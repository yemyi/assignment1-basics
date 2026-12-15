from __future__ import annotations

from collections import Counter
import heapq
import json
import os
from pathlib import Path
from typing import Any

import regex as re

# Regex pre-tokenizer from the assignment handout (a variant of GPT-2's pattern).
PRETOKEN_PATTERN = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

# Reuse single-byte bytes objects to avoid repeatedly allocating them.
BYTE_TOKENS: tuple[bytes, ...] = tuple(bytes([value]) for value in range(256))

Token = bytes
Pair = tuple[Token, Token]


def _build_special_pattern(special_tokens: list[str]) -> Any | None:
    """Build a pattern matching special tokens, preferring longer matches."""
    unique_tokens = sorted({token for token in special_tokens if token}, key=len, reverse=True)
    if not unique_tokens:
        return None
    return re.compile("|".join(re.escape(token) for token in unique_tokens))


def _count_pretokens(text: str, special_pattern: Any | None) -> dict[tuple[Token, ...], int]:
    """Pre-tokenize text, treating special tokens as hard boundaries, and count pre-tokens."""
    counts: dict[tuple[Token, ...], int] = {}
    segments = special_pattern.split(text) if special_pattern is not None else [text]
    for segment in segments:
        if not segment:
            continue
        for match in PRETOKEN_PATTERN.finditer(segment):
            encoded = match.group(0).encode("utf-8")
            pretoken = tuple(BYTE_TOKENS[value] for value in encoded)
            counts[pretoken] = counts.get(pretoken, 0) + 1
    return counts


def _merge_occurrences(tokens: list[Token], pair: Pair) -> list[Token]:
    """Merge all non-overlapping occurrences of pair in tokens, left to right."""
    first, second = pair
    merged = first + second
    result: list[Token] = []
    index = 0
    length = len(tokens)
    while index < length:
        if index + 1 < length and tokens[index] == first and tokens[index + 1] == second:
            result.append(merged)
            index += 2
        else:
            result.append(tokens[index])
            index += 1
    return result


class _PairIndex:
    """Maintain pair counts and efficiently retrieve the most frequent pair.

    Ties are broken by choosing the lexicographically greatest pair, matching
    Python's ``max`` over ``tuple[bytes, bytes]`` values.
    """

    def __init__(self, pair_counts: dict[Pair, int]) -> None:
        self.counts: dict[Pair, int] = dict(pair_counts)
        self.buckets: dict[int, set[Pair]] = {}
        self.heap: list[int] = []
        for pair, count in self.counts.items():
            if count <= 0:
                continue
            if count in self.buckets:
                self.buckets[count].add(pair)
            else:
                self.buckets[count] = {pair}
                heapq.heappush(self.heap, -count)

    def _add_to_bucket(self, pair: Pair, count: int) -> None:
        bucket = self.buckets.get(count)
        if bucket is None:
            self.buckets[count] = {pair}
            heapq.heappush(self.heap, -count)
        else:
            bucket.add(pair)

    def _remove_from_bucket(self, pair: Pair, count: int) -> None:
        bucket = self.buckets[count]
        bucket.remove(pair)
        if not bucket:
            del self.buckets[count]

    def change(self, pair: Pair, delta: int) -> None:
        if delta == 0:
            return
        old_count = self.counts.get(pair, 0)
        new_count = old_count + delta
        if old_count > 0:
            self._remove_from_bucket(pair, old_count)
        if new_count > 0:
            self.counts[pair] = new_count
            self._add_to_bucket(pair, new_count)
        else:
            self.counts.pop(pair, None)

    def best_pair(self) -> tuple[Pair, int] | None:
        while self.heap and -self.heap[0] not in self.buckets:
            heapq.heappop(self.heap)
        if not self.heap:
            return None
        best_count = -self.heap[0]
        bucket = self.buckets[best_count]
        return max(bucket), best_count


def train_bpe(
    input_path: str | os.PathLike[str],
    vocab_size: int,
    special_tokens: list[str],
    **kwargs: object,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Train a byte-level BPE tokenizer.

    Args:
        input_path: Path to a UTF-8 text corpus.
        vocab_size: Maximum final vocabulary size, including all special tokens.
        special_tokens: Strings that act as hard boundaries during training.
        **kwargs: Reserved for compatibility with callers.

    Returns:
        A tuple of ``(vocab, merges)``. ``vocab`` maps token IDs to byte strings,
        and ``merges`` lists the learned merges in creation order.
    """
    del kwargs
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")

    text = Path(input_path).read_text(encoding="utf-8")
    special_pattern = _build_special_pattern(special_tokens)
    pretoken_counts = _count_pretokens(text, special_pattern)

    vocab: dict[int, bytes] = {index: BYTE_TOKENS[index] for index in range(256)}
    seen_specials: set[str] = set()
    for token in special_tokens:
        if token in seen_specials:
            continue
        seen_specials.add(token)
        vocab[len(vocab)] = token.encode("utf-8")

    num_merges = max(0, vocab_size - len(vocab))
    merges: list[tuple[bytes, bytes]] = []
    if num_merges == 0 or not pretoken_counts:
        return vocab, merges

    words: list[list[Token]] = [list(pretoken) for pretoken in pretoken_counts]
    frequencies: list[int] = list(pretoken_counts.values())
    pair_counts: dict[Pair, int] = {}
    pair_to_words: dict[Pair, set[int]] = {}

    for word_id, tokens in enumerate(words):
        frequency = frequencies[word_id]
        for pair in zip(tokens, tokens[1:]):
            pair_counts[pair] = pair_counts.get(pair, 0) + frequency
            pair_to_words.setdefault(pair, set()).add(word_id)

    pair_index = _PairIndex(pair_counts)

    while len(merges) < num_merges:
        best = pair_index.best_pair()
        if best is None:
            break
        best_pair, _ = best
        merges.append(best_pair)
        vocab[len(vocab)] = best_pair[0] + best_pair[1]

        affected_words = list(pair_to_words.get(best_pair, ()))
        for word_id in affected_words:
            tokens = words[word_id]
            old_counter: Counter[Pair] = Counter(zip(tokens, tokens[1:]))
            new_tokens = _merge_occurrences(tokens, best_pair)
            if len(new_tokens) == len(tokens):
                continue
            new_counter: Counter[Pair] = Counter(zip(new_tokens, new_tokens[1:]))
            frequency = frequencies[word_id]

            for pair in old_counter.keys() | new_counter.keys():
                old_occurrences = old_counter.get(pair, 0)
                new_occurrences = new_counter.get(pair, 0)
                if old_occurrences == new_occurrences:
                    continue

                pair_index.change(pair, (new_occurrences - old_occurrences) * frequency)
                if old_occurrences > 0 and new_occurrences == 0:
                    members = pair_to_words.get(pair)
                    if members is not None:
                        members.discard(word_id)
                        if not members:
                            del pair_to_words[pair]
                elif old_occurrences == 0 and new_occurrences > 0:
                    pair_to_words.setdefault(pair, set()).add(word_id)

            words[word_id] = new_tokens

    return vocab, merges


def gpt2_bytes_to_unicode() -> dict[int, str]:
    """Return the GPT-2 byte-to-printable-Unicode mapping used for serialization."""
    byte_values = (
        list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    )
    code_points = byte_values[:]
    n = 0
    for byte in range(256):
        if byte not in byte_values:
            byte_values.append(byte)
            code_points.append(256 + n)
            n += 1
    return dict(zip(byte_values, (chr(code_point) for code_point in code_points), strict=True))


def save_tokenizer_files(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    vocab_filepath: str | os.PathLike[str],
    merges_filepath: str | os.PathLike[str],
) -> None:
    """Serialize a vocabulary and merges in the GPT-2 JSON/text format."""
    encoder = gpt2_bytes_to_unicode()

    def encode_token(token: bytes) -> str:
        return "".join(encoder[byte] for byte in token)

    vocab_json = {encode_token(token): token_id for token_id, token in vocab.items()}
    with Path(vocab_filepath).open("w", encoding="utf-8") as vocab_file:
        json.dump(vocab_json, vocab_file, ensure_ascii=False)
    with Path(merges_filepath).open("w", encoding="utf-8") as merges_file:
        for first, second in merges:
            merges_file.write(f"{encode_token(first)} {encode_token(second)}\n")


def load_tokenizer_files(
    vocab_filepath: str | os.PathLike[str],
    merges_filepath: str | os.PathLike[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Load a vocabulary and merges serialized by :func:`save_tokenizer_files`."""
    decoder = {character: byte for byte, character in gpt2_bytes_to_unicode().items()}

    def decode_token(token: str) -> bytes:
        return bytes(decoder[character] for character in token)

    with Path(vocab_filepath).open(encoding="utf-8") as vocab_file:
        raw_vocab: dict[str, int] = json.load(vocab_file)
    vocab = {int(token_id): decode_token(token) for token, token_id in raw_vocab.items()}

    merges: list[tuple[bytes, bytes]] = []
    with Path(merges_filepath).open(encoding="utf-8") as merges_file:
        for line in merges_file:
            cleaned = line.rstrip("\n")
            parts = cleaned.split(" ")
            if len(parts) != 2:
                continue
            merges.append((decode_token(parts[0]), decode_token(parts[1])))
    return vocab, merges
