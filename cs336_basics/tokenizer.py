from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from typing import Any

import regex as re

from cs336_basics.bpe import BYTE_TOKENS, PRETOKEN_PATTERN, load_tokenizer_files


class Tokenizer:
    """A byte-level BPE tokenizer supporting special tokens."""

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ) -> None:
        self.vocab: dict[int, bytes] = dict(vocab)
        self.merges: list[tuple[bytes, bytes]] = list(merges)

        reverse_vocab: dict[bytes, int] = {token: token_id for token_id, token in self.vocab.items()}
        next_id = max(self.vocab, default=-1) + 1
        self.special_tokens: list[str] = []
        seen_specials: set[str] = set()
        for token in special_tokens or []:
            if not token or token in seen_specials:
                continue
            seen_specials.add(token)
            self.special_tokens.append(token)
            encoded = token.encode("utf-8")
            if encoded not in reverse_vocab:
                self.vocab[next_id] = encoded
                reverse_vocab[encoded] = next_id
                next_id += 1

        self.token_to_id: dict[bytes, int] = {token: token_id for token_id, token in self.vocab.items()}
        self.merge_ranks: dict[tuple[bytes, bytes], int] = {}
        for rank, pair in enumerate(self.merges):
            self.merge_ranks.setdefault(pair, rank)

        self._special_to_id: dict[str, int] = {
            token: self.token_to_id[token.encode("utf-8")] for token in self.special_tokens
        }
        ordered_specials = sorted(self.special_tokens, key=len, reverse=True)
        self._special_pattern: Any | None = (
            re.compile("(" + "|".join(re.escape(token) for token in ordered_specials) + ")")
            if ordered_specials
            else None
        )
        self._special_prefixes: set[str] = {
            token[:prefix_length] for token in self.special_tokens for prefix_length in range(1, len(token))
        }
        self._max_special_len = max((len(token) for token in self.special_tokens), default=0)

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str | os.PathLike[str],
        merges_filepath: str | os.PathLike[str],
        special_tokens: list[str] | None = None,
    ) -> Tokenizer:
        vocab, merges = load_tokenizer_files(vocab_filepath, merges_filepath)
        return cls(vocab, merges, special_tokens)

    def _encode_pretoken(self, pretoken: str) -> list[int]:
        encoded = pretoken.encode("utf-8")
        tokens: list[bytes] = [BYTE_TOKENS[byte] for byte in encoded]

        while len(tokens) > 1:
            best_rank: int | None = None
            best_pair: tuple[bytes, bytes] | None = None
            for index in range(len(tokens) - 1):
                pair = (tokens[index], tokens[index + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break

            merged_tokens: list[bytes] = []
            index = 0
            while index < len(tokens):
                if index + 1 < len(tokens) and tokens[index] == best_pair[0] and tokens[index + 1] == best_pair[1]:
                    merged_tokens.append(best_pair[0] + best_pair[1])
                    index += 2
                else:
                    merged_tokens.append(tokens[index])
                    index += 1
            tokens = merged_tokens

        return [self.token_to_id[token] for token in tokens]

    def _encode_normal_with_tail(self, text: str, hold_last: bool) -> tuple[list[int], str]:
        ids: list[int] = []
        previous: Any | None = None
        for match in PRETOKEN_PATTERN.finditer(text):
            if previous is not None:
                ids.extend(self._encode_pretoken(previous.group(0)))
            previous = match
        if previous is None:
            return ids, text if hold_last else ""
        if hold_last:
            return ids, text[previous.start() :]
        ids.extend(self._encode_pretoken(previous.group(0)))
        return ids, ""

    def _encode_normal(self, text: str) -> list[int]:
        ids, _ = self._encode_normal_with_tail(text, hold_last=False)
        return ids

    def _encode_piece(self, text: str) -> list[int]:
        if not text:
            return []
        if self._special_pattern is None:
            return self._encode_normal(text)

        ids: list[int] = []
        for index, part in enumerate(self._special_pattern.split(text)):
            if index % 2 == 1:
                ids.append(self._special_to_id[part])
            elif part:
                ids.extend(self._encode_normal(part))
        return ids

    def _special_tail_hold_len(self, buffer: str) -> int:
        if not self.special_tokens:
            return 0
        max_complete = 0
        for token in self.special_tokens:
            if len(token) > max_complete and buffer.endswith(token):
                max_complete = len(token)
        limit = min(len(buffer), self._max_special_len - 1)
        for length in range(limit, 0, -1):
            if buffer[-length:] in self._special_prefixes:
                if length >= max_complete:
                    return length
                return 0
        return 0

    def _consume_pending(self, buffer: str, final: bool) -> tuple[list[int], str]:
        if not buffer:
            return [], ""
        if final:
            return self._encode_piece(buffer), ""

        special_hold = self._special_tail_hold_len(buffer)
        cutoff = len(buffer) - special_hold
        base = buffer[:cutoff]
        suffix = buffer[cutoff:]
        ids: list[int] = []
        if not base:
            return ids, suffix

        if self._special_pattern is None:
            normal_ids, normal_tail = self._encode_normal_with_tail(base, hold_last=True)
            return normal_ids, normal_tail + suffix

        parts = self._special_pattern.split(base)
        tail = ""
        for index, part in enumerate(parts):
            if index % 2 == 1:
                ids.append(self._special_to_id[part])
            elif index == len(parts) - 1 and part:
                normal_ids, tail = self._encode_normal_with_tail(part, hold_last=True)
                ids.extend(normal_ids)
            elif part:
                ids.extend(self._encode_normal(part))
        return ids, tail + suffix

    def encode(self, text: str) -> list[int]:
        return self._encode_piece(text)

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        pending = ""
        for chunk in iterable:
            if not chunk:
                continue
            pending += chunk
            ids, pending = self._consume_pending(pending, final=False)
            yield from ids
        ids, _ = self._consume_pending(pending, final=True)
        yield from ids

    def decode(self, ids: list[int]) -> str:
        token_bytes = b"".join(self.vocab[token_id] for token_id in ids)
        return token_bytes.decode("utf-8", errors="replace")
