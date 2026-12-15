from __future__ import annotations

import argparse
from collections.abc import Sequence

import torch
from torch import Tensor

from cs336_basics.model import TransformerLM, softmax
from cs336_basics.nn_utils import load_checkpoint
from cs336_basics.optimizer import AdamW
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.train import resolve_device


def sample_next_token(
    logits: Tensor,
    temperature: float = 1.0,
    top_p: float | None = None,
    generator: torch.Generator | None = None,
) -> int:
    """Sample one token ID from next-token logits with temperature and top-p filtering."""
    if temperature < 0:
        raise ValueError(f"temperature must be non-negative, got {temperature}")
    logits_float = logits.detach().to(torch.float32)
    if temperature == 0.0:
        return int(torch.argmax(logits_float).item())
    if top_p is not None and not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")

    probabilities = softmax(logits_float / temperature, dim=-1)
    if top_p is not None and top_p < 1.0:
        sorted_probabilities, sorted_indices = torch.sort(probabilities, descending=True)
        cumulative_before = torch.cumsum(sorted_probabilities, dim=-1) - sorted_probabilities
        keep_mask = cumulative_before < top_p
        filtered_sorted = sorted_probabilities * keep_mask
        probabilities = torch.zeros_like(probabilities)
        probabilities.scatter_(-1, sorted_indices, filtered_sorted)
        probabilities = probabilities / probabilities.sum()

    sampled = torch.multinomial(probabilities, num_samples=1, generator=generator)
    return int(sampled.item())


@torch.no_grad()
def generate(
    model: torch.nn.Module,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    temperature: float = 1.0,
    top_p: float | None = None,
    eos_token_id: int | None = None,
    context_length: int | None = None,
    device: torch.device | None = None,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Autoregressively generate token IDs after a prompt."""
    if not prompt_ids:
        raise ValueError("prompt_ids must not be empty")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")

    sequence = list(prompt_ids)
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            model_input = sequence[-context_length:] if context_length is not None else sequence
            input_tensor = torch.tensor([model_input], dtype=torch.long, device=device)
            logits = model(input_tensor)[0, -1, :]
            next_token = sample_next_token(logits, temperature=temperature, top_p=top_p, generator=generator)
            if eos_token_id is not None and next_token == eos_token_id:
                break
            sequence.append(next_token)
    finally:
        model.train(was_training)
    return sequence[len(prompt_ids) :]


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text from a trained Transformer LM.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--vocab-file", type=str, required=True)
    parser.add_argument("--merges-file", type=str, required=True)
    parser.add_argument("--special-tokens", type=str, default="<|endoftext|>")
    parser.add_argument("--prompt", type=str, default="Once upon a time")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--d-ff", type=int, default=1344)
    parser.add_argument("--rope-theta", type=float, default=10_000.0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    special_tokens = [token for token in args.special_tokens.split(",") if token]
    tokenizer = Tokenizer.from_files(args.vocab_file, args.merges_file, special_tokens=special_tokens)

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
        device=device,
    )
    optimizer = AdamW(model.parameters())
    load_checkpoint(args.checkpoint, model, optimizer)
    model.eval()

    prompt_ids = tokenizer.encode(args.prompt)
    eos_token_id = next(
        (token_id for token_id, token in tokenizer.vocab.items() if token == b"<|endoftext|>"),
        None,
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)
    generated_ids = generate(
        model,
        prompt_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p if args.top_p < 1.0 else None,
        eos_token_id=eos_token_id,
        context_length=args.context_length,
        device=device,
        generator=generator,
    )
    print(args.prompt + tokenizer.decode(generated_ids))


if __name__ == "__main__":
    main()
