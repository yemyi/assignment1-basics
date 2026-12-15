from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import numpy.typing as npt
import torch

from cs336_basics.model import TransformerLM
from cs336_basics.nn_utils import (
    cosine_learning_rate_schedule,
    cross_entropy,
    get_batch,
    gradient_clipping,
    load_checkpoint,
    save_checkpoint,
)
from cs336_basics.optimizer import AdamW

_DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Transformer language model.")
    parser.add_argument("--train-data", type=str, required=True, help="Path to .npy or raw token array.")
    parser.add_argument("--val-data", type=str, default=None, help="Optional path to validation token array.")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Directory for checkpoints.")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint to resume from.")
    parser.add_argument("--log-file", type=str, default=None, help="JSONL log file.")
    parser.add_argument("--data-dtype", type=str, default="uint16", help="Raw token array dtype if not .npy.")
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--d-ff", type=int, default=1344)
    parser.add_argument("--rope-theta", type=float, default=10_000.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=1_000)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--cosine-cycle-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--checkpoint-interval", type=int, default=500)
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda, mps, ...")
    parser.add_argument("--dtype", type=str, default="float32", choices=sorted(_DTYPE_MAP))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-rmsnorm", action="store_true", help="Remove all RMSNorm layers (ablation).")
    parser.add_argument("--post-norm", action="store_true", help="Use post-norm Transformer blocks (ablation).")
    parser.add_argument("--no-rope", action="store_true", help="Disable RoPE positional embeddings (ablation).")
    parser.add_argument("--ffn-type", type=str, default="swiglu", choices=["swiglu", "silu"], help="FFN variant.")
    parser.add_argument("--compile", action="store_true", help="Compile the model with torch.compile.")
    return parser.parse_args(argv)


def resolve_device(device_name: str) -> torch.device:
    if device_name != "auto":
        return torch.device(device_name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_dataset(path: str | os.PathLike[str], data_dtype: str) -> npt.NDArray[Any]:
    if Path(path).suffix == ".npy":
        return np.load(path, mmap_mode="r")
    return np.memmap(path, dtype=np.dtype(data_dtype), mode="r")


def evaluate_loss(
    model: torch.nn.Module,
    dataset: npt.NDArray[Any],
    batch_size: int,
    context_length: int,
    device: torch.device,
    num_batches: int,
) -> float:
    model.eval()
    num_possible_starts = len(dataset) - context_length
    if num_possible_starts <= 0:
        raise ValueError("dataset is too short for the requested context_length")
    total_examples = max(1, batch_size * num_batches)
    starts = np.linspace(0, num_possible_starts - 1, total_examples, dtype=np.int64)
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for batch_index in range(num_batches):
            batch_starts = starts[batch_index * batch_size : (batch_index + 1) * batch_size]
            if len(batch_starts) == 0:
                continue
            inputs = np.stack([dataset[start : start + context_length] for start in batch_starts])
            targets = np.stack([dataset[start + 1 : start + 1 + context_length] for start in batch_starts])
            inputs_tensor = torch.tensor(inputs, dtype=torch.long, device=device)
            targets_tensor = torch.tensor(targets, dtype=torch.long, device=device)
            logits = model(inputs_tensor)
            loss = cross_entropy(logits, targets_tensor)
            token_count = len(batch_starts) * context_length
            total_loss += float(loss.item()) * token_count
            total_tokens += token_count
    model.train()
    return total_loss / total_tokens if total_tokens > 0 else float("nan")


def write_log(log_handle: TextIO | None, record: dict[str, Any]) -> None:
    if log_handle is not None:
        log_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        log_handle.flush()


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = resolve_device(args.device)
    data_dtype = _DTYPE_MAP[args.dtype]
    train_dataset = load_dataset(args.train_data, args.data_dtype)
    val_dataset = load_dataset(args.val_data, args.data_dtype) if args.val_data else None
    cosine_cycle_steps = args.cosine_cycle_steps if args.cosine_cycle_steps is not None else args.max_steps

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
        device=device,
        dtype=data_dtype,
        use_rmsnorm=not args.no_rmsnorm,
        use_post_norm=args.post_norm,
        use_rope=not args.no_rope,
        ffn_type=args.ffn_type,
    )
    forward_model: Any = model
    if args.compile:
        forward_model = torch.compile(model)

    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )

    iteration = 0
    if args.resume is not None:
        iteration = load_checkpoint(args.resume, model, optimizer)

    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir is not None else None
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.perf_counter()
    log_path = Path(args.log_file) if args.log_file is not None else None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = log_path.open("a", encoding="utf-8") if log_path is not None else None

    try:
        write_log(
            log_handle,
            {
                "type": "config",
                "device": str(device),
                "args": vars(args),
                "start_iteration": iteration,
                "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            },
        )
        print(
            f"device={device} params={sum(p.numel() for p in model.parameters()):,} "
            f"start_iteration={iteration} max_steps={args.max_steps}"
        )

        if val_dataset is not None and args.eval_interval > 0:
            val_loss = evaluate_loss(
                model, val_dataset, args.batch_size, args.context_length, device, args.eval_batches
            )
            write_log(
                log_handle,
                {
                    "type": "eval",
                    "step": iteration,
                    "val_loss": val_loss,
                    "wall_time": time.perf_counter() - start_time,
                },
            )
            print(f"step {iteration}: val_loss={val_loss:.4f}")

        model.train()
        while iteration < args.max_steps:
            learning_rate = cosine_learning_rate_schedule(
                it=iteration,
                max_learning_rate=args.lr,
                min_learning_rate=args.min_lr,
                warmup_iters=args.warmup_steps,
                cosine_cycle_iters=cosine_cycle_steps,
            )
            for group in optimizer.param_groups:
                group["lr"] = learning_rate

            inputs, targets = get_batch(train_dataset, args.batch_size, args.context_length, str(device))
            optimizer.zero_grad()
            logits = forward_model(inputs)
            loss = cross_entropy(logits, targets)
            loss.backward()
            if args.grad_clip > 0:
                gradient_clipping(model.parameters(), args.grad_clip)
            optimizer.step()
            iteration += 1

            if args.log_interval > 0 and (iteration % args.log_interval == 0 or iteration == args.max_steps):
                record = {
                    "type": "train",
                    "step": iteration,
                    "loss": float(loss.item()),
                    "lr": learning_rate,
                    "wall_time": time.perf_counter() - start_time,
                }
                write_log(log_handle, record)
                print(f"step {iteration}: loss={loss.item():.4f} lr={learning_rate:.6g}")

            if val_dataset is not None and args.eval_interval > 0 and iteration % args.eval_interval == 0:
                val_loss = evaluate_loss(
                    model, val_dataset, args.batch_size, args.context_length, device, args.eval_batches
                )
                write_log(
                    log_handle,
                    {
                        "type": "eval",
                        "step": iteration,
                        "val_loss": val_loss,
                        "wall_time": time.perf_counter() - start_time,
                    },
                )
                print(f"step {iteration}: val_loss={val_loss:.4f}")

            if (
                checkpoint_dir is not None
                and args.checkpoint_interval > 0
                and (iteration % args.checkpoint_interval == 0 or iteration == args.max_steps)
            ):
                checkpoint_path = checkpoint_dir / f"checkpoint_{iteration:07d}.pt"
                save_checkpoint(model, optimizer, iteration, checkpoint_path)
                write_log(
                    log_handle,
                    {
                        "type": "checkpoint",
                        "step": iteration,
                        "path": str(checkpoint_path),
                        "wall_time": time.perf_counter() - start_time,
                    },
                )
                print(f"step {iteration}: saved checkpoint to {checkpoint_path}")

        write_log(
            log_handle,
            {
                "type": "finished",
                "step": iteration,
                "wall_time": time.perf_counter() - start_time,
            },
        )
    finally:
        if log_handle is not None:
            log_handle.close()


if __name__ == "__main__":
    main()
