from __future__ import annotations

import html
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from cs336_basics.bpe import save_tokenizer_files, train_bpe
from cs336_basics.tokenizer import Tokenizer

_COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]


def prepare_dataset(
    corpus_path: str | Path,
    output_dir: str | Path,
    vocab_size: int = 1_000,
    special_token: str = "<|endoftext|>",
    split_fraction: float = 0.9,
) -> dict[str, Any]:
    """Train a local BPE tokenizer on a fixture corpus and save tokenized train/val arrays."""
    corpus_path = Path(corpus_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    vocab, merges = train_bpe(corpus_path, vocab_size, [special_token])
    tokenizer_time = time.perf_counter() - start
    save_tokenizer_files(vocab, merges, output_dir / "vocab.json", output_dir / "merges.txt")

    tokenizer = Tokenizer(vocab, merges, [special_token])
    encode_start = time.perf_counter()
    with corpus_path.open(encoding="utf-8") as handle:
        tokens = np.fromiter(tokenizer.encode_iterable(handle), dtype=np.uint16)
    encode_time = time.perf_counter() - encode_start

    eot_bytes = special_token.encode("utf-8")
    eot_id = next(token_id for token_id, token in vocab.items() if token == eot_bytes)
    target_split = int(len(tokens) * split_fraction)
    candidates = np.flatnonzero(tokens[target_split:] == eot_id)
    split_index = int(target_split + candidates[0] + 1) if len(candidates) > 0 else target_split
    train_tokens: npt.NDArray[np.uint16] = tokens[:split_index]
    val_tokens: npt.NDArray[np.uint16] = tokens[split_index:]
    np.save(output_dir / "train_tokens.npy", train_tokens)
    np.save(output_dir / "val_tokens.npy", val_tokens)

    corpus_bytes = corpus_path.stat().st_size
    metadata: dict[str, Any] = {
        "corpus_path": str(corpus_path),
        "corpus_bytes": corpus_bytes,
        "vocab_size": len(vocab),
        "special_token": special_token,
        "eot_id": eot_id,
        "tokenizer_seconds": tokenizer_time,
        "encode_seconds": encode_time,
        "total_tokens": int(len(tokens)),
        "train_tokens": int(len(train_tokens)),
        "val_tokens": int(len(val_tokens)),
        "split_index": split_index,
        "bytes_per_token": corpus_bytes / len(tokens),
        "vocab_file": str(output_dir / "vocab.json"),
        "merges_file": str(output_dir / "merges.txt"),
        "train_file": str(output_dir / "train_tokens.npy"),
        "val_file": str(output_dir / "val_tokens.npy"),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def extract_curve(records: list[dict[str, Any]], metric: str) -> list[tuple[int, float]]:
    curve: list[tuple[int, float]] = []
    for record in records:
        if metric == "train_loss" and record.get("type") == "train":
            value = float(record["loss"])
        elif metric == "val_loss" and record.get("type") == "eval":
            value = float(record["val_loss"])
        else:
            continue
        if math.isfinite(value):
            curve.append((int(record["step"]), value))
    return curve


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Return compact summary statistics for one run log."""
    configs = [record for record in records if record.get("type") == "config"]
    trains = [record for record in records if record.get("type") == "train"]
    evals = [record for record in records if record.get("type") == "eval"]
    finished = [record for record in records if record.get("type") == "finished"]
    summary: dict[str, Any] = {
        "args": configs[-1].get("args", {}) if configs else {},
        "start_iteration": configs[0].get("start_iteration") if configs else None,
        "parameter_count": configs[0].get("parameter_count") if configs else None,
        "final_train_loss": float(trains[-1]["loss"]) if trains else None,
        "final_val_loss": float(evals[-1]["val_loss"]) if evals else None,
        "steps": int(finished[-1]["step"]) if finished else (int(trains[-1]["step"]) if trains else None),
        "wall_time": float(finished[-1]["wall_time"]) if finished else None,
    }
    return summary


def write_loss_svg(
    curves: dict[str, list[tuple[int, float]]],
    output_path: str | Path,
    title: str = "Validation loss",
    width: int = 860,
    height: int = 480,
) -> None:
    """Draw one or more (step, loss) curves into a self-contained SVG file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    valid_curves = {label: [(x, y) for x, y in points if math.isfinite(y)] for label, points in curves.items()}
    valid_curves = {label: points for label, points in valid_curves.items() if points}
    if not valid_curves:
        output_path.write_text('<svg xmlns="http://www.w3.org/2000/svg"></svg>', encoding="utf-8")
        return

    left, right, top, bottom = 78, 24, 48, 58
    plot_width = width - left - right
    plot_height = height - top - bottom
    all_x = [x for points in valid_curves.values() for x, _ in points]
    all_y = [y for points in valid_curves.values() for _, y in points]
    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    if max_x == min_x:
        max_x = min_x + 1
    if max_y == min_y:
        max_y = min_y + 1.0
    y_padding = (max_y - min_y) * 0.05
    min_y -= y_padding
    max_y += y_padding

    def scale_x(value: float) -> float:
        return left + (value - min_x) / (max_x - min_x) * plot_width

    def scale_y(value: float) -> float:
        return top + (max_y - value) / (max_y - min_y) * plot_height

    elements: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2:.1f}" y="26" text-anchor="middle" font-family="sans-serif" font-size="18">{html.escape(title)}</text>',
    ]
    for tick in range(5):
        fraction = tick / 4
        y_value = min_y + (max_y - min_y) * fraction
        y_pos = scale_y(y_value)
        elements.append(f'<line x1="{left}" y1="{y_pos:.2f}" x2="{width - right}" y2="{y_pos:.2f}" stroke="#e6e6e6"/>')
        elements.append(
            f'<text x="{left - 8}" y="{y_pos + 4:.2f}" text-anchor="end" font-family="sans-serif" font-size="11">{y_value:.3f}</text>'
        )
        x_value = min_x + (max_x - min_x) * fraction
        x_pos = scale_x(x_value)
        elements.append(f'<line x1="{x_pos:.2f}" y1="{top}" x2="{x_pos:.2f}" y2="{height - bottom}" stroke="#f2f2f2"/>')
        elements.append(
            f'<text x="{x_pos:.2f}" y="{height - bottom + 18}" text-anchor="middle" font-family="sans-serif" font-size="11">{int(round(x_value))}</text>'
        )
    elements.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" stroke="#333"/>')
    elements.append(
        f'<line x1="{left}" y1="{height - bottom}" x2="{width - right}" y2="{height - bottom}" stroke="#333"/>'
    )
    elements.append(
        f'<text x="{width / 2:.1f}" y="{height - 14}" text-anchor="middle" font-family="sans-serif" font-size="13">step</text>'
    )
    elements.append(
        f'<text x="18" y="{height / 2:.1f}" text-anchor="middle" font-family="sans-serif" font-size="13" transform="rotate(-90 18 {height / 2:.1f})">loss</text>'
    )

    for index, (label, points) in enumerate(valid_curves.items()):
        color = _COLORS[index % len(_COLORS)]
        point_string = " ".join(f"{scale_x(x):.2f},{scale_y(y):.2f}" for x, y in points)
        elements.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{point_string}"/>')
        legend_y = top + 14 + index * 18
        elements.append(
            f'<line x1="{width - right - 190}" y1="{legend_y}" x2="{width - right - 160}" y2="{legend_y}" stroke="{color}" stroke-width="3"/>'
        )
        elements.append(
            f'<text x="{width - right - 152}" y="{legend_y + 4}" font-family="sans-serif" font-size="12">{html.escape(label)}</text>'
        )
    elements.append("</svg>")
    output_path.write_text("\n".join(elements) + "\n", encoding="utf-8")
