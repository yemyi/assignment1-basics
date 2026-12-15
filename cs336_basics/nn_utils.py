from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch import Tensor


def cross_entropy(inputs: Tensor, targets: Tensor) -> Tensor:
    """Average cross-entropy loss over all leading batch dimensions.

    Args:
        inputs: Unnormalized logits with shape ``(..., vocab_size)``.
        targets: Ground-truth class indices with shape ``(...)``.
    """
    shifted = inputs - inputs.max(dim=-1, keepdim=True).values
    log_sum_exp = torch.log(torch.exp(shifted).sum(dim=-1))
    target_logits = shifted.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return (log_sum_exp - target_logits).mean()


def cosine_learning_rate_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    """Cosine learning rate decay with linear warmup."""
    if it < warmup_iters:
        return max_learning_rate * it / warmup_iters
    if it > cosine_cycle_iters:
        return min_learning_rate
    progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_learning_rate + (max_learning_rate - min_learning_rate) * cosine_factor


def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    """Clip the combined L2 norm of gradients in place."""
    grads = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if not grads:
        return
    with torch.no_grad():
        total_norm_sq = torch.zeros((), device=grads[0].device, dtype=grads[0].dtype)
        for grad in grads:
            total_norm_sq = total_norm_sq + grad.detach().pow(2).sum()
        total_norm = total_norm_sq.sqrt()
        clip_coefficient = max_l2_norm / (total_norm + 1e-6)
        if clip_coefficient < 1.0:
            for grad in grads:
                grad.mul_(clip_coefficient)
