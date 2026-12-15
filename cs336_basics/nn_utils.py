from __future__ import annotations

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
