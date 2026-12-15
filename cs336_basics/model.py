from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn.init import trunc_normal_


class Linear(nn.Module):
    """A bias-free linear transformation y = W x."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        std = math.sqrt(2.0 / (in_features + out_features))
        trunc_normal_(self.weight, mean=0.0, std=std, a=-3.0 * std, b=3.0 * std)

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.weight.transpose(-1, -2)


class Embedding(nn.Module):
    """An embedding lookup table."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))
        trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids: Tensor) -> Tensor:
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: Tensor) -> Tensor:
        input_dtype = x.dtype
        x_float = x.to(torch.float32)
        rms = torch.sqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        result = (x_float / rms) * self.weight.to(torch.float32)
        return result.to(input_dtype)


def silu(x: Tensor) -> Tensor:
    """SiLU activation: x * sigmoid(x)."""
    return x * torch.sigmoid(x)


def softmax(x: Tensor, dim: int) -> Tensor:
    """Numerically stable softmax along the given dimension."""
    shifted = x - x.max(dim=dim, keepdim=True).values
    exponentials = torch.exp(shifted)
    return exponentials / exponentials.sum(dim=dim, keepdim=True)


def scaled_dot_product_attention(
    Q: Tensor,
    K: Tensor,
    V: Tensor,
    mask: Tensor | None = None,
) -> Tensor:
    """Scaled dot-product attention with an optional boolean mask (True means attend)."""
    d_k = Q.shape[-1]
    scores = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(~mask.to(dtype=torch.bool), float("-inf"))
    attention_weights = softmax(scores, dim=-1)
    return attention_weights @ V


class CausalMultiHeadSelfAttention(nn.Module):
    """Causal multi-head self-attention with optional rotary embeddings."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        rope: RotaryPositionalEmbedding | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.rope = rope

    def forward(self, x: Tensor, token_positions: Tensor | None = None) -> Tensor:
        *leading, sequence_length, _ = x.shape
        q = self.q_proj(x).view(*leading, sequence_length, self.num_heads, self.d_head).transpose(-3, -2)
        k = self.k_proj(x).view(*leading, sequence_length, self.num_heads, self.d_head).transpose(-3, -2)
        v = self.v_proj(x).view(*leading, sequence_length, self.num_heads, self.d_head).transpose(-3, -2)

        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(sequence_length, device=x.device)
            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)

        causal_mask = torch.tril(torch.ones(sequence_length, sequence_length, dtype=torch.bool, device=x.device))
        attended = scaled_dot_product_attention(q, k, v, causal_mask)
        concatenated = attended.transpose(-3, -2).contiguous().view(*leading, sequence_length, self.d_model)
        return self.output_proj(concatenated)


class _Identity(nn.Module):
    """A parameter-free identity module used for ablations."""

    def forward(self, x: Tensor) -> Tensor:
        return x


class TransformerBlock(nn.Module):
    """A pre-norm Transformer block with causal attention and SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int,
        theta: float,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        *,
        use_rmsnorm: bool = True,
        use_post_norm: bool = False,
        use_rope: bool = True,
        ffn_type: str = "swiglu",
    ) -> None:
        super().__init__()
        if ffn_type not in {"swiglu", "silu"}:
            raise ValueError(f"Unknown ffn_type: {ffn_type}")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.use_rmsnorm = use_rmsnorm
        self.use_post_norm = use_post_norm
        self.use_rope = use_rope
        self.ffn_type = ffn_type
        rope = (
            RotaryPositionalEmbedding(
                theta=theta,
                d_k=d_model // num_heads,
                max_seq_len=max_seq_len,
                device=device,
            )
            if use_rope
            else None
        )
        self.attn = CausalMultiHeadSelfAttention(
            d_model,
            num_heads,
            rope=rope,
            device=device,
            dtype=dtype,
        )
        self.ln1: nn.Module = RMSNorm(d_model, device=device, dtype=dtype) if use_rmsnorm else _Identity()
        self.ffn: nn.Module = (
            SwiGLU(d_model, d_ff, device=device, dtype=dtype)
            if ffn_type == "swiglu"
            else SiLUFeedForward(d_model, d_ff, device=device, dtype=dtype)
        )
        self.ln2: nn.Module = RMSNorm(d_model, device=device, dtype=dtype) if use_rmsnorm else _Identity()

    def forward(self, x: Tensor, token_positions: Tensor | None = None) -> Tensor:
        if self.use_post_norm:
            z = self.ln1(x + self.attn(x, token_positions))
            return self.ln2(z + self.ffn(z))
        z = x + self.attn(self.ln1(x), token_positions)
        return z + self.ffn(self.ln2(z))


class TransformerLM(nn.Module):
    """A decoder-only Transformer language model."""

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        *,
        use_rmsnorm: bool = True,
        use_post_norm: bool = False,
        use_rope: bool = True,
        ffn_type: str = "swiglu",
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.rope_theta = rope_theta
        self.use_rmsnorm = use_rmsnorm
        self.use_post_norm = use_post_norm
        self.use_rope = use_rope
        self.ffn_type = ffn_type

        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    max_seq_len=context_length,
                    theta=rope_theta,
                    device=device,
                    dtype=dtype,
                    use_rmsnorm=use_rmsnorm,
                    use_post_norm=use_post_norm,
                    use_rope=use_rope,
                    ffn_type=ffn_type,
                )
                for _ in range(num_layers)
            ]
        )
        self.ln_final: nn.Module = RMSNorm(d_model, device=device, dtype=dtype) if use_rmsnorm else _Identity()
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, in_indices: Tensor) -> Tensor:
        x = self.token_embeddings(in_indices)
        token_positions = torch.arange(in_indices.shape[-1], device=in_indices.device)
        for layer in self.layers:
            x = layer(x, token_positions)
        x = self.ln_final(x)
        return self.lm_head(x)


def compute_d_ff(d_model: int) -> int:
    """Choose a SwiGLU inner dimension near 8/3 d_model, rounded to a multiple of 64."""
    approximate = int(8.0 * d_model / 3.0)
    return max(64, 64 * round(approximate / 64))


class SwiGLU(nn.Module):
    """Position-wise SwiGLU feed-forward network."""

    def __init__(
        self,
        d_model: int,
        d_ff: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if d_ff is None:
            d_ff = compute_d_ff(d_model)
        self.d_model = d_model
        self.d_ff = d_ff
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(silu(self.w1(x)) * self.w3(x))


class SiLUFeedForward(nn.Module):
    """Non-gated SiLU feed-forward network used for the SwiGLU ablation."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(silu(self.w1(x)))


class RotaryPositionalEmbedding(nn.Module):
    """Rotary position embeddings applied to adjacent pairs of a final dimension."""

    cos: Tensor
    sin: Tensor

    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        if d_k % 2 != 0:
            raise ValueError(f"d_k must be even, got {d_k}")
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len

        frequency_indices = torch.arange(0, d_k, 2, dtype=torch.float32, device=device)
        inverse_frequencies = 1.0 / (theta ** (frequency_indices / d_k))
        positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)
        angles = torch.outer(positions, inverse_frequencies)
        self.register_buffer("cos", torch.cos(angles), persistent=False)
        self.register_buffer("sin", torch.sin(angles), persistent=False)

    def forward(self, x: Tensor, token_positions: Tensor) -> Tensor:
        positions = token_positions.to(device=self.cos.device)
        cos = self.cos[positions].to(device=x.device, dtype=x.dtype)
        sin = self.sin[positions].to(device=x.device, dtype=x.dtype)
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        while cos.ndim < x_even.ndim:
            cos = cos.unsqueeze(-3)
            sin = sin.unsqueeze(-3)
        rotated_even = x_even * cos - x_odd * sin
        rotated_odd = x_even * sin + x_odd * cos
        return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)
