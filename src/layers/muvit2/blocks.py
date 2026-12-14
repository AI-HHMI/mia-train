# Ported from the Weigert lab's `muvit` package (repository muvit-dev, commit ff4c38b):
# Copyright (c) 2025-2026, Albert Dominguez Mantes, Martin Weigert, BSD 3-Clause License.
# Their notice, with the license's conditions and disclaimer, is in src/layers/muvit2/LICENSE.
"""The muvit2 encoder's building blocks, under the parameter names of the Weigert lab's checkpoints.

Ported from `muvit.bblocks` (muvit-dev ff4c38b): `FeedForward`, `RoPEAttention` and
`TransformerRoPELayer` restricted to self-attention over every token (their `attention_mode="all"`),
and `ContinuousScaleEmbedding`. Names inside these modules are theirs (`attn.to_q`, `ff.ff.0.0`,
`mlp.2`, ...); only the encoder's top level is renamed to this repo's conventions (`models.muvit2`).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import AxialRoPE


class FeedForward(nn.Module):
    """Linear -> GELU -> Linear, nested as theirs so the weights sit at `ff.0.0` and `ff.2`."""

    def __init__(self, dim: int, mult: int) -> None:
        super().__init__()
        hidden = dim * mult
        self.ff = nn.Sequential(
            nn.Sequential(nn.Linear(dim, hidden), nn.GELU()),
            nn.Dropout(0.0),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff(x)


class RoPEAttention(nn.Module):
    """Multi-head self-attention with bias-free projections and rotary queries and keys.

    `rope` is the encoder's one shared rotary module (their `rotary_shared`): every layer holds a
    reference to the same instance, so a state dict lists its frequencies once per layer, as theirs
    does, while there is a single set of parameters.
    """

    def __init__(self, dim: int, heads: int, rope: AxialRoPE) -> None:
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)
        self.rope = rope

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, N, H * d) -> (B, H, N, d)."""
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2).contiguous()

    def forward(self, x: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        cosine, sine = rotary
        q = self.rope.rotate(self._heads(self.to_q(x)), cosine, sine)
        k = self.rope.rotate(self._heads(self.to_k(x)), cosine, sine)
        v = self._heads(self.to_v(x))
        out = F.scaled_dot_product_attention(q, k, v)
        return self.to_out(out.transpose(1, 2).flatten(2))


class TransformerRoPELayer(nn.Module):
    """Pre-norm block: `x + attn(norm1(x))`, then `x + ff(norm2(x))`."""

    def __init__(self, dim: int, heads: int, ff_mult: int, rope: AxialRoPE) -> None:
        super().__init__()
        self.attn = RoPEAttention(dim, heads, rope)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim, ff_mult)

    def forward(self, x: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rotary)
        return x + self.ff(self.norm2(x))


class ContinuousScaleEmbedding(nn.Module):
    """A per-level embedding from the level's voxel size: `mlp(log10(voxel size) + 1)`, added.

    The voxel size is in the checkpoint's canonical unit (nanometres for the isoorg MAEs), per
    spatial axis, so an anisotropic level is told apart from an isotropic one.
    """

    def __init__(self, dim: int, rank: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(rank, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, x: torch.Tensor, voxel_sizes: torch.Tensor) -> torch.Tensor:
        """(B, L, N, D) tokens, (L, rank) or (B, L, rank) voxel sizes -> (B, L, N, D).

        (L, rank) is one set of sizes for the whole batch; (B, L, rank) is each sample's own.
        """
        embedding = self.mlp(torch.log10(voxel_sizes) + 1).unsqueeze(-2)  # (..., L, 1, D)
        return x + (embedding if voxel_sizes.ndim == 3 else embedding[None])
