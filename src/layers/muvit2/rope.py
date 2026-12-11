# Ported from the Weigert lab's `muvit` package (repository muvit-dev, commit ff4c38b):
# Copyright (c) 2025-2026, Albert Dominguez Mantes, Martin Weigert, BSD 3-Clause License.
# Their notice, with the license's conditions and disclaimer, is in src/layers/muvit2/LICENSE.
"""The muvit2 encoder's rotary embedding: axial, interleaved, trainable, on physical coordinates.

Ported from the Weigert lab's `muvit.rope.RotaryPositionalEmbedding` (muvit-dev ff4c38b), axial mode
with trainable frequencies only, which is what their isoorg MAE checkpoints use. It differs from
`layers.common.rope` in every respect that matters for loading their weights, so it is its own
module:

  * The head dimension is split per axis as `[d - 2 * (d // 3 // 2 * 2)] + [d // 3 // 2 * 2] * 2`
    (24/20/20 at a 64-wide head): the first axis takes the remainder.
  * Pairs are *interleaved*: features (2i, 2i + 1) rotate together, by `coords * inv_freq[i]`.
  * The frequencies are parameters, initialised geometrically between 2*pi/lambda_min and
    2*pi/lambda_max, with the wavelengths in the coordinates' own unit (nanometres here).
  * The phase is computed in float64 from float64 coordinates, then cast to the activations' dtype
    for the rotation itself -- their PyTorch path and their Triton kernel both rotate in that dtype.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def split_rope_dims(rank: int, dim: int) -> list[int]:
    """Head-dimension slice per axis, each even, the remainder going to the first axis."""
    dims = [(dim // rank) // 2 * 2] * (rank - 1)
    dims = [dim - sum(dims), *dims]
    if min(dims) <= 8:
        raise ValueError(
            f"head dimension {dim} leaves an axis {min(dims)} rotary features (need > 8)"
        )
    return dims


def init_inv_freqs(dim: int, lambda_min: float, lambda_max: float) -> torch.Tensor:
    """`dim // 2` inverse frequencies, geometric from 2*pi/lambda_min down to 2*pi/lambda_max."""
    if not 0 < lambda_min < lambda_max:
        raise ValueError(f"need 0 < lambda_min < lambda_max, got {lambda_min}, {lambda_max}")
    n = dim // 2
    fastest, slowest = 2 * math.pi / lambda_min, 2 * math.pi / lambda_max
    steps = torch.arange(n).float() / max(n - 1, 1)
    return fastest * (slowest / fastest) ** steps


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """(..., 2k) -> each interleaved pair (a, b) replaced by (-b, a)."""
    pairs = x.unflatten(-1, (-1, 2))
    return torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)


class AxialRoPE(nn.Module):
    """Rotary embedding over `rank`-D coordinates, one trainable frequency set per axis."""

    def __init__(self, rank: int, head_dim: int, lambda_min: float, lambda_max: float) -> None:
        super().__init__()
        self.rank = rank
        self.head_dim = head_dim
        self.inv_freqs = nn.ParameterList(
            nn.Parameter(init_inv_freqs(d, lambda_min, lambda_max))
            for d in split_rope_dims(rank, head_dim)
        )

    def prepare(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(..., N, rank) float64 coordinates -> cosine and sine, (..., 1, N, head_dim) float64.

        Computed once per forward and shared by every layer, as their `rotary_shared` encoder does.
        """
        if coords.dtype != torch.float64:
            raise TypeError(f"rotary coordinates must be float64, got {coords.dtype}")
        phase = torch.cat(
            [coords[..., axis, None] * inv_freq for axis, inv_freq in enumerate(self.inv_freqs)],
            dim=-1,
        )
        phase = phase.repeat_interleave(2, dim=-1).unsqueeze(-3)
        return phase.cos(), phase.sin()

    @staticmethod
    def rotate(
        x: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor
    ) -> torch.Tensor:
        """Rotate (B, H, N, head_dim) queries or keys, in their own dtype."""
        cosine, sine = cosine.to(x.dtype), sine.to(x.dtype)
        return x * cosine + rotate_half(x) * sine
