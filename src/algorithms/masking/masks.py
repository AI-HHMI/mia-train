"""Random masks over a patch grid, for the strategies that hide patches and predict them."""

from __future__ import annotations

import math

import torch


def random_mask(
    grid: tuple[int, ...],
    batch: int,
    ratio: float,
    *,
    granularity: int = 1,
    device: torch.device | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """A random mask over the patch grid -> (batch, prod(grid)) bool.

    `granularity` masks in square groups of that many patches per axis rather than one at a time.
    SimMIM's central finding is that this matters: masking single 16-voxel patches leaves every
    hidden patch surrounded by visible neighbours, so the task is solved by local interpolation and
    the encoder learns nothing much. A coarser unit forces prediction from context.

    Every sample gets exactly the same *number* of masked units, drawn independently -- the ratio
    is a rate, not an average over the batch.
    """
    if not 0.0 < ratio < 1.0:
        raise ValueError(f"mask ratio must be in (0, 1), got {ratio}")
    if granularity < 1:
        raise ValueError(f"granularity must be at least 1 patch, got {granularity}")

    coarse = tuple(max(1, math.ceil(extent / granularity)) for extent in grid)
    units = math.prod(coarse)
    n_masked = max(1, int(round(units * ratio)))

    # Randomly permute each row and take the first n_masked -- a uniform sample without
    # replacement, done batched.
    order = torch.rand(batch, units, device=device, generator=generator).argsort(dim=1)
    flat = torch.zeros(batch, units, dtype=torch.bool, device=device)
    flat.scatter_(1, order[:, :n_masked], True)

    mask = flat.reshape(batch, *coarse)
    for axis in range(len(grid)):
        mask = mask.repeat_interleave(granularity, dim=axis + 1)
    # `ceil` above may have overshot; trim back to the real grid.
    mask = mask[(slice(None), *(slice(0, extent) for extent in grid))]
    return mask.reshape(batch, math.prod(grid))
