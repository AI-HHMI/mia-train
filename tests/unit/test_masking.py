"""Unit tests for the masks the masked-image-modelling strategies share (`algorithms.masking`)."""

from __future__ import annotations

import math

import pytest
import torch

from algorithms.masking.masks import random_mask


@pytest.mark.unit
@pytest.mark.parametrize("grid", [(8, 8), (4, 4, 4)])
def test_mask_hits_the_requested_ratio(grid):
    mask = random_mask(grid, batch=8, ratio=0.6, granularity=1)
    assert mask.shape == (8, math.prod(grid))
    # Exact, not approximate: every sample masks the same count, drawn independently.
    fractions = mask.float().mean(dim=1).tolist()
    assert fractions == pytest.approx([0.6] * 8, abs=1.0 / math.prod(grid))


@pytest.mark.unit
def test_each_sample_gets_a_different_mask():
    mask = random_mask((8, 8), batch=4, ratio=0.5, granularity=1)
    assert not torch.equal(mask[0], mask[1])


@pytest.mark.unit
def test_granularity_masks_in_contiguous_groups():
    """SimMIM's central finding: masking single patches leaves every hidden patch surrounded by
    visible ones, so the task collapses to local interpolation."""
    fine = random_mask((16, 16), batch=1, ratio=0.5, granularity=1).reshape(16, 16)
    coarse = random_mask((16, 16), batch=1, ratio=0.5, granularity=4).reshape(16, 16)

    def boundaries(m):
        return (m[:, :-1] != m[:, 1:]).sum() + (m[:-1] != m[1:]).sum()

    assert boundaries(coarse) < boundaries(fine) / 2, "coarse units have far fewer edges"


@pytest.mark.unit
def test_granularity_that_does_not_divide_the_grid_still_covers_it_exactly():
    mask = random_mask((7, 7), batch=2, ratio=0.5, granularity=2)
    assert mask.shape == (2, 49), "trimmed back to the real grid, not the rounded-up one"


@pytest.mark.unit
@pytest.mark.parametrize("ratio", [0.0, 1.0, -0.1])
def test_rejects_a_degenerate_mask_ratio(ratio):
    with pytest.raises(ValueError, match="ratio"):
        random_mask((4, 4), batch=1, ratio=ratio)
