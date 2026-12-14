"""`algorithms.muvit2_mae`: masked autoencoding for the muvit2 encoder.

What is pinned: the two masking settings (the hidden unit, and how the visible units are shared
between the levels), that every sample keeps the same number of visible tokens under both, that
the encoder is handed the visible tokens only, and that only hidden patches are scored.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.utils.data as data

import algorithms.muvit2_mae as muvit2_mae
from algorithms.muvit2_mae import MuViT2MAE, level_masks, visible_units
from algorithms.registry import AlgorithmRegistry
from data.base import BaseDataset
from models.muvit2 import MuViT2Encoder3D

pytestmark = pytest.mark.unit

GRID = (4, 4, 4)            # a 32^3 crop at patch 8: 64 patches per level


def _encoder(levels: int = 2) -> MuViT2Encoder3D:
    torch.manual_seed(0)
    return MuViT2Encoder3D(
        voxel_sizes=[[1.0] * 3, [4.0] * 3][:levels], rotary_lambda_min=2.0,
        rotary_lambda_max=512.0, patch_size=8, in_chans=1, embed_dim=64, depth=2, num_heads=2,
    )


def _algorithm(levels: int = 2, **overrides: Any) -> MuViT2MAE:
    kwargs: dict[str, Any] = dict(
        input_axes="lczyx", decoder_embed_dim=64, decoder_depth=1, decoder_num_heads=2
    )
    kwargs.update(overrides)
    return MuViT2MAE(_encoder(levels), **kwargs)


def _batch(levels: int = 2, size: int = 32, batch: int = 2) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    return {
        "img": torch.rand(batch, levels, 1, size, size, size, generator=generator),
        # As miao reports them, (B, L, 3): here the sizes the encoder is configured with.
        "pixel_size": torch.tensor([[1.0] * 3, [4.0] * 3][:levels]).expand(batch, -1, -1).clone(),
    }


def _hidden_per_level(mask: torch.Tensor, levels: int = 2) -> torch.Tensor:
    """(B, L * n) -> (B, L): how many patches of each level are hidden."""
    return mask.unflatten(1, (levels, -1)).sum(dim=-1)


# ---------------------------------------------------------------- the masks


def test_registered_under_its_config_name():
    assert AlgorithmRegistry.get("muvit2_mae") is MuViT2MAE


def test_visible_units_count_what_random_mask_leaves_on_every_level():
    assert visible_units(GRID, 2, 0.75, 1) == 2 * 16
    assert visible_units(GRID, 2, 0.75, 2) == 2 * 2          # 8 blocks per level, 6 hidden
    assert visible_units(GRID, 1, 0.9, 1) == 6               # 64 patches, 58 hidden


def test_equal_split_hides_the_same_number_on_every_level():
    mask = level_masks(GRID, 2, 6, 0.75, split="equal")
    assert mask.shape == (6, 128) and mask.dtype == torch.bool
    assert torch.equal(_hidden_per_level(mask), torch.full((6, 2), 48))
    assert not torch.equal(mask[0, :64], mask[0, 64:]), "the levels are drawn independently"


def test_dirichlet_split_keeps_the_total_and_varies_the_levels():
    torch.manual_seed(0)
    hidden = _hidden_per_level(level_masks(GRID, 2, 64, 0.75, split="dirichlet"))
    assert torch.equal(hidden.sum(dim=1), torch.full((64,), 96)), "one budget over both levels"
    finest_share = (64 - hidden[:, 0]) / 32.0                 # of each sample's 32 visible patches
    assert finest_share.min() < 0.1 and finest_share.max() > 0.9, "the draw is lopsided"
    assert 0.3 < finest_share.mean() < 0.7, "and symmetric between the levels"


def test_dirichlet_alpha_sets_how_lopsided_the_split_is():
    torch.manual_seed(0)
    even = _hidden_per_level(level_masks(GRID, 2, 32, 0.75, split="dirichlet", alpha=1e4))
    assert (even - 48).abs().max() <= 12, "a large alpha approaches the equal split"
    sharp = _hidden_per_level(level_masks(GRID, 2, 32, 0.75, split="dirichlet", alpha=0.01))
    emptied = (sharp == 64).any(dim=1).float().mean()
    assert emptied > 0.9, "a small alpha gives one level the whole visible budget"


@pytest.mark.parametrize("split", ["equal", "dirichlet"])
def test_blocks_are_hidden_whole_under_either_split(split):
    torch.manual_seed(0)
    mask = level_masks(GRID, 2, 8, 0.75, granularity=2, split=split)
    # (sample, level, block, patch within the block): a block is hidden whole or not at all.
    blocks = mask.reshape(8, 2, 2, 2, 2, 2, 2, 2).permute(0, 1, 2, 4, 6, 3, 5, 7)
    blocks = blocks.reshape(8, 2, 8, 8)
    per_block = blocks.sum(dim=-1)
    assert ((per_block == 0) | (per_block == 8)).all()
    assert torch.equal(mask.sum(dim=1), torch.full((8,), 2 * 6 * 8)), "6 of 8 blocks per level"


def test_level_masks_refuse_what_they_cannot_draw():
    with pytest.raises(ValueError, match="level_split"):
        level_masks(GRID, 2, 1, 0.75, split="uniform")
    with pytest.raises(ValueError, match="does not divide"):
        level_masks(GRID, 2, 1, 0.75, granularity=3)


# ---------------------------------------------------------------- the algorithm


def test_training_step_trains_the_encoder_and_the_decoder():
    algorithm = _algorithm()
    out = algorithm.training_step(_batch())
    assert torch.isfinite(out["loss"]) and out["loss"].requires_grad
    assert out["masked_fraction"].item() == pytest.approx(0.75)
    out["loss"].backward()
    trained = dict(algorithm.named_parameters())
    for name in (
        "model.patch_embed.0.weight", "model.level_embed.mlp.0.weight",
        "model.blocks.0.attn.to_q.weight", "model.blocks.0.attn.rope.inv_freqs.0",
        "decoder_embed.weight", "mask_token", "mask_scale.mlp.0.weight",
        "decoder_blocks.0.attn.to_q.weight", "decoder_head.weight",
    ):
        assert trained[name].grad is not None and trained[name].grad.abs().sum() > 0, name


@pytest.mark.parametrize(
    ("split", "granularity"), [("dirichlet", 1), ("equal", 1), ("dirichlet", 2)]
)
def test_a_step_compiles_as_one_graph(split, granularity):
    """A graph break in the step splits what `torch.compile` optimizes, silently: `visible_units`
    had one (`math.prod` over a generator), at each of its calls."""
    algorithm = _algorithm(level_split=split, mask_granularity=granularity)
    # `fullgraph` turns a graph break into an error; the eager backend traces without compiling.
    compiled = torch.compile(algorithm, fullgraph=True, backend="eager")
    assert torch.isfinite(compiled(_batch())["loss"])


def test_only_hidden_patches_are_scored(monkeypatch):
    """With the decoder's output pinned to zero, the loss is the hidden patches' mean square, and
    the per-level numbers are each level's own."""
    algorithm = _algorithm()
    batch = _batch()
    torch.manual_seed(3)
    hidden = level_masks(GRID, 2, 2, 0.75, split="dirichlet")
    monkeypatch.setattr(muvit2_mae, "level_masks", lambda *args, **kwargs: hidden)
    monkeypatch.setattr(
        algorithm, "_decode", lambda *args: torch.zeros(2, 128, 512)
    )
    out = algorithm.training_step(batch)

    volumes = algorithm.encoder.prepare_input(batch["img"], "lczyx")
    per_patch = algorithm.encoder.patchify(volumes).pow(2).mean(dim=-1)
    assert out["loss"].item() == pytest.approx(per_patch[hidden].mean().item(), rel=1e-5)
    for level in range(2):
        chosen = hidden[:, level * 64 : (level + 1) * 64]
        expected = per_patch[:, level * 64 : (level + 1) * 64][chosen].mean().item()
        assert out[f"loss_level{level}"].item() == pytest.approx(expected, rel=1e-5)
    visible_on_finest = (~hidden[:, :64]).sum(dim=1).float().mean().item()
    assert out["finest_visible_share"].item() == pytest.approx(visible_on_finest / 32)


def test_the_encoder_is_handed_the_visible_tokens_in_grid_order(monkeypatch):
    algorithm = _algorithm()
    torch.manual_seed(3)
    hidden = level_masks(GRID, 2, 2, 0.75, split="dirichlet")
    monkeypatch.setattr(muvit2_mae, "level_masks", lambda *args, **kwargs: hidden)
    seen: dict[str, torch.Tensor] = {}
    encode = algorithm.encoder.encode

    def recording(volumes, layers=(), keep=None, **kwargs):
        seen["keep"] = keep
        return encode(volumes, layers, keep, **kwargs)

    monkeypatch.setattr(algorithm.encoder, "encode", recording)
    algorithm.training_step(_batch())
    for row in range(2):
        assert torch.equal(seen["keep"][row], torch.nonzero(~hidden[row]).flatten())


def test_block_masking_with_an_equal_split_on_one_level():
    """lmd_ssl_v3's arm 1l in miniature: one level, blocks, the same share hidden everywhere."""
    algorithm = _algorithm(levels=1, mask_ratio=0.9, mask_granularity=2, level_split="equal")
    out = algorithm.training_step(_batch(levels=1))
    assert out["masked_fraction"].item() == pytest.approx(56 / 64)      # 7 of 8 blocks
    assert out["finest_visible_share"].item() == pytest.approx(1.0)
    out["loss"].backward()


def test_validation_scores_the_same_objective():
    algorithm = _algorithm(norm_pix_loss=True)
    with torch.no_grad():
        out = algorithm.validation_step(_batch())
    assert torch.isfinite(out["loss"]) and set(out) >= {"loss_level0", "loss_level1"}


def test_refuses_a_mask_that_leaves_nothing_to_encode():
    # A 16^3 crop is one block of two patches per axis: hiding it hides the level.
    algorithm = _algorithm(mask_granularity=2)
    with pytest.raises(ValueError, match="hides every unit"):
        algorithm.training_step(_batch(size=16))


def test_refuses_a_granularity_that_does_not_divide_the_grid():
    with pytest.raises(ValueError, match="does not divide"):
        _algorithm(mask_granularity=3).training_step(_batch())


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mask_ratio": 1.0}, "mask_ratio"),
        ({"mask_granularity": 0}, "mask_granularity"),
        ({"level_split": "uniform"}, "level_split"),
        ({"dirichlet_alpha": 0.0}, "dirichlet_alpha"),
        ({"decoder_num_heads": 5}, "must divide"),
    ],
)
def test_invalid_settings_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _algorithm(**kwargs)


def test_the_decoder_blocks_are_checkpointable():
    algorithm = _algorithm(decoder_depth=3)
    assert algorithm.checkpointable_modules() == tuple(algorithm.decoder_blocks)


class _AxesDataset(BaseDataset):
    """A dataset that exists only to declare a sample axis order."""

    def build_dataset(self) -> data.Dataset:
        return data.TensorDataset(torch.zeros(1))

    @property
    def sample_axes(self) -> str | None:
        return "lczyx"


def test_takes_the_axis_order_from_the_dataset():
    assert _algorithm(input_axes=None, dataset=_AxesDataset()).input_axes == "lczyx"
    with pytest.raises(ValueError, match="contradicts"):
        _algorithm(input_axes="lcxyz", dataset=_AxesDataset())


# ---------------------------------------------------------------- each sample's own voxel sizes


def _two_scales() -> dict[str, torch.Tensor]:
    """A batch whose second sample is read at twice the first's voxel sizes."""
    batch = _batch()
    batch["pixel_size"] = batch["pixel_size"] * torch.tensor([1.0, 2.0]).view(2, 1, 1)
    return batch


def test_the_batchs_voxel_sizes_reach_the_encoder_and_the_decoder(monkeypatch):
    algorithm, batch = _algorithm(), _two_scales()
    seen: dict[str, torch.Tensor] = {}
    encode, scale = algorithm.encoder.encode, algorithm.mask_scale.forward
    rotary = algorithm.decoder_blocks[0].attn.rope.prepare

    def encoding(volumes, layers=(), keep=None, voxel_sizes=None):
        seen["encoder"] = voxel_sizes
        return encode(volumes, layers, keep, voxel_sizes)

    def scaling(tokens, voxel_sizes):
        seen["mask tokens"] = voxel_sizes
        return scale(tokens, voxel_sizes)

    def placing(coords):
        seen["decoder positions"] = coords
        return rotary(coords)

    monkeypatch.setattr(algorithm.encoder, "encode", encoding)
    monkeypatch.setattr(algorithm.mask_scale, "forward", scaling)
    monkeypatch.setattr(algorithm.decoder_blocks[0].attn.rope, "prepare", placing)
    out = algorithm.training_step(batch)
    assert torch.isfinite(out["loss"])
    for name in ("encoder", "mask tokens"):
        torch.testing.assert_close(seen[name], batch["pixel_size"], msg=name)
    positions = seen["decoder positions"]
    assert positions.shape == (2, 128, 3)
    torch.testing.assert_close(positions[1], 2 * positions[0])


def test_a_step_with_per_sample_voxel_sizes_trains_and_compiles_as_one_graph():
    algorithm, batch = _algorithm(), _two_scales()
    out = algorithm.training_step(batch)
    out["loss"].backward()
    assert algorithm.encoder.level_embed.mlp[0].weight.grad.abs().sum() > 0
    explanation = torch._dynamo.explain(algorithm.training_step)(batch)
    assert explanation.graph_break_count == 0, explanation.break_reasons


def test_a_batch_without_voxel_sizes_is_refused_unless_the_encoder_keeps_its_own():
    batch = {"img": _batch()["img"]}
    with pytest.raises(KeyError, match="pixel_size"):
        _algorithm().training_step(batch)

    torch.manual_seed(0)
    fixed = MuViT2Encoder3D(
        voxel_sizes=[[1.0] * 3, [4.0] * 3], rotary_lambda_min=2.0, rotary_lambda_max=512.0,
        patch_size=8, in_chans=1, embed_dim=64, depth=2, num_heads=2, data_voxel_sizes=False,
    )
    algorithm = MuViT2MAE(
        fixed, input_axes="lczyx", decoder_embed_dim=64, decoder_depth=1, decoder_num_heads=2
    )
    assert torch.isfinite(algorithm.training_step(batch)["loss"])
    # ... and what the batch reports is then not read at all.
    assert torch.isfinite(algorithm.training_step(_two_scales())["loss"])
