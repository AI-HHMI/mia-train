"""`models.muvit2`: a port that must load the Weigert lab's checkpoints and compute their encoder.

Agreement with their code itself is measured outside this suite, against their private repository
(muvit2_collab/probes/muvit2_port_equivalence). What is pinned here is what that agreement rests on:
their names inside a block under this repo's names for the stack and stem, the one shared rotary
module, the rotary arithmetic, concentric level geometry, the axis order the weights were trained
in, and joint attention across levels.
"""

from __future__ import annotations

import math

import pytest
import torch

from layers.muvit2.rope import AxialRoPE, init_inv_freqs, split_rope_dims
from models.muvit2 import MuViT2Encoder3D
from utils.pretrained import load_pretrained

pytestmark = pytest.mark.unit

TWO_LEVELS = [[1.0, 1.0, 1.0], [4.0, 4.0, 4.0]]


def _model(levels=TWO_LEVELS, depth: int = 3, seed: int = 0) -> MuViT2Encoder3D:
    torch.manual_seed(seed)
    return MuViT2Encoder3D(
        voxel_sizes=levels, rotary_lambda_min=2.0, rotary_lambda_max=512.0, patch_size=8,
        in_chans=1, embed_dim=64, depth=depth, num_heads=2, ff_mult=4,
    )


def _volumes(levels: int = 2, size: int = 16, seed: int = 1) -> torch.Tensor:
    return torch.rand(2, levels, 1, size, size, size, generator=torch.Generator().manual_seed(seed))


def test_parameter_names_and_one_shared_rotary_module():
    model = _model(depth=2)
    per_layer = [
        "attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight", "attn.to_out.weight",
        "attn.rope.inv_freqs.0", "attn.rope.inv_freqs.1", "attn.rope.inv_freqs.2",
        "norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias",
        "ff.ff.0.0.weight", "ff.ff.0.0.bias", "ff.ff.2.weight", "ff.ff.2.bias",
    ]
    expected = {
        "patch_embed.0.weight", "patch_embed.0.bias", "patch_embed.1.weight", "patch_embed.1.bias",
        "level_embed.mlp.0.weight", "level_embed.mlp.0.bias",
        "level_embed.mlp.2.weight", "level_embed.mlp.2.bias",
        *(f"blocks.{i}.{name}" for i in range(2) for name in per_layer),
    }
    # A state dict lists the shared frequencies under every layer, as theirs does ...
    assert set(model.state_dict()) == expected
    # ... while there is one set of parameters, reachable from every layer.
    rope = [name for name, _ in model.named_parameters() if ".rope." in name]
    assert rope == [f"blocks.0.attn.rope.inv_freqs.{a}" for a in range(3)]
    assert model.blocks[1].attn.rope is model.blocks[0].attn.rope


def test_the_rotary_split_and_initial_band_are_theirs():
    assert split_rope_dims(3, 64) == [24, 20, 20]       # their 64-wide heads: 12/10/10 frequencies
    freqs = init_inv_freqs(24, 51.84, 8192.0)
    assert freqs.shape == (12,) and freqs.dtype == torch.float32
    assert freqs[0].item() == pytest.approx(2 * math.pi / 51.84)
    assert freqs[-1].item() == pytest.approx(2 * math.pi / 8192.0)
    with pytest.raises(ValueError, match="rotary features"):
        split_rope_dims(3, 16)


def test_rotary_attention_sees_only_position_differences():
    rope = AxialRoPE(3, 32, 2.0, 512.0).double()
    coords = torch.rand(10, 3, dtype=torch.float64) * 100
    q = torch.randn(1, 1, 10, 32, dtype=torch.float64)
    k = torch.randn(1, 1, 10, 32, dtype=torch.float64)

    def scores(c: torch.Tensor) -> torch.Tensor:
        cos, sin = rope.prepare(c)
        return rope.rotate(q, cos, sin) @ rope.rotate(k, cos, sin).transpose(-1, -2)

    shifted = coords + torch.tensor([1e4, -3e3, 7.5], dtype=torch.float64)
    torch.testing.assert_close(scores(shifted), scores(coords), rtol=1e-9, atol=1e-9)
    assert not torch.allclose(scores(coords * 2), scores(coords))


def test_levels_are_concentric_and_span_their_voxel_size_times_the_crop():
    coords = _model().patch_coords((16, 16, 16)).reshape(2, 8, 3)
    assert coords.dtype == torch.float64
    torch.testing.assert_close(coords.mean(dim=1), torch.zeros(2, 3, dtype=torch.float64))
    # Patch centres at (i + 0.5) / 2 of a 16-voxel box: +-4 voxels of the level's own size.
    assert coords[0].abs().max().item() == 4.0 and coords[1].abs().max().item() == 16.0


def test_prepare_input_consumes_the_levels_in_the_trained_axis_order():
    model = _model()
    prepared = model.prepare_input(torch.rand(3, 2, 1, 16, 16, 16), "lczyx")
    assert prepared.shape == (3, 2, 1, 16, 16, 16)
    with pytest.raises(ValueError, match="trained on 'zyx' crops"):
        model.prepare_input(torch.rand(3, 2, 1, 16, 16, 16), "lcxyz")
    with pytest.raises(ValueError, match="configured for 2 scale levels"):
        model.prepare_input(torch.rand(3, 3, 1, 16, 16, 16), "lczyx")


def test_the_finest_tokens_carry_the_coarse_levels_context():
    model = _model().eval()
    volumes = _volumes()
    altered = volumes.clone()
    altered[:, 1] = torch.rand_like(altered[:, 1])
    with torch.no_grad():
        tokens, grid = model.patch_features(volumes)
        again, _ = model.patch_features(volumes)
        other, _ = model.patch_features(altered)
    assert grid == (2, 2, 2) and tokens.shape == (2, 8, 64)
    assert torch.equal(tokens, again)
    assert (tokens - other).abs().max() > 1e-3, "the fine level never attended to the coarse one"


def test_skip_layers_are_the_residual_stream_and_end_at_patch_features():
    model = _model().eval()
    volumes = _volumes()
    with torch.no_grad():
        skips, grid = model.layer_patch_features(volumes, (0, 2))
        final, _ = model.patch_features(volumes)
    assert len(skips) == 2 and all(s.shape == (2, 8, 64) for s in skips)
    assert torch.equal(skips[-1], final)


def test_init_loads_the_shared_frequencies_from_one_copy_or_from_every_block(tmp_path):
    """The rotary frequencies are one set of parameters that `state_dict()` lists under every
    block. `[init]` reads both layouts: a checkpoint a run here wrote repeats them under each
    block (a pretraining run handing its encoder to a fine-tune), and one reduced to a single copy
    holds them under block 0."""
    source = _model(seed=0)
    with torch.no_grad():  # away from their initial band, so that loading them is visible
        for frequencies in source.blocks[0].attn.rope.parameters():
            frequencies.mul_(1.5)
    every_copy = source.state_dict()
    one_copy = {k: v for k, v in every_copy.items()
                if ".attn.rope." not in k or k.startswith("blocks.0.")}
    assert len(every_copy) - len(one_copy) == 2 * 3     # blocks 1 and 2, three axes each
    for seed, state in ((1, one_copy), (2, every_copy)):
        torch.save(state, tmp_path / "encoder.pth")
        target = _model(seed=seed)
        report = load_pretrained(target, tmp_path / "encoder.pth", strict=True)
        assert not report.unused
        assert len(report.shared_copies) == len(state) - len(one_copy)
        for (name, a), (_, b) in zip(
            source.named_parameters(), target.named_parameters(), strict=True
        ):
            assert torch.equal(a, b), name


def test_voxel_sizes_must_coarsen_level_by_level():
    with pytest.raises(ValueError, match="strictly coarser"):
        _model(levels=[[4.0] * 3, [1.0] * 3])
    with pytest.raises(ValueError, match="strictly coarser"):
        _model(levels=[[1.0] * 3, [1.0] * 3])
    _model(levels=[[1.0] * 3])


def test_flops_follow_the_joint_sequence():
    model = _model()
    n, d = 2 * 8, 64
    per_block = 2 * (4 * n * d * d) + 2 * (2 * n * n * d) + 2 * (2 * n * d * 4 * d)
    assert model.flops((2, 1, 16, 16, 16)) == 2 * n * 512 * d + 3 * per_block
    with pytest.raises(ValueError, match="levels, channels"):
        model.flops((1, 1, 16, 16, 16))


def test_patchify_is_the_layout_the_projection_reads():
    """Level after level, row-major over the grid, each patch as (p1 p2 p3 c)."""
    model = _model()
    volumes = _volumes()
    patches = model.patchify(volumes)
    assert patches.shape == (2, 2 * 8, 512)
    # Patch (1, 0, 1) of level 1: voxels [8:16, 0:8, 8:16], flattened with the channel last.
    expected = volumes[0, 1, :, 8:16, 0:8, 8:16].permute(1, 2, 3, 0).reshape(-1)
    assert torch.equal(patches[0, 8 + 5], expected)
    with torch.no_grad():
        projected = model.patch_embed(patches.unflatten(1, (2, -1)))
        embedded = model.level_embed(projected, model.voxel_sizes).flatten(1, 2)
        assert torch.equal(model.embed(volumes), embedded)


def test_encode_runs_on_the_kept_tokens_alone():
    """What masked autoencoding needs: a token that is not kept cannot reach the kept ones."""
    model = _model().eval()
    volumes = _volumes()
    keep = torch.tensor([[0, 3, 9, 15], [2, 8, 13, 14]])
    altered = volumes.clone()
    altered[0, 0, :, 8:16, 8:16, 8:16] += 1.0      # sample 0's token 7, which it does not keep
    with torch.no_grad():
        kept, _ = model.encode(volumes, keep=keep)
        again, _ = model.encode(altered, keep=keep)
        everything, _ = model.encode(volumes)
        in_order, _ = model.encode(volumes, keep=torch.arange(16).expand(2, -1))
    assert kept.shape == (2, 4, 64)
    assert torch.equal(kept, again)
    assert torch.equal(in_order, everything)
    # Fewer tokens attended over, so the kept ones differ from their values in the full sequence.
    assert not torch.allclose(kept[0], everything[0, keep[0]])


def test_kept_tokens_are_placed_by_their_own_coordinates():
    """Two samples keeping different tokens get different positions: swap the kept sets, and each
    sample's output follows its tokens."""
    model = _model().eval()
    volume = _volumes()[:1].expand(2, -1, -1, -1, -1, -1)      # the same sample twice
    keep = torch.tensor([[1, 4, 10], [10, 4, 1]])
    with torch.no_grad():
        tokens, _ = model.encode(volume, keep=keep)
    torch.testing.assert_close(tokens[0], tokens[1].flip(0), rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------- each sample's own voxel sizes

DOUBLED = [[2.0, 2.0, 2.0], [8.0, 8.0, 8.0]]


def test_a_batch_told_the_configured_sizes_encodes_as_it_does_untold():
    model, volumes = _model().eval(), _volumes()
    told = model.voxel_sizes.expand(2, -1, -1)
    with torch.no_grad():
        torch.testing.assert_close(model(volumes, told), model(volumes), rtol=1e-5, atol=1e-6)


def test_every_sample_is_encoded_with_its_own_voxel_sizes():
    model, volumes = _model().eval(), _volumes()
    sizes = torch.tensor([TWO_LEVELS, DOUBLED])
    with torch.no_grad():
        together = model(volumes, sizes)
        for index in range(2):
            alone = model(volumes[index : index + 1], sizes[index : index + 1])
            torch.testing.assert_close(together[index : index + 1], alone, rtol=1e-5, atol=1e-6)
        # The same voxels, told another voxel size, are another input.
        assert not torch.allclose(together[1:], model(volumes[1:]), atol=1e-3)


def test_the_positions_and_the_scale_embedding_both_follow_the_sample():
    model, volumes = _model().eval(), _volumes()
    sizes = torch.tensor([TWO_LEVELS, DOUBLED])
    coords = model.patch_coords((16, 16, 16), sizes)
    shared = model.patch_coords((16, 16, 16))
    assert coords.shape == (2, 16, 3) and coords.dtype == torch.float64
    torch.testing.assert_close(coords[0], shared)
    torch.testing.assert_close(coords[1], 2 * shared)  # twice the voxel, twice the window
    with torch.no_grad():
        embedded, untold = model.embed(volumes, sizes), model.embed(volumes)
    torch.testing.assert_close(embedded[0], untold[0])
    assert not torch.allclose(embedded[1], untold[1], atol=1e-4)


def test_kept_tokens_take_their_own_samples_positions():
    model = _model()
    coords = model.patch_coords((16, 16, 16), torch.tensor([TWO_LEVELS, DOUBLED]))
    keep = torch.tensor([[0, 9], [9, 3]])
    taken = model.take_coords(coords, keep)
    assert taken.shape == (2, 2, 3)
    for row in range(2):
        for slot in range(2):
            assert torch.equal(taken[row, slot], coords[row, keep[row, slot]])


@pytest.mark.parametrize("shape", [(2, 3, 3), (3, 2, 3), (2, 3), (2, 2, 2)])
def test_voxel_sizes_of_another_shape_are_refused(shape):
    model, volumes = _model(), _volumes()
    with pytest.raises(ValueError, match="voxel_sizes must be"):
        model(volumes, torch.ones(shape))


def test_a_batchs_voxel_sizes_are_read_for_an_encoder_that_computes_with_them():
    from models.base import batch_voxel_sizes

    model, sizes = _model(), torch.tensor([TWO_LEVELS, DOUBLED])
    assert model.uses_voxel_sizes
    assert batch_voxel_sizes(model, {"img": 0, "pixel_size": sizes}) is sizes
    assert batch_voxel_sizes(model, {"img": 0, "nm": sizes}, key="nm") is sizes
    # Falling back on the configured sizes would tell the model a voxel size the data lacks.
    with pytest.raises(KeyError, match="data_voxel_sizes"):
        batch_voxel_sizes(model, {"img": 0})

    fixed = MuViT2Encoder3D(
        voxel_sizes=TWO_LEVELS, rotary_lambda_min=2.0, rotary_lambda_max=512.0,
        embed_dim=64, depth=1, num_heads=2, data_voxel_sizes=False,
    )
    assert batch_voxel_sizes(fixed, {"img": 0, "pixel_size": sizes}) is None
    assert batch_voxel_sizes(torch.nn.Linear(1, 1), {"img": 0}) is None
