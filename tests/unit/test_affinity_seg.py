"""Unit tests for the supervised affinity instance-segmentation algorithm."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from algorithms.affinity_seg import AffinitySegmentation
from algorithms.registry import AlgorithmRegistry
from layers.common.dense_heads import VoxelHead, default_skip_layers
from models.base import BaseModel
from models.dinov3_vit3d import DinoVisionTransformer3D
from models.muvit import MuViT3D
from models.vit import ViT3D

CROP = 16
PATCH = 8


def _encoder() -> ViT3D:
    return ViT3D(
        img_size=(CROP, CROP, CROP), patch_size=(PATCH, PATCH, PATCH), in_channels=1,
        embed_dim=32, depth=1, num_heads=4,
    )


def _algorithm(**overrides: Any) -> AffinitySegmentation:
    kwargs: dict[str, Any] = dict(input_axes="lcxyz", decoder_hidden_dim=8, long_range=4)
    kwargs.update(overrides)
    return AffinitySegmentation(_encoder(), **kwargs)


def _batch(batch_size: int = 2, ids: int = 3) -> dict[str, torch.Tensor]:
    """A dataset-shaped batch: image (B, L, C, X, Y, Z), label (B, L, X, Y, Z)."""
    torch.manual_seed(0)
    image = torch.rand(batch_size, 1, 1, CROP, CROP, CROP)
    label = torch.randint(0, ids, (batch_size, 1, CROP, CROP, CROP))
    return {"img": image, "label": label}


# ---------------------------------------------------------------- registration


@pytest.mark.unit
def test_registered_under_its_config_name():
    assert AlgorithmRegistry.get("affinity_seg") is AffinitySegmentation


@pytest.mark.unit
def test_offsets_follow_the_configured_long_range():
    assert _algorithm(long_range=7).offsets == (
        (1, 0, 0), (0, 1, 0), (0, 0, 1), (7, 0, 0), (0, 7, 0), (0, 0, 7),
    )


# ---------------------------------------------------------------- axis order


@pytest.mark.unit
@pytest.mark.parametrize("axes", ["lczyx", "lzyx", "lcyxz"])
def test_rejects_a_spatial_order_other_than_xyz(axes):
    """The affinity channels are defined against the benchmark's x,y,z indexing.

    A z,y,x dataset would build transposed targets, train perfectly happily, and score as
    nonsense -- there is no downstream symptom, so it has to be caught here.
    """
    with pytest.raises(ValueError, match="spatial order"):
        _algorithm(input_axes=axes)


@pytest.mark.unit
@pytest.mark.parametrize("axes", ["lcxyz", "lxyz"])
def test_accepts_xyz_with_or_without_a_channel_axis(axes):
    assert _algorithm(input_axes=axes).input_axes == axes


@pytest.mark.unit
def test_rejects_input_axes_contradicting_the_dataset():
    class _Dataset:
        sample_axes = "lcxyz"

    with pytest.raises(ValueError, match="contradicts"):
        AffinitySegmentation(_encoder(), _Dataset(), input_axes="lczyx")


@pytest.mark.unit
def test_requires_an_axis_order_from_somewhere():
    with pytest.raises(ValueError, match="no axis order"):
        AffinitySegmentation(_encoder())


@pytest.mark.unit
def test_a_positive_ignore_index_is_refused():
    """Unannotated voxels stored as 255 would be renumbered into ordinary instances by the
    connected-components split before anything masked them: masked_fraction rose from 0.29 to
    0.66 in a CPU check, with a finite loss throughout."""
    with pytest.raises(ValueError, match="ignore_index must be 0 or negative"):
        _algorithm(ignore_index=255)


# ---------------------------------------------------------------- the step


@pytest.mark.unit
def test_training_step_reports_loss_and_diagnostics():
    out = _algorithm().training_step(_batch())
    assert set(out) == {
        "loss", "affinity_accuracy", "boundary_accuracy", "target_positive_rate",
        "masked_fraction",
    }
    assert out["loss"].ndim == 0 and torch.isfinite(out["loss"])
    assert 0.0 <= out["affinity_accuracy"] <= 1.0
    assert 0.0 <= out["boundary_accuracy"] <= 1.0


@pytest.mark.unit
def test_validation_step_matches_training_step_in_eval():
    algorithm = _algorithm().eval()
    batch = _batch()
    with torch.no_grad():
        assert torch.allclose(
            algorithm.training_step(batch)["loss"], algorithm.validation_step(batch)["loss"]
        )


@pytest.mark.unit
def test_gradient_reaches_both_the_encoder_and_the_decoder():
    algorithm = _algorithm()
    algorithm.training_step(_batch())["loss"].backward()

    named = dict(algorithm.named_parameters())
    # The encoder is stored by the base class as `model`; `self.encoder` is the same module, so
    # torch reports it once under the first name it was registered with.
    assert any(n.startswith("model.") and p.grad is not None for n, p in named.items())
    assert any(n.startswith("decoder") and p.grad is not None for n, p in named.items())
    assert all(p.grad is not None for p in algorithm.parameters()), "every parameter trains"


@pytest.mark.unit
def test_masked_fraction_matches_the_analytic_border_fraction():
    """Every offset loses the slab it shifts in from, and nothing else."""
    algorithm = _algorithm(long_range=4, split_disconnected=False)
    out = algorithm.training_step(_batch())

    expected = (3 * (CROP - 1) + 3 * (CROP - 4)) / (6 * CROP)
    assert out["masked_fraction"].item() == pytest.approx(expected, abs=1e-6)


@pytest.mark.unit
def test_a_perfect_prediction_scores_near_zero_loss():
    """Sanity that the loss is oriented correctly: matching the target must be rewarded."""
    algorithm = _algorithm(split_disconnected=False).eval()
    batch = _batch()
    labels = algorithm._prepare_labels(batch["label"])
    target, mask = algorithm._targets(labels)

    confident = (target * 2 - 1) * 20.0  # +-20 logits, i.e. the right answer, loudly
    per_voxel = torch.nn.functional.binary_cross_entropy_with_logits(
        confident, target, reduction="none"
    )
    assert (per_voxel * mask).sum() / mask.sum() < 1e-6


@pytest.mark.unit
def test_missing_label_key_says_what_to_configure():
    batch = _batch()
    del batch["label"]
    with pytest.raises(KeyError, match="label_key"):
        _algorithm().training_step(batch)


@pytest.mark.unit
def test_rejects_a_label_crop_that_does_not_match_the_image():
    batch = _batch()
    batch["label"] = batch["label"][:, :, : CROP // 2]
    with pytest.raises(ValueError, match="co-registered"):
        _algorithm().training_step(batch)


@pytest.mark.unit
def test_multi_level_labels_supervise_the_finest_level():
    """A multi-scale batch carries one label array per scale; only level 0 is a target.

    This used to raise. It now selects the finest level, matching what a multi-scale encoder's
    dense head predicts into. The assertion is that level 0 is what reaches the loss -- the danger
    is not a crash but a silent one: every level has the same shape, so supervising level 2 would
    train the model against a 4x larger physical extent and nothing downstream would object.
    """
    batch = _batch()
    fine = batch["label"]
    coarse = torch.full_like(fine, 7)                    # a level that must NOT be supervised
    batch["label"] = torch.cat([fine, coarse], dim=1)

    algorithm = _algorithm()
    got = algorithm._prepare_labels(batch["label"])
    assert got.shape == fine.squeeze(1).shape
    torch.testing.assert_close(got, fine.squeeze(1).long())
    assert not (got == 7).all(), "supervised the coarse level instead of the finest"


@pytest.mark.unit
def test_rejects_a_label_of_the_wrong_rank():
    batch = _batch()
    batch["label"] = batch["label"].squeeze(1)  # dropped the level axis
    with pytest.raises(ValueError, match="D batch"):
        _algorithm().training_step(batch)


# ---------------------------------------------------------------- patch_features contract


@pytest.mark.unit
def test_vit3d_patch_features_covers_the_whole_grid():
    encoder = _encoder()
    tokens, grid = encoder.patch_features(torch.randn(2, 1, CROP, CROP, CROP))
    assert grid == (2, 2, 2)
    assert tokens.shape == (2, 8, encoder.embed_dim), "one token per patch, none dropped"


@pytest.mark.unit
def test_dinov3_patch_features_drops_cls_and_storage_tokens():
    encoder = DinoVisionTransformer3D(
        img_size=CROP, patch_size=PATCH, in_chans=1, embed_dim=32, depth=1, num_heads=4,
        n_storage_tokens=3, pos_embed_rope_dtype="fp32",
    )
    tokens, grid = encoder.patch_features(torch.randn(2, 1, CROP, CROP, CROP))
    assert grid == (2, 2, 2)
    assert tokens.shape == (2, 8, 32), "patch tokens only -- CLS and registers have no grid slot"


@pytest.mark.unit
def test_multiscale_encoder_returns_the_finest_level_on_its_own_grid():
    """MuViT3D used to decline `patch_features` because its sequence spans several grids.

    It now answers with the finest level's tokens, because that is the one level co-registered
    with the volume a dense head predicts into -- see `MuViT3D.patch_features`. What this pins is
    that the answer is ONE level's worth of tokens filling the finest grid, not the joint
    sequence: handing the decoder all `L * P` tokens is still the shape-plausible mistake, and it
    would be caught only by `test_decoder_rejects_tokens_that_do_not_fill_the_grid` below, and
    only by luck.
    """
    encoder = MuViT3D(
        levels=(1, 4), img_size=(CROP, CROP, CROP), patch_size=(PATCH, PATCH, PATCH),
        in_channels=1, embed_dim=32, depth=1, num_heads=4,
    )
    tokens, grid = encoder.patch_features(
        torch.randn(2, encoder.num_levels, 1, CROP, CROP, CROP)
    )
    assert grid == encoder.grid_size == (2, 2, 2)
    assert tokens.shape == (2, 8, 32)
    assert tokens.shape[1] * encoder.num_levels == encoder.num_patches


@pytest.mark.unit
def test_multiscale_encoder_still_rejects_a_single_level_sample():
    """The level axis is required: a (B, C, D, H, W) sample is a caller error, not a 1-level one."""
    encoder = MuViT3D(
        levels=(1, 4), img_size=(CROP, CROP, CROP), patch_size=(PATCH, PATCH, PATCH),
        in_channels=1, embed_dim=32, depth=1, num_heads=4,
    )
    with pytest.raises(ValueError, match="expected input"):
        encoder.patch_features(torch.randn(1, 1, CROP, CROP, CROP))


@pytest.mark.unit
def test_decoder_rejects_tokens_that_do_not_fill_the_grid():
    algorithm = _algorithm()
    tokens = torch.randn(2, 7, 32)  # a 2x2x2 grid needs 8
    with pytest.raises(ValueError, match="does not fill|holds"):
        algorithm._decode(tokens, (2, 2, 2), torch.Size((CROP, CROP, CROP)))


@pytest.mark.unit
def test_logits_come_back_at_voxel_resolution_with_one_channel_per_offset():
    algorithm = _algorithm()
    tokens, grid = algorithm.encoder.patch_features(torch.randn(2, 1, CROP, CROP, CROP))
    logits = algorithm._decode(tokens, grid, torch.Size((CROP, CROP, CROP)))
    assert logits.shape == (2, 6, CROP, CROP, CROP)


# ---------------------------------------------------------------- decoder choice


@pytest.mark.unit
def test_subpixel_decoder_produces_the_same_shaped_logits():
    """Swapping the decoder must be invisible to everything downstream of the head."""
    interpolate = _algorithm().training_step(_batch())
    subpixel = _algorithm(decoder="subpixel", decoder_readout_dim=4).training_step(_batch())
    assert set(interpolate) == set(subpixel)
    assert torch.isfinite(subpixel["loss"])


@pytest.mark.unit
def test_subpixel_decoder_starts_from_the_trivial_constant():
    """Zero-initialised output: every logit identical, so a warm encoder sees no random gradient."""
    algorithm = _algorithm(decoder="subpixel", decoder_readout_dim=4)
    volumes = algorithm.encoder.prepare_input(_batch()["img"], "lcxyz")
    with torch.no_grad():
        tokens, grid = algorithm.encoder.patch_features(volumes)
        logits = algorithm._decode(tokens, grid, volumes.shape[2:])
    assert torch.equal(logits, torch.zeros_like(logits))


@pytest.mark.unit
def test_subpixel_decoder_is_the_checkpointable_region():
    algorithm = _algorithm(decoder="subpixel", decoder_readout_dim=4)
    assert algorithm.checkpointable_modules() == (algorithm.decoder_out,)


@pytest.mark.unit
def test_interpolate_stays_the_default():
    """Every checkpoint trained on this task so far carries the interpolating head."""
    assert isinstance(_algorithm().decoder_out, VoxelHead)


@pytest.mark.unit
def test_unknown_decoder_is_rejected():
    with pytest.raises(ValueError, match="decoder must be one of"):
        _algorithm(decoder="transposed")


# ---------------------------------------------------- delegating the split to the dataloader


@pytest.mark.unit
def test_no_sample_transform_when_splitting_is_off():
    assert _algorithm(split_disconnected=False).sample_transform() is None


def _reentering_labels() -> torch.Tensor:
    """(B, L, X, Y, Z) holding one id in two runs 4 voxels apart -- exactly `long_range` here.

    The gap is the point: `_algorithm` uses `long_range=4`, so the (4, 0, 0) offset relates x=0
    to x=4, which carry the same id on disk but belong to different components inside the crop.
    That one affinity channel is where splitting is visible and everything else is unchanged.
    """
    labels = torch.zeros(1, 1, CROP, 1, 1, dtype=torch.long)
    labels[0, 0, 0:2] = 5
    labels[0, 0, 4:6] = 5
    return labels


@pytest.mark.unit
def test_the_device_path_still_splits_when_nothing_was_delegated():
    """An algorithm driven without the engine must not silently produce unsplit targets.

    `sample_transform` is what hands the work to the workers, and an algorithm nobody asked for
    one is still responsible for doing it. A test or a notebook that builds this class directly
    would otherwise train against targets joining pieces the crop shows as separate.
    """
    algorithm = _algorithm(split_disconnected=True)
    assert algorithm._split_delegated is False

    target, _ = algorithm._targets(algorithm._prepare_labels(_reentering_labels()))
    long_range_x = algorithm.offsets.index((4, 0, 0))
    assert target[0, long_range_x, 0, 0, 0] == 0.0, "the two runs must not be one object"


@pytest.mark.unit
def test_an_unsplit_run_would_call_them_one_object():
    """The control for the test above: without splitting, that same affinity is positive.

    Without it, the assertion above would pass just as well against a target that is zero for an
    unrelated reason.
    """
    algorithm = _algorithm(split_disconnected=False)
    target, _ = algorithm._targets(algorithm._prepare_labels(_reentering_labels()))
    long_range_x = algorithm.offsets.index((4, 0, 0))
    assert target[0, long_range_x, 0, 0, 0] == 1.0


@pytest.mark.unit
def test_delegating_stops_the_algorithm_doing_it_twice(monkeypatch: pytest.MonkeyPatch):
    """Once delegated, `_targets` must not repeat the pass -- that was the entire point.

    Patched on `algorithms.affinity_seg`, not on the module that defines it: the algorithm does
    `from .affinity.targets import relabel_connected`, which binds the name in its own namespace
    at import, so patching the definition site would leave the call site untouched and the spy
    would never fire.
    """
    algorithm = _algorithm(split_disconnected=True)
    assert algorithm.sample_transform() is not None
    assert algorithm._split_delegated is True

    def fail(*args: Any, **kwargs: Any):
        raise AssertionError("the device-side split ran even though the workers had it")

    monkeypatch.setattr("algorithms.affinity_seg.relabel_connected", fail)
    algorithm._targets(algorithm._prepare_labels(_reentering_labels()))


# ------------------------------------------------------------------------------ label erosion


def _touching_halves() -> torch.Tensor:
    """(B, L, X, Y, Z) labels: instance 1 for x < 8, instance 2 from x = 8, touching at one face."""
    label = torch.ones(1, 1, CROP, CROP, CROP, dtype=torch.int64)
    label[:, :, CROP // 2:] = 2
    return label


@pytest.mark.unit
def test_label_erosion_opens_a_two_voxel_gap_between_touching_instances():
    """+1-in-x targets: one cut at the face without erosion, the face and both eroded sides with."""
    labels = _touching_halves()
    plain = _algorithm(split_disconnected=False)
    eroded = _algorithm(split_disconnected=False, label_erosion=1)
    along_x = [plain._targets(plain._prepare_labels(labels))[0][0, 0, :-1, 5, 5],
               eroded._targets(eroded._prepare_labels(labels))[0][0, 0, :-1, 5, 5]]
    cuts = [torch.nonzero(target == 0).flatten().tolist() for target in along_x]
    assert cuts == [[7], [6, 7, 8]]


@pytest.mark.unit
def test_label_erosion_leaves_crop_faces_and_the_default_target_alone():
    labels = _touching_halves()
    plain = _algorithm(split_disconnected=False)
    zero = _algorithm(split_disconnected=False, label_erosion=0)
    eroded = _algorithm(split_disconnected=False, label_erosion=1)
    target, _ = plain._targets(plain._prepare_labels(labels))
    assert torch.equal(zero._targets(zero._prepare_labels(labels))[0], target)
    # +1 in y at the y = 0 face, far from the instance face: a crop face is not a boundary.
    assert eroded._targets(eroded._prepare_labels(labels))[0][0, 1, 2, 0, 5] == 1


@pytest.mark.unit
def test_label_erosion_keeps_ignored_voxels_ignored():
    """The loss mask must not change: an ignored voxel becoming background would be supervised."""
    labels = _touching_halves()
    labels[:, :, :, :3] = -1
    plain = _algorithm(split_disconnected=False)
    eroded = _algorithm(split_disconnected=False, label_erosion=1)
    _, mask = plain._targets(plain._prepare_labels(labels))
    assert torch.equal(eroded._targets(eroded._prepare_labels(labels))[1], mask)


@pytest.mark.unit
def test_label_erosion_trains_and_refuses_negative_steps():
    out = _algorithm(label_erosion=1).training_step(_batch())
    assert torch.isfinite(out["loss"])
    with pytest.raises(ValueError, match="label_erosion"):
        _algorithm(label_erosion=-1)


# ------------------------------------------------------------------------------------ UNETR head


def _dinov3(depth: int = 4) -> DinoVisionTransformer3D:
    torch.manual_seed(0)
    return DinoVisionTransformer3D(
        img_size=CROP, patch_size=PATCH, in_chans=1, embed_dim=32, depth=depth, num_heads=4,
        n_storage_tokens=2, pos_embed_rope_dtype="fp32",
    )


def _unetr(**overrides: Any) -> AffinitySegmentation:
    kwargs: dict[str, Any] = dict(
        input_axes="lcxyz", long_range=4, decoder="unetr", decoder_zero_init_output=False,
    )
    kwargs.update(overrides)
    return AffinitySegmentation(_dinov3(), **kwargs)


@pytest.mark.unit
@pytest.mark.parametrize(
    "depth, levels, expected",
    [(24, 4, (5, 11, 17, 23)), (24, 3, (7, 15, 23)), (12, 4, (2, 5, 8, 11)), (4, 3, (0, 2, 3))],
)
def test_default_skip_layers_end_each_quarter_of_the_stack(depth, levels, expected):
    """(12, 4) is UNETR's own 3/6/9/12 (1-based); (24, 4) is ViT-L at patch 16."""
    assert default_skip_layers(depth, levels) == expected


@pytest.mark.unit
def test_dinov3_layer_patch_features_ends_in_patch_features():
    encoder = _dinov3().eval()
    volume = torch.randn(2, 1, CROP, CROP, CROP)
    layers, grid = encoder.layer_patch_features(volume, [0, 2, 3])
    tokens, patch_grid = encoder.patch_features(volume)
    assert grid == patch_grid == (2, 2, 2)
    assert len(layers) == 3 and all(t.shape == (2, 8, 32) for t in layers)
    torch.testing.assert_close(layers[-1], tokens)


@pytest.mark.unit
def test_unetr_decoder_trains_and_predicts_at_voxel_resolution():
    algorithm = _unetr()
    assert algorithm.skip_layers == (0, 2, 3), "patch 8 -> 3 stages over a 4-block encoder"
    metrics = algorithm.training_step(_batch())
    assert torch.isfinite(metrics["loss"])
    metrics["loss"].backward()
    head = algorithm.decoder_out
    assert head.skips[0][0].weight.grad.abs().sum() > 0, "the shallowest skip is trained"
    assert head.image.conv1.weight.grad.abs().sum() > 0, "the raw-image path is trained"
    assert algorithm.encoder.patch_embed.proj.weight.grad.abs().sum() > 0, "so is the encoder"
    logits = algorithm.logits(torch.rand(2, 1, CROP, CROP, CROP))
    assert logits.shape == (2, len(algorithm.offsets), CROP, CROP, CROP)


@pytest.mark.unit
def test_unetr_with_descriptors_emits_them_after_the_affinities():
    algorithm = _unetr(lsd_sigma=16.0)
    assert algorithm.decoder_out.out.out_channels == len(algorithm.offsets) + algorithm.lsd_channels
    batch = _batch()
    batch["pixel_size"] = torch.full((2, 1, 3), 8.0)
    metrics = algorithm.training_step(batch)
    assert torch.isfinite(metrics["loss"]) and "loss_lsd" in metrics


class _NoLayers(ViT3D):
    """An encoder that leaves `layer_patch_features` at the base class's refusal."""

    layer_patch_features = BaseModel.layer_patch_features


@pytest.mark.unit
def test_unetr_refuses_an_encoder_without_intermediate_layers():
    encoder = _NoLayers(
        img_size=(CROP, CROP, CROP), patch_size=(PATCH, PATCH, PATCH), in_channels=1,
        embed_dim=32, depth=4, num_heads=4,
    )
    with pytest.raises(ValueError, match="layer_patch_features"):
        AffinitySegmentation(encoder, input_axes="lcxyz", decoder="unetr")


@pytest.mark.unit
def test_unetr_decoder_reads_a_plain_vit():
    torch.manual_seed(0)
    encoder = ViT3D(
        img_size=(CROP, CROP, CROP), patch_size=(PATCH, PATCH, PATCH), in_channels=1,
        embed_dim=32, depth=4, num_heads=4,
    )
    algorithm = AffinitySegmentation(
        encoder, input_axes="lcxyz", long_range=4, decoder="unetr",
        decoder_zero_init_output=False,
    )
    assert algorithm.skip_layers == (0, 2, 3)
    metrics = algorithm.training_step(_batch())
    assert torch.isfinite(metrics["loss"])
    metrics["loss"].backward()
    assert algorithm.encoder.patch_embed.weight.grad.abs().sum() > 0, "the encoder is trained"
    logits = algorithm.logits(torch.rand(2, 1, CROP, CROP, CROP))
    assert logits.shape == (2, len(algorithm.offsets), CROP, CROP, CROP)


@pytest.mark.unit
@pytest.mark.parametrize("layers", [(0, 3), (2, 0, 3), (0, 2, 4), (-1, 2, 3)])
def test_unetr_refuses_skip_layers_that_are_not_one_per_stage_in_order(layers):
    with pytest.raises(ValueError, match="decoder_skip_layers"):
        _unetr(decoder_skip_layers=layers)


@pytest.mark.unit
@pytest.mark.parametrize(
    "decoder, expected",
    [
        ("interpolate", {"decoder.0.weight", "decoder.0.bias", "decoder_out.0.weight",
                         "decoder_out.0.bias", "decoder_out.2.weight", "decoder_out.2.bias"}),
        ("subpixel", {"decoder_out.project.weight", "decoder_out.project.bias",
                      "decoder_out.expand.weight", "decoder_out.expand.bias",
                      "decoder_out.refine.0.weight", "decoder_out.refine.0.bias",
                      "decoder_out.refine.2.weight", "decoder_out.refine.2.bias",
                      "decoder_out.out.weight", "decoder_out.out.bias"}),
    ],
)
def test_the_other_heads_keep_their_checkpoint_names(decoder, expected):
    """Adding the UNETR option must not rename a single existing head tensor."""
    algorithm = _algorithm(decoder=decoder)
    head = {name for name, _ in algorithm.named_parameters() if not name.startswith("model.")}
    assert head == expected
