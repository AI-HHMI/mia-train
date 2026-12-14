"""`semantic_seg`: its heads, its ignored voxels, its label sets, and slabs computing exactly the
undivided decode.

The slab half mirrors `test_affinity_chunked.py`, for the reason given there: decoding the volume in
slabs is only worth having if it is not also a change of objective, and the ways it could become one
-- a halo shorter than a head's reach, a slab upsampled at another rate than the volume, means taken
of means -- change no shape and move the loss by a little. So every check is equality against the
undivided decode, not finiteness.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn.functional as F

from algorithms.semantic_seg import SemanticSegmentation
from models.dinov3_vit3d import DinoVisionTransformer3D
from models.vit import ViT3D

CROP = 48
PATCH = 8
CLASSES = 4
IGNORE = 255
EMBED = 32
DECODERS = ("interpolate", "linear", "subpixel", "unetr")


def _encoder(kind: str, seed: int) -> torch.nn.Module:
    torch.manual_seed(seed)
    if kind == "dinov3":
        return DinoVisionTransformer3D(
            img_size=CROP, patch_size=PATCH, in_chans=1, embed_dim=EMBED, depth=3, num_heads=4,
            n_storage_tokens=2, pos_embed_rope_dtype="fp32",
        )
    return ViT3D(
        img_size=(CROP, CROP, CROP), patch_size=(PATCH, PATCH, PATCH), in_channels=1,
        embed_dim=EMBED, depth=1, num_heads=4,
    )


def _algorithm(
    decoder: str = "interpolate", seed: int = 0, **overrides: Any
) -> SemanticSegmentation:
    """The UNETR head needs an encoder layer per x2 stage; the one-block `ViT3D` has too few."""
    encoder = overrides.pop("encoder", "dinov3" if decoder == "unetr" else "vit")
    kwargs: dict[str, Any] = dict(
        input_axes="lcxyz", num_classes=CLASSES, decoder=decoder, ignore_index=IGNORE,
        decoder_hidden_dim=8, decoder_readout_dim=4, decoder_widths=(3, 4, 6),
        # Off, so every head starts as something other than a constant predictor -- a zero-init
        # output would make the chunked and undivided arms agree for the wrong reason.
        decoder_zero_init_output=False,
    )
    kwargs.update(overrides)
    return SemanticSegmentation(_encoder(encoder, seed), **kwargs)


def _batch(batch_size: int = 2) -> dict[str, torch.Tensor]:
    """Images, and labels ignored outside a box -- as CMCT's are outside their annotated region.

    The box is aligned to neither the patches nor the slabs, so slab faces cut through supervised
    and ignored voxels alike.
    """
    torch.manual_seed(1)
    labels = torch.randint(0, CLASSES, (batch_size, 1, CROP, CROP, CROP))
    outside = torch.ones_like(labels, dtype=torch.bool)
    outside[..., 10:37, 6:30, 12:44] = False
    labels[outside] = IGNORE
    return {"img": torch.rand(batch_size, 1, 1, CROP, CROP, CROP), "label": labels}


def _value(tensor: torch.Tensor) -> float:
    return float(tensor.detach())


# ---------------------------------------------------------------- the heads


@pytest.mark.unit
@pytest.mark.parametrize("decoder", DECODERS)
def test_scores_come_back_at_voxel_resolution_with_one_channel_per_class(decoder):
    algorithm = _algorithm(decoder).eval()
    with torch.no_grad():
        scores = algorithm.logits(torch.rand(2, 1, CROP, CROP, CROP))
    assert scores.shape == (2, CLASSES, CROP, CROP, CROP)


@pytest.mark.unit
def test_the_default_head_keeps_its_parameter_names():
    """Checkpoints written before the head was shared with `affinity_seg` still load into it."""
    # The encoder is registered twice, as the algorithm's `model` and as its `encoder`.
    names = {
        name for name in _algorithm().state_dict() if not name.startswith(("encoder.", "model."))
    }
    assert names == {
        "decoder.0.weight", "decoder.0.bias",
        "decoder_out.0.weight", "decoder_out.0.bias",
        "decoder_out.2.weight", "decoder_out.2.bias",
    }


@pytest.mark.unit
def test_the_linear_head_learns_nothing_at_voxel_resolution():
    algorithm = _algorithm("linear")
    assert not list(algorithm.decoder_out.parameters())
    assert tuple(algorithm.decoder.weight.shape) == (CLASSES, EMBED, 1, 1, 1)


@pytest.mark.unit
def test_unetr_decoder_reads_a_plain_vit():
    """`ViT3D` gives the UNETR head its skip layers too, so an encoder pretrained with `mae` can
    be fine-tuned under it. `test_affinity_seg` checks the same for affinities."""
    torch.manual_seed(0)
    encoder = ViT3D(
        img_size=(CROP, CROP, CROP), patch_size=(PATCH, PATCH, PATCH), in_channels=1,
        embed_dim=EMBED, depth=4, num_heads=4,
    )
    algorithm = SemanticSegmentation(
        encoder, input_axes="lcxyz", num_classes=CLASSES, decoder="unetr", ignore_index=IGNORE,
        decoder_widths=(3, 4, 6), decoder_zero_init_output=False,
    )
    assert algorithm.skip_layers == (0, 2, 3)
    metrics = algorithm.training_step(_batch())
    assert torch.isfinite(metrics["loss"])
    metrics["loss"].backward()
    assert algorithm.encoder.patch_embed.weight.grad.abs().sum() > 0, "the encoder is trained"
    scores = algorithm.logits(torch.rand(2, 1, CROP, CROP, CROP))
    assert scores.shape == (2, CLASSES, CROP, CROP, CROP)


# ---------------------------------------------------------------- what is supervised


@pytest.mark.unit
def test_ignored_voxels_leave_the_loss_and_the_metrics():
    algorithm = _algorithm("linear")
    batch = _batch()
    reported = algorithm.training_step(batch)

    labels = algorithm._prepare_labels(batch["label"])
    scores = algorithm.logits(algorithm.encoder.prepare_input(batch["img"], "lcxyz"))
    expected = F.cross_entropy(scores, labels, ignore_index=IGNORE)
    assert _value(reported["loss"]) == pytest.approx(_value(expected), rel=1e-5)

    valid = labels != IGNORE
    accuracy = (scores.argmax(dim=1)[valid] == labels[valid]).double().mean()
    assert _value(reported["pixel_accuracy"]) == pytest.approx(float(accuracy), rel=1e-6)


@pytest.mark.unit
def test_ignored_labels_leave_the_loss_and_the_metrics_like_the_ignore_index():
    """As for CellMap's all-organelles crops, where 0 is unannotated and a composite id names no
    single class: an id in `ignore_labels` counts exactly as a voxel labelled `ignore_index`."""
    batch = _batch()
    relabelled = batch["label"].clone()
    relabelled[(relabelled == 0) | (relabelled == 2)] = IGNORE
    expected = _algorithm("linear").training_step({**batch, "label": relabelled})
    algorithm = _algorithm("linear", ignore_labels=(2, 0))
    reported = algorithm.training_step(batch)

    assert {k: _value(v) for k, v in reported.items()} == {
        k: _value(v) for k, v in expected.items()
    }
    # Configuration, not state: a checkpoint written with or without it loads either way.
    assert "ignored_ids" not in algorithm.state_dict()


@pytest.mark.unit
def test_a_batch_with_nothing_supervised_has_a_zero_loss_and_finite_gradients():
    """0/0 would be NaN, and a NaN loss would turn every parameter it reaches into NaN."""
    algorithm = _algorithm("subpixel")
    batch = _batch()
    batch["label"][:] = IGNORE
    reported = algorithm.training_step(batch)

    assert _value(reported["loss"]) == 0.0
    reported["loss"].backward()
    for name, parameter in algorithm.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name
    assert torch.isnan(reported["pixel_accuracy"]) and torch.isnan(reported["mean_iou"])


@pytest.mark.unit
def test_class_weights_normalise_as_cross_entropy_does_and_survive_chunking():
    weights = (0.5, 2.0, 1.0, 3.0)
    batch = _batch()
    whole = _algorithm("subpixel", class_weights=weights)
    split = _algorithm("subpixel", class_weights=weights, decode_chunks=3)

    labels = whole._prepare_labels(batch["label"])
    scores = whole.logits(whole.encoder.prepare_input(batch["img"], "lcxyz"))
    # Per window, then averaged: the weighted normaliser differs from window to window.
    expected = torch.stack([
        F.cross_entropy(scores[b : b + 1], labels[b : b + 1], weight=torch.tensor(weights),
                        ignore_index=IGNORE)
        for b in range(len(labels))
    ]).mean()
    whole_loss = _value(whole.training_step(batch)["loss"])
    assert whole_loss == pytest.approx(_value(expected), rel=1e-5)
    assert _value(split.training_step(batch)["loss"]) == pytest.approx(whole_loss, rel=1e-5)


def _reference_dice_loss(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """muvit2-experiments' batch-pooled soft Dice (`MaskedCCEDiceLoss`, `dice_batch`), spelt out."""
    probs = scores.double().softmax(dim=1)
    valid = labels != IGNORE
    per_class = []
    for c in range(1, CLASSES):
        member = labels == c
        overlap = (probs[:, c] * member).sum()
        mass = (probs[:, c] * valid).sum()
        per_class.append(1 - (2 * overlap + 1e-6) / (mass + member.sum() + 1e-6))
    return torch.stack(per_class).mean()


@pytest.mark.unit
def test_without_a_dice_weight_the_loss_is_cross_entropy_alone():
    reported = _algorithm("linear").training_step(_batch())
    assert "dice_loss" not in reported and "cross_entropy" not in reported


@pytest.mark.unit
@pytest.mark.parametrize("weight", [1.0, 0.5])
def test_the_dice_term_is_soft_dice_over_the_foreground_pooled_over_the_batch(weight):
    """Two crops in one batch, so the pooling across samples is part of what is checked."""
    algorithm = _algorithm("subpixel", dice_weight=weight)
    batch = _batch()
    reported = algorithm.training_step(batch)

    labels = algorithm._prepare_labels(batch["label"])
    scores = algorithm.logits(algorithm.encoder.prepare_input(batch["img"], "lcxyz"))
    cross_entropy = _value(F.cross_entropy(scores, labels, ignore_index=IGNORE))
    dice = float(_reference_dice_loss(scores, labels))
    assert _value(reported["cross_entropy"]) == pytest.approx(cross_entropy, rel=1e-5)
    assert _value(reported["dice_loss"]) == pytest.approx(dice, rel=1e-5)
    assert _value(reported["loss"]) == pytest.approx(cross_entropy + weight * dice, rel=1e-5)


@pytest.mark.unit
def test_a_batch_with_nothing_supervised_has_a_zero_dice_term():
    """No class labelled and none predicted on a supervised voxel: every ratio is a perfect 1."""
    algorithm = _algorithm("subpixel", dice_weight=1.0)
    batch = _batch()
    batch["label"][:] = IGNORE
    reported = algorithm.training_step(batch)

    assert _value(reported["dice_loss"]) == 0.0 and _value(reported["loss"]) == 0.0
    reported["loss"].backward()
    for name, parameter in algorithm.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name


@pytest.mark.unit
def test_dice_weight_must_not_be_negative():
    with pytest.raises(ValueError, match="dice_weight"):
        _algorithm("linear", dice_weight=-1.0)


@pytest.mark.unit
def test_checkpointing_the_head_changes_nothing_but_memory():
    batch = _batch()
    plain = _algorithm().training_step(batch)
    recomputed = _algorithm(checkpoint_decoder=True).training_step(batch)
    assert _value(recomputed["loss"]) == pytest.approx(_value(plain["loss"]), rel=1e-6)
    recomputed["loss"].backward()


# ---------------------------------------------------------------- slabs


@pytest.mark.unit
@pytest.mark.parametrize("chunks", [2, 4])
@pytest.mark.parametrize("decoder", DECODERS)
def test_chunked_metrics_match_the_undivided_decode(decoder, chunks):
    batch = _batch()
    whole = _algorithm(decoder).training_step(batch)
    split = _algorithm(decoder, decode_chunks=chunks).training_step(batch)

    assert set(whole) == set(split)
    for name, expected in whole.items():
        assert _value(split[name]) == pytest.approx(_value(expected), rel=1e-5, abs=1e-6), (
            f"{name} differs at decode_chunks={chunks}"
        )


@pytest.mark.unit
@pytest.mark.parametrize("decoder", DECODERS)
def test_chunked_logits_match_the_undivided_decode(decoder):
    """Prediction calls `logits()`, which decodes in the training step's slabs when it chunks."""
    torch.manual_seed(2)
    volumes = torch.rand(2, 1, CROP, CROP, CROP)
    whole, split = _algorithm(decoder).eval(), _algorithm(decoder, decode_chunks=4).eval()
    with torch.no_grad():
        expected = whole.logits(volumes)
        torch.testing.assert_close(split.logits(volumes), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize("decoder", DECODERS)
def test_chunked_dice_matches_the_undivided_decode(decoder):
    """The Dice sums are accumulated over slabs before the ratio, like every other term."""
    batch = _batch()
    whole = _algorithm(decoder, dice_weight=1.0).training_step(batch)
    split = _algorithm(decoder, dice_weight=1.0, decode_chunks=3).training_step(batch)
    for name in ("loss", "cross_entropy", "dice_loss"):
        assert _value(split[name]) == pytest.approx(_value(whole[name]), rel=1e-5, abs=1e-6), name


def _gradient_disagreement(decoder: str, dtype: torch.dtype, **overrides: Any) -> float:
    """Largest gradient difference, relative to the undivided decode's, over every parameter."""
    torch.set_default_dtype(dtype)
    try:
        batch = {
            name: value.to(dtype) if value.is_floating_point() else value
            for name, value in _batch().items()
        }
        whole = _algorithm(decoder, **overrides)
        split = _algorithm(decoder, decode_chunks=3, **overrides)
        whole.training_step(batch)["loss"].backward()
        split.training_step(batch)["loss"].backward()
        reference = dict(whole.named_parameters())
        worst = 0.0
        for name, parameter in split.named_parameters():
            assert parameter.grad is not None, f"{name} received no gradient when chunked"
            expected = reference[name].grad
            assert expected is not None
            scale = max(float(expected.abs().max()), 1e-30)
            worst = max(worst, float((parameter.grad - expected).abs().max()) / scale)
        return worst
    finally:
        torch.set_default_dtype(torch.float32)


@pytest.mark.unit
@pytest.mark.parametrize("decoder", ["subpixel", "unetr"])
def test_chunked_gradients_match_the_undivided_decode(decoder):
    """In float64, where summing in slabs and summing at once can only differ by algebra.

    `test_affinity_chunked.test_chunked_gradients_match_the_undivided_decode` explains why float32
    cannot tell a rounding difference from a small halo error.
    """
    assert _gradient_disagreement(decoder, torch.float64) < 1e-12


@pytest.mark.unit
@pytest.mark.parametrize("decoder", ["subpixel", "unetr"])
def test_chunked_dice_gradients_match_the_undivided_decode(decoder):
    """The ratio of slab-summed terms has to backpropagate into every slab, not only the last."""
    assert _gradient_disagreement(decoder, torch.float64, dice_weight=1.0) < 1e-12


@pytest.mark.unit
@pytest.mark.parametrize("decoder", ["interpolate", "linear"])
def test_interpolating_chunked_gradients_match_the_undivided_decode(decoder):
    """Bounded in float32 only: `VoxelHead` upsamples in float32 whatever the default dtype.

    The forward equality above is the exact check for these heads -- a halo too short changes the
    scores at every slab face by far more than this.
    """
    assert _gradient_disagreement(decoder, torch.float32) < 5e-3


# ---------------------------------------------------------------- label sets

# 3 is also an output class, as CellMap's composite ids are; 6 is not one.
SETS = {3: [1, 2], 6: [0, 2]}


def _set_batch() -> dict[str, torch.Tensor]:
    """`_batch`, with a block inside its supervised box relabelled with the set id 6."""
    batch = _batch()
    batch["label"][..., 12:20, 8:16, 14:30] = 6
    return batch


def _reference_set_terms(
    algorithm: SemanticSegmentation, batch: dict[str, torch.Tensor]
) -> tuple[float, float, float]:
    """Loss, pixel accuracy and mean IoU of a `SETS` run, spelt out voxel by voxel."""
    labels = algorithm._prepare_labels(batch["label"])
    scores = algorithm.logits(algorithm.encoder.prepare_input(batch["img"], "lcxyz")).double()
    valid = labels != IGNORE
    log_probs = scores.log_softmax(dim=1)
    target = log_probs.gather(1, labels.clamp(0, CLASSES - 1).unsqueeze(1)).squeeze(1)
    argmax = scores.argmax(dim=1)
    correct = argmax == labels
    for label, members in SETS.items():
        here = labels == label
        target = torch.where(here, log_probs[:, members].logsumexp(dim=1), target)
        correct = torch.where(here, torch.isin(argmax, torch.tensor(members)), correct)
    single = valid & ~torch.isin(labels, torch.tensor(list(SETS)))
    truth, predicted = labels[single], argmax[single]
    ious = [
        float(((truth == c) & (predicted == c)).sum() / ((truth == c) | (predicted == c)).sum())
        for c in range(CLASSES)
        if (truth == c).any()
    ]
    mean_iou = sum(ious) / len(ious)
    return float(-target[valid].mean()), float(correct[valid].double().mean()), mean_iou


@pytest.mark.unit
def test_a_set_voxel_is_supervised_by_the_probability_on_its_set():
    algorithm = _algorithm("linear", label_sets=SETS)
    batch = _set_batch()
    reported = algorithm.training_step(batch)

    loss, accuracy, mean_iou = _reference_set_terms(algorithm, batch)
    assert _value(reported["loss"]) == pytest.approx(loss, rel=1e-5)
    assert _value(reported["pixel_accuracy"]) == pytest.approx(accuracy, rel=1e-6)
    assert _value(reported["mean_iou"]) == pytest.approx(mean_iou, rel=1e-6)
    # Configuration, not state, like `ignore_labels`.
    assert not {"accepts", "label_set_ids"} & set(algorithm.state_dict())


@pytest.mark.unit
def test_voxels_with_one_class_train_as_cross_entropy_in_a_set_run():
    """No voxel carries the set id here, so the set path has to reproduce the plain one."""
    batch = _batch()
    plain = _algorithm("linear").training_step(batch)
    with_sets = _algorithm("linear", label_sets={6: [0, 1]}).training_step(batch)
    assert set(with_sets) == set(plain)
    for name, expected in plain.items():
        assert _value(with_sets[name]) == pytest.approx(_value(expected), rel=1e-5), name


@pytest.mark.unit
def test_without_label_sets_the_plain_path_runs():
    algorithm = _algorithm("linear", label_sets={})
    assert algorithm.accepts is None and algorithm.label_set_ids is None
    batch = _batch()
    reported = algorithm.training_step(batch)
    expected = _algorithm("linear").training_step(batch)
    assert {k: _value(v) for k, v in reported.items()} == {
        k: _value(v) for k, v in expected.items()
    }


@pytest.mark.unit
def test_label_set_ids_may_arrive_as_toml_strings():
    from_toml = _algorithm("linear", label_sets={str(k): v for k, v in SETS.items()})
    assert torch.equal(from_toml.accepts, _algorithm("linear", label_sets=SETS).accepts)


@pytest.mark.unit
def test_set_voxels_stay_out_of_the_dice_term():
    """Including id 3's, which is also an output class: they must not count as class 3's."""
    algorithm = _algorithm("subpixel", label_sets=SETS, dice_weight=1.0)
    batch = _set_batch()
    reported = algorithm.training_step(batch)

    labels = algorithm._prepare_labels(batch["label"])
    scores = algorithm.logits(algorithm.encoder.prepare_input(batch["img"], "lcxyz"))
    single_only = labels.masked_fill(torch.isin(labels, torch.tensor(list(SETS))), IGNORE)
    dice = float(_reference_dice_loss(scores, single_only))
    loss, _, _ = _reference_set_terms(algorithm, batch)
    assert _value(reported["dice_loss"]) == pytest.approx(dice, rel=1e-5)
    assert _value(reported["cross_entropy"]) == pytest.approx(loss, rel=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (dict(label_sets={3: []}), "empty"),
        (dict(label_sets={3: [CLASSES]}), "output class"),
        (dict(label_sets={3: [2], 2: [1]}), "label set itself"),
        (dict(label_sets={3: [0, 1]}, ignore_labels=(0,)), "neither ignored"),
        (dict(label_sets={0: [1]}, ignore_labels=(0,)), "both ignored"),
        (dict(label_sets={IGNORE: [1]}), "both ignored"),
        (dict(label_sets={-2: [1]}), "negative"),
        (dict(label_sets=SETS, class_weights=(1.0,) * CLASSES), "class_weights"),
    ],
)
def test_label_sets_that_name_no_class_a_voxel_can_be_are_refused(overrides, match):
    with pytest.raises(ValueError, match=match):
        _algorithm("linear", **overrides)


@pytest.mark.unit
@pytest.mark.parametrize("decoder", ["subpixel", "unetr"])
def test_chunked_set_terms_match_the_undivided_decode(decoder):
    batch = _set_batch()
    whole = _algorithm(decoder, label_sets=SETS, dice_weight=1.0).training_step(batch)
    split = _algorithm(
        decoder, label_sets=SETS, dice_weight=1.0, decode_chunks=3
    ).training_step(batch)
    for name, expected in whole.items():
        assert _value(split[name]) == pytest.approx(_value(expected), rel=1e-5, abs=1e-6), name


@pytest.mark.unit
@pytest.mark.parametrize("decoder", ["subpixel", "unetr"])
def test_chunked_set_gradients_match_the_undivided_decode(decoder):
    """`_batch`'s labels hold the set id 3 already, so set voxels cross every slab face."""
    assert _gradient_disagreement(decoder, torch.float64, label_sets=SETS, dice_weight=1.0) < 1e-12


# ---------------------------------------------------------------- the batch is a mean of windows


def _uneven_batch() -> dict[str, torch.Tensor]:
    """Four windows supervised over very different fractions of their voxels, one not at all."""
    batch = _batch(4)
    batch["label"][0, :, :, :, 30:] = IGNORE
    batch["label"][1, :, :, 12:] = IGNORE
    batch["label"][3] = IGNORE
    return batch


@pytest.mark.unit
def test_the_loss_is_the_mean_of_its_windows_losses():
    """Each window weighs the same, however much of it is labelled; an empty one counts as 0."""
    batch = _uneven_batch()
    algorithm = _algorithm("subpixel")
    whole = _value(algorithm.training_step(batch)["loss"])
    each = [
        _value(algorithm.training_step({k: v[b : b + 1] for k, v in batch.items()})["loss"])
        for b in range(4)
    ]
    assert each[3] == 0.0
    assert whole == pytest.approx(sum(each) / 4, rel=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize("decoder", ["subpixel", "unetr"])
def test_a_batch_split_across_ranks_trains_what_it_trains_whole(decoder):
    """Data parallelism averages the ranks' gradients: two halves of a batch, averaged, must give
    the whole batch's gradient -- which a loss pooled over each rank's voxels does not."""
    batch = _uneven_batch()
    whole = _algorithm(decoder)
    whole.training_step(batch)["loss"].backward()
    halves = _algorithm(decoder)
    for part in (slice(0, 2), slice(2, 4)):
        (halves.training_step({k: v[part] for k, v in batch.items()})["loss"] / 2).backward()
    for (name, a), (_, b) in zip(
        whole.named_parameters(), halves.named_parameters(), strict=True
    ):
        if a.grad is None:
            assert b.grad is None, name
            continue
        torch.testing.assert_close(b.grad, a.grad, rtol=1e-4, atol=1e-7, msg=name)


# ---------------------------------------------------------------- multi-scale encoders


def _multi_scale(decoder: str = "unetr", **overrides: Any) -> SemanticSegmentation:
    """A two-level muvit2 encoder (1 and 4 voxel units, z-y-x as its checkpoints were trained)."""
    from models.muvit2 import MuViT2Encoder3D

    torch.manual_seed(0)
    encoder = MuViT2Encoder3D(
        voxel_sizes=[[1.0] * 3, [4.0] * 3], rotary_lambda_min=2.0, rotary_lambda_max=512.0,
        patch_size=PATCH, in_chans=1, embed_dim=64, depth=3, num_heads=2,
    )
    kwargs: dict[str, Any] = dict(
        input_axes="lczyx", num_classes=CLASSES, decoder=decoder, ignore_index=IGNORE,
        decoder_widths=(3, 4, 6), decoder_zero_init_output=False,
    )
    kwargs.update(overrides)
    return SemanticSegmentation(encoder, **kwargs)


def _multi_scale_batch() -> dict[str, torch.Tensor]:
    """Two levels of image and of labels, as miao returns them; the coarse labels are noise."""
    batch = _batch()
    torch.manual_seed(3)
    coarse = torch.randint(0, CLASSES, batch["label"].shape)
    return {
        "img": torch.cat([batch["img"], torch.rand_like(batch["img"])], dim=1),
        "label": torch.cat([batch["label"], coarse], dim=1),
        # As miao reports them, (B, L, 3): here the sizes the encoder is configured with.
        "pixel_size": torch.tensor([[1.0] * 3, [4.0] * 3]).expand(len(batch["img"]), -1, -1),
    }


@pytest.mark.unit
def test_a_multi_scale_batch_is_supervised_at_its_finest_level():
    batch = _multi_scale_batch()
    reference = _multi_scale().training_step(batch)
    relabelled = dict(batch, label=torch.cat([batch["label"][:, :1], torch.zeros_like(
        batch["label"][:, 1:])], dim=1))
    other = _multi_scale().training_step(relabelled)
    for name, value in reference.items():
        assert _value(other[name]) == _value(value), f"{name} moved with the coarse labels"
    assert torch.isfinite(reference["loss"])


@pytest.mark.unit
@pytest.mark.parametrize("decoder", ["unetr", "subpixel"])
def test_multi_scale_chunked_metrics_match_the_undivided_decode(decoder):
    batch = _multi_scale_batch()
    whole = _multi_scale(decoder).training_step(batch)
    split = _multi_scale(decoder, decode_chunks=3).training_step(batch)
    for name, expected in whole.items():
        assert _value(split[name]) == pytest.approx(_value(expected), rel=1e-5, abs=1e-6), name


@pytest.mark.unit
def test_multi_scale_logits_come_back_at_the_finest_levels_resolution():
    torch.manual_seed(2)
    volumes = torch.rand(2, 2, 1, CROP, CROP, CROP)
    whole, split = _multi_scale().eval(), _multi_scale(decode_chunks=4).eval()
    with torch.no_grad():
        expected = whole.logits(volumes)
        assert expected.shape == (2, CLASSES, CROP, CROP, CROP)
        torch.testing.assert_close(split.logits(volumes), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.unit
def test_a_multi_scale_step_computes_with_the_batchs_voxel_sizes():
    batch = _multi_scale_batch()
    reference = _multi_scale().training_step(batch)
    finer = dict(batch, pixel_size=batch["pixel_size"] / 4)
    assert _value(_multi_scale().training_step(finer)["loss"]) != _value(reference["loss"])
    with pytest.raises(KeyError, match="pixel_size"):
        _multi_scale().training_step({k: v for k, v in batch.items() if k != "pixel_size"})


@pytest.mark.unit
def test_multi_scale_logits_take_each_windows_voxel_sizes():
    torch.manual_seed(2)
    volumes = torch.rand(2, 2, 1, CROP, CROP, CROP)
    model = _multi_scale().eval()
    configured = model.encoder.voxel_sizes.expand(2, -1, -1)
    with torch.no_grad():
        untold = model.logits(volumes)
        torch.testing.assert_close(model.logits(volumes, configured), untold, rtol=1e-5, atol=1e-6)
        mixed = model.logits(volumes, configured * torch.tensor([1.0, 0.25]).view(2, 1, 1))
    torch.testing.assert_close(mixed[0], untold[0], rtol=1e-5, atol=1e-6)
    assert not torch.allclose(mixed[1], untold[1], atol=1e-4)
