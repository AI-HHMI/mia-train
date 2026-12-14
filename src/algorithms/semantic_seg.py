"""Supervised semantic segmentation: one class per voxel.

The other dense task here, `affinity_seg`, predicts *relationships* between neighbouring voxels
because instance identities are arbitrary and unbounded. Semantic classes are neither -- there is
a fixed vocabulary and "mitochondrion" means the same thing in every crop -- so this predicts the
class directly and needs no post-processing to be read as a segmentation.

One algorithm serves 2D and 3D. Rank enters in exactly two places, both derived from the encoder's
own patch grid rather than configured: the convolution used by the head, and the interpolation
mode that lifts it back to input resolution. Everything else -- the loss, the metrics, the axis
handling -- is written against `len(grid)`.

The head is the one `affinity_seg` uses (`algorithms.dense.decoding`): the same choice of decoders,
and the same slab decoding for crops whose voxel-resolution tensors would not fit otherwise.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.nn.functional import all_reduce
from torch.utils.checkpoint import checkpoint

from data.base import BaseDataset
from layers.common.dense_heads import CONV
from models.base import BaseModel, batch_voxel_sizes

from .base import BaseAlgorithm
from .dense.decoding import DenseDecoding
from .registry import AlgorithmRegistry

#: muvit2-experiments' `MulticlassDiceLoss` default. It matters only for a class with nothing
#: labelled and nothing predicted, whose ratio it makes a perfect 1 rather than 0/0.
DICE_SMOOTH = 1e-6


def _sum_over_ranks(tensor: torch.Tensor) -> torch.Tensor:
    """Sum across every process, carrying the gradient back to each; unchanged on one process.

    With data parallelism that is the global batch. Ranks that hold the same sample under tensor
    parallelism add identical sums, which scales a class's overlap and both its masses alike and
    leaves the Dice ratio unchanged.
    """
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        return all_reduce(tensor)
    return tensor


@AlgorithmRegistry.register("semantic_seg")
class SemanticSegmentation(DenseDecoding, BaseAlgorithm):
    """Per-voxel class prediction from an encoder's patch tokens.

    `num_classes` is the size of the label vocabulary including background at index 0, and every
    label id must be below it. CellMap ids are sparse -- its combined all-organelles labelling uses
    ids 1 to 74 -- so this is the id space (75 there), not the number of classes present in any one
    crop.

    `ignore_index` excludes voxels from the loss and from every metric. It defaults to -1, which no
    uint8 label volume holds, so by default every voxel is supervised and 0 is a class like any
    other; -1 is also the value miao's `label_fill` conventionally gives the part of a window
    outside its label crop, which is then left out with no further setting. `ignore_labels` leaves
    out more ids the same way. What 0 means depends on the label set, not on its source: in CMCT,
    three CellMap classes on crops annotated for exactly those, 0 is "annotated, and none of the
    three" and is learned like any class; in CellMap's all-organelles crops every annotated voxel
    carries a class, so 0 is unannotated and belongs in `ignore_labels` there, and a composite id (a
    whole organelle where its parts were not painted) names no single class -- left out the same
    way, or supervised as the set of its parts with `label_sets`.

    `label_sets` lets a label id stand for a set of classes, `{id: [classes]}`: "this voxel is one
    of these, which one not said". Such a voxel's loss is minus the log of the probability on the
    set as a whole -- cross-entropy with the target's logit replaced by a logsumexp over the set's
    -- so it does not care how that probability is split among the members, and the voxels that do
    carry a single class teach the split. A single class is the one-element set, for which this is
    exactly cross-entropy. CellMap's composites are the case it was written for (`{50: [3, 4, 5]}`:
    a mitochondrion, membrane, lumen or ribosome), and it fits any data annotated at different
    granularity. Members must be output classes, neither ignored nor sets themselves; an id cannot
    be both ignored and a set; a set id may lie at or above `num_classes`, naming no output of its
    own. TOML table keys are strings, so `{ 50 = [3, 4, 5] }` reads as id 50. A set voxel counts as
    correct in `pixel_accuracy` when the class predicted is in its set, and is left out of the
    per-class counts behind `mean_iou` and out of the Dice term, having no single class to credit.

    `class_weights` reweights the loss per class. Dense EM segmentation is severely imbalanced --
    background dominates and small organelles are rare -- so a run that optimises plain accuracy
    can score well while never predicting a rare class at all. Left unset, no reweighting is
    applied; the per-class IoU in the metrics is what exposes the problem. It cannot be combined
    with `label_sets`: a weight belongs to a voxel's one class, which a set voxel does not have.

    `decoder` picks how patch tokens become class scores at voxel resolution, from the heads in
    `layers.common.dense_heads`, built by `algorithms.dense.decoding`:

      * `"interpolate"` (the default, and this algorithm's only head before 2026-10-04): a 1x1
        projection to `decoder_hidden_dim` on the patch grid, trilinear upsampling, then a 3x3 and
        a 1x1 convolution at voxel resolution.
      * `"linear"`: one 1x1 convolution from token features to class scores on the patch grid,
        then trilinear upsampling. The dense linear probe: with the encoder frozen it measures the
        encoder's features and nothing else.
      * `"subpixel"`: each token decodes its own patch block. `decoder_hidden_dim` is its width on
        the patch grid, `decoder_readout_dim` its width at voxel resolution, and
        `decoder_refine_depth` the 3x3 convolutions that mix across block seams.
      * `"unetr"`: UNETR's decoder, on tokens from `decoder_skip_layers` (by default the ends of the
        encoder's quarters) and the raw image. `decoder_widths` are its channels at strides 1, 2,
        4, ..., and `decoder_image_skip` switches the image path. Needs an encoder that implements
        `layer_patch_features`.
      * `"unet"`: the same decoder on a hierarchical encoder's own maps (`pyramid_features`).

    `decoder_zero_init_output` zeroes the sub-pixel, UNETR and U-Net heads' last convolution, with
    `affinity_seg`'s meaning and default. Turn it off when the encoder is being trained too: a
    zeroed output sends the encoder no gradient until it grows (`SubPixelHead`).

    The cross-entropy is each window's mean over its own supervised voxels, averaged over the
    batch's windows: every window weighs the same whatever fraction of it is labelled, and the
    loss and its gradient are the same however a global batch is split across data-parallel ranks,
    whose gradients are averaged -- one GPU at batch 16 trains what eight at batch 2 do. At one
    window per rank it is the window's own mean, as it always was.

    `decode_chunks` decodes and scores the volume in that many slabs along the first spatial axis,
    each inside its own checkpoint, so only one slab's voxel-resolution tensors exist at a time. At
    a 512^3 crop a single 16-channel tensor at voxel resolution already reaches cuDNN's 2^31-element
    limit. Every head can be chunked; the interpolating ones need a crop that is a whole number of
    patches along that axis (`VoxelHead`). The loss and the metrics are accumulated as
    sums over slabs and divided once, so `decode_chunks` changes memory and speed, not what is
    computed (`tests/unit/test_semantic_seg.py`). `logits()` decodes in the same slabs, so
    prediction stays under the same limits as training.

    `checkpoint_decoder` recomputes the head in the backward pass when the volume is decoded whole;
    with `decode_chunks > 1` every slab already is.

    `dice_weight` adds a soft Dice term: `loss = cross-entropy + dice_weight * mean_c (1 - Dice_c)`,
    over the classes other than 0. Per class, the softmax mass on the class's own voxels, the
    class's whole softmax mass and its voxel count are summed over the supervised voxels of the
    *global* batch -- every slab and every rank -- before the ratio is taken. That is the loss
    muvit2-experiments trains its segmentation with (`MaskedCCEDiceLoss`, `dice_batch`, class 0 as
    background), and the pooling is the point: scored crop by crop, a class absent from a crop
    would cost it a full 1.0 however well it was predicted. 0, the default, leaves the loss
    cross-entropy alone.
    """

    def __init__(
        self,
        model: BaseModel,
        dataset: BaseDataset | None = None,
        input_axes: str | None = None,
        input_key: str = "img",
        pixel_size_key: str = "pixel_size",
        label_key: str = "label",
        num_classes: int = 64,
        decoder_hidden_dim: int = 128,
        ignore_index: int = -1,
        ignore_labels: Sequence[int] = (),
        label_sets: Mapping[int | str, Sequence[int]] | None = None,
        class_weights: tuple[float, ...] | list[float] | None = None,
        checkpoint_decoder: bool = False,
        decoder: str = "interpolate",
        decoder_readout_dim: int = 16,
        decoder_refine_depth: int = 2,
        decoder_zero_init_output: bool = True,
        decoder_widths: Sequence[int] | None = None,
        decoder_skip_layers: Sequence[int] | None = None,
        decoder_image_skip: bool = True,
        decode_chunks: int = 1,
        dice_weight: float = 0.0,
    ) -> None:
        super().__init__(model, dataset)
        if num_classes < 2:
            raise ValueError(f"num_classes must be at least 2, got {num_classes}")
        if decode_chunks < 1:
            raise ValueError(f"decode_chunks must be at least 1, got {decode_chunks}")
        if dice_weight < 0:
            raise ValueError(f"dice_weight must be >= 0, got {dice_weight}")
        self.dice_weight = dice_weight

        self.input_axes = self._resolve_input_axes(input_axes, dataset)
        self.input_key = input_key
        self.pixel_size_key = pixel_size_key
        self.label_key = label_key
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        # A buffer so it follows the module to the GPU; not persistent, since which ids a run leaves
        # out is configuration, and a checkpoint written with or without them loads either way.
        self.register_buffer(
            "ignored_ids", torch.tensor(sorted({int(i) for i in ignore_labels}), dtype=torch.long),
            persistent=False,
        )
        sets = {
            int(label): sorted({int(c) for c in classes})
            for label, classes in (label_sets or {}).items()
        }
        ignored = {int(i) for i in ignore_labels} | {ignore_index}
        for label, classes in sets.items():
            if label < 0:
                raise ValueError(f"label_sets id {label} is negative, and label ids are not")
            if label in ignored:
                raise ValueError(f"label {label} is both ignored and a label set; it can be one")
            if not classes:
                raise ValueError(
                    f"label_sets[{label}] is empty; leave the id out with ignore_labels instead"
                )
            stray = [c for c in classes if not 0 <= c < num_classes or c in ignored or c in sets]
            if stray:
                raise ValueError(
                    f"label_sets[{label}] lists {stray}: a member must be an output class below "
                    f"num_classes={num_classes}, neither ignored nor a label set itself"
                )
        if sets and class_weights is not None:
            raise ValueError(
                "class_weights cannot be combined with label_sets: a weight belongs to a voxel's "
                "one class, and a voxel labelled with a set has none"
            )
        # Row k: the classes label k allows -- itself for a class, its members for a set. None
        # without sets, which keeps the plain cross-entropy path. Non-persistent, as `ignored_ids`.
        accepts = set_ids = None
        if sets:
            accepts = torch.zeros(max(num_classes, max(sets) + 1), num_classes, dtype=torch.bool)
            accepts[:num_classes] = torch.eye(num_classes, dtype=torch.bool)
            for label, classes in sets.items():
                accepts[label] = False
                accepts[label, classes] = True
            set_ids = torch.tensor(sorted(sets), dtype=torch.long)
        self.register_buffer("accepts", accepts, persistent=False)
        self.register_buffer("label_set_ids", set_ids, persistent=False)
        self.checkpoint_decoder = checkpoint_decoder
        self.decode_chunks = decode_chunks
        self.encoder = model

        self.spatial_rank = len([axis for axis in self.input_axes if axis not in "lc"])
        if self.spatial_rank not in CONV:
            raise ValueError(
                f"axis order {self.input_axes!r} implies {self.spatial_rank} spatial axes; this "
                "algorithm supports 2 or 3"
            )
        self._build_head(
            model, decoder, num_classes, self.spatial_rank,
            hidden_dim=decoder_hidden_dim, readout_dim=decoder_readout_dim,
            refine_depth=decoder_refine_depth, zero_init_output=decoder_zero_init_output,
            widths=decoder_widths, skip_layers=decoder_skip_layers, image_skip=decoder_image_skip,
        )

        weights = None if class_weights is None else torch.tensor(list(class_weights)).float()
        if weights is not None and weights.numel() != num_classes:
            raise ValueError(
                f"class_weights has {weights.numel()} entries but num_classes={num_classes}"
            )
        # A buffer, not a plain attribute: it has to follow the module to the GPU, and it belongs
        # in the checkpoint so a resumed run keeps the weighting it was trained with.
        self.register_buffer("class_weights", weights, persistent=weights is not None)

    def checkpointable_modules(self) -> tuple[nn.Module, ...]:
        """The full-resolution half of the head, where this algorithm's memory goes.

        Same reasoning as `affinity_seg`: `decoder` runs on the patch grid and is negligible,
        while everything inside `decoder_out` runs at input resolution and scales with
        `num_classes`. The upsampling is deliberately inside that module, since a checkpointed
        region stores its own inputs and an interpolation done outside would leave its
        full-resolution result held for the whole backward pass.
        """
        return (self.decoder_out,)

    @staticmethod
    def _resolve_input_axes(input_axes: str | None, dataset: BaseDataset | None) -> str:
        """Settle on the sample axis order, preferring the dataset's own answer."""
        from_dataset = dataset.sample_axes if dataset is not None else None
        if input_axes is not None and from_dataset is not None and input_axes != from_dataset:
            raise ValueError(
                f"input_axes={input_axes!r} contradicts the dataset's sample_axes="
                f"{from_dataset!r}; remove input_axes and let the dataset declare the layout"
            )
        axes = input_axes or from_dataset
        if axes is None:
            raise ValueError(
                "no axis order available: pass input_axes, or use a dataset that declares "
                "sample_axes"
            )
        return axes

    def _prepare_labels(self, labels: torch.Tensor) -> torch.Tensor:
        """(B, *label axes) -> (B, *spatial) int64, with `ignore_labels` set to `ignore_index`.

        Labels carry the level axis but not the channel axis -- there is one class per voxel, not
        one per channel -- so the level axis is located against the axis string with 'c' removed.
        """
        label_axes = self.input_axes.replace("c", "")
        expected_dims = len(label_axes) + 1
        if labels.dim() != expected_dims:
            raise ValueError(
                f"labels imply a {expected_dims}-D batch from axis order {label_axes!r}, got "
                f"{tuple(labels.shape)}"
            )
        # A multi-scale batch carries one label array per level; the FINEST, index 0, is the target,
        # for the reasons `affinity_seg._prepare_labels` gives: it is the level co-registered with a
        # multi-scale encoder's dense output, and miao orders levels fine-to-coarse.
        level_dim = label_axes.index("l") + 1
        labels = labels.select(level_dim, 0).long()
        ignored: torch.Tensor = self.ignored_ids  # type: ignore[assignment]
        if ignored.numel():
            labels = labels.masked_fill(torch.isin(labels, ignored), self.ignore_index)
        return labels

    #: See `affinity_seg.prediction_kind`. Per-voxel class scores, so a predictor writes them as
    #: `class_scores` and an argmax -- not a threshold -- turns them into a labelling.
    prediction_kind = "class_scores"

    @property
    def prediction_channels(self) -> int:
        return self.num_classes

    @staticmethod
    def squash(logits: torch.Tensor) -> torch.Tensor:
        """Class scores are stored as softmax probabilities, so tiles blend commensurably.

        Blending raw logits across overlapping tiles would average quantities whose scale is
        arbitrary per tile; probabilities are on a common scale and sum to one.
        """
        return torch.softmax(logits, dim=1)

    squash_convention = "softmax over classes"

    def logits(
        self, volumes: torch.Tensor, voxel_sizes: torch.Tensor | None = None
    ) -> torch.Tensor:
        """(B, C, *spatial) input -> (B, num_classes, *spatial) class scores.

        `voxel_sizes`, (B, L, 3), are the windows' level voxel sizes, for an encoder that computes
        with them (`encoder.uses_voxel_sizes`); such an encoder falls back to its configured ones
        when none are given.

        Public because evaluation drives the model through it directly -- tiled and orthoplane
        inference need scores for a window, not a loss. With `decode_chunks > 1` the head runs in
        the training step's slabs and the slabs are concatenated: the same scores, from tensors
        that stay under the same limits.
        """
        tokens, grid = self._encode(volumes, voxel_sizes)
        return self._decode_volume(tokens, grid, volumes.shape[-self.spatial_rank:], volumes)

    def _terms(self, scores: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Scores and labels -> the unnormalised sums every reported number is a ratio of.

        Sums rather than means because that is what composes: a volume decoded in slabs reports
        exactly what it would decoded whole, however the slabs are sized. In order: per window,
        `(B,)`, the summed cross-entropy and its normaliser (the window's supervised voxels, or
        their total class weight when `class_weights` is set -- `F.cross_entropy`'s own 'mean');
        then over the batch, the correctly classified and the supervised voxels, and per class the
        intersection, the predicted and the labelled count -- over the voxels with a single class:
        a `label_sets` voxel is supervised, and correct when its prediction is in its set, but
        counts towards no class. With `dice_weight > 0`, three more per class from 1 on, with
        gradients: the softmax mass on the class's voxels, its whole softmax mass, and its voxel
        count.
        """
        # `register_buffer` widens the attribute's static type to Tensor | Module; it is a
        # tensor or None by construction here.
        weights: torch.Tensor | None = self.class_weights  # type: ignore[assignment]
        accepts: torch.Tensor | None = self.accepts  # type: ignore[assignment]
        valid = labels != self.ignore_index
        accept: torch.Tensor | None = None
        if accepts is None:
            single = valid
            targets = labels[single]
            per_voxel = F.cross_entropy(
                scores, labels, weight=weights, ignore_index=self.ignore_index, reduction="none"
            )
            loss_sum = per_voxel.flatten(1).sum(dim=1)
            counted = valid if weights is None else weights[torch.where(valid, labels, 0)] * valid
            normaliser = counted.flatten(1).sum(dim=1).to(loss_sum.dtype)
        else:
            set_ids: torch.Tensor = self.label_set_ids  # type: ignore[assignment]
            single = valid & ~torch.isin(labels, set_ids)
            targets = labels[single]
            # (B, C, *spatial): the classes each voxel's label allows.
            accept = accepts[torch.where(valid, labels, 0)].movedim(-1, 1)
            # Cross-entropy with the target's logit replaced by a logsumexp over the allowed ones:
            # minus the log of the probability on the set, and exactly cross-entropy for one class.
            z = scores.to(torch.promote_types(scores.dtype, torch.float32))
            allowed = z.masked_fill(~accept, float("-inf")).logsumexp(dim=1)
            per_voxel = (z.logsumexp(dim=1) - allowed).masked_fill(~valid, 0.0)
            loss_sum = per_voxel.flatten(1).sum(dim=1)
            normaliser = valid.flatten(1).sum(dim=1).to(loss_sum.dtype)
        with torch.no_grad():
            argmax = scores.argmax(dim=1)
            predicted = argmax[single]
            hit = predicted == targets
            # A set voxel is right when the class predicted is one its label allows.
            correct = hit.sum() if accept is None else (
                accept.gather(1, argmax.unsqueeze(1)).squeeze(1) & valid
            ).sum()
            intersection = torch.bincount(targets[hit], minlength=self.num_classes)
            predicted_count = torch.bincount(predicted, minlength=self.num_classes)
            labelled_count = torch.bincount(targets, minlength=self.num_classes)
        dice: tuple[torch.Tensor, ...] = ()
        if self.dice_weight > 0:
            # At least float32 whatever the autocast: these are sums over millions of voxels.
            probs = scores.to(torch.promote_types(scores.dtype, torch.float32)).softmax(dim=1)
            probs = probs[:, 1:]
            classes = torch.arange(1, self.num_classes, device=labels.device)
            member = labels.unsqueeze(1) == classes.view(1, -1, *([1] * (labels.dim() - 1)))
            if accept is not None:
                # A set voxel is no class's member, even where its id is also an output class.
                member = member & single.unsqueeze(1)
            dims = (0, *range(2, probs.dim()))
            dice = (
                (probs * member).sum(dim=dims),
                (probs * single.unsqueeze(1)).sum(dim=dims),
                member.sum(dim=dims).to(probs.dtype),
            )
        return (
            loss_sum, normaliser, correct, valid.sum(),
            intersection, predicted_count, labelled_count, *dice,
        )

    def _slab_terms(
        self,
        tokens: torch.Tensor | list[torch.Tensor],
        grid: tuple[int, ...],
        labels: torch.Tensor,
        span: tuple[int, int],
        volumes: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """One slab's `_terms`: scores of voxels `span` of the first axis, against their labels."""
        scores = self._decode(tokens, grid, labels.shape[1:], volumes, span=span)
        return self._terms(scores, labels[:, span[0] : span[1]])

    def _step(self, batch: Any) -> dict[str, torch.Tensor]:
        if self.label_key not in batch:
            raise KeyError(
                f"batch has no {self.label_key!r} key, so there is nothing to supervise against; "
                f"got keys {sorted(batch)}"
            )
        volumes = self.encoder.prepare_input(batch[self.input_key], self.input_axes)
        labels = self._prepare_labels(batch[self.label_key])
        # The spatial axes are the last ones under both encoder layouts, (B, C, *spatial) and a
        # multi-scale (B, L, C, *spatial), so they are taken from the end.
        size = volumes.shape[-self.spatial_rank:]
        if labels.shape[0] != volumes.shape[0] or labels.shape[1:] != size:
            raise ValueError(
                f"label crop {tuple(labels.shape)} does not match the image crop "
                f"{tuple(volumes.shape)} it must be co-registered with"
            )

        tokens, grid = self._encode(
            volumes, batch_voxel_sizes(self.encoder, batch, self.pixel_size_key)
        )
        if self.decode_chunks == 1:
            if self.checkpoint_decoder:
                scores = checkpoint(self._decode, tokens, grid, size, volumes, use_reentrant=False)
            else:
                scores = self._decode(tokens, grid, size, volumes)
            totals = self._terms(scores, labels)
        else:
            # Decode and score one slab at a time, each inside its own checkpoint, so only one
            # slab's voxel-resolution activations are ever live -- which is what `decode_chunks`
            # is for, the head being proportional to voxels while the encoder is to tokens.
            patch = size[0] // grid[0]
            sums: tuple[torch.Tensor, ...] | None = None
            for lo, hi in self._chunk_spans(grid[0]):
                terms = checkpoint(
                    self._slab_terms, tokens, grid, labels, (lo * patch, hi * patch), volumes,
                    use_reentrant=False,
                )
                sums = terms if sums is None else tuple(
                    running + term for running, term in zip(sums, terms, strict=True)
                )
            assert sums is not None  # `_chunk_spans` never returns an empty list
            totals = sums
        return self._metrics(totals)

    def _metrics(self, totals: tuple[torch.Tensor, ...]) -> dict[str, torch.Tensor]:
        """`_terms`' sums over the whole volume -> the loss and the logged metrics.

        The metrics are ratios of counts summed over the global batch -- every slab and every rank,
        as the Dice term's sums are -- so they describe the whole batch however its windows are
        split across ranks. One rank's share alone can hold nothing to score: no supervised voxel,
        or no voxel of a single class. Each rank used to report its own ratios, and the cross-rank
        average in `reduce_metrics` then carried that one rank's NaN into the logged value.
        """
        loss_sum, normaliser, correct, supervised, intersection, predicted, labelled, *dice = totals
        # A window in which every voxel is ignored has nothing to learn from. Dividing its summed
        # cross-entropy -- zero, over no voxels -- by 1 rather than by its zero normaliser keeps its
        # loss at exactly 0 with a defined gradient, where a mean would be 0/0 and turn every
        # parameter it reaches into NaN. It still counts as a window in the batch's mean, so the
        # mean does not depend on which windows share a rank.
        per_window = loss_sum / torch.where(normaliser > 0, normaliser, torch.ones_like(normaliser))
        loss = per_window.mean()
        parts: dict[str, torch.Tensor] = {}
        if dice:
            overlap, mass, count = (_sum_over_ranks(term) for term in dice)
            dice_loss = (1 - (2 * overlap + DICE_SMOOTH) / (mass + count + DICE_SMOOTH)).mean()
            parts = {"cross_entropy": loss.detach(), "dice_loss": dice_loss.detach()}
            loss = loss + self.dice_weight * dice_loss
        with torch.no_grad():
            counts = _sum_over_ranks(
                torch.cat([torch.stack([correct, supervised]), intersection, predicted, labelled])
            )
            correct, supervised = counts[0], counts[1]
            intersection, predicted, labelled = counts[2:].view(3, self.num_classes)
            # NaN when nothing in the global batch is supervised: no voxel to have got right.
            accuracy = correct / supervised
            # Mean IoU over the classes *present in this batch*, which is the number that moves
            # when a rare organelle starts being predicted. Accuracy will not: background alone
            # can carry it past 0.9 while every organelle is missed. NaN when no class is present,
            # rather than a 0 that would drag the logged average down as if the model had failed.
            present = labelled > 0
            union = predicted + labelled - intersection
            mean_iou = (intersection / union.clamp_min(1))[present].mean()
        return {
            "loss": loss,
            "pixel_accuracy": accuracy,
            "mean_iou": mean_iou,
            "classes_present": present.sum().float(),
            **parts,
        }

    def training_step(self, batch: Any) -> dict[str, torch.Tensor]:
        return self._step(batch)

    def validation_step(self, batch: Any) -> dict[str, torch.Tensor]:
        return self._step(batch)
