"""Initialise a model from weights trained somewhere else.

Distinct from resuming: `engine.checkpoint.CheckpointManager` restores a run's own model *and*
optimizer *and* step so training continues exactly, and only from that run's directory. This
starts a *new* run from someone else's weights -- an earlier pretraining run here, or a released
checkpoint like DINOv3's -- taking the model and nothing else.

Two things this deliberately makes noisy rather than convenient:

  - **Nothing loaded is an error.** A mistyped path prefix that matches no parameter would leave
    the model at its random initialisation and train without complaint, and the loss curve of a
    from-scratch run looks entirely reasonable. That failure is silent and expensive, so it raises.
  - **Every decision is reported.** The summary names what was copied, what was reshaped to fit,
    what stayed at its initial value, and what the checkpoint offered that the model had no use
    for. A pretrained run whose encoder silently kept 3 of its 40 tensors is not worth debugging
    a week later.
"""

from __future__ import annotations

import itertools
import logging
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

logger = logging.getLogger(__name__)

# Wrappers a checkpoint's real state dict is commonly buried under.
_NESTING_KEYS = ("model", "state_dict", "teacher", "student")

# The per-channel (mean, std) each released DINOv3 backbone standardises its [0, 1] RGB input
# with, keyed by the pretraining dataset its filename names (upstream README, "Pretrained
# backbones": ImageNet's statistics for LVD-1689M, satellite ones for SAT-493M).
_RELEASE_STATISTICS = {
    "lvd1689m": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "sat493m": ((0.430, 0.411, 0.296), (0.213, 0.156, 0.143)),
}


@dataclass
class LoadReport:
    """What `load_pretrained` did with each tensor, for logging and for tests to assert on."""

    copied: list[str] = field(default_factory=list)
    inflated: list[str] = field(default_factory=list)
    # Kernels whose release's input standardisation was folded in before inflation, and the
    # dataset whose statistics were used.
    folded: list[str] = field(default_factory=list)
    folded_statistics: str = ""
    merged: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    kept_initial: list[str] = field(default_factory=list)
    unused: list[str] = field(default_factory=list)
    mismatched: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = field(default_factory=list)
    # Checkpoint keys `prefix` removed before any matching happened.
    #
    # These are invisible to every other category: the filter runs first, so a key it drops is
    # never a candidate to be copied and never counts as `unused` either. That is how an [init]
    # can look completely healthy -- "370 copied, 0 unused" -- while silently discarding a trained
    # head, which is exactly what happened to a pseudo-labelling arm meant to warm-start from the
    # model that produced its labels. Recorded so the count appears in the run's log.
    filtered_by_prefix: list[str] = field(default_factory=list)
    # Checkpoint keys that repeated a tensor the model shares between modules, beyond the one name
    # it is matched by (see `_fold_shared_copies`). Neither copied nor unused, so counted here.
    shared_copies: list[str] = field(default_factory=list)

    def summary(self) -> str:
        parts = [
            f"{len(self.copied)} copied",
            f"{len(self.inflated)} inflated 2D->3D",
            f"{len(self.merged)} LoRA adapters merged",
            f"{len(self.skipped)} skipped",
            f"{len(self.kept_initial)} kept at initial value",
            f"{len(self.unused)} unused from checkpoint",
        ]
        if self.mismatched:
            parts.append(f"{len(self.mismatched)} shape mismatches")
        # Appended only when it happened, so a load without a prefix reads exactly as before.
        if self.filtered_by_prefix:
            parts.append(f"{len(self.filtered_by_prefix)} filtered out by prefix")
        if self.shared_copies:
            parts.append(f"{len(self.shared_copies)} further copies of shared tensors")
        return ", ".join(parts)


def _unwrap(state: Any) -> dict[str, torch.Tensor]:
    """Dig the tensor mapping out of whatever the checkpoint file wrapped it in.

    A named wrapper wins over loose tensors alongside it. A run saved here holds
    `{"model": ..., "optim": ..., "train_state": {"step": tensor}}`, and taking whichever level
    happens to contain a tensor first would come back with the step counter and drop the weights.
    """
    if not isinstance(state, dict):
        raise ValueError(f"checkpoint is a {type(state).__name__}, not a state dict")

    for key in _NESTING_KEYS:
        inner = state.get(key)
        if isinstance(inner, dict) and any(isinstance(v, torch.Tensor) for v in inner.values()):
            return {k: v for k, v in inner.items() if isinstance(v, torch.Tensor)}

    tensors = {k: v for k, v in state.items() if isinstance(v, torch.Tensor)}
    if tensors:
        return tensors
    raise ValueError(
        "checkpoint contains no tensors at the top level or under any of "
        f"{list(_NESTING_KEYS)}; is this a state dict?"
    )


def read_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    """Load a state dict from a `.pth`/`.pt` file or a PyTorch Distributed Checkpoint directory.

    A run saved by this repo is a DCP *directory*, written sharded; a released checkpoint is a
    single file. Both arrive here as one flat name -> tensor mapping.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no checkpoint at {path}")

    if path.is_dir():
        # DCP stores one shard per rank, so it is converted through torch's own reader rather
        # than reassembled here.
        from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

        with tempfile.TemporaryDirectory() as scratch:
            flattened = Path(scratch) / "converted.pt"
            dcp_to_torch_save(str(path), str(flattened))
            return _unwrap(torch.load(flattened, map_location="cpu", weights_only=False))

    return _unwrap(torch.load(path, map_location="cpu", weights_only=False))


def resize_patch_kernel(kernel: torch.Tensor, ratio: int) -> torch.Tensor:
    """A patch kernel (E, C, kd, kh, kw) -> one for a patch `ratio` times smaller on every axis.

    FlexiViT's pseudo-inverse resize, specialised to an integer factor. The question it answers:
    the model will now see a patch of `k / ratio` voxels where the checkpoint saw `k`; treat the
    new patch as the old one viewed at `1 / ratio` the resolution, and ask for the kernel `w'`
    whose response to the downsampled patch best reproduces the old kernel's response to the
    full one, `<B x, w'> ~ <x, w>` over inputs `x`, with `B` the block-mean downsampler. The
    least-squares answer is `(B B^T)^-1 B w`; for block means `B B^T = I / ratio^3`, so `w'` is
    simply the SUM of `w` over each `ratio^3` block. Exact for any patch that is constant over
    those blocks, which is what a 2x-upsampled image is -- the same operation the 4 nm runs apply
    to the data, folded into the first layer instead.
    """
    if ratio < 1:
        raise ValueError(f"ratio must be a positive integer, got {ratio}")
    if ratio == 1:
        return kernel
    e, c, d, h, w = kernel.shape
    if d % ratio or h % ratio or w % ratio:
        raise ValueError(f"kernel {tuple(kernel.shape)} does not divide by {ratio}")
    return kernel.reshape(e, c, d // ratio, ratio, h // ratio, ratio, w // ratio, ratio).sum(
        dim=(3, 5, 7)
    )


def release_statistics(path: str | Path) -> tuple[str, tuple[float, ...], tuple[float, ...]]:
    """(dataset, mean, std) of the released DINOv3 checkpoint at `path`, read off its filename.

    A release file names its pretraining dataset (`dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`),
    and the dataset decides the input standardisation; nothing inside the file records it.
    """
    name = Path(path).name.lower()
    found = [dataset for dataset in _RELEASE_STATISTICS if dataset in name]
    if len(found) != 1:
        raise ValueError(
            f"{path} carries an RGB patch kernel, and inflating it into a grey model reproduces "
            "the 2D model only once the input standardisation that model was trained with is "
            "folded in. That is known for the released DINOv3 files, whose names say which "
            f"dataset they were pretrained on ({sorted(_RELEASE_STATISTICS)}); this name says "
            f"{'none' if not found else 'several'}. Load the release file under its own name."
        )
    mean, std = _RELEASE_STATISTICS[found[0]]
    return found[0], mean, std


def fold_input_standardisation(
    weight: torch.Tensor, bias: torch.Tensor, mean: Sequence[float], std: Sequence[float]
) -> tuple[torch.Tensor, torch.Tensor]:
    """A patch kernel and bias that take raw [0, 1] input -> ones that take it standardised.

    The released 2D model computes `sum_c w_c * (x_c - m_c) / s_c + b`. Nothing in the data
    pipeline standardises with a release's statistics -- miao's `normalize` stops at [0, 1] -- so
    they are moved into the layer instead: `w_c / s_c` per channel, and the constant
    `-sum_c (m_c / s_c) * sum_hw w_c` into the bias. The patch embedding is a stride-equals-kernel
    convolution with no padding, so that constant is the same for every patch and the fold is
    exact.
    """
    shape = (1, -1, 1, 1)
    mean_t = torch.tensor(mean, dtype=torch.float64).view(shape)
    std_t = torch.tensor(std, dtype=torch.float64).view(shape)
    folded = weight.double() / std_t
    shifted = bias.double() - (folded * mean_t).sum(dim=(1, 2, 3))
    return folded.to(weight.dtype), shifted.to(bias.dtype)


def inflate_2d_to_3d(weight: torch.Tensor, target: torch.Size, spatial_axes: str) -> torch.Tensor:
    """A 2D patch-embedding kernel (E, C, kh, kw) -> a 3D one (E, C', *k), spatial dims ordered as
    `spatial_axes` names them (DinoVisionTransformer3D: "xyz").

    The axes are bound by name: the 2D kernel's rows go on y and its columns on x, so a z-section
    is the 2D image I[y, x] -- the binding superposition RoPE makes -- and depth is z. It used to
    follow position, which under "xyz" spread the kernel along x and laid it on y-z planes.

    Two independent adjustments:

    *Channels.* A checkpoint trained on RGB has three input channels where volumetric microscopy
    has one. A grey image is an RGB image whose channels are equal, so the 2D model's response to
    it is the per-channel responses SUMMED, and the kernel is summed to match. That holds only
    for a kernel that takes its input unstandardised: a released kernel expects the release's
    standardisation, which `load_pretrained` folds in first (`fold_input_standardisation`).

    *Depth.* The kernel is repeated along the new axis and divided by its length, so a volume that
    is constant in z reproduces the 2D model's output on that slice exactly. Dividing matters: a
    plain repeat would multiply every activation by the patch depth and push the first layer far
    outside the range the rest of the pretrained stack expects.

    A third, only when the model's patch is SMALLER than the checkpoint's by an integer factor
    (a 16-pixel release into a patch-8 model): the inflated cube is pseudo-inverse resized with
    `resize_patch_kernel`, so the patch-8 model starts as the 2D model would respond to the same
    tissue seen at half resolution. A larger patch, or a non-integer factor, is refused.
    """
    if weight.ndim != 4 or len(target) != 5:
        raise ValueError(
            f"inflation goes from a 4D conv kernel to a 5D one, got {tuple(weight.shape)} -> "
            f"{tuple(target)}"
        )
    out_channels, in_channels, height, width = weight.shape
    target_out, target_in, *spatial = target
    if sorted(spatial_axes) != ["x", "y", "z"]:
        raise ValueError(f"spatial_axes must order x, y and z, got {spatial_axes!r}")
    extent = dict(zip(spatial_axes, spatial, strict=True))
    depth, target_height, target_width = extent["z"], extent["y"], extent["x"]

    if out_channels != target_out:
        raise ValueError(
            f"cannot inflate a {tuple(weight.shape)} kernel into {tuple(target)}: the output "
            "channels must match."
        )
    if (height, width) != (target_height, target_width):
        divisible = (
            height % target_height == 0 and width % target_width == 0
            and height // target_height == width // target_width
            and height >= target_height
        )
        if not divisible:
            raise ValueError(
                f"cannot inflate a {tuple(weight.shape)} kernel into {tuple(target)}: the in-plane "
                "kernel must match, or be a whole multiple of the target's (a smaller patch, "
                "resized by block sums). Configure the model with the checkpoint's patch size, or "
                "resize the kernel yourself first."
            )
    ratio = height // target_height

    if in_channels != target_in:
        if target_in == 1:
            weight = weight.sum(dim=1, keepdim=True)
        elif in_channels == 1:
            weight = weight.expand(-1, target_in, -1, -1) / target_in
        else:
            raise ValueError(
                f"cannot map {in_channels} checkpoint input channels onto {target_in}; only "
                "summing to 1 channel or spreading 1 channel over several is defined"
            )

    # (E, C, kh, kw) -> (E, C, z, y, x), each z-slice carrying 1/kd of the original kernel, then
    # into the target's own order. The cube is built at the checkpoint's kernel size
    # (depth * ratio) and only then resized, so the depth normalisation and the resize compose as
    # two independent, exact steps.
    cube = weight.unsqueeze(2).expand(-1, -1, depth * ratio, -1, -1) / (depth * ratio)
    cube = resize_patch_kernel(cube, ratio)
    return cube.permute(0, 1, *(2 + "zyx".index(axis) for axis in spatial_axes)).contiguous()


def merge_lora_tensors(
    checkpoint: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Fold every LoRA adapter in a state dict into the weight it adapts. Returns (state, merged).

    An adapted layer stores `<layer>.weight` alongside `<layer>.lora_a`, `<layer>.lora_b` and
    `<layer>.lora_scaling`; the layer it is equivalent to stores `weight + scaling * B @ A` and
    nothing else. This performs that substitution on the *checkpoint*, before any of it reaches a
    model, which is what makes an adapted run's output loadable by a config that knows nothing about
    LoRA -- and, when the destination model is itself adapted, what re-bases the adaptation into the
    frozen prior so the new adapter starts from zero again.

    The scaling is read from the checkpoint rather than from the loading run's `[lora].alpha`,
    because those are not the same number: `alpha` may have changed since the adapter was trained,
    and using the current one would rescale a delta by the ratio with nothing to indicate it. That
    is the whole reason `LoRAMixin` registers it as a persistent buffer.
    """
    merged: dict[str, torch.Tensor] = dict(checkpoint)
    folded = []
    for key in sorted(checkpoint):
        if not key.endswith(".lora_a"):
            continue
        layer = key[: -len(".lora_a")]
        names = (f"{layer}.lora_a", f"{layer}.lora_b", f"{layer}.lora_scaling", f"{layer}.weight")
        missing = [name for name in names if name not in merged]
        if missing:
            # An adapter is three tensors plus the weight they modify; any subset is a checkpoint
            # that was assembled by hand or truncated, and folding what is left would produce a
            # weight that is neither the base nor the adapted one.
            raise ValueError(
                f"cannot merge the LoRA adapter at {layer!r}: the checkpoint is missing {missing}. "
                "A complete adapter is lora_a, lora_b, lora_scaling and the weight they adapt."
            )
        lora_a = merged.pop(f"{layer}.lora_a")
        lora_b = merged.pop(f"{layer}.lora_b")
        lora_scaling = merged.pop(f"{layer}.lora_scaling")
        base = merged[f"{layer}.weight"]
        merged[f"{layer}.weight"] = base + (
            lora_scaling.to(base.dtype) * (lora_b.to(base.dtype) @ lora_a.to(base.dtype))
        )
        folded.append(layer)
    return merged, folded


def _fold_shared_copies(
    checkpoint: dict[str, torch.Tensor], model: nn.Module, path: str | Path
) -> list[str]:
    """Reduce, in place, the copies of a tensor `model` shares to the one name it is matched by.

    A module handed to several parents is listed once by `named_parameters` and under every parent
    by `state_dict`: muvit2 gives one rotary embedding to all its blocks, so a checkpoint written
    from it repeats the frequencies under each block. Matched name by name, all but one copy would
    be left without a home. They are one tensor, so the copies must agree. Returns the names
    removed.
    """
    matched_by: dict[int, str] = {}
    removed: list[str] = []
    members = itertools.chain(
        model.named_parameters(remove_duplicate=False), model.named_buffers(remove_duplicate=False)
    )
    for name, tensor in members:
        first = matched_by.setdefault(id(tensor), name)
        if first == name or name not in checkpoint:
            continue
        copy = checkpoint.pop(name)
        if not torch.equal(checkpoint.setdefault(first, copy), copy):
            raise ValueError(
                f"{path} holds different values under {first!r} and {name!r}, which this model "
                "shares as one tensor. The model that was trained kept them apart, so it is "
                "configured differently from this one."
            )
        removed.append(name)
    return removed


def load_pretrained(
    model: nn.Module,
    path: str | Path,
    *,
    prefix: str = "",
    inflate: bool = False,
    skip: Sequence[str] = (),
    strict: bool = True,
    allow_unused: bool = False,
    merge_lora: bool = False,
) -> LoadReport:
    """Copy what fits from the checkpoint at `path` into `model`, in place.

    `prefix` is stripped from the checkpoint's keys before matching, which is how an encoder is
    lifted out of a checkpoint that stored a whole algorithm: a masked-autoencoding run saves its
    encoder under `model.` alongside its decoder, and `prefix="model."` takes the former and
    ignores the latter.

    `inflate` allows a 2D patch embedding to be reshaped into a 3D one, after folding a released
    RGB kernel's input standardisation into it (see `fold_input_standardisation`). Nothing else is
    reshaped, so a transformer block whose width disagrees is reported rather than quietly
    truncated.

    `allow_unused` permits the checkpoint to carry tensors this model has no home for. Left off,
    that is an error, because the usual cause is an architecture that disagrees: a released DINOv3
    ViT has LayerScale and a masked key bias, and a model configured without them loads perfectly,
    reports nothing wrong, and computes a different function from the one that was trained. Turn
    it on when the checkpoint genuinely holds more than you want -- a full algorithm when you only
    need its encoder.

    `skip` names key prefixes the model should keep its own values for. The case this exists for
    is a buffer the model *derives* rather than learns: DINOv3's `rope_embed.periods` is computed
    from `base` in `init_weights`, and its length depends on how many axes the rotary embedding
    splits across -- 2D and 3D disagree. Transferring it would be meaningless and not transferring
    it costs nothing, so it is skipped rather than treated as a mismatch. A prefix that also
    catches a *learned* parameter the checkpoint holds at the model's own shape is refused, since
    it would discard trained weights rather than sidestep a mismatch: `rope_embed.` at a 3D->3D
    load under superposition RoPE caught the learned depth gate `rope_embed.depth_scale` and reset
    it to zero.

    A tensor the model shares between modules is one destination, whichever of its names the
    checkpoint lists it under; several copies must agree (see `_fold_shared_copies`).
    """
    if isinstance(skip, str):
        # Matched one character at a time, a string would skip nearly everything.
        raise ValueError(f"skip must be a sequence of key prefixes, e.g. [{skip!r}], not a string")
    checkpoint = read_state_dict(path)
    filtered_by_prefix: list[str] = []
    if prefix:
        filtered_by_prefix = sorted(key for key in checkpoint if not key.startswith(prefix))
        checkpoint = {
            key[len(prefix) :]: value for key, value in checkpoint.items() if key.startswith(prefix)
        }
    # After the prefix strip, so the adapter keys are named as the model names them, and before
    # matching, so the folded weights are what gets copied and the adapter tensors never appear as
    # `unused`.
    merged_layers: list[str] = []
    if merge_lora:
        checkpoint, merged_layers = merge_lora_tensors(checkpoint)
        if not merged_layers:
            raise ValueError(
                f"merge_lora is set but {path} holds no LoRA adapter, so nothing would be merged "
                "and the option is silently doing nothing. Drop it, or point at a checkpoint from "
                "a run whose config had a [lora] section."
            )

    shared_copies = _fold_shared_copies(checkpoint, model, path)

    # Parameters and buffers together: a model's rotary period tables and masked-bias masks are
    # buffers, and a checkpoint carries them alongside the weights.
    destinations: dict[str, torch.Tensor] = dict(model.named_parameters())
    destinations.update(model.named_buffers())

    report = LoadReport(
        merged=merged_layers, filtered_by_prefix=filtered_by_prefix, shared_copies=shared_copies
    )
    if inflate:
        _fold_release_standardisation(checkpoint, destinations, path, skip, report)
    discarded: list[str] = []
    with torch.no_grad():
        for name, destination in destinations.items():
            source = checkpoint.pop(name, None)
            if any(name.startswith(ignored) for ignored in skip):
                if (
                    isinstance(destination, nn.Parameter)
                    and source is not None
                    and source.shape == destination.shape
                ):
                    discarded.append(name)
                report.skipped.append(name)
                continue
            if source is None:
                report.kept_initial.append(name)
                continue
            if source.shape == destination.shape:
                destination.copy_(source)
                report.copied.append(name)
            elif inflate and source.ndim == 4 and destination.ndim == 5:
                destination.copy_(
                    inflate_2d_to_3d(source, destination.shape, _spatial_axes_of(model, name))
                    .to(destination.dtype)
                )
                report.inflated.append(name)
            else:
                report.mismatched.append(
                    (name, tuple(source.shape), tuple(destination.shape))
                )
    report.unused = sorted(
        key for key in checkpoint if not any(key.startswith(ignored) for ignored in skip)
    )

    if discarded:
        raise ValueError(
            f"skip = {list(skip)} catches {discarded}, learned parameter(s) {path} holds at this "
            "model's own shape, so it would throw trained weights away rather than sidestep a "
            "mismatch. Skip only what the model derives -- for DINOv3's rotary embedding the "
            'buffers, ["rope_embed.periods", "rope_embed.depth_periods"] -- or nothing: at a '
            "3D->3D load every rope tensor already fits, and `rope_embed.depth_scale` is "
            "superposition RoPE's learned depth gate."
        )
    logger.info("loaded pretrained weights from %s: %s", path, report.summary())
    if report.inflated:
        logger.info("inflated 2D->3D: %s", ", ".join(report.inflated))
    if report.kept_initial:
        logger.info("kept at initial value: %s", ", ".join(report.kept_initial))

    # `strict` relaxes the shape and leftover checks only. A load that matched nothing still
    # raises -- it would train from scratch under an [init] path -- and every load is summarised:
    # returning early used to skip both, so a wrong prefix under strict = false loaded zero
    # tensors without printing a line.
    if strict and report.mismatched:
        details = "\n".join(
            f"  {name}: checkpoint {source} vs model {destination}"
            for name, source, destination in report.mismatched
        )
        raise ValueError(
            f"{len(report.mismatched)} tensor(s) in {path} do not fit this model:\n{details}\n"
            f"{_mismatch_hint(report)}"
        )
    # Checked before the leftovers: if *nothing* matched, every checkpoint key is unused, and
    # "36 tensors have no home" would bury the real problem, which is that none of them do.
    if not report.copied and not report.inflated:
        raise ValueError(
            f"nothing in {path} matched this model's parameters, so it would have trained from "
            f"scratch. The checkpoint offers keys like {sorted(checkpoint)[:5]}; the model wants "
            f"{sorted(destinations)[:5]}. Set `prefix` if the checkpoint stores the encoder under "
            "one."
        )
    if strict and report.unused and not allow_unused:
        raise ValueError(
            f"{len(report.unused)} tensor(s) in {path} have no home in this model, so it is "
            f"configured differently from the one that was trained: {report.unused[:6]}"
            f"{' ...' if len(report.unused) > 6 else ''}\n{_unused_hint(report)}"
        )
    _log_load(model, path, report)
    return report


def _spatial_axes_of(model: nn.Module, name: str) -> str:
    """The spatial axis order declared by the nearest module enclosing tensor `name`.

    Inflation needs it to know which kernel dim is depth. DinoVisionTransformer3D declares it, and
    a load into an algorithm reaches the encoder by a longer name (`model.patch_embed...`).
    """
    path = name
    while path:
        path = path.rpartition(".")[0]
        axes = getattr(model.get_submodule(path), "spatial_axes", None)
        if isinstance(axes, str):
            return axes
    raise ValueError(
        f"cannot inflate {name} into {type(model).__name__}: no module holding it declares "
        "`spatial_axes`, so which kernel dimension is depth (z) is unknown"
    )


def _fold_release_standardisation(
    checkpoint: dict[str, torch.Tensor],
    destinations: dict[str, torch.Tensor],
    path: str | Path,
    skip: Sequence[str],
    report: LoadReport,
) -> None:
    """Fold the release's input standardisation into every RGB kernel about to be inflated.

    In place on `checkpoint`, before anything is matched, so a kernel and its bias change together
    whichever order the model lists them in.
    """
    for name, destination in destinations.items():
        source = checkpoint.get(name)
        if (
            source is None
            or source.ndim != 4
            or destination.ndim != 5
            or source.shape[1] != 3
            or any(name.startswith(ignored) for ignored in skip)
        ):
            continue
        dataset, mean, std = release_statistics(path)
        bias = name.removesuffix("weight") + "bias"
        checkpoint[name], checkpoint[bias] = fold_input_standardisation(
            source, checkpoint[bias], mean, std
        )
        report.folded.append(name)
        report.folded_statistics = dataset
    if report.folded:
        logger.info(
            "folded the %s input standardisation into: %s",
            report.folded_statistics, ", ".join(report.folded),
        )


def _log_load(model: nn.Module, path: Path, report: LoadReport) -> None:
    """Put what `[init]` actually did into the run's log, on the primary rank.

    A successful load used to say nothing at all, which made the one failure mode that raises no
    error impossible to notice after the fact: a `prefix` narrow enough to drop tensors you meant
    to keep. Nothing is wrong from `load_pretrained`'s point of view -- every key it was shown
    found a home -- so it returns quietly and the run trains on a partly-initialised model.

    The categories that mean "something did not arrive" are therefore named with examples, not
    just counted. `filtered_by_prefix` is the one worth reading first: a nonzero count next to a
    `prefix` is either deliberate (lifting an encoder out of an algorithm checkpoint) or the bug.
    """
    if dist.is_initialized() and dist.get_rank() != 0:
        return

    def examples(names: list[str], limit: int = 4) -> str:
        return ", ".join(names[:limit]) + (" ..." if len(names) > limit else "")

    print(f"[init] {type(model).__name__} <- {path}", flush=True)
    print(f"[init]   {report.summary()}", flush=True)
    if report.folded:
        print(
            f"[init]   {report.folded_statistics} input standardisation folded into: "
            f"{examples(report.folded)}",
            flush=True,
        )
    for label, names in (
        ("filtered out by prefix", report.filtered_by_prefix),
        ("skipped", report.skipped),
        ("kept at initial value", report.kept_initial),
        ("mismatched, kept at initial value", [name for name, _, _ in report.mismatched]),
        ("unused from checkpoint", report.unused),
    ):
        if names:
            print(f"[init]   {len(names)} {label}: {examples(names)}", flush=True)


def _unused_hint(report: LoadReport) -> str:
    """Name the setting that would consume the leftovers, when it is one we recognise."""
    missing = []
    if any("ls1.gamma" in key or "ls2.gamma" in key for key in report.unused):
        missing.append("layerscale_init (the released DINOv3 ViTs use 1.0e-05)")
    if any("bias_mask" in key for key in report.unused):
        missing.append("mask_k_bias = true")
    if any("storage_tokens" in key for key in report.unused):
        missing.append("n_storage_tokens (the released DINOv3 ViTs use 4)")
    if missing:
        return "The model appears to be missing: " + "; ".join(missing) + "."
    return (
        "Set allow_unused = true if the checkpoint is expected to hold more than this model "
        "needs, or `prefix` to select the part you want."
    )


def _mismatch_hint(report: LoadReport) -> str:
    """Turn the most common mismatch into the sentence that actually fixes it."""
    for name, _, _ in report.mismatched:
        if "rope_embed" in name:
            return (
                "rope_embed buffers are derived from `base` in the model's own init_weights, not "
                "learned, and 2D and 3D split their channels differently -- so their lengths "
                'disagree and there is nothing to transfer. Add skip = ["rope_embed."] to the '
                "[init] section; the model will keep its own, which loses nothing."
            )
        if name.startswith("patch_embed."):
            return (
                "The patch embedding does not fit. Set inflate_2d_to_3d = true to lift a 2D "
                "kernel into 3D, and configure the model with the checkpoint's patch size -- the "
                "in-plane kernel has to match already."
            )
    return (
        "Check that the model's embed_dim, depth, num_heads and patch_size match the checkpoint's."
    )
