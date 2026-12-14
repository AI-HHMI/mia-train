"""One volume's aligned tile lattice, and the miao reads that fill it.

**Volumes are read through miao**, which owns this format: `miao.store.open_store` for the arrays,
and `VolumeDataset`'s resolved geometry for the read shapes, per-level voxel sizes and the permuted
bounding box. Reading them here instead would be a second implementation of the transform chain
that produced the training data, and it would drift. It is also the only thing that works on
every store in the corpus:
`em-drosophila-flyem-hemibrain` carries an illegal top-level `_source` key in its group metadata,
which zarr-python refuses outright and tensorstore ignores.

**Why this does its own tiling rather than using miao's `sampling = "sequential"`.** That grid
samples a volume; it does not tile it for reconstruction. Measured on `kasthuri15_ac4`: its patch
origins sit on the *native* 6 nm lattice (x steps alternate 1008 and 1026 nm) and each patch spans
2052 nm resampled to 256 voxels, i.e. 8.016 nm per voxel rather than 8.000. Successive patches are
independent resamplings of incommensurate physical boxes, so stitching them needs a second
resampling -- and an affinity cannot survive one: channel 0 asserts "the voxel one step along x is
mine", a statement about one specific voxel spacing.

So the lattice is built the other way round. Per axis, miao's own native read shape `R` is rounded
up to even; tiles start at native multiples of `R'/2` and therefore land at output multiples of
`patch/2`. Every tile is the same resampling operation, the output lattice is exactly uniform, and
one output voxel measures `R' * native / patch`.

By default the scored region is the largest lattice-aligned sub-box of `bounding_box`, centred in
it: shrinking rather than padding, so nothing is predicted from data invented to fill a tile, and
the covered fraction is recorded as `box_coverage`.

**With `cover_box`, the lattice covers the box exactly on every axis the model sees at the store's
own resolution** (`R' == patch`): one last tile is added flush with the box's far face. Its origin
is still a whole voxel, so it sits on the same lattice as the others, and the blend absorbs its
larger overlap; every voxel is predicted from real data, and every patch size covers the same
region. It is opt-in so that tables already scored on the centred sub-box can take new rows on
that same region (mia-evals refuses a table whose rows score different regions). On a resampled
axis a flush tile would land between output voxels (a 7.5 nm axis read for an 8 nm model: native
origin 1838 maps to output 1717.3), so that axis keeps the centred sub-box either way.

**The lattice lives in the voxels of the pyramid level miao reads**, `image_level`: level 0 unless
a coarser rung serves the target resolution better (a 4 nm store asked for 8 nm reads its level 1).
The bounding box is stated in level-0 voxels, by the data config and by miao alike, so it is
converted through that level's own origin -- most of the corpus's pyramids give each level its own
translation -- to the level's voxels lying wholly inside it; tiles, `native_box()` and the artifact
geometry are then all in those voxels, and level 0 is the identity.

**The ground truth is read here too**, on the same lattice. Putting a labelling on this grid needs
the volume's storage axis order, its image level, its *label* level -- which is not the same rung
(zebrafish labels are 16x16x30 nm against an 8x8x7.5 nm image) -- and the label's own channel axis
where it has one. That is the same transform chain the prediction went through, and duplicating it
in the scorer would be a second chance to get it wrong in a way no test compares. Each output voxel
takes the label stored under its center, found through both levels' voxel sizes and origins.

Every geometric value taken from miao is in **storage** axis order (`img_spatial_axes`), not the
config's `output_axes`: miao permutes the config's xyz box into the store's zyx where they differ,
and mixing the two transposes a volume. The model is the exception: it was trained on samples in
its run's `output_axes` order, so each tile is transposed into that order on the way in and back on
the way out (`AxisOrder`).

`tests/unit/test_predict.py` holds the parity test that reads a box both ways -- through miao's own
sampler and through `VolumeGrid` -- and requires the two to agree to the bit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def aligned_tiling(
    extent: int, read: int, patch: int, steps_per_patch: int = 2, cover: bool = False
) -> tuple[list[int], list[int], int]:
    """Native tile origins, output tile origins, and the output extent, all on one lattice.

    The window advances by `patch / steps_per_patch` output voxels: 2 (the default) is the
    half-window overlap every scored run used, 4 a quarter-window step. `read` and `patch` must
    both divide by `steps_per_patch` so a native stride of `read / steps` maps to an output stride
    of exactly `patch / steps` -- one lattice, no drift between tiles.

    The covered native extent is `read + (n - 1) * read / steps`, at most `extent`: the tail that
    does not complete a stride is dropped rather than padded, so no voxel is predicted from data
    invented to fill a tile. With `cover`, at the store's own resolution (`read == patch`), the
    tiles cover `extent` exactly instead: when the strides stop short, one last tile is placed flush
    with the far face, at `extent - read`. On a resampled axis that origin would land between output
    voxels, so `cover` changes nothing there.
    """
    if steps_per_patch < 1:
        raise ValueError(f"steps_per_patch must be at least 1, got {steps_per_patch}")
    if read % steps_per_patch:
        raise ValueError(
            f"read shape must divide by {steps_per_patch} to step by read / {steps_per_patch}, "
            f"got {read}"
        )
    if patch % steps_per_patch:
        raise ValueError(
            f"patch size must divide by {steps_per_patch} to step by patch / {steps_per_patch}, "
            f"got {patch}"
        )
    if extent < read:
        raise ValueError(
            f"the region spans {extent} native voxels but one patch needs {read}: the bounding box "
            "is smaller than a patch at this resolution. Predict at a finer target resolution, or "
            "with a model trained at a smaller patch."
        )
    stride = read // steps_per_patch
    count = (extent - read) // stride + 1
    native = [k * stride for k in range(count)]
    output = [k * (patch // steps_per_patch) for k in range(count)]
    if cover and read == patch and native[-1] + read < extent:
        native.append(extent - read)
        output.append(extent - patch)
    return native, output, output[-1] + patch


def resample_image(block: np.ndarray, target: tuple[int, ...]) -> np.ndarray:
    """Trilinear to `target`, on raw values.

    miao normalises *after* resampling, so this must too, or the two disagree at the edges.
    """
    if tuple(block.shape) == target:
        return block.astype(np.float32)
    tensor = torch.from_numpy(np.ascontiguousarray(block)).float()[None, None]
    return (
        F.interpolate(tensor, size=target, mode="trilinear", align_corners=False)
        .squeeze(0).squeeze(0).numpy()
    )


def normalize(
    block: np.ndarray, dtype: np.dtype, low: float | None, high: float | None, clip: bool = True
) -> np.ndarray:
    """miao's `_normalize_image_tensor`: a window if one is given, else divide by the dtype max.

    `clip` is the volume's `normalize_clip`: off, the window is a plain linear map, and values past
    it fall outside [0, 1].
    """
    out = block.astype(np.float32)
    if low is not None and high is not None:
        if clip:
            out = np.clip(out, low, high)
        return (out - float(low)) / (float(high) - float(low))
    if np.issubdtype(dtype, np.integer):
        return out / float(np.iinfo(dtype).max)
    return out


def patch_normalize(tile: np.ndarray) -> np.ndarray:
    """miao's `_patch_normalize_image_tensor` for a single-level tile: zero mean, unit std.

    Through torch, as miao computes it -- its unbiased std, floored at 1e-8 -- so that a tile and
    miao's training sample agree to the bit.
    """
    values = torch.from_numpy(np.ascontiguousarray(tile, dtype=np.float32))
    std = values.std().clamp_min(1e-8)
    return ((values - values.mean()) / std).numpy()


def storage_axes_of(config: Any, volume_name: str) -> str:
    """The spatial axis order this volume is *stored* in, which is not the config's output order.

    Needed before a `VolumeGrid` exists, because the grid's patch size has to be expressed in this
    order and the grid takes the patch as an argument.
    """
    from miao.dataset import VolumeDataset

    single = config.model_copy(
        update={"volumes": [v for v in config.volumes if v.name == volume_name]}
    )
    if not single.volumes:
        raise SystemExit(
            f"no volume named {volume_name!r}; the config holds "
            f"{[v.name for v in config.volumes]}"
        )
    return str(VolumeDataset(single)._volumes[0].img_spatial_axes)


class AxisOrder:
    """A model's input axis order against a store's, and the transposes between them.

    miao hands every training sample over in the run's `output_axes` order, permuting each store's
    own axes by name, while `VolumeGrid` reads tiles in the store's order. So a tile must reach the
    model transposed into the order it was trained on, and what comes back must be transposed into
    the store's -- where boxes, masks, ground truth and the artifact all live. Without this a store
    laid out differently from the training data (LSD's z, y, x hemibrain regions, under a model
    trained on lmd's x, y, z crops) reaches the model with two axes exchanged: an input it never
    saw in training -- with `rotate = "inplane"` the sectioning axis never moves -- and output
    that still looks plausible.

    Axes are matched by name. When the two orders agree every method returns its input untouched,
    so a store laid out like the training data predicts exactly as it did before.
    """

    def __init__(self, storage: str, model: str) -> None:
        if sorted(storage) != sorted(model):
            raise SystemExit(
                f"the store's axes {storage!r} and the model's {model!r} are not the same axes"
            )
        self.storage, self.model = storage, model
        self.identity = storage == model
        self._to_model = [storage.index(axis) for axis in model]
        self._to_storage = [model.index(axis) for axis in storage]

    @classmethod
    def of(cls, grid: Any, algorithm: Any) -> AxisOrder:
        """The order between `grid`'s store and the axes `algorithm` was trained on."""
        axes = getattr(algorithm, "input_axes", None)
        if axes is None:
            raise SystemExit(
                f"{type(algorithm).__name__} declares no input_axes, so the axis order it was "
                "trained on -- and so how to hand it a tile -- is unknown"
            )
        return cls(str(grid.axes), "".join(axis for axis in axes if axis in "xyz"))

    def _apply(self, array: Any, order: list[int], leading: int) -> Any:
        if self.identity:
            return array
        full = [*range(leading), *(leading + axis for axis in order)]
        if isinstance(array, torch.Tensor):
            return array.permute(*full)
        return np.transpose(array, full)

    def to_model(self, array: Any, leading: int = 0) -> Any:
        """Store-order spatial axes (after `leading` others) -> the model's order."""
        return self._apply(array, self._to_model, leading)

    def to_storage(self, array: Any, leading: int = 0) -> Any:
        """Model-order spatial axes (after `leading` others) -> the store's order."""
        return self._apply(array, self._to_storage, leading)

    def values_to_model(self, values: Any) -> list[float]:
        """A per-axis sequence in the store's order -> the same values in the model's order."""
        return [float(values[axis]) for axis in self._to_model]

    def shape_to_storage(self, shape: Any) -> tuple[int, ...]:
        """A per-axis tuple in the model's order -> the same values in the store's order."""
        return tuple(int(shape[axis]) for axis in self._to_storage)

    def channel_order(self, offsets: Any) -> list[int]:
        """Affinity channels re-indexed for the store: entry j is the model channel whose offset,
        written along the store's axes, is `offsets[j]`.

        Each affinity channel means "the neighbour this offset away along the input's axes". Once
        transposed into the store's order, channel j must mean the same along the store's axes --
        the layout an affinity artifact promises and mutex watershed reads.
        """
        stored = [tuple(int(o[self.model.index(axis)]) for axis in self.storage) for o in offsets]
        where = {offset: channel for channel, offset in enumerate(stored)}
        wanted = [tuple(int(v) for v in o) for o in offsets]
        missing = [o for o in wanted if o not in where]
        if missing:
            raise SystemExit(
                f"the affinity offsets {wanted} do not map onto themselves when the model's axes "
                f"{self.model!r} are written in the store's order {self.storage!r} ({missing} have "
                "no counterpart), so no channel order makes the artifact's layout hold"
            )
        return [where[o] for o in wanted]


class VolumeGrid:
    """The aligned lattice for one volume, and the reads that fill it. All in storage axis order."""

    #: How many window steps span one patch: the window advances by `patch / steps_per_patch`.
    #: 2 is the half-window overlap every scored run used; a class default so a geometry built
    #: without `__init__` (the tests) has one.
    steps_per_patch: int = 2
    #: Cover the box exactly where no axis is resampled (`aligned_tiling`'s `cover`); off by
    #: default, the centred sub-box every table so far was scored on.
    cover_box: bool = False
    #: The coarser scale levels a multi-scale model reads around each tile, one per resolution
    #: after the first (`read_levels`); empty for a single-scale data config.
    context_levels: tuple[dict[str, Any], ...] = ()

    def __init__(
        self,
        config: Any,
        volume_name: str,
        patch: list[int],
        box: list[list[int]] | None = None,
        steps_per_patch: int = 2,
        cover_box: bool = False,
    ) -> None:
        """`box` restricts the region to a sub-box of the volume's own `bounding_box`.

        In level-0 image voxels, storage axis order, as `[[lo, hi], ...]`. Used to predict one
        block of a large volume at a time -- pseudo-labelling walks a volume in blocks because a
        whole one does not fit in memory -- and clipped to the annotated box, so a caller cannot
        widen the region past what the data config declares. `steps_per_patch` sets the window
        step and `cover_box` whether the tiles reach the box's far faces, see `aligned_tiling`.
        """
        from miao.dataset import VolumeDataset
        from miao.store import create_context

        try:
            volume = next(v for v in config.volumes if v.name == volume_name)
        except StopIteration:
            raise SystemExit(
                f"no volume named {volume_name!r}; the config holds "
                f"{[v.name for v in config.volumes]}"
            ) from None
        self.volume = volume
        self.context = create_context(cache_bytes=config.cache_bytes)

        # One volume, so `_volumes[0]` is it. Taking the geometry from miao is deliberate: a
        # reimplementation would be a second transform chain to keep in step with the one that
        # produced the training data.
        single = config.model_copy(update={"volumes": [volume]})
        resolved = VolumeDataset(single)._volumes
        if len(resolved) != 1:
            # A `fixed_axes` value listing several indices makes miao expand the entry into one
            # volume per frame; taking the first would predict one frame under the entry's name.
            raise SystemExit(
                f"volume {volume_name!r} pins several indices with fixed_axes "
                f"{volume.fixed_axes}, which miao expands into {len(resolved)} volumes; a "
                "prediction is one volume, so give each frame its own entry"
            )
        info = resolved[0]
        self.info = info
        # The frame a time series is read at, {axis: index}; empty for an ordinary volume. Read
        # from the resolved entry, where miao has normalised a range like "10:11" to 10. The
        # installed miao may predate `fixed_axes`, in which case nothing can be pinned.
        self.fixed_axes: dict[str, int] = dict(getattr(info.config, "fixed_axes", None) or {})
        self.axes: str = info.img_spatial_axes
        self.patch = list(patch)
        self.rank = len(self.axes)
        self.image_level = int(info.scales.chosen_levels[0])
        # None for a volume with no `label_key`: pseudo-labelling runs this lattice over unlabeled
        # volumes, where there is no ground truth to read and `read_ground_truth` says so itself.
        self.label_level = (
            int(info.scales.label_chosen_levels[0])
            if info.scales.label_chosen_levels is not None else None
        )
        self.image_voxel = [float(v) for v in info.img_level_voxels[self.image_level]]
        # miao's own frame for that level: its voxel over level 0's, and the two levels' origin
        # difference in level-0 voxels (zero unless the pyramid gives its levels separate origins).
        offsets = info.scales.image_center_offsets
        self.level_factor = [float(f) for f in info.scales.relative_scale_factors[0]]
        self.level_offset = (
            [float(o) for o in offsets[0]] if offsets is not None else [0.0] * len(self.axes)
        )
        self.steps_per_patch = int(steps_per_patch)
        self.cover_box = bool(cover_box)
        scales = info.scales
        # Every level's voxel size as miao reports it to training (a sample's `pixel_size`), in
        # storage order: what an encoder that computes with voxel sizes is told for each tile.
        self.level_voxels = [[float(v) for v in level] for level in scales.resolutions]
        self.context_levels = tuple(
            {
                "level": int(scales.chosen_levels[k]),
                "read": [int(r) for r in scales.read_shapes[k]],
                "factor": [float(f) for f in scales.relative_scale_factors[k]],
                "offset": (
                    [float(o) for o in offsets[k]]
                    if offsets is not None else [0.0] * len(self.axes)
                ),
            }
            for k in range(1, len(scales.resolutions))
        )
        if self.context_levels and volume.patch_normalize:
            # miao standardises every level by the coarsest crop's statistics; not reproduced here.
            raise SystemExit(
                f"volume {volume_name!r} sets patch_normalize, which the multi-scale reader does "
                "not reproduce"
            )

        self._resolve_geometry(box, volume_name)

    def _resolve_geometry(self, box: list[list[int]] | None, volume_name: str) -> None:
        """Compute the lattice from `self.info`, `self.patch` and `self.image_voxel`.

        Separated from `__init__` so the arithmetic can be exercised without opening a store: the
        one invariant that matters here -- that the image tiles and `native_box()` describe the
        *same* region -- was violated once and cost a whole scoring run, and the test for it should
        not depend on cluster storage being mounted. See
        `tests/unit/test_predict.py::test_tiles_and_ground_truth_cover_the_same_region`.
        """
        info = self.info
        if info.bounding_box is None:
            raise SystemExit(
                f"volume {volume_name!r} has no bounding_box. It is not optional for scoring: "
                "several volumes in this corpus annotate an offset sub-box, and the LICONN dentate "
                "gyrus and hippocampus blocks hold 0% ground truth in their own central block."
            )
        declared = np.asarray(info.bounding_box)
        low = [int(v) for v in declared[:, 0]]
        high = [int(v) for v in declared[:, 1]]
        if box is not None:
            if len(box) != len(low):
                raise SystemExit(
                    f"box has {len(box)} axes but volume {volume_name!r} has {len(low)}"
                )
            # Intersected, not replaced: a block outside the annotation has no ground truth, and
            # silently predicting there would produce a region that cannot be scored.
            low = [max(a, int(pair[0])) for a, pair in zip(low, box, strict=True)]
            high = [min(a, int(pair[1])) for a, pair in zip(high, box, strict=True)]
            if any(h <= lo for lo, h in zip(low, high, strict=True)):
                raise SystemExit(
                    f"the requested box {box} does not overlap volume {volume_name!r}'s annotated "
                    f"box {declared.tolist()}"
                )
        if self.image_level != 0:
            low, high = self._at_image_level(low, high)
        self.box_low = low
        self.box_extent = [h - lo for lo, h in zip(low, high, strict=True)]

        steps = self.steps_per_patch
        read = [int(r) for r in info.scales.read_shapes[0]]
        # Rounded up to a multiple of the step count so the native stride is a whole number of
        # voxels (for the default 2 this is the "make it even" rule every scored run used).
        self.read = [r + (-r) % steps for r in read]
        tiled = [
            aligned_tiling(extent, r, p, steps, cover=self.cover_box)
            for extent, r, p in zip(self.box_extent, self.read, self.patch, strict=True)
        ]
        self.native_origins = [t[0] for t in tiled]
        self.output_origins = [t[1] for t in tiled]
        self.output_shape = tuple(t[2] for t in tiled)
        self.native_extent = [
            o[-1] + r for r, o in zip(self.read, self.native_origins, strict=True)
        ]
        # Centre the lattice in the bounding box rather than anchoring it at the low corner. The
        # covered extent is fixed by the lattice -- a tile that does not complete a stride is
        # dropped -- but *which* part is covered is free, and for a thin volume the difference is
        # large: Kasthuri AC4 annotates 100 native z slices and one 72-slice tile fits, so the
        # choice is between the first 72 and the middle 72.
        #
        # `native_box()` and `tiles` both apply this offset, and they must: the ground truth is
        # read from the former and the image from the latter, so a version of this that centred
        # only one of them compared a prediction against truth from a different region.
        self.native_offsets = [
            (extent - covered) // 2
            for extent, covered in zip(self.box_extent, self.native_extent, strict=True)
        ]
        self.covers_full_box = self.native_extent == self.box_extent
        self.box_coverage = float(
            np.prod([c / e for c, e in zip(self.native_extent, self.box_extent, strict=True)])
        )
        self.effective_voxel = [
            r * v / p
            for r, v, p in zip(self.read, self.image_voxel, self.patch, strict=True)
        ]

    def _at_image_level(self, low: list[int], high: list[int]) -> tuple[list[int], list[int]]:
        """A level-0 box `[low, high)` -> the voxels of `image_level` lying wholly inside it.

        In miao's frame (`VolumeDataset._resolve_scale`) level-0 voxel j sits at reference
        coordinate j, and voxel i of the read level at `i * factor - offset`, `factor` wide. Wholly
        inside rather than overlapping, for the reason the tiling shrinks rather than pads.
        """
        lows, highs = [], []
        for lo, hi, factor, offset in zip(
            low, high, self.level_factor, self.level_offset, strict=True
        ):
            lows.append(int(np.ceil((lo - 0.5 + offset) / factor + 0.5 - 1e-6)))
            highs.append(int(np.floor((hi - 0.5 + offset) / factor + 0.5 + 1e-6)))
        return lows, highs

    @property
    def tiles(self) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
        """(native origin, output origin) per tile, storage axis order; native origins in voxels
        of `image_level`."""
        out: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        indices: list[tuple[int, ...]] = [()]
        for axis_origins in self.native_origins:
            indices = [prefix + (i,) for prefix in indices for i in range(len(axis_origins))]
        for index in indices:
            out.append((
                tuple(
                    self.box_low[a] + self.native_offsets[a] + self.native_origins[a][i]
                    for a, i in enumerate(index)
                ),
                tuple(self.output_origins[a][i] for a, i in enumerate(index)),
            ))
        return out

    def native_box(self) -> list[list[int]]:
        """The aligned sub-box actually covered, in voxels of `image_level`, storage order."""
        return [
            [low + offset, low + offset + extent]
            for low, offset, extent in zip(
                self.box_low, self.native_offsets, self.native_extent, strict=True
            )
        ]

    def _open(self, key: str, level: int) -> Any:
        """A tensorstore handle for one array of this volume, through miao.

        miao owns this format, and using its opener is what makes the reads here the reads that
        produced the training data. It is also the only thing that works on every store in the
        corpus: `em-drosophila-flyem-hemibrain` carries an illegal top-level `_source` key in its
        group metadata, which zarr-python refuses and tensorstore ignores.

        A volume pinned with `fixed_axes` is described by miao's metadata with the pinned axes
        already removed, so the handle has to drop them the same way: `fixed_index` says where each
        sits in this array and which index it takes at this level.
        """
        from miao.store import open_store

        path = Path(self.volume.path) / key / f"s{level}"
        if not self.fixed_axes:
            # The call the installed miao accepts whether or not it knows `fixed_axes`.
            return open_store(path, self.volume.format, self.context)
        meta = self.info.image_meta if key == self.volume.image_key else self.info.label_meta
        return open_store(
            path, self.volume.format, self.context, meta.scales[level].fixed_index
        )

    def image_handle(self) -> Any:
        return self._open(self.volume.image_key, self.image_level)

    def read_image(self, handle: Any, origin: tuple[int, ...]) -> np.ndarray:
        """One tile: read, resample to the patch, normalise. Storage order throughout.

        The tile is spatial: a store with a channel axis (NISB's `raw` is c, x, y, z, one channel)
        has its channel taken, as `read_ground_truth` does for labels, and the predictor adds the
        model's input channel itself.
        """
        window: list[Any] = [slice(o, o + r) for o, r in zip(origin, self.read, strict=True)]
        if "c" in self.info.img_axes:
            window.insert(self.info.img_axes.index("c"), 0)
        block = np.asarray(handle[tuple(window)])
        out = self._finish(block)
        # miao standardizes each sample after normalizing it, so each tile here.
        if self.volume.patch_normalize:
            out = patch_normalize(out)
        return out

    def _finish(self, block: np.ndarray) -> np.ndarray:
        """A raw read -> resampled to the patch and normalized, miao's two steps in its order.

        `normalize: false` leaves the intensities raw -- no window and no division by the dtype's
        maximum -- and `normalize_clip: false` makes the window a linear map that clips nothing.
        Skipping either hands the model off-distribution input that is still scored without
        complaint. A miao that predates `normalize_clip` clips every window.
        """
        resampled = resample_image(block, tuple(self.patch))
        if not self.volume.normalize:
            return resampled.astype(np.float32, copy=False)
        return normalize(resampled, np.dtype(block.dtype),
                         self.volume.normalize_min, self.volume.normalize_max,
                         clip=getattr(self.volume, "normalize_clip", True))

    def context_handles(self) -> list[Any]:
        """A handle per coarser level of `context`, in its order."""
        return [self._open(self.volume.image_key, level["level"]) for level in self.context_levels]

    def read_levels(
        self, handle: Any, contexts: list[Any], origin: tuple[int, ...]
    ) -> np.ndarray:
        """(L, *patch): the tile at `origin` and each coarser level around it, as miao reads them.

        miao reads every level around one sample centre, a coarser level at
        `floor((centre + offset) / factor) - read // 2` of its own voxels. The tile's centre is
        `origin + read // 2` at the image level, which is the centre miao would have drawn for it,
        and each coarser level is read from there by miao's own arithmetic, so a tile whose context
        lies inside the volume is handed what training sees. Where a coarser read leaves the array
        -- a tile near the volume's face, a position training never samples, since miao keeps every
        level inside -- the part outside is raw 0 before normalising: what the Weigert lab's loaders
        pad with at every stage.
        """
        levels = [self.read_image(handle, origin)]
        centre = [
            (o + r // 2) * factor - offset
            for o, r, factor, offset in zip(
                origin, self.read, self.level_factor, self.level_offset, strict=True
            )
        ]
        for level, context in zip(self.context_levels, contexts, strict=True):
            start = [
                int(np.floor((c + offset) / factor)) - r // 2
                for c, offset, factor, r in zip(
                    centre, level["offset"], level["factor"], level["read"], strict=True
                )
            ]
            levels.append(self._finish(self._read_raw(context, tuple(start), level["read"])))
        return np.stack(levels)

    def _read_raw(self, handle: Any, origin: tuple[int, ...], shape: list[int]) -> np.ndarray:
        """`shape` voxels from `origin` of the array, in its dtype; raw 0 where that leaves it."""
        spatial = [i for i, axis in enumerate(self.info.img_axes) if axis != "c"]
        extent = [int(handle.shape[i]) for i in spatial]
        low = [min(max(o, 0), n) for o, n in zip(origin, extent, strict=True)]
        high = [
            max(min(o + s, n), lo) for o, s, n, lo in zip(origin, shape, extent, low, strict=True)
        ]
        window: list[Any] = [slice(lo, hi) for lo, hi in zip(low, high, strict=True)]
        if "c" in self.info.img_axes:
            window.insert(self.info.img_axes.index("c"), 0)
        block = np.asarray(handle[tuple(window)])
        if tuple(block.shape) == tuple(shape):
            return block
        out = np.zeros(shape, dtype=block.dtype)
        inside = tuple(slice(lo - o, hi - o) for lo, hi, o in zip(low, high, origin, strict=True))
        out[inside] = block
        return out

    def read_ground_truth(self) -> np.ndarray:
        """The whole aligned region's labeling, on the output lattice, as int64.

        Each output voxel takes the label stored under its center. The center is located in miao's
        frame, as the tiles are: voxel i of the image level sits at reference coordinate
        `i * factor - offset`, and reference coordinate r at label index `(r + offset) / factor`,
        with the label level's own factor and offset. So the labels need not share the image's
        level, voxel size or origin (zebrafish labels are 16x16x30 nm against an 8x8x7.5 nm image),
        and the image may be read above level 0. The labels are looked up by index: interpolating
        them would round ids above 2**24 through float32.
        """
        if self.volume.label_key is None:
            raise SystemExit(
                f"volume {self.volume.name!r} has no label_key, so there is no ground truth to "
                "write beside the prediction."
            )
        info = self.info
        label_axes: str = info.lbl_spatial_axes
        if label_axes != self.axes:
            raise SystemExit(
                f"volume {self.volume.name!r} stores its image as {self.axes!r} and its labels as "
                f"{label_axes!r}. Scoring across that permutation is not implemented, and guessing "
                "it would misalign every voxel while still returning a number."
            )

        handle = self._open(self.volume.label_key, self.label_level)
        shape = list(handle.shape)
        channel_axis = None
        if info.lbl_axes is not None and "c" in info.lbl_axes:
            channel_axis = info.lbl_axes.index("c")
            shape.pop(channel_axis)

        label_factor = info.scales.label_relative_scale_factors[0]
        label_offset = info.scales.label_center_offsets[0]
        window: list[Any] = []
        lookup: list[np.ndarray] = []
        for axis, (low, high) in enumerate(self.native_box()):
            count = self.output_shape[axis]
            # Output voxel centers in voxels of the image level, where voxel i is centered at i.
            centers = low - 0.5 + (2 * np.arange(count) + 1) * (high - low) / (2 * count)
            reference = centers * self.level_factor[axis] - self.level_offset[axis]
            # A center on the face between two label voxels takes the upper one, as miao's does.
            stored = np.floor(
                (reference + float(label_offset[axis])) / float(label_factor[axis]) + 0.5 + 1e-9
            ).astype(np.int64)
            # A label array that ends a partial voxel short of the image: its last voxel serves.
            stored = np.clip(stored, 0, shape[axis] - 1)
            window.append(slice(int(stored[0]), int(stored[-1]) + 1))
            lookup.append(stored - stored[0])
        if channel_axis is not None:
            window.insert(channel_axis, 0)

        block = np.asarray(handle[tuple(window)]).astype(np.int64)
        if any(index[-1] != len(index) - 1 for index in lookup):
            block = block[np.ix_(*lookup)]
        return block
