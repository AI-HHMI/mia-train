"""`prediction.grid` must read exactly what miao reads, and tile on a lattice that stitches.

The parity test is the important one. `prediction.grid` reproduces miao's read, resample and
normalisation rather than calling into it, because miao offers no "read this exact box" entry point
-- its samplers choose the origin. A reimplementation that drifted would feed the encoder something
subtly unlike its training data and still produce a plausible score, so the two are compared
directly on real volumes: a box narrow enough to leave miao a handful of legal positions, then the
same box read both ways and required to agree to the bit.

Marked `slow` because it opens stores under /groups. Everything else here is pure arithmetic,
plus the `VolumePredictor` dispatch in `prediction.dense` and the `--override` parsing in
`predict.py`.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from prediction.dense import blend_weight
from prediction.grid import aligned_tiling, normalize

pytestmark = pytest.mark.unit

DATA_CONFIG = Path(__file__).resolve().parents[1] / "data/lmd_val_singlescale.yaml"
NISB_CONFIG = Path(__file__).resolve().parents[2] / "configs/data/nisb_base.yaml"
# A light-sheet time series stored t, c, z, y, x (48 frames, one channel); each label array
# annotates a single frame, so it is predicted one frame at a time via `fixed_axes`.
TIMESERIES = Path(
    "/groups/miaai/miaai/lmd-v0.0.1/data/lm-zebrafish-Betzig-mosaic-example_annotations_Thayer"
    "/crop-001_dsr_timeseries_48t_1c.zarr"
)
TIMESERIES_LABEL = "labels/manual_gt-cell-t10_postproofread"


# ----------------------------------------------------------------- the lattice


def test_tiling_lands_on_the_output_lattice():
    """Native stride R/2 must map to output stride exactly patch/2, or tiles cannot be stitched."""
    native, output, extent = aligned_tiling(480, 206, 256)
    assert native == [0, 103, 206]
    assert output == [0, 128, 256]
    assert extent == 512
    # Successive output origins differ by exactly patch/2, with no drift accumulating.
    assert {b - a for a, b in zip(output, output[1:], strict=False)} == {128}


def test_cover_reaches_the_box_at_the_stores_own_resolution():
    """read == patch with `cover`: a last tile flush with the far face covers the box, real data.

    The NISB case: 1350 z slices at a 256 patch stop at 1280 on half-window strides, and a 1024 x
    1024 x 512 window covers 2560 of 3000 -- so two patch sizes were scored on different regions.
    """
    native, output, extent = aligned_tiling(1000, 256, 256, cover=True)
    assert native == output == [0, 128, 256, 384, 512, 640, 744]
    assert extent == 1000
    assert aligned_tiling(1350, 256, 256, cover=True)[0][-1] + 256 == 1350
    assert aligned_tiling(3000, 1024, 1024, cover=True) == (
        [0, 512, 1024, 1536, 1976], [0, 512, 1024, 1536, 1976], 3000)
    # A box the strides already fill gains no tile.
    assert aligned_tiling(896, 256, 256, cover=True) == ([0, 128, 256, 384, 512, 640],) * 2 + (896,)
    # Off by default: the lattice every existing table was scored on.
    assert aligned_tiling(1000, 256, 256) == ([0, 128, 256, 384, 512, 640],) * 2 + (896,)
    # And on a resampled axis it changes nothing either way.
    assert aligned_tiling(480, 206, 256, cover=True) == aligned_tiling(480, 206, 256)


def test_tiling_shrinks_rather_than_pads():
    """Resampled: the tail that does not complete a stride is dropped, no voxel from invented data.

    A tile flush with the far face would start at native 274, which maps to output 340.3 -- off the
    lattice the other tiles share.
    """
    native, _, _ = aligned_tiling(480, 206, 256)
    covered = 206 + (len(native) - 1) * 103
    assert covered == 412 <= 480
    # One more tile would need native data past the box.
    assert native[-1] + 206 == covered


def test_an_odd_read_shape_is_refused():
    """An odd read cannot halve into a stride: the lattice would drift half a voxel per tile."""
    with pytest.raises(ValueError, match="must divide by 2"):
        aligned_tiling(480, 205, 256)


def test_a_region_smaller_than_one_patch_is_refused():
    with pytest.raises(ValueError, match="smaller than a patch"):
        aligned_tiling(100, 206, 256)


# ----------------------------------------------------------------- resampling and normalisation


def _write_slabs(root: Path, key: str, dtype: str, offset: int) -> None:
    """A (z, y, x) array at 1 nm voxels holding slabs along z four voxels thick, each its index
    plus `offset`, in the OME-NGFF layout `VolumeGrid` opens (level path `s0`)."""
    import json

    import zarr
    from zarr.storage import LocalStore

    group = zarr.open_group(LocalStore(str(root)), mode="a", zarr_format=2)
    for part in key.split("/"):
        group = group[part] if part in group else group.create_group(part)
    shape = (96, 32, 32)
    slabs = np.floor((np.arange(shape[0]) + 0.5) / 4) + offset
    array = group.create_array("s0", shape=shape, chunks=shape, dtype=dtype, overwrite=True)
    array[:] = np.broadcast_to(slabs[:, None, None], shape).astype(dtype)
    (root / key / ".zattrs").write_text(json.dumps({"multiscales": [{
        "version": "0.4",
        "axes": [{"name": a, "type": "space", "unit": "nanometer"} for a in "zyx"],
        "datasets": [{"path": "s0", "coordinateTransformations": [
            {"type": "scale", "scale": [1.0, 1.0, 1.0]}]}],
    }]}))


@pytest.mark.parametrize("resolution", [1.0, 1.5, 0.6, 2.0])
def test_ground_truth_lines_up_with_the_tiles_the_model_sees(tmp_path, resolution):
    """The truth a prediction is scored against must describe the place each tile shows.

    Image and labels hold one pattern on one grid, slabs along z four voxels thick, so where a tile
    interpolates across a boundary its value rounds to the slab under the voxel's centre, and
    `truth == round(image) + 1000` holds at every voxel (a voxel centred exactly on a boundary
    shows both slabs, and either is right). Resampled with `i * s // t`, the truth took the first
    label voxel each output voxel overlaps and sat 0.4-0.5 output voxels off the image by any
    non-integer ratio: 1.5 and 0.6 here.
    """
    from miao.config import MiaoConfig

    from prediction.grid import VolumeGrid

    _write_slabs(tmp_path, "raw", "float32", 0)
    _write_slabs(tmp_path, "labels/seg", "uint16", 1000)
    config = MiaoConfig(
        volumes=[{"name": "slabs", "path": str(tmp_path), "image_key": "raw", "format": "zarr2",
                  "label_key": "labels/seg", "bounding_box": [[0, 32], [0, 32], [0, 96]]}],
        resolutions=[[resolution] * 3], output_axes="lcxyz", patch_size=[8, 8, 8],
    )
    grid = VolumeGrid(config, "slabs", [8, 8, 8])
    truth = grid.read_ground_truth() - 1000
    handle = grid.image_handle()
    # An upsampled tile clamps at its own faces, where its neighbours take over; compare inside.
    inside = (slice(1, -1) if any(r < p for r, p in zip(grid.read, grid.patch, strict=True))
              else slice(None),) * 3
    for native, out in grid.tiles:
        image = grid.read_image(handle, native)[inside]
        label = truth[tuple(slice(o, o + p) for o, p in zip(out, grid.patch, strict=True))][inside]
        tie = np.abs(image - np.floor(image) - 0.5) < 1e-6
        right = (label == np.round(image)) | (
            tie & ((label == np.floor(image)) | (label == np.ceil(image)))
        )
        assert right.all(), (
            f"tile at {native}: {(~right).mean():.0%} of the truth names another slab than the "
            "tile shows there"
        )


def test_ground_truth_keeps_ids_that_float32_cannot_hold(tmp_path):
    """Labels are looked up by index, never interpolated: float32 cannot hold an id above 2**24.

    At 1.5 nm on a 1 nm store every output voxel takes a stored voxel of its own choosing, and the
    ids must come through exact. A float32 round trip, how miao's nearest path once resampled
    labels, turns a store of tens of thousands of instances into one.
    """
    from miao.config import MiaoConfig

    from prediction.grid import VolumeGrid

    _write_slabs(tmp_path, "raw", "float32", 0)
    _write_slabs(tmp_path, "labels/seg", "uint64", 2**40)
    config = MiaoConfig(
        volumes=[{"name": "slabs", "path": str(tmp_path), "image_key": "raw", "format": "zarr2",
                  "label_key": "labels/seg", "bounding_box": [[0, 32], [0, 32], [0, 96]]}],
        resolutions=[[1.5] * 3], output_axes="lcxyz", patch_size=[8, 8, 8],
    )
    truth = VolumeGrid(config, "slabs", [8, 8, 8]).read_ground_truth()
    ids = np.unique(truth)
    assert truth.dtype == np.int64 and len(ids) > 1
    assert set(ids.tolist()) <= {2**40 + slab for slab in range(24)}
    # For contrast: the float32 route collapses them into one id.
    assert len(set(np.float32(ids).astype(np.int64).tolist())) == 1


def _write_label_levels(root: Path, key: str, levels: list[tuple[str, int, float]]) -> None:
    """Labels for the slab pattern of `_write_slabs`, one array per `(name, factor, translation)`.

    A level's voxel is `factor` nm wide and its first voxel is centered at `translation` nm, on
    the frame where the 1 nm image's voxel j is centered at j nm. It holds 1000 plus the slab
    under its center, where slab k spans [4k - 0.5, 4k + 3.5) nm along z.
    """
    import json

    import zarr
    from zarr.storage import LocalStore

    group = zarr.open_group(LocalStore(str(root)), mode="a", zarr_format=2)
    for part in key.split("/"):
        group = group[part] if part in group else group.create_group(part)
    datasets = []
    for name, factor, translation in levels:
        shape = (96 // factor, 32 // factor, 32 // factor)
        centers = translation + np.arange(shape[0]) * factor
        slabs = np.floor((centers + 0.5) / 4) + 1000
        array = group.create_array(name, shape=shape, chunks=shape, dtype="uint16")
        array[:] = np.broadcast_to(slabs[:, None, None], shape).astype("uint16")
        transforms: list[dict[str, Any]] = [{"type": "scale", "scale": [float(factor)] * 3}]
        if translation:
            transforms.append({"type": "translation", "translation": [translation] * 3})
        datasets.append({"path": name, "coordinateTransformations": transforms})
    (root / key / ".zattrs").write_text(json.dumps({"multiscales": [{
        "version": "0.4",
        "axes": [{"name": a, "type": "space", "unit": "nanometer"} for a in "zyx"],
        "datasets": datasets,
    }]}))


def test_ground_truth_from_coarser_labels_follows_their_own_origin(tmp_path):
    """Labels at 2 nm under a 1 nm image, each label voxel over two image voxels: the zebrafish
    layout (16x16x30 nm labels on an 8x8x7.5 nm image), with a box that starts inside a label voxel.

    The truth must name, at every output voxel, the slab the tile shows there. The reader once
    scaled the box by the two voxel sizes and spread the label block evenly over it. A box that did
    not start on a label voxel's face then put up to one label voxel of truth in the wrong place.
    """
    from miao.config import MiaoConfig

    from prediction.grid import VolumeGrid

    _write_slabs(tmp_path, "raw", "float32", 0)
    _write_label_levels(tmp_path, "labels/seg", [("s0", 2, 0.5)])
    config = MiaoConfig(
        volumes=[{"name": "slabs", "path": str(tmp_path), "image_key": "raw", "format": "zarr2",
                  "label_key": "labels/seg", "bounding_box": [[0, 32], [0, 32], [5, 93]]}],
        resolutions=[[1.0] * 3], output_axes="lcxyz", patch_size=[8, 8, 8],
    )
    grid = VolumeGrid(config, "slabs", [8, 8, 8])
    assert grid.image_level == 0 and grid.native_box()[0] == [5, 93]      # z: label voxel 2 is cut
    truth = grid.read_ground_truth() - 1000
    handle = grid.image_handle()
    for native, out in grid.tiles:
        label = truth[tuple(slice(o, o + p) for o, p in zip(out, grid.patch, strict=True))]
        assert np.array_equal(label, grid.read_image(handle, native)), native


def _write_two_level_slabs(root: Path) -> None:
    """`raw` at 1 nm with a 2 nm level s1 placed by lmd's convention (translation (2 - 1) / 2):
    slabs along z four level-0 voxels thick holding their index, s1 their 2x2x2 means."""
    import json

    import zarr
    from zarr.storage import LocalStore

    raw = zarr.open_group(LocalStore(str(root)), mode="a", zarr_format=2).create_group("raw")
    shape = (96, 32, 32)
    s0 = np.broadcast_to(np.floor((np.arange(shape[0]) + 0.5) / 4)[:, None, None], shape)
    s1 = s0.reshape(48, 2, 16, 2, 16, 2).mean(axis=(1, 3, 5))
    for level, data in (("s0", s0), ("s1", s1)):
        array = raw.create_array(level, shape=data.shape, chunks=data.shape, dtype="float32")
        array[:] = data.astype("float32")
    (root / "raw" / ".zattrs").write_text(json.dumps({"multiscales": [{
        "version": "0.4",
        "axes": [{"name": a, "type": "space", "unit": "nanometer"} for a in "zyx"],
        "datasets": [
            {"path": "s0", "coordinateTransformations": [{"type": "scale", "scale": [1.0] * 3}]},
            {"path": "s1", "coordinateTransformations": [
                {"type": "scale", "scale": [2.0] * 3},
                {"type": "translation", "translation": [0.5] * 3},
            ]},
        ],
    }]}))


def test_a_coarser_level_is_read_as_miao_reads_it_and_placed_where_it_came_from(tmp_path):
    """A 1 nm store predicted at 2 nm reads its level 1, as an 8 nm model reads a 4 nm store.

    The tile is miao's own level-1 read, to the bit; the artifact's geometry puts every output
    voxel where its content came from (s1 holds a slab's index wherever the slab is two s1 voxels
    thick, so every voxel is checkable); and the recorded `scale` is against level 0, so a scorer
    that places predictions on the store's own voxels refuses this one rather than misplacing it.
    """
    from miao.config import MiaoConfig
    from miao.dataset import VolumeDataset

    from predict import shared_attrs
    from prediction.artifact import ome_geometry
    from prediction.grid import VolumeGrid

    _write_two_level_slabs(tmp_path)
    volume = {"name": "slabs", "path": str(tmp_path), "image_key": "raw", "format": "zarr2",
              "bounding_box": [[3, 93], [1, 31], [0, 32]]}
    config = MiaoConfig(volumes=[volume], resolutions=[[2.0] * 3], output_axes="lczyx",
                        patch_size=[8, 8, 8])
    grid = VolumeGrid(config, "slabs", [8, 8, 8])
    assert grid.image_level == 1 and grid.read == [8, 8, 8]
    assert grid.box_low == [2, 1, 0] and grid.box_extent == [44, 14, 16]

    geometry = ome_geometry(grid)
    first, voxel = np.array(geometry["translation_nm"]), np.array(geometry["voxel_nm"])
    handle = grid.image_handle()
    for native, out in grid.tiles:
        tile = grid.read_image(handle, native)
        centres = first[0] + (out[0] + np.arange(8)) * voxel[0]
        # Level-0 voxel j is centred at j nm, so slab k spans [4k - 0.5, 4k + 3.5) nm.
        expected = np.floor((centres + 0.5) / 4)[:, None, None]
        assert np.array_equal(tile, np.broadcast_to(expected, tile.shape)), native

    sampler = VolumeDataset(config.model_copy(update={
        "volumes": [config.volumes[0].model_copy(update={"bounding_box": [[20, 40], [6, 26],
                                                                            [4, 24]]})],
        "sampling": "sequential", "overlap": 0,
    }))
    sample = sampler[0]
    low = sample["bbox"].numpy()[0, 0]      # miao's (origin * factor - offset) * 1 nm
    origin = tuple(
        int(round((low[a] + grid.level_offset[a]) / grid.level_factor[a])) for a in range(3)
    )
    assert np.abs(grid.read_image(handle, origin) - sample["img"].numpy()[0, 0]).max() == 0.0

    attrs = shared_attrs(grid, tmp_path, 0, tmp_path / "data.yaml")
    assert attrs["image_level"] == 1 and attrs["scale"] == [0.5, 0.5, 0.5]


@pytest.mark.parametrize("label_levels", [
    # The image's own pyramid, as CREMI's labels have it: both are read at level 1.
    [("s0", 1, 0.0), ("s1", 2, 0.5)],
    # Labels stored at level 0 only: read there, under an image read at level 1.
    [("s0", 1, 0.0)],
])
def test_ground_truth_is_placed_under_an_image_read_above_level_zero(tmp_path, label_levels):
    """A 1 nm store predicted at 2 nm reads image level 1, whose voxels start half a level-0 voxel
    in. The truth must name, at every output voxel, the slab the tile shows there, whichever level
    the labels are read at. The reader once refused every image level above 0.
    """
    from miao.config import MiaoConfig

    from prediction.grid import VolumeGrid

    _write_two_level_slabs(tmp_path)
    _write_label_levels(tmp_path, "labels/seg", label_levels)
    volume = {"name": "slabs", "path": str(tmp_path), "image_key": "raw", "format": "zarr2",
              "label_key": "labels/seg", "bounding_box": [[3, 93], [1, 31], [0, 32]]}
    config = MiaoConfig(volumes=[volume], resolutions=[[2.0] * 3], output_axes="lczyx",
                        patch_size=[8, 8, 8])
    grid = VolumeGrid(config, "slabs", [8, 8, 8])
    assert grid.image_level == 1 and grid.label_level == len(label_levels) - 1
    truth = grid.read_ground_truth() - 1000
    handle = grid.image_handle()
    for native, out in grid.tiles:
        label = truth[tuple(slice(o, o + p) for o, p in zip(out, grid.patch, strict=True))]
        assert np.array_equal(label, grid.read_image(handle, native)), native


def test_normalisation_follows_the_volume_not_the_dtype():
    """A windowed uint16 volume must not be divided by 255 or by 65535."""
    block = np.array([100, 219, 569, 919, 2000], dtype=np.uint16)
    windowed = normalize(block, np.dtype(np.uint16), 219.0, 919.0)
    assert windowed[0] == pytest.approx(0.0)          # clamped up to the window floor
    assert windowed[2] == pytest.approx(0.5)
    assert windowed[4] == pytest.approx(1.0)          # clamped down to the ceiling

    plain = normalize(block, np.dtype(np.uint16), None, None)
    assert plain[2] == pytest.approx(569 / 65535)


def test_an_unclipped_window_is_a_plain_linear_map():
    """`normalize_clip: false`: the window maps its two ends to 0 and 1 and clips nothing."""
    block = np.array([100, 219, 569, 919, 2000], dtype=np.uint16)
    linear = normalize(block, np.dtype(np.uint16), 219.0, 919.0, clip=False)
    np.testing.assert_allclose(linear, (block.astype(np.float32) - 219) / 700, rtol=1e-6)
    assert linear[0] < 0 and linear[4] > 1
    clipped = normalize(block, np.dtype(np.uint16), 219.0, 919.0)
    assert np.array_equal(clipped, np.clip(linear, 0, 1))


def test_an_unclipped_window_reaches_the_reader_as_it_reaches_miao(tmp_path):
    """A volume with `normalize_clip: false` is predicted on what its model was trained on.

    The reader once clipped every window. A model trained on unclipped input was then handed
    clipped tiles, which differ wherever the store leaves its window, and was still scored
    without complaint.
    """
    from miao.config import MiaoConfig, VolumeConfig
    from miao.dataset import VolumeDataset

    from prediction.grid import VolumeGrid

    if "normalize_clip" not in VolumeConfig.model_fields:
        pytest.skip("this miao has no normalize_clip")
    _write_slabs(tmp_path, "raw", "uint16", 0)          # slabs along z holding 0 .. 23
    volume = {"name": "slabs", "path": str(tmp_path), "image_key": "raw", "format": "zarr2",
              "bounding_box": [[0, 96], [0, 32], [0, 32]],
              "normalize_min": 8.0, "normalize_max": 16.0, "normalize_clip": False}
    config = MiaoConfig(volumes=[volume], resolutions=[[1.0] * 3], output_axes="lczyx",
                        patch_size=[8, 8, 8])
    grid = VolumeGrid(config, "slabs", [8, 8, 8])
    handle = grid.image_handle()
    tiles = np.stack([grid.read_image(handle, native) for native, _ in grid.tiles])
    # Slab k becomes (k - 8) / 8 under the window [8, 16]: -1 for the first, 1.875 for the last.
    assert tiles.min() == -1.0 and tiles.max() == 1.875

    sampler = VolumeDataset(config.model_copy(update={"sampling": "sequential", "overlap": 0}))
    for index in (0, len(sampler) // 2, len(sampler) - 1):
        sample = sampler[index]
        low = sample["bbox"].numpy()[0, 0]
        origin = tuple(
            int(round((low[a] + grid.level_offset[a]) / grid.level_factor[a])) for a in range(3)
        )
        assert np.array_equal(grid.read_image(handle, origin), sample["img"].numpy()[0, 0]), origin


# ----------------------------------------------------------------- checks against the run


def test_the_window_is_checked_per_axis_name(monkeypatch):
    """A permuted non-cubic window is refused; the same window in another axis order is not."""
    import predict

    monkeypatch.setattr(predict, "storage_axes_of", lambda config, name: "zyx")
    run = {"data": {"kwargs": {"patch_size": [256, 256, 128], "output_axes": "lcxyz"}}}
    same = SimpleNamespace(output_axes="lczyx", patch_size=[128, 256, 256])
    assert predict.resolve_patch(same, run, "v", None) == [128, 256, 256]
    swapped = SimpleNamespace(output_axes="lczyx", patch_size=[256, 256, 128])
    with pytest.raises(SystemExit, match="trained on"):
        predict.resolve_patch(swapped, run, "v", None)


def test_predicting_at_another_resolution_is_refused():
    import predict

    run = {"data": {"kwargs": {"resolutions": [[9.0, 9.0, 20.0]], "output_axes": "lcxyz"}}}
    predict.check_resolution(
        SimpleNamespace(resolutions=[[20, 9, 9]], output_axes="lczyx"), run, allow=False
    )
    swapped = SimpleNamespace(resolutions=[[9, 9, 20]], output_axes="lczyx")
    with pytest.raises(SystemExit, match="trained at"):
        predict.check_resolution(swapped, run, allow=False)
    predict.check_resolution(swapped, run, allow=True)
    sampled = {"data": {"kwargs": {"resolutions": None, "output_axes": "lcxyz"}}}
    predict.check_resolution(swapped, sampled, allow=False)


# ----------------------------------------------------------------- parity with miao


@pytest.mark.slow
@pytest.mark.parametrize(
    ("config", "volume", "box"),
    [
        (DATA_CONFIG, "liconn_mouse_hippocampus", None),
        (DATA_CONFIG, "kasthuri15_ac4", None),
        (DATA_CONFIG, "liconn_expid82", None),
        # The training config leaves NISB's cubes unboxed, and the grid needs a box.
        (NISB_CONFIG, "NISB base seed0", [[0, 3000], [0, 3000], [0, 1350]]),
    ],
)
def test_reader_matches_miao_exactly(config: Path, volume: str, box: list[list[int]] | None) -> None:
    """Same patch, read both ways: what the model is handed must be miao's sample, to the bit.

    Covers the four shapes of the problem present in these configs: a uint16 volume with an
    intensity window, an anisotropic uint8 volume whose axes are up-sampled in z and down-sampled in
    x and y at once, a volume whose storage axis order differs from the config's, and a store with
    a channel axis (NISB's `raw` is c, x, y, z), which the reader once indexed as if it had none.
    The third is why the comparison goes through `AxisOrder`, the transform inference applies: this
    test once transposed predict.py's read by hand before comparing, so the values agreed while the
    model, which never got that transpose, was handed every such tile with z and x exchanged.
    """
    pytest.importorskip("miao")
    if not config.is_file():
        pytest.skip(f"{config} not present")
    from miao.config import load_config

    base = load_config(config)
    if box is not None:
        base = base.model_copy(update={"volumes": [
            v.model_copy(update={"bounding_box": box}) if v.name == volume else v
            for v in base.volumes
        ]})
    _assert_reader_matches_miao(base, volume)


@pytest.mark.slow
@pytest.mark.parametrize("override", [{"patch_normalize": True}, {"normalize": False}])
def test_reader_matches_miao_under_its_other_normalisations(override: dict[str, Any]) -> None:
    """`patch_normalize` and `normalize: false` reach predict.py's reader as they reach miao's.

    Both were once ignored here: tiles stayed windowed (or were divided by the dtype's maximum)
    while training saw standardised (or raw) intensities.
    """
    pytest.importorskip("miao")
    if not DATA_CONFIG.is_file():
        pytest.skip(f"{DATA_CONFIG} not present")
    from miao.config import load_config

    volume = "kasthuri15_ac4"
    base = load_config(DATA_CONFIG)
    base = base.model_copy(update={"volumes": [
        v.model_copy(update=override) if v.name == volume else v for v in base.volumes
    ]})
    _assert_reader_matches_miao(base, volume)


def _assert_reader_matches_miao(base: Any, volume: str) -> None:
    """One patch of `volume`, read by predict.py's reader and by miao, must agree to the bit."""
    from miao.dataset import VolumeDataset

    from predict import resolve_patch
    from prediction.grid import AxisOrder, VolumeGrid

    out_axes = "".join(axis for axis in base.output_axes if axis in "xyz")
    grid = VolumeGrid(base, volume, resolve_patch(base, {}, volume, None))
    read = [int(r) for r in grid.info.scales.read_shapes[0]]

    # Slack of 8 rather than 1: miao's centre bounds are derived from the coarsest window and leave
    # a little more room than the read shape alone, by an amount that differs per volume. A handful
    # of legal positions is fine -- each one is compared at its own origin.
    entry = next(v for v in base.volumes if v.name == volume)
    box_storage = [[grid.box_low[a], grid.box_low[a] + read[a] + 8] for a in range(3)]
    box_output = [box_storage[grid.axes.index(axis)] for axis in out_axes]
    dataset = VolumeDataset(base.model_copy(update={
        "volumes": [entry.model_copy(update={"bounding_box": box_output})],
        "sampling": "sequential", "overlap": 0,
        "tensorstore_context": {"cache_pool": {"total_bytes_limit": 1 << 26}},
    }))
    assert len(dataset) >= 1

    sample = dataset[0]
    theirs = sample["img"].numpy()[0, 0]
    low_nm = sample["bbox"].numpy()[0, 0]
    read_origin = tuple(
        int(round(low_nm[out_axes.index(axis)] / grid.image_voxel[i]))
        for i, axis in enumerate(grid.axes)
    )

    grid.read = read                        # compare at miao's own read shape, not the even one
    mine = AxisOrder(grid.axes, out_axes).to_model(
        grid.read_image(grid.image_handle(), read_origin)
    )
    assert mine.shape == theirs.shape
    assert np.abs(mine - theirs).max() == 0.0


def _timeseries_config(fixed_axes: dict[str, Any]) -> Any:
    """The time series as one entry pinned by `fixed_axes`, or a skip without it or its miao."""
    miao_config = pytest.importorskip("miao.config")
    if "fixed_axes" not in miao_config.VolumeConfig.model_fields:
        pytest.skip("the installed miao predates fixed_axes")
    if not TIMESERIES.is_dir():
        pytest.skip(f"{TIMESERIES} not present")
    return miao_config.MiaoConfig(
        volumes=[{
            "name": "timeseries", "path": str(TIMESERIES), "image_key": "raw",
            "label_key": TIMESERIES_LABEL, "format": "zarr3", "fixed_axes": fixed_axes,
            "bounding_box": [[0, 152], [0, 508], [0, 1466]],
        }],
        resolutions=[[200, 108, 108]], output_axes="lczyx", patch_size=[64, 128, 128],
    )


@pytest.mark.slow
def test_a_pinned_frame_is_read_as_miao_reads_it() -> None:
    """A time series pinned to one frame: its tiles, ground truth and provenance are that frame's.

    miao describes such a volume with the pinned axis removed, so a reader that opened the arrays
    without the pin would index t, c and z with the z, y, x window. The tiles must equal miao's
    sample to the bit, the ground truth must be frame 10 of the label array, and the attrs must
    name the frame: every frame shares the store path, so nothing else tells them apart.
    """
    base = _timeseries_config({"t": 10})
    _assert_reader_matches_miao(base, "timeseries")

    import zarr

    from predict import resolve_patch, shared_attrs
    from prediction.grid import VolumeGrid

    grid = VolumeGrid(base, "timeseries", resolve_patch(base, {}, "timeseries", None))
    window = tuple(slice(low, high) for low, high in grid.native_box())
    labels = zarr.open_array(str(TIMESERIES / TIMESERIES_LABEL / "s0"), mode="r")
    assert np.array_equal(grid.read_ground_truth(), np.asarray(labels[(10, 0, *window)]))
    assert shared_attrs(grid, Path("run"), 0, Path("data.yaml"))["source_fixed_axes"] == {"t": 10}


@pytest.mark.slow
def test_an_entry_pinning_several_frames_is_refused() -> None:
    """miao expands `fixed_axes: {t: [1, 10]}` into two volumes, and a prediction is one."""
    base = _timeseries_config({"t": [1, 10]})

    from predict import resolve_patch
    from prediction.grid import VolumeGrid

    with pytest.raises(SystemExit, match="give each frame its own entry"):
        VolumeGrid(base, "timeseries", resolve_patch(base, {}, "timeseries", None))


def test_blend_weight_generalises_the_cubic_closed_form():
    """A non-cubic patch must still get a centre-weighted map, and a cubic one the old values.

    The old `patch_weight(size)` took one integer and assumed a cube. Models trained at a
    non-cubic patch are legitimate -- an anisotropic volume is the obvious case -- so the weight is
    now per-axis, and this pins that it did not change the cubic answer.
    """
    cubic = blend_weight((6, 6, 6))
    assert cubic.shape == (6, 6, 6)
    # Chessboard distance to the outside: 1 at every face, rising to 3 at the centre of a 6-cube.
    assert cubic[0, 0, 0] == 1.0
    assert cubic[3, 3, 3] == 3.0
    assert cubic[0, 3, 3] == 1.0

    oblong = blend_weight((2, 8, 8))
    assert oblong.shape == (2, 8, 8)
    # The short axis caps the weight everywhere: no voxel is more than 1 from a face along it.
    assert oblong.max() == 1.0


def test_aligned_tiling_with_a_quarter_window_step():
    """`steps_per_patch=4`: the window advances by a quarter, native and output strides in step."""
    native, output, extent = aligned_tiling(480, 208, 256, steps_per_patch=4)
    assert native == [0, 52, 104, 156, 208, 260]          # 208 / 4 = 52 native voxels per step
    assert output == [0, 64, 128, 192, 256, 320]          # 256 / 4 = 64 output voxels per step
    assert extent == 256 + 5 * 64
    # Every native origin maps to its output origin by the one resampling factor 256 / 208.
    for n, o in zip(native, output, strict=True):
        assert n * 256 == o * 208
    # The default reproduces the half-window lattice exactly.
    assert aligned_tiling(480, 206, 256) == aligned_tiling(480, 206, 256, steps_per_patch=2)
    with pytest.raises(ValueError, match="divide by 4"):
        aligned_tiling(480, 206, 256, steps_per_patch=4)


@pytest.mark.parametrize("cover_box", [False, True])
def test_volume_grid_covers_the_box_where_the_model_sees_native_voxels(cover_box):
    """8 nm store, 8 nm model, a box the strides do not fill.

    With `cover_box` the grid is the box, nothing centred; without, the centred sub-box -- the
    gary_comparison case, a 1000^3 test box scored on its central 896^3 (71.9%).
    """
    class FakeInfo:
        img_spatial_axes = "zyx"
        lbl_spatial_axes = "zyx"
        lbl_axes = "zyx"
        bounding_box = np.array([[0, 300], [0, 1000], [0, 1000]])
        img_level_voxels = {0: [8.0, 8.0, 8.0]}
        lbl_level_voxels = {0: [8.0, 8.0, 8.0]}

        class scales:
            chosen_levels = [0]
            label_chosen_levels = [0]
            read_shapes = [np.array([128, 256, 256])]

    from prediction.grid import VolumeGrid

    grid = VolumeGrid.__new__(VolumeGrid)
    grid.volume = None
    grid.patch = [128, 256, 256]
    grid.info = FakeInfo()
    grid.axes = "zyx"
    grid.rank = 3
    grid.image_level = 0
    grid.label_level = 0
    grid.image_voxel = FakeInfo.img_level_voxels[0]
    grid.steps_per_patch = 2
    grid.cover_box = cover_box
    VolumeGrid._resolve_geometry(grid, None, "fake")

    if cover_box:
        assert grid.covers_full_box and grid.box_coverage == 1.0
        assert grid.native_box() == [[0, 300], [0, 1000], [0, 1000]]
        assert tuple(grid.output_shape) == (300, 1000, 1000)
        assert grid.native_origins[0] == [0, 64, 128, 172]   # 172 = 300 - 128, flush with the face
    else:
        assert not grid.covers_full_box
        assert grid.native_box() == [[22, 278], [52, 948], [52, 948]]     # centred, 256 and 896
        assert tuple(grid.output_shape) == (256, 896, 896)
    for axis in range(3):
        starts = [native[axis] for native, _ in grid.tiles]
        assert [min(starts), max(starts) + grid.read[axis]] == grid.native_box()[axis]


def test_volume_grid_quarter_step_rounds_reads_and_keeps_tiles_on_the_truth_region():
    """The covering invariant of the test below, at a quarter-window step.

    Reads are rounded UP to a multiple of the step count (71 -> 72, 342 -> 344), so every native
    stride is whole and the tiles and `native_box()` still describe one region.
    """
    class FakeInfo:
        img_spatial_axes = "zyx"
        lbl_spatial_axes = "zyx"
        lbl_axes = "zyx"
        bounding_box = np.array([[0, 100], [0, 1024], [0, 1024]])
        img_level_voxels = {0: [29.0, 6.0, 6.0]}
        lbl_level_voxels = {0: [29.0, 6.0, 6.0]}

        class scales:
            chosen_levels = [0]
            label_chosen_levels = [0]
            read_shapes = [np.array([71, 342, 342])]

    from prediction.grid import VolumeGrid

    grid = VolumeGrid.__new__(VolumeGrid)
    grid.volume = None
    grid.patch = [256, 256, 256]
    grid.info = FakeInfo()
    grid.axes = "zyx"
    grid.rank = 3
    grid.image_level = 0
    grid.label_level = 0
    grid.image_voxel = FakeInfo.img_level_voxels[0]
    grid.steps_per_patch = 4
    VolumeGrid._resolve_geometry(grid, None, "fake")

    assert grid.read == [72, 344, 344]
    assert grid.output_origins[1][:3] == [0, 64, 128]
    assert grid.native_origins[1][:3] == [0, 86, 172]
    assert grid.native_origins[0] == [0, 18]                 # 100 slices, 72-slice tiles, stride 18
    counts = [len(o) for o in grid.native_origins]
    assert len(grid.tiles) == counts[0] * counts[1] * counts[2]
    tiles = grid.tiles
    for axis in range(3):
        starts = [native[axis] for native, _ in tiles]
        low, high = min(starts), max(starts) + grid.read[axis]
        assert [low, high] == grid.native_box()[axis]


def test_tiles_and_ground_truth_cover_the_same_region():
    """The invariant whose violation invalidated a whole scoring run.

    `VolumeGrid` decides a region once and two things then read from it: the image tiles, and the
    ground truth. They must be the same region. When centring was added to improve coverage, the
    tiles moved to the middle of the annotated box and `read_ground_truth` was left reading from its
    low corner -- a ~40-voxel offset between prediction and truth. Nothing raised. The scores were
    plausible and meaningless, and every test in the suite still passed: the reader parity tests
    compared image reads against miao, the oracle test compared the ground truth against itself, and
    the synthetic fixtures had no bounding box and so no offset to get wrong.

    Checked without touching a store, so it costs nothing and cannot be skipped for want of data.
    """
    class FakeInfo:
        img_spatial_axes = "zyx"
        lbl_spatial_axes = "zyx"
        lbl_axes = "zyx"
        # A box whose extent does not divide the stride, so the lattice must shrink and therefore
        # has somewhere to be centred. Kasthuri's shape: 100 native z slices, one 72-slice tile.
        bounding_box = np.array([[0, 100], [0, 1024], [0, 1024]])
        img_level_voxels = {0: [29.0, 6.0, 6.0]}
        lbl_level_voxels = {0: [29.0, 6.0, 6.0]}

        class scales:
            chosen_levels = [0]
            label_chosen_levels = [0]
            read_shapes = [np.array([71, 342, 342])]

    from prediction.grid import VolumeGrid

    grid = VolumeGrid.__new__(VolumeGrid)          # geometry only; no store is opened
    grid.volume = None
    grid.patch = [256, 256, 256]
    grid.info = FakeInfo()
    grid.axes = FakeInfo.img_spatial_axes
    grid.rank = 3
    grid.image_level = 0
    grid.label_level = 0
    grid.image_voxel = FakeInfo.img_level_voxels[0]
    VolumeGrid._resolve_geometry(grid, None, "fake")

    assert grid.native_offsets != [0, 0, 0], "the fixture must actually need centring"

    # The region the image tiles cover, per axis, from the tiles themselves.
    tiles = grid.tiles
    for axis in range(3):
        starts = [native[axis] for native, _ in tiles]
        low, high = min(starts), max(starts) + grid.read[axis]
        declared = grid.native_box()[axis]
        assert [low, high] == declared, (
            f"axis {axis}: tiles cover [{low}, {high}) but native_box says {declared}. Ground "
            "truth is read from native_box, so prediction and truth would describe different "
            "regions and every score would be meaningless."
        )


# ---------------------------------------------------------------------------------------------
# The VolumePredictor dispatch. These protect the dense path: every scored run in this repo was
# produced by `predict_volume`, and the dispatch must be a pure wrapper around it.
# ---------------------------------------------------------------------------------------------


class _FakeGrid:
    """Enough of `VolumeGrid` for `predict_volume`: a patch, two overlapping tiles, a fixed read."""

    patch = [8, 8, 8]
    context_levels: tuple[dict[str, Any], ...] = ()     # single-scale: no coarser levels
    output_shape = (12, 8, 8)
    effective_voxel = [1.0, 1.0, 1.0]
    axes = "zyx"
    box_coverage = 1.0

    def __init__(self, seed: int = 0) -> None:
        generator = np.random.default_rng(seed)
        self._tiles = [((0, 0, 0), (0, 0, 0)), ((4, 0, 0), (4, 0, 0))]
        self._reads = {origin: generator.random((8, 8, 8), dtype=np.float32)
                       for origin, _ in self._tiles}

    @property
    def tiles(self):
        return list(self._tiles)

    def image_handle(self):
        return None

    def read_image(self, handle, origin):
        return self._reads[tuple(origin)]


class _SingleScale:
    """An encoder's `prepare_input` as every single-scale 3D encoder has it."""

    def prepare_input(self, batch, axes):
        from models.base import single_scale_volumes

        return single_scale_volumes(self, batch, axes)


class _DenseAlgorithm:
    """A dense-output strategy in miniature: three channels of a deterministic function."""

    encoder: Any = _SingleScale()
    prediction_kind = "affinity"
    prediction_channels = 3
    squash_convention = "sigmoid(0.2 * logit)"
    input_axes = "lczyx"                         # trained in the fake grid's own order
    offsets = ((1, 0, 0), (0, 1, 0), (0, 0, 1))

    def volume_predictor(self):
        return None

    def logits(self, volumes):
        x = volumes[:, 0]
        return torch.stack([x, x * 2 - 1, -x], dim=1)

    @staticmethod
    def squash(logits):
        return torch.sigmoid(0.2 * logits)


@pytest.mark.unit
def test_the_dense_predictor_is_byte_identical_to_the_bare_dense_path():
    from prediction.dense import DensePredictor, predict_volume

    algorithm = _DenseAlgorithm()
    device = torch.device("cpu")
    direct = predict_volume(algorithm, _FakeGrid(), device)
    wrapped = DensePredictor(algorithm).run(_FakeGrid(), device)

    assert wrapped.array.dtype == direct.dtype == np.float16
    assert np.array_equal(wrapped.array, direct), "the wrapper must not touch the numbers"
    assert wrapped.kind == "affinity"
    assert wrapped.attrs == {
        "convention": "sigmoid(0.2 * logit), blended in that space",
        "channels": 3,
        "model_axes": "zyx",
        "offsets": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    }


class _ClassScores(_DenseAlgorithm):
    """Five classes scored from the input, so the winning class changes from voxel to voxel."""

    prediction_kind = "class_scores"
    prediction_channels = 5
    squash_convention = "softmax over classes"

    def logits(self, volumes):
        x = volumes[:, 0]
        return torch.stack([torch.sin(7 * k * x + k) for k in range(5)], dim=1)

    @staticmethod
    def squash(logits):
        return torch.softmax(logits, dim=1)


@pytest.mark.unit
def test_argmax_ranks_the_blended_scores_without_blending_them():
    """`--argmax` writes the argmax of the float32 blended mean -- the two fake tiles overlap, so
    the blend matters -- as uint8, kind class_labels."""
    from prediction.dense import DensePredictor, accumulate, predict_volume

    algorithm, device, grid = _ClassScores(), torch.device("cpu"), _FakeGrid()
    total, weight, _ = accumulate(algorithm, grid, device, (0, 0, 0), grid.output_shape,
                                  progress=False)
    expected = (total.numpy() / weight.numpy()).argmax(axis=0)

    labels = predict_volume(algorithm, _FakeGrid(), device, argmax=True)
    assert labels.dtype == np.uint8 and labels.shape == grid.output_shape
    assert np.array_equal(labels, expected)
    assert len(np.unique(labels)) > 1, "a constant labelling would pass for the wrong reason"

    wrapped = DensePredictor(algorithm, argmax=True).run(_FakeGrid(), device)
    assert np.array_equal(wrapped.array, labels)
    assert wrapped.kind == "class_labels"
    assert wrapped.attrs == {
        "convention": "argmax of the softmax over classes, blended in that space",
        "classes": 5,
        "background_id": 0,
        "model_axes": "zyx",
    }


@pytest.mark.unit
def test_argmax_classes_matches_numpy_across_slabs_and_widens_past_256_classes():
    from prediction.dense import argmax_classes

    rng = np.random.default_rng(0)
    few = rng.random((3, 37, 2, 5), dtype=np.float32)       # slabs of 2 rows, the last of 1
    assert argmax_classes(torch.from_numpy(few)).dtype == np.uint8
    assert np.array_equal(argmax_classes(torch.from_numpy(few)), few.argmax(axis=0))
    many = rng.random((300, 5, 2, 2), dtype=np.float32)
    assert argmax_classes(torch.from_numpy(many)).dtype == np.uint16
    assert np.array_equal(argmax_classes(torch.from_numpy(many)), many.argmax(axis=0))


class _LatticeGrid(_FakeGrid):
    """Tiles half a window apart on every axis, so that a voxel sums up to eight of them."""

    output_shape = (16, 12, 12)

    def __init__(self, seed: int = 0) -> None:
        generator = np.random.default_rng(seed)
        starts = [range(0, extent - 8 + 1, 4) for extent in self.output_shape]
        self._tiles = [((z, y, x), (z, y, x)) for z, y, x in itertools.product(*starts)]
        self._reads = {origin: generator.random((8, 8, 8), dtype=np.float32)
                       for origin, _ in self._tiles}


def _host_sums(algorithm, grid, device, low, shape):
    """`accumulate` as it was until 2026-12-19: every tile copied to the host and added there in
    numpy. Each artifact made before then holds this arithmetic."""
    from prediction.dense import overlapping

    channels = int(algorithm.prediction_channels)
    total = np.zeros((channels, *shape), dtype=np.float32)
    weight = np.zeros((1, *shape), dtype=np.float32)
    single = blend_weight(tuple(grid.patch))[None]
    for native, out in overlapping(grid.tiles, grid.patch, low, shape):
        batch = torch.from_numpy(grid.read_image(None, native)[None, None, None]).to(device)
        volumes = algorithm.encoder.prepare_input(batch, "lczyx")
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
            logits = algorithm.logits(volumes)
        stored = algorithm.squash(logits.float())[0].cpu().numpy()
        inside = tuple(slice(max(o, lo) - o, min(o + p, lo + s) - o)
                       for o, p, lo, s in zip(out, grid.patch, low, shape, strict=True))
        window = tuple(slice(max(o, lo) - lo, min(o + p, lo + s) - lo)
                       for o, p, lo, s in zip(out, grid.patch, low, shape, strict=True))
        part = (slice(None), *inside)
        total[(slice(None), *window)] += stored[part] * single[part]
        weight[(slice(None), *window)] += single[part]
    return total, weight


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA device"))]


@pytest.mark.unit
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("strategy", [_DenseAlgorithm, _ClassScores])
@pytest.mark.parametrize("low, shape", [((0, 0, 0), (16, 12, 12)), ((3, 2, 1), (9, 7, 10))])
def test_sums_kept_on_the_device_are_the_hosts_bit_for_bit(device, strategy, low, shape):
    """The sums moved from numpy on the host to the model's device, where the tiles are. The
    numbers must not have moved with them: the sums, their float16 mean and the labelling they
    imply, over the whole lattice and over a box that cuts through its tiles."""
    from prediction.dense import accumulate, argmax_classes, blend

    device, grid = torch.device(device), _LatticeGrid()
    total, weight, tiles = accumulate(strategy(), grid, device, low, shape, progress=False)
    host_total, host_weight = _host_sums(strategy(), grid, device, low, shape)

    assert total.device.type == device.type and tiles == 12
    assert np.array_equal(total.cpu().numpy().view(np.uint32), host_total.view(np.uint32))
    assert np.array_equal(weight.cpu().numpy(), host_weight)
    mean = (host_total / np.maximum(host_weight, 1e-8)).astype(np.float16)
    assert np.array_equal(blend(total, weight).view(np.uint16), mean.view(np.uint16))
    assert np.array_equal(argmax_classes(total), host_total.argmax(axis=0))


@pytest.mark.unit
@pytest.mark.parametrize("device", DEVICES)
def test_blend_and_argmax_round_and_break_ties_as_numpy_does(device):
    """What a lattice of sigmoids never shows: a voxel no tile reached (weight 0), means beyond
    float16's range and below its precision, and classes that tie."""
    from prediction.dense import argmax_classes, blend

    rng = np.random.default_rng(1)
    size = (4, 33, 6, 5)
    total = (rng.standard_normal(size) * 10.0 ** rng.integers(-9, 9, size)).astype(np.float32)
    weight = rng.integers(0, 5, (1, *size[1:])).astype(np.float32)
    with np.errstate(over="ignore"):
        expected = (total / np.maximum(weight, 1e-8)).astype(np.float16)
    assert (weight == 0).any() and np.isinf(expected).any() and (expected == 0).any()
    blended = blend(torch.from_numpy(total).to(device), torch.from_numpy(weight).to(device))
    assert np.array_equal(blended.view(np.uint16), expected.view(np.uint16))

    ties = rng.integers(0, 3, (5, *size[1:])).astype(np.float32)
    assert np.array_equal(argmax_classes(torch.from_numpy(ties).to(device)), ties.argmax(axis=0))


@pytest.mark.unit
def test_a_box_too_large_for_the_gpu_is_refused_with_the_way_out(monkeypatch):
    """CUDA's own error names neither the sums that filled the card nor `--block`."""
    from prediction.dense import predict_volume

    class _Full(_DenseAlgorithm):
        def logits(self, volumes):
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 128.00 GiB.")

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(
        name="NVIDIA A100-SXM4-80GB", total_memory=80 * 2**30))
    with pytest.raises(SystemExit, match=r"A100-SXM4-80GB ran out of memory.*80 GiB.*--block N"):
        predict_volume(_Full(), _FakeGrid(), torch.device("cpu"))


@pytest.mark.unit
def test_tiles_are_read_in_order_and_one_ahead():
    """The next tile is read while the model runs the current one, and no tile beyond it."""
    from prediction.dense import read_ahead

    started: list[int] = []

    def read(item):
        started.append(item)
        if item == 3:
            raise OSError("unreadable")
        return item * 10

    reads = read_ahead(read, range(5))
    assert next(reads) == 0 and 2 not in started
    assert next(reads) == 10 and 3 not in started
    assert next(reads) == 20
    with pytest.raises(OSError, match="unreadable"):
        next(reads)
    assert started == [0, 1, 2, 3, 4]              # 4 was being read when 3 was found unreadable
    assert list(read_ahead(read, [])) == []


@pytest.mark.unit
def test_argmax_is_refused_for_channels_that_are_not_classes():
    from prediction.dense import DensePredictor

    with pytest.raises(SystemExit, match="ranks class scores.*'affinity'"):
        DensePredictor(_DenseAlgorithm(), argmax=True)


@pytest.mark.unit
@pytest.mark.parametrize("flags, message", [
    (["--no-truth", "--truth-only"], "would write nothing"),
    (["--argmax", "--truth-only"], "makes none"),
])
def test_output_flags_that_contradict_each_other_are_refused(tmp_path, monkeypatch, flags, message):
    import predict

    monkeypatch.setattr("sys.argv", ["predict.py", str(tmp_path), "--data-config",
                                     str(tmp_path / "unread.yaml"), "--out", str(tmp_path / "out"),
                                     *flags])
    with pytest.raises(SystemExit, match=message):
        predict.main()


@pytest.mark.unit
def test_volumes_without_labels_need_no_truth_and_are_told_before_the_model_loads(
    tmp_path, monkeypatch
):
    import yaml

    import predict

    config = tmp_path / "unlabeled.yaml"
    config.write_text(yaml.safe_dump({
        "resolutions": [[8.0, 8.0, 8.0]], "output_axes": "lczyx", "patch_size": [64, 64, 64],
        "volumes": [{"name": "a", "path": str(tmp_path / "a.zarr"), "image_key": "raw",
                     "format": "zarr2"}],
    }))
    argv = ["predict.py", str(tmp_path / "no_run"), "--data-config", str(config),
            "--out", str(tmp_path / "out")]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit, match="no label_key.*--no-truth"):
        predict.main()
    assert not (tmp_path / "out").exists()
    # With the flag the run gets past the check, as far as looking for the model.
    monkeypatch.setattr("sys.argv", [*argv, "--no-truth"])
    with pytest.raises(FileNotFoundError, match="resolved_config.json"):
        predict.main()


@pytest.mark.unit
def test_without_truth_only_the_prediction_is_written(tmp_path, monkeypatch):
    import predict
    from prediction.types import VolumePrediction

    class _Grid:
        rank = 3
        reads = 0

        def read_ground_truth(self):
            _Grid.reads += 1
            return np.zeros((4, 4, 4), dtype=np.int64)

    class _Predictor:
        def run(self, grid, device):
            return VolumePrediction(np.zeros((4, 4, 4), np.uint8), "class_labels", {})

    written: list[Path] = []
    monkeypatch.setattr(predict, "resolve_patch", lambda *args: [4, 4, 4])
    monkeypatch.setattr(predict, "VolumeGrid", lambda *args, **kwargs: _Grid())
    monkeypatch.setattr(predict, "ome_geometry", lambda grid: {})
    monkeypatch.setattr(predict, "shared_attrs", lambda *args: {})
    monkeypatch.setattr(predict, "write_ome_artifact",
                        lambda path, array, **kwargs: written.append(path) or path)
    run = (None, "v", tmp_path, tmp_path, tmp_path / "c.yaml", 0, {}, _Predictor(),
           torch.device("cpu"), None)

    predict.run_volume(*run, write_truth=False)
    assert written == [tmp_path / "v.zarr"] and _Grid.reads == 0
    predict.run_volume(*run)
    assert written[1:] == [tmp_path / "v.zarr", tmp_path / "v.gt.zarr"] and _Grid.reads == 1


@pytest.mark.unit
def test_axes_are_matched_by_name_and_an_affinity_channel_follows_its_axis():
    from prediction.grid import AxisOrder

    order = AxisOrder("zyx", "xyz")                 # a z, y, x store; a model trained x, y, z
    store = np.arange(2 * 3 * 4).reshape(2, 3, 4)          # z = 2, y = 3, x = 4
    assert order.to_model(store).shape == (4, 3, 2)
    assert np.array_equal(order.to_storage(order.to_model(store)), store)
    assert order.shape_to_storage((4, 3, 2)) == (2, 3, 4)
    six = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (10, 0, 0), (0, 10, 0), (0, 0, 10))
    # The model's +z channel (2) is the store's first axis, and so on.
    assert order.channel_order(six) == [2, 1, 0, 5, 4, 3]
    same = AxisOrder("xyz", "xyz")
    assert same.to_model(store) is store and same.channel_order(six) == list(range(6))
    with pytest.raises(SystemExit, match="not the same axes"):
        AxisOrder("zyx", "xyc")
    with pytest.raises(SystemExit, match="no counterpart"):
        order.channel_order(((1, 0, 0), (0, 1, 0), (0, 0, 3)))


class _StoreZYX:
    """One tile over a 6 x 8 x 10 store laid out z, y, x -- not the order the model trained in."""

    patch = [6, 8, 10]
    context_levels = ()
    output_shape = (6, 8, 10)
    effective_voxel = [1.0, 1.0, 1.0]
    axes = "zyx"
    box_coverage = 1.0

    def __init__(self) -> None:
        self.read = np.random.default_rng(0).random((6, 8, 10), dtype=np.float32)

    @property
    def tiles(self):
        return [((0, 0, 0), (0, 0, 0))]

    def image_handle(self):
        return None

    def read_image(self, handle, origin):
        return self.read


class _Directional:
    """Trained on x, y, z: each channel the input minus its neighbour along one of ITS axes."""

    encoder = _SingleScale()
    prediction_kind = "affinity"
    prediction_channels = 6
    squash_convention = "identity"
    input_axes = "lcxyz"
    offsets = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0), (0, 2, 0), (0, 0, 2))

    def __init__(self) -> None:
        self.seen: list[torch.Tensor] = []

    def volume_predictor(self):
        return None

    def logits(self, volumes):
        self.seen.append(volumes.clone())
        x = volumes[:, 0]
        return torch.stack([x - torch.roll(x, -distance, dims=1 + axis)
                            for distance in (1, 2) for axis in range(3)], dim=1)

    @staticmethod
    def squash(logits):
        return logits


@pytest.mark.unit
def test_a_tile_reaches_the_model_in_its_training_order_and_returns_in_the_stores():
    """A model trained on x, y, z tiles, a store laid out z, y, x: the model must be handed the tile
    transposed, as miao handed it every training sample, and its channels must come back meaning
    "along the store's axis i" -- the layout an affinity artifact promises mutex watershed."""
    from prediction.dense import predict_volume

    grid, algorithm = _StoreZYX(), _Directional()
    out = predict_volume(algorithm, grid, torch.device("cpu"))
    assert torch.equal(algorithm.seen[0][0, 0], torch.from_numpy(grid.read.transpose(2, 1, 0)))
    assert out.shape == (6, 6, 8, 10)
    for channel, (distance, axis) in enumerate((d, a) for d in (1, 2) for a in range(3)):
        expected = grid.read - np.roll(grid.read, -distance, axis=axis)
        assert np.allclose(out[channel], expected, atol=2e-3), f"channel {channel}"


@pytest.mark.unit
def test_dispatch_prefers_the_strategy_s_own_predictor_and_falls_back_to_dense():
    from prediction.dense import DensePredictor, select_predictor

    assert isinstance(select_predictor(_DenseAlgorithm()), DensePredictor)

    class _Own:
        def run(self, grid, device):
            raise AssertionError("not called here")

    class _WithOwn(_DenseAlgorithm):
        def volume_predictor(self):
            return _Own()

    assert isinstance(select_predictor(_WithOwn()), _Own)


@pytest.mark.unit
def test_a_strategy_with_neither_predictor_nor_dense_protocol_is_refused_up_front():
    from prediction.dense import select_predictor

    class _Neither:
        def volume_predictor(self):
            return None

    with pytest.raises(SystemExit, match=r"lacks \['logits'.*volume_predictor"):
        select_predictor(_Neither())


@pytest.mark.unit
def test_overrides_patch_the_resolved_record_and_refuse_what_the_run_never_had():
    from engine.rebuild import apply_overrides

    # Real registered names: the key check is against what the class accepts, so that a knob
    # added after a run was trained can still be set on that run's checkpoint.
    resolved = {
        "algorithm": {"name": "promptable_seg", "kwargs": {"pred_iou_thresh": 0.88,
                                                          "prefer": "part"}},
        "model": {"name": "dinov3_vit3d", "kwargs": {"use_fa4": True}},
        "data": {"name": "d", "kwargs": {}},
    }
    patched = apply_overrides(
        resolved,
        ["algorithm.pred_iou_thresh=0.7", 'algorithm.prefer="whole"', "model.use_fa4=false"],
    )
    assert patched["algorithm"]["kwargs"] == {"pred_iou_thresh": 0.7, "prefer": "whole"}
    assert patched["model"]["kwargs"] == {"use_fa4": False}
    # The caller's record is untouched: it is the run's history, not scratch space.
    assert resolved["algorithm"]["kwargs"]["pred_iou_thresh"] == 0.88

    with pytest.raises(SystemExit, match="accepts no 'typo'"):
        apply_overrides(resolved, ["algorithm.typo=1"])
    # Not in the run's record, but the class takes it: allowed, which is the whole point.
    later = apply_overrides(resolved, ["algorithm.nms_iou=0.6"])
    assert later["algorithm"]["kwargs"]["nms_iou"] == 0.6
    with pytest.raises(SystemExit, match="only"):
        apply_overrides(resolved, ["trainer.lr=1"])
    with pytest.raises(SystemExit, match="expected section.key=value"):
        apply_overrides(resolved, ["pred_iou_thresh=0.7"])
    with pytest.raises(SystemExit, match="not a TOML value"):
        apply_overrides(resolved, ["algorithm.prefer=whole"])  # an unquoted string


def _geometry_only_grid(chosen_levels, label_chosen_levels):
    """A `VolumeGrid` built without a store, as the tiles-vs-ground-truth test above does."""
    class FakeInfo:
        img_spatial_axes = "zyx"
        lbl_spatial_axes = "zyx"
        lbl_axes = "zyx"
        bounding_box = np.array([[0, 100], [0, 1024], [0, 1024]])
        img_level_voxels = {0: [29.0, 6.0, 6.0], 1: [58.0, 12.0, 12.0]}
        lbl_level_voxels = {0: [29.0, 6.0, 6.0]}

        class scales:
            read_shapes = [np.array([71, 342, 342])]

    FakeInfo.scales.chosen_levels = chosen_levels
    FakeInfo.scales.label_chosen_levels = label_chosen_levels

    from prediction.grid import VolumeGrid

    grid = VolumeGrid.__new__(VolumeGrid)
    grid.volume = None
    grid.patch = [256, 256, 256]
    grid.info = FakeInfo()
    grid.axes = FakeInfo.img_spatial_axes
    grid.rank = 3
    grid.image_level = int(chosen_levels[0])
    grid.label_level = (
        int(label_chosen_levels[0]) if label_chosen_levels is not None else None
    )
    grid.image_voxel = FakeInfo.img_level_voxels[grid.image_level]
    return grid


def test_an_ome_artifact_carries_the_lattice_geometry_and_its_attrs(tmp_path):
    """One level, axes in storage order, scale = lattice voxel, translation = first voxel's
    centre; the attrs on the group and again on the array."""
    import zarr

    from prediction.artifact import LEVEL, multiscales, write_ome_artifact

    labels = np.arange(2 * 3 * 4, dtype=np.uint32).reshape(2, 3, 4)
    path = write_ome_artifact(
        tmp_path / "v.zarr", labels, axes="zyx", voxel_nm=[8.0, 8.0, 8.0],
        translation_nm=[112.0, 504.0, 504.0], attrs={"kind": "instances", "background_id": 0},
    )
    group = zarr.open_group(str(path), mode="r")
    ome = dict(group.attrs)["ome"]
    assert ome["version"] == "0.5" and len(ome["multiscales"]) == 1
    (dataset,) = ome["multiscales"][0]["datasets"]
    assert dataset["path"] == LEVEL
    assert dataset["coordinateTransformations"] == [
        {"type": "scale", "scale": [8.0, 8.0, 8.0]},
        {"type": "translation", "translation": [112.0, 504.0, 504.0]},
    ]
    assert [a["name"] for a in ome["multiscales"][0]["axes"]] == ["z", "y", "x"]
    assert dict(group.attrs)["kind"] == "instances"
    assert dict(group[LEVEL].attrs)["kind"] == "instances"
    assert np.array_equal(group[LEVEL][:], labels) and group[LEVEL].dtype == np.uint32

    # A channel-first array gets a leading channel axis with unit scale.
    ms = multiscales("zyx", [8.0, 8.0, 8.0], [0.0, 0.0, 0.0], channels=True, name="a")
    assert ms["multiscales"][0]["axes"][0] == {"name": "c", "type": "channel"}
    transforms = ms["multiscales"][0]["datasets"][0]["coordinateTransformations"]
    assert transforms[0]["scale"] == [1.0, 8.0, 8.0, 8.0]
    with pytest.raises(ValueError, match="rank"):
        write_ome_artifact(tmp_path / "bad.zarr", np.zeros((2, 2)), axes="zyx", voxel_nm=[1, 1, 1],
                           translation_nm=[0, 0, 0], attrs={})


@pytest.mark.unit
def test_ome_geometry_places_the_first_lattice_voxel_by_the_stores_convention():
    """Lattice voxel 0 spans native voxels [low, low + v/e); its centre is low*v + (e - v)/2,
    plus the store's own level translation."""
    from types import SimpleNamespace

    from prediction.artifact import ome_geometry

    scales = {0: SimpleNamespace(translation_or_zeros=lambda: [0.0, 3.0, 0.0, 0.0])}  # c,z,y,x
    info = SimpleNamespace(image_meta=SimpleNamespace(scales=scales), img_spatial_idx=[1, 2, 3])
    grid = SimpleNamespace(
        info=info, image_level=0, axes="zyx",
        image_voxel=[29.0, 6.0, 6.0],            # kasthuri's native voxel
        effective_voxel=[8.0, 8.0, 8.0],         # the 8 nm lattice
        native_box=lambda: [[14, 86], [84, 939], [84, 939]],
    )
    g = ome_geometry(grid)
    assert g["axes"] == "zyx" and g["voxel_nm"] == [8.0, 8.0, 8.0]
    # z: 14 * 29 + (8 - 29) / 2 + 3;  y, x: 84 * 6 + (8 - 6) / 2
    assert g["translation_nm"] == pytest.approx([14 * 29 - 10.5 + 3.0, 84 * 6 + 1.0, 84 * 6 + 1.0])


@pytest.mark.unit
def test_labellings_are_written_as_the_narrowest_unsigned_type():
    """Neuroglancer has no int64; uint32 holds nearly every labelling and uint64 the rest."""
    from predict import unsigned_labels

    small = np.array([[0, 3], [7, 2**32 - 1]], dtype=np.int64)
    assert unsigned_labels(small).dtype == np.uint32
    assert np.array_equal(unsigned_labels(small), small)
    huge = np.array([0, 2**40], dtype=np.int64)          # a 64-bit hemibrain body id
    assert unsigned_labels(huge).dtype == np.uint64
    assert int(unsigned_labels(huge)[1]) == 2**40
    already = np.array([1, 2], dtype=np.uint32)
    assert unsigned_labels(already) is already
    with pytest.raises(ValueError, match="negative"):
        unsigned_labels(np.array([-1, 4], dtype=np.int64))
    with pytest.raises(TypeError, match="integer"):
        unsigned_labels(np.array([0.5]))


@pytest.mark.unit
def test_a_volume_without_labels_still_gets_a_lattice():
    """Pseudo-labelling tiles unlabeled volumes: no `label_key`, so no label level to resolve.

    Mirrors the `label_level` branch in `VolumeGrid.__init__`; `read_ground_truth` is where the
    absence of labels is reported, and only when someone asks for them.
    """
    from prediction.grid import VolumeGrid

    grid = _geometry_only_grid(chosen_levels=[0], label_chosen_levels=None)
    VolumeGrid._resolve_geometry(grid, None, "unlabeled")
    assert grid.label_level is None
    assert len(grid.tiles) > 0


@pytest.mark.parametrize(("offset", "expected"), [
    # lmd's pyramids: level 1's translation is (scale_1 - scale_0) / 2, so its voxel i covers
    # level-0 voxels 2i and 2i + 1, and a box maps to [ceil(lo / 2), floor(hi / 2)).
    (-0.5, [[5, 505], [3, 403], [0, 300]]),
    # A level sharing level 0's origin: voxel i covers [2i - 1, 2i + 1) in level-0 coordinates,
    # so a voxel the box's edge cuts through is left out.
    (0.0, [[6, 505], [4, 403], [1, 300]]),
])
def test_a_coarser_level_is_tiled_in_its_own_voxels_inside_the_box(offset, expected):
    """A 4 nm store asked for 8 nm is read at level 1: the level-0 box must become level-1 voxels
    through the level's own origin, or every tile is read from twice its coordinate."""
    from prediction.grid import VolumeGrid

    class FakeInfo:
        img_spatial_axes = "zyx"
        bounding_box = np.array([[10, 1010], [6, 806], [0, 600]])

        class scales:
            read_shapes = [np.array([256, 256, 256])]

    grid = VolumeGrid.__new__(VolumeGrid)
    grid.info, grid.patch, grid.image_level = FakeInfo(), [256, 256, 256], 1
    grid.image_voxel = [8.0, 8.0, 8.0]
    grid.level_factor, grid.level_offset = [2.0] * 3, [offset] * 3
    VolumeGrid._resolve_geometry(grid, None, "fine-store")

    box = zip(grid.box_low, grid.box_extent, strict=True)
    assert [[low, low + extent] for low, extent in box] == expected
    # Every tile lies inside the level-0 box: level-1 voxel i spans reference coordinates
    # [2i - offset - 1, 2i - offset + 1), level-0 voxel j spans [j - 0.5, j + 0.5).
    for origin, _ in grid.tiles:
        for axis, o in enumerate(origin):
            low, high = FakeInfo.bounding_box[axis]
            assert low - 0.5 <= 2 * o - offset - 1 + 1e-9
            assert 2 * (o + grid.read[axis]) - offset - 1 <= high - 0.5 + 1e-9


def test_every_volume_in_the_config_is_predicted_unless_one_is_named():
    """`--volume` is optional: the data config already lists the split, so one command covers it."""
    from types import SimpleNamespace

    from predict import volumes_to_predict

    config = SimpleNamespace(volumes=[SimpleNamespace(name="a"), SimpleNamespace(name="b")])
    assert volumes_to_predict(config, None) == ["a", "b"]
    assert volumes_to_predict(config, "b") == ["b"]
    with pytest.raises(SystemExit, match="no volume named 'c'"):
        volumes_to_predict(config, "c")


# ----------------------------------------------------------------- multi-scale tiles


def _write_coarse_pair(root: Path, translation: float, dtype: str = "float32") -> np.ndarray:
    """`raw` with s0 at 1 nm (64^3), s1 at 2 nm and an independent s2 at 4 nm (16^3) placed at
    `translation`, level paths consecutive as `VolumeGrid._open` reads them.

    Random values, so a read from the wrong place cannot agree by accident; returns s2."""
    import json

    import zarr
    from zarr.storage import LocalStore

    rng = np.random.default_rng(5)
    raw = zarr.open_group(LocalStore(str(root)), mode="a", zarr_format=2).create_group("raw")
    levels = {"s0": rng.random((64, 64, 64)), "s1": rng.random((32, 32, 32)),
              "s2": rng.random((16, 16, 16))}
    if dtype == "uint8":
        levels = {k: (v * 200 + 30).astype("uint8") for k, v in levels.items()}
    for name, data in levels.items():
        array = raw.create_array(name, shape=data.shape, chunks=data.shape, dtype=dtype)
        array[:] = data.astype(dtype)
    coarse = [{"type": "scale", "scale": [4.0] * 3}]
    if translation:
        coarse.append({"type": "translation", "translation": [translation] * 3})
    (root / "raw" / ".zattrs").write_text(json.dumps({"multiscales": [{
        "version": "0.4",
        "axes": [{"name": a, "type": "space", "unit": "nanometer"} for a in "zyx"],
        "datasets": [
            {"path": "s0", "coordinateTransformations": [{"type": "scale", "scale": [1.0] * 3}]},
            {"path": "s1", "coordinateTransformations": [{"type": "scale", "scale": [2.0] * 3}]},
            {"path": "s2", "coordinateTransformations": coarse},
        ],
    }]}))
    return levels["s2"]


@pytest.mark.parametrize("translation", [0.0, 1.5], ids=["unshifted", "shifted"])
def test_the_coarser_levels_around_a_tile_are_what_miao_reads_around_it(tmp_path, translation):
    """Every level of a multi-scale tile is miao's own read for that sample, to the bit."""
    from miao.config import MiaoConfig
    from miao.dataset import VolumeDataset

    from prediction.grid import VolumeGrid

    _write_coarse_pair(tmp_path, translation)
    volume = {"name": "pair", "path": str(tmp_path), "image_key": "raw", "format": "zarr2",
              "bounding_box": [[0, 64], [0, 64], [0, 64]]}
    config = MiaoConfig(volumes=[volume], resolutions=[[1.0] * 3, [4.0] * 3],
                        output_axes="lczyx", patch_size=[8, 8, 8])
    grid = VolumeGrid(config, "pair", [8, 8, 8])
    assert len(grid.context_levels) == 1 and grid.context_levels[0]["level"] == 2
    handle, contexts = grid.image_handle(), grid.context_handles()

    sampler = VolumeDataset(config.model_copy(update={"sampling": "sequential", "overlap": 0}))
    for index in (0, 3, len(sampler) // 2, len(sampler) - 1):
        sample = sampler[index]
        origin = tuple(int(round(v)) for v in sample["bbox"].numpy()[0, 0])
        mine = grid.read_levels(handle, contexts, origin)
        theirs = sample["img"].numpy()[:, 0]
        assert mine.shape == theirs.shape == (2, 8, 8, 8)
        assert np.abs(mine - theirs).max() == 0.0, (index, origin)


def test_a_coarser_read_past_the_volume_is_raw_zero_before_normalising(tmp_path):
    """A corner tile's 4 nm context reaches 3 coarse voxels past the array on every axis: those
    are the raw value 0, normalised like any other, and the rest is the store's."""
    from miao.config import MiaoConfig, VolumeConfig

    from prediction.grid import VolumeGrid

    s2 = _write_coarse_pair(tmp_path, 0.0, dtype="uint8")
    volume: dict[str, Any] = {"name": "pair", "path": str(tmp_path), "image_key": "raw",
                              "format": "zarr2", "bounding_box": [[0, 64], [0, 64], [0, 64]],
                              "normalize_min": 40.0, "normalize_max": 200.0}
    clip = "normalize_clip" in VolumeConfig.model_fields
    if clip:
        volume["normalize_clip"] = False
    config = MiaoConfig(volumes=[volume], resolutions=[[1.0] * 3, [4.0] * 3],
                        output_axes="lczyx", patch_size=[8, 8, 8])
    grid = VolumeGrid(config, "pair", [8, 8, 8], cover_box=True)
    coarse = grid.read_levels(grid.image_handle(), grid.context_handles(), (0, 0, 0))[1]
    pad = normalize(np.zeros(1, np.uint8), np.dtype(np.uint8), 40.0, 200.0, clip=not clip)[0]
    assert pad == (pytest.approx(-0.25) if clip else 0.0)
    for axis in range(3):
        assert np.all(coarse[(slice(None),) * axis + (slice(0, 3),)] == pad), axis
    inside = normalize(s2[:5, :5, :5], np.dtype(np.uint8), 40.0, 200.0, clip=not clip)
    assert np.array_equal(coarse[3:, 3:, 3:], inside)


class _TwoLevelGrid(_FakeGrid):
    """`_FakeGrid` with one coarser level: each tile comes with its context, as `read_levels`."""

    context_levels = ({"level": 1, "read": [8, 8, 8], "factor": [4.0] * 3, "offset": [0.0] * 3},)

    def context_handles(self):
        return [None]

    def read_levels(self, handle, contexts, origin):
        tile = self._reads[tuple(origin)]
        return np.stack([tile, 1 - tile])


class _TwoLevels:
    """A two-level multi-scale encoder's `prepare_input`."""

    def prepare_input(self, batch, axes):
        from models.base import multi_scale_volumes

        return multi_scale_volumes(self, batch, axes, 2)


class _MultiScale(_DenseAlgorithm):
    """Insists on the (B, L, C, *patch) layout a multi-scale encoder consumes."""

    encoder = _TwoLevels()

    def logits(self, volumes):
        assert volumes.shape == (1, 2, 1, 8, 8, 8), volumes.shape
        return super().logits(volumes[:, 0] + 0 * volumes[:, 1])


def test_a_multi_scale_model_is_handed_every_level_around_each_tile():
    from prediction.dense import predict_volume

    device = torch.device("cpu")
    multi = predict_volume(_MultiScale(), _TwoLevelGrid(), device)
    single = predict_volume(_DenseAlgorithm(), _FakeGrid(), device)
    assert np.array_equal(multi, single)


class _OneLevel:
    """A multi-scale encoder built for a single level: it still consumes the level axis."""

    def prepare_input(self, batch, axes):
        from models.base import multi_scale_volumes

        return multi_scale_volumes(self, batch, axes, 1)


class _OneLevelScale(_DenseAlgorithm):
    encoder = _OneLevel()

    def logits(self, volumes):
        assert volumes.shape == (1, 1, 1, 8, 8, 8), volumes.shape
        return super().logits(volumes[:, 0])


def test_a_multi_scale_encoder_at_one_level_still_gets_its_level_axis():
    """The layout is the encoder's to decide (`prepare_input`), not the data config's levels."""
    from prediction.dense import predict_volume

    device = torch.device("cpu")
    one = predict_volume(_OneLevelScale(), _FakeGrid(), device)
    assert np.array_equal(one, predict_volume(_DenseAlgorithm(), _FakeGrid(), device))
