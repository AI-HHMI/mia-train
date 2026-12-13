"""Unit tests for initialising a model from weights trained elsewhere."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from models.dinov3_vit import DinoVisionTransformer
from models.dinov3_vit3d import DinoVisionTransformer3D
from utils.pretrained import (
    fold_input_standardisation,
    inflate_2d_to_3d,
    load_pretrained,
    read_state_dict,
)

DINO = dict(img_size=32, patch_size=8, embed_dim=96, depth=1, num_heads=4,
            pos_embed_rope_dtype="fp32")
# What the releases standardise their input with, as the upstream README gives it.
STATISTICS = {
    "lvd1689m": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "sat493m": ((0.430, 0.411, 0.296), (0.213, 0.156, 0.143)),
}


def _released_checkpoint(tmp_path, dataset="lvd1689m", **overrides):
    """A file structurally identical to a published DINOv3 release, named the way they are.

    The port kept upstream's attribute names, so a 2D model's own state dict has exactly the key
    names Meta ships -- which is what makes this a faithful stand-in without needing the (licence
    gated) weights themselves. The name matters too: it is how a release states the dataset, and
    so the input standardisation, it was pretrained with.
    """
    kwargs = {**DINO, "in_chans": 3, **overrides}
    model = DinoVisionTransformer(**kwargs)
    path = tmp_path / f"dinov3_vits8_pretrain_{dataset}-00000000.pth"
    torch.save(model.state_dict(), path)
    return path, model


# ---------------------------------------------------------------- inflation


def _section(volume_or_kernel: torch.Tensor) -> torch.Tensor:
    """(..., x, y) -> (..., y, x): an x, y plane as the 2D image whose rows are y and columns x."""
    return volume_or_kernel.transpose(-1, -2)


@pytest.mark.unit
def test_inflation_spreads_the_kernel_over_depth_and_normalises():
    weight = torch.randn(4, 1, 8, 8)
    out = inflate_2d_to_3d(weight, torch.Size((4, 1, 8, 8, 8)), "xyz")

    assert out.shape == (4, 1, 8, 8, 8)
    # Every z-slice carries 1/depth of the original, so summing over z returns it exactly, with the
    # 2D rows on y and columns on x.
    assert torch.allclose(_section(out.sum(dim=-1)), weight, atol=1e-6)
    assert torch.allclose(_section(out[..., 0]), weight / 8, atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize("spatial_axes", ["xyz", "xzy", "yxz", "yzx", "zxy", "zyx"])
def test_inflation_binds_depth_rows_and_columns_by_axis_name(spatial_axes):
    """Depth is z and the 2D kernel's rows and columns are y and x, whatever order the target's
    dims come in. It used to follow position, which under xyz spread the kernel along x."""
    torch.manual_seed(0)
    weight = torch.randn(4, 1, 8, 8)
    out = inflate_2d_to_3d(weight, torch.Size((4, 1, 8, 8, 8)), spatial_axes)
    as_zyx = out.permute(0, 1, *(2 + spatial_axes.index(axis) for axis in "zyx"))
    assert torch.allclose(as_zyx, weight.unsqueeze(2).expand(-1, -1, 8, -1, -1) / 8, atol=1e-7)


@pytest.mark.unit
def test_inflation_sums_rgb_down_to_one_channel():
    """A grey image is an RGB image with equal channels, so its response is the channel sum."""
    weight = torch.randn(4, 3, 8, 8)
    out = inflate_2d_to_3d(weight, torch.Size((4, 1, 8, 8, 8)), "xyz")
    assert torch.allclose(
        _section(out.sum(dim=-1)), weight.sum(dim=1, keepdim=True), atol=1e-6
    )


@pytest.mark.unit
def test_folding_the_standardisation_matches_standardising_the_input():
    # Float64, so the comparison checks the algebra rather than float32 summation order.
    torch.manual_seed(0)
    weight, bias = torch.randn(4, 3, 8, 8, dtype=torch.float64), torch.randn(4, dtype=torch.float64)
    mean, std = STATISTICS["sat493m"]
    image = torch.rand(1, 3, 16, 16, dtype=torch.float64)
    shape = (1, 3, 1, 1)
    standardised = (image - torch.tensor(mean, dtype=torch.float64).view(shape)) / torch.tensor(
        std, dtype=torch.float64
    ).view(shape)

    folded_weight, folded_bias = fold_input_standardisation(weight, bias, mean, std)
    expected = torch.nn.functional.conv2d(standardised, weight, bias, stride=8)
    got = torch.nn.functional.conv2d(image, folded_weight, folded_bias, stride=8)
    assert torch.allclose(got, expected, atol=1e-10)


@pytest.mark.unit
@pytest.mark.parametrize("dataset", sorted(STATISTICS))
def test_an_rgb_release_sees_a_grey_volume_as_its_standardised_image(tmp_path, dataset):
    """What inflation promises for the releases every [init] config loads: a volume constant along
    depth is embedded exactly as the 2D model embeds that picture -- given as RGB, standardised the
    way the release was trained -- on every slice. Averaging the channels without the statistics,
    as this used to, left the released ViT-L's stem tokens at cosine ~0.69 (LVD) and ~0.53 (SAT)
    to the 2D model's on a real NISB slice."""
    torch.manual_seed(0)
    path, model_2d = _released_checkpoint(tmp_path, dataset=dataset)
    model_3d = DinoVisionTransformer3D(in_chans=1, **DINO)
    report = load_pretrained(model_3d, path, inflate=True, skip=["rope_embed."])
    assert report.folded == ["patch_embed.proj.weight"] and report.folded_statistics == dataset

    mean, std = STATISTICS[dataset]
    image = torch.rand(1, 1, 32, 32)  # [0, 1], as miao's normalize delivers it
    rgb = (image.expand(-1, 3, -1, -1) - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(
        std
    ).view(1, 3, 1, 1)
    # Constant along z, each z-section the image I[y, x]; the 3D tokens come out (x, y, z).
    volume = _section(image).unsqueeze(-1).expand(-1, -1, -1, -1, 32).contiguous()
    with torch.no_grad():
        flat = model_2d.eval().patch_embed(rgb)
        solid = model_3d.eval().patch_embed(volume)

    for z in range(solid.shape[3]):
        assert torch.allclose(solid[0, :, :, z], flat[0].transpose(0, 1), atol=1e-5)


@pytest.mark.unit
def test_an_rgb_checkpoint_of_unknown_standardisation_is_refused(tmp_path):
    """Without the release's name there is no telling which statistics to fold in, and guessing
    would reproduce the mis-scaled stem this exists to prevent."""
    path, _ = _released_checkpoint(tmp_path)
    renamed = path.rename(tmp_path / "my_backbone.pth")
    model = DinoVisionTransformer3D(in_chans=1, **DINO)
    with pytest.raises(ValueError, match="input standardisation"):
        load_pretrained(model, renamed, inflate=True, skip=["rope_embed."])


@pytest.mark.unit
def test_inflation_rejects_a_larger_or_non_integer_in_plane_kernel():
    with pytest.raises(ValueError, match="in-plane kernel must match"):
        inflate_2d_to_3d(torch.randn(4, 1, 8, 8), torch.Size((4, 1, 16, 16, 16)), "xyz")  # larger
    with pytest.raises(ValueError, match="in-plane kernel must match"):
        inflate_2d_to_3d(torch.randn(4, 1, 12, 12), torch.Size((4, 1, 8, 8, 8)), "xyz")   # 1.5x


@pytest.mark.unit
def test_inflation_into_a_smaller_patch_sums_the_kernel_over_blocks():
    """16 -> 8: the pseudo-inverse resize for block-mean downsampling is the block SUM, and the
    resized kernel's response to a half-resolution patch equals the full kernel's response to the
    2x-upsampled (block-constant) patch."""
    torch.manual_seed(0)
    weight = torch.randn(4, 3, 16, 16)
    small = inflate_2d_to_3d(weight, torch.Size((4, 1, 8, 8, 8)), "xyz")
    full = inflate_2d_to_3d(weight, torch.Size((4, 1, 16, 16, 16)), "xyz")
    assert small.shape == (4, 1, 8, 8, 8)
    blocks = full.reshape(4, 1, 8, 2, 8, 2, 8, 2).sum(dim=(3, 5, 7))
    assert torch.allclose(small, blocks, atol=1e-6)

    patch = torch.randn(1, 1, 8, 8, 8)
    upsampled = torch.nn.functional.interpolate(patch, scale_factor=2, mode="nearest")
    response_small = torch.nn.functional.conv3d(patch, small)
    response_full = torch.nn.functional.conv3d(upsampled, full)
    assert torch.allclose(response_small, response_full, atol=1e-4)


@pytest.mark.unit
def test_a_2d_release_transfers_into_a_model_with_half_its_patch(tmp_path):
    """A patch-8 release into a patch-4 3D model (the arm3_p8 situation, scaled down)."""
    torch.manual_seed(0)
    path, _ = _released_checkpoint(tmp_path)                       # patch 8, RGB
    small = {**DINO, "patch_size": 4}
    model = DinoVisionTransformer3D(in_chans=1, pos_embed_rope_type="vanilla", **small)
    report = load_pretrained(model, path, inflate=True, skip=["rope_embed."])
    assert "patch_embed.proj.weight" in report.inflated
    assert model.patch_embed.proj.weight.shape == (96, 1, 4, 4, 4)
    tokens, grid = model.eval().patch_features(torch.rand(1, 1, 32, 32, 32))
    assert tuple(grid) == (8, 8, 8) and tokens.shape[-1] == 96


@pytest.mark.unit
def test_inflation_rejects_an_undefined_channel_mapping():
    with pytest.raises(ValueError, match="input channels"):
        inflate_2d_to_3d(torch.randn(4, 3, 8, 8), torch.Size((4, 2, 8, 8, 8)), "xyz")


@pytest.mark.unit
def test_inflating_into_an_algorithm_reads_the_axis_order_off_its_encoder(tmp_path):
    """`[init] target = "algorithm"` loads into the algorithm, where the kernel is
    `model.patch_embed.proj.weight`; the order comes from the encoder holding it."""
    torch.manual_seed(0)
    source = nn.Module()
    source.model = DinoVisionTransformer(**{**DINO, "in_chans": 1})
    path = tmp_path / "simmim_2d_run.pth"
    torch.save(source.state_dict(), path)

    algorithm = nn.Module()
    algorithm.model = DinoVisionTransformer3D(in_chans=1, **DINO)
    report = load_pretrained(algorithm, path, inflate=True, skip=["model.rope_embed."])

    kernel = algorithm.model.patch_embed.proj.weight
    assert report.inflated == ["model.patch_embed.proj.weight"]
    assert torch.equal(
        kernel, inflate_2d_to_3d(source.model.patch_embed.proj.weight, kernel.shape, "xyz")
    )


@pytest.mark.unit
def test_inflating_into_a_module_that_declares_no_axis_order_is_refused(tmp_path):
    """Which kernel dim is depth is a property of the model, not of the tensor's shape."""
    path, _ = _released_checkpoint(tmp_path, in_chans=1)

    class _Bare(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.patch_embed = nn.Module()
            self.patch_embed.proj = nn.Conv3d(1, 96, kernel_size=8, stride=8)

    with pytest.raises(ValueError, match="spatial_axes"):
        load_pretrained(_Bare(), path, inflate=True, strict=False)


@pytest.mark.unit
def test_inflated_patch_embedding_reproduces_the_2d_response(tmp_path):
    """The property the 1/depth normalisation exists for.

    A volume that is constant along z is the same picture on every slice, so its patch embedding
    should equal the 2D model's on that picture. A plain repeat would scale it by the patch depth
    and push the rest of the pretrained stack out of range.
    """
    torch.manual_seed(0)
    path, model_2d = _released_checkpoint(tmp_path, in_chans=1)
    model_3d = DinoVisionTransformer3D(in_chans=1, **DINO)
    load_pretrained(model_3d, path, inflate=True, skip=["rope_embed."])

    image = torch.rand(1, 1, 32, 32)
    # Constant along z, each z-section the image I[y, x]; the 3D tokens come out (x, y, z).
    volume = _section(image).unsqueeze(-1).expand(-1, -1, -1, -1, 32).contiguous()
    with torch.no_grad():
        flat = model_2d.eval().patch_embed(image)
        solid = model_3d.eval().patch_embed(volume)

    for z in range(solid.shape[3]):
        assert torch.allclose(solid[0, :, :, z], flat[0].transpose(0, 1), atol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize("normalize_coords", ["separate", "max", "min"])
def test_a_2d_release_one_patch_deep_is_the_2d_model(tmp_path, normalize_coords):
    """The whole network, not just the stem: superposition RoPE and inflation bind depth to z and
    the 2D rows and columns to y and x, so a volume one patch deep whose z-section is the image
    I[y, x] gives the 2D model's tokens on I. With depth bound by position instead, the kernel was
    spread along x and the 2D layout laid on y and z.

    One patch deep because only then is the comparison exact: the CLS and storage tokens appear
    once while a deeper volume repeats every in-plane patch, which reweights attention. No
    LayerScale, so the block's attention -- where RoPE acts -- contributes in full; and the image
    is not square, so it also pins which extent the model hands the RoPE as x and which as y. In
    every normalisation: one patch deep, z is the grid's shortest side, which "min" used to
    divide the in-plane coordinates by.
    """
    torch.manual_seed(0)
    options = dict(
        in_chans=1, n_storage_tokens=4, mask_k_bias=True,
        pos_embed_rope_normalize_coords=normalize_coords,
    )
    path, model_2d = _released_checkpoint(tmp_path, **options)
    model_3d = DinoVisionTransformer3D(pos_embed_rope_type="superposition", **options, **DINO)
    load_pretrained(model_3d, path, inflate=True, skip=["rope_embed."])

    image = torch.rand(1, 1, 24, 40)  # 3 patch rows (y) by 5 patch columns (x)
    volume = _section(image).unsqueeze(-1).expand(-1, -1, -1, -1, 8).contiguous()
    with torch.no_grad():
        flat = model_2d.eval().forward_features(image)
        solid = model_3d.eval().forward_features(volume)

    tokens_3d = solid["x_norm_patchtokens"].reshape(5, 3, -1)                  # (x, y)
    tokens_2d = flat["x_norm_patchtokens"].reshape(3, 5, -1).transpose(0, 1)
    assert torch.allclose(tokens_3d, tokens_2d, atol=1e-5)
    assert torch.allclose(solid["x_norm_clstoken"], flat["x_norm_clstoken"], atol=1e-5)


# ---------------------------------------------------------------- reading


@pytest.mark.unit
def test_reads_a_plain_state_dict_file(tmp_path):
    path, model = _released_checkpoint(tmp_path)
    assert set(read_state_dict(path)) == set(model.state_dict())


@pytest.mark.unit
@pytest.mark.parametrize("wrapper", ["model", "state_dict", "teacher"])
def test_digs_the_state_dict_out_of_a_wrapper(tmp_path, wrapper):
    path = tmp_path / "wrapped.pth"
    torch.save({wrapper: {"a": torch.zeros(2)}, "epoch": 7}, path)
    assert set(read_state_dict(path)) == {"a"}


@pytest.mark.unit
def test_rejects_a_file_with_no_tensors(tmp_path):
    path = tmp_path / "empty.pth"
    torch.save({"epoch": 7, "notes": "hello"}, path)
    with pytest.raises(ValueError, match="no tensors"):
        read_state_dict(path)


@pytest.mark.unit
def test_missing_checkpoint_names_the_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="no checkpoint at"):
        read_state_dict(tmp_path / "absent.pth")


# ---------------------------------------------------------------- loading


@pytest.mark.unit
def test_a_2d_release_transfers_into_the_3d_model(tmp_path):
    path, _ = _released_checkpoint(tmp_path, n_storage_tokens=4)
    model = DinoVisionTransformer3D(in_chans=1, n_storage_tokens=4, **DINO)

    report = load_pretrained(model, path, inflate=True, skip=["rope_embed."])

    assert report.inflated == ["patch_embed.proj.weight"]
    assert not report.mismatched and not report.unused
    # Every transformer weight has to have moved -- that is the point of pretraining.
    blocks = {name for name, _ in model.named_parameters() if name.startswith("blocks.")}
    assert blocks <= set(report.copied)
    assert "cls_token" in report.copied and "storage_tokens" in report.copied


@pytest.mark.unit
@pytest.mark.parametrize("rope", ["vanilla", "superposition"])
def test_both_rope_types_accept_a_2d_checkpoint(rope, tmp_path):
    """`rope_embed` buffers are derived from `base`, not learned, so neither type needs them."""
    path, _ = _released_checkpoint(tmp_path)
    model = DinoVisionTransformer3D(in_chans=1, pos_embed_rope_type=rope, **DINO)
    report = load_pretrained(model, path, inflate=True, skip=["rope_embed."])
    assert not report.mismatched
    assert torch.isfinite(model.eval()(torch.randn(1, 1, 32, 32, 32))).all()


@pytest.mark.unit
def test_superposition_depth_gate_stays_closed_after_a_2d_load(tmp_path):
    """A 2D checkpoint carries no depth information, so the gate must start at zero -- which makes
    the loaded model behave exactly as its 2D self until it learns otherwise."""
    path, _ = _released_checkpoint(tmp_path)
    model = DinoVisionTransformer3D(in_chans=1, pos_embed_rope_type="superposition", **DINO)
    load_pretrained(model, path, inflate=True, skip=["rope_embed."])
    assert model.rope_embed.depth_scale.detach().item() == 0.0


@pytest.mark.unit
def test_a_skip_that_would_discard_a_learned_parameter_is_refused(tmp_path):
    """At 3D->3D under superposition every rope tensor already fits, and `rope_embed.` also catches
    the learned depth gate: four runs restarted it at zero where their predecessors had learned
    0.05-0.28. Skipping the derived buffers alone keeps it."""
    source = DinoVisionTransformer3D(in_chans=1, pos_embed_rope_type="superposition", **DINO)
    with torch.no_grad():
        source.rope_embed.depth_scale.fill_(0.25)
    path = tmp_path / "stage_a.pth"
    torch.save(source.state_dict(), path)

    model = DinoVisionTransformer3D(in_chans=1, pos_embed_rope_type="superposition", **DINO)
    with pytest.raises(ValueError, match="rope_embed.depth_scale"):
        load_pretrained(model, path, skip=["rope_embed."])

    load_pretrained(model, path, skip=["rope_embed.periods", "rope_embed.depth_periods"])
    assert model.rope_embed.depth_scale.item() == pytest.approx(0.25)


@pytest.mark.unit
def test_rope_mismatch_without_skip_says_what_to_add(tmp_path):
    path, _ = _released_checkpoint(tmp_path)
    model = DinoVisionTransformer3D(in_chans=1, **DINO)
    with pytest.raises(ValueError, match=r'skip = \["rope_embed."\]'):
        load_pretrained(model, path, inflate=True)


@pytest.mark.unit
def test_patch_embed_mismatch_without_inflate_says_what_to_set(tmp_path):
    path, _ = _released_checkpoint(tmp_path)
    model = DinoVisionTransformer3D(in_chans=1, **DINO)
    with pytest.raises(ValueError, match="inflate_2d_to_3d = true"):
        load_pretrained(model, path, skip=["rope_embed."])


@pytest.mark.unit
def test_a_checkpoint_matching_nothing_is_an_error_not_a_silent_scratch_run(tmp_path):
    """The failure this guards against: a wrong prefix leaves the model at random init, and the
    resulting loss curve looks entirely normal."""
    path = tmp_path / "unrelated.pth"
    torch.save({"totally.different.key": torch.zeros(3)}, path)
    model = DinoVisionTransformer(in_chans=3, **DINO)
    with pytest.raises(ValueError, match="would have trained from scratch"):
        load_pretrained(model, path)


@pytest.mark.unit
def test_prefix_lifts_an_encoder_out_of_a_whole_algorithm_checkpoint(tmp_path):
    """A pretraining run checkpoints the algorithm, so the encoder sits under `model.` beside a
    decoder that a downstream task has no use for."""
    encoder = DinoVisionTransformer3D(in_chans=1, **DINO)
    algorithm = nn.Module()
    algorithm.model = encoder
    algorithm.decoder_head = nn.Linear(96, 512)  # the SSL objective's own, discarded here
    path = tmp_path / "ssl_run.pth"
    torch.save(algorithm.state_dict(), path)

    fresh = DinoVisionTransformer3D(in_chans=1, **DINO)
    report = load_pretrained(fresh, path, prefix="model.")

    assert not report.mismatched and not report.kept_initial
    assert all(not k.startswith("decoder") for k in report.copied)
    for name, tensor in fresh.state_dict().items():
        assert torch.equal(tensor, encoder.state_dict()[name]), name


@pytest.mark.unit
def test_non_strict_reports_mismatches_instead_of_raising(tmp_path):
    path, _ = _released_checkpoint(tmp_path)
    model = DinoVisionTransformer3D(in_chans=1, **DINO)
    report = load_pretrained(model, path, strict=False)

    assert report.mismatched, "the mismatches are still reported"
    assert report.copied, "and what did fit was still loaded"


@pytest.mark.unit
def test_non_strict_still_refuses_a_checkpoint_matching_nothing(tmp_path):
    """`strict = false` relaxes shapes and leftovers, not the scratch-run guard."""
    path = tmp_path / "unrelated.pth"
    torch.save({"totally.different.key": torch.zeros(3)}, path)
    model = DinoVisionTransformer(in_chans=3, **DINO)
    with pytest.raises(ValueError, match="would have trained from scratch"):
        load_pretrained(model, path, strict=False)


@pytest.mark.unit
def test_non_strict_still_prints_what_it_loaded(tmp_path, capsys):
    path, _ = _released_checkpoint(tmp_path)
    load_pretrained(DinoVisionTransformer3D(in_chans=1, **DINO), path, strict=False)
    out = capsys.readouterr().out
    assert "[init]" in out and "mismatched, kept at initial value" in out


@pytest.mark.unit
def test_a_string_skip_is_rejected(tmp_path):
    path, _ = _released_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="not a string"):
        load_pretrained(DinoVisionTransformer(in_chans=3, **DINO), path, skip="rope_embed.")


@pytest.mark.unit
def test_reads_back_a_distributed_checkpoint_directory(tmp_path):
    """A run saved by this repo is a DCP directory holding the whole algorithm.

    Laid out as `CheckpointManager` writes it: the algorithm's state under "model", the optimizer
    beside it, and the step counter as a loose tensor -- which must not be mistaken for the
    weights.
    """
    import torch.distributed.checkpoint as dcp

    encoder = DinoVisionTransformer3D(in_chans=1, **DINO)
    algorithm = nn.Module()
    algorithm.model = encoder
    algorithm.decoder_head = nn.Linear(96, 512)

    dcp.save(
        {
            "model": algorithm.state_dict(),
            "optim": {"state": {}},
            "train_state": {"step": torch.tensor(10)},
        },
        checkpoint_id=str(tmp_path / "step_10"),
    )

    fresh = DinoVisionTransformer3D(in_chans=1, **DINO)
    report = load_pretrained(fresh, tmp_path / "step_10", prefix="model.")

    assert not report.mismatched and not report.kept_initial
    assert all(not k.startswith("decoder") for k in report.copied)
    for name, tensor in fresh.state_dict().items():
        assert torch.equal(tensor, encoder.state_dict()[name]), name


@pytest.mark.unit
def test_leftover_checkpoint_tensors_are_an_error_by_default(tmp_path):
    """The silent failure this exists for.

    A released DINOv3 ViT has LayerScale and a masked key bias. A model configured without them
    loads every tensor it recognises, reports nothing wrong, and computes a different function
    from the one that was trained.
    """
    path, _ = _released_checkpoint(tmp_path, layerscale_init=1e-5, mask_k_bias=True)
    plain = DinoVisionTransformer(in_chans=3, **DINO)  # no layerscale, no masked bias

    with pytest.raises(ValueError, match="no home in this model"):
        load_pretrained(plain, path)


@pytest.mark.unit
def test_the_leftovers_name_the_setting_that_would_consume_them(tmp_path):
    path, _ = _released_checkpoint(tmp_path, layerscale_init=1e-5, mask_k_bias=True)
    plain = DinoVisionTransformer(in_chans=3, **DINO)

    with pytest.raises(ValueError, match="layerscale_init"):
        load_pretrained(plain, path)


@pytest.mark.unit
def test_a_correctly_configured_model_consumes_the_whole_checkpoint(tmp_path):
    path, _ = _released_checkpoint(tmp_path, layerscale_init=1e-5, mask_k_bias=True)
    matching = DinoVisionTransformer(
        in_chans=3, layerscale_init=1e-5, mask_k_bias=True, **DINO
    )
    report = load_pretrained(matching, path)
    assert not report.unused and not report.kept_initial and not report.mismatched


@pytest.mark.unit
def test_allow_unused_permits_a_checkpoint_that_holds_more(tmp_path):
    """Legitimate when the checkpoint really does carry more than this model wants."""
    path, _ = _released_checkpoint(tmp_path, layerscale_init=1e-5, mask_k_bias=True)
    plain = DinoVisionTransformer(in_chans=3, **DINO)

    report = load_pretrained(plain, path, allow_unused=True)
    assert report.unused and report.copied


@pytest.mark.unit
def test_prefix_filtered_keys_are_reported_not_silently_dropped(tmp_path):
    """A `prefix` narrow enough to discard tensors must say so.

    This is the one failure mode `load_pretrained` cannot raise on: the filter runs before any
    matching, so a key it removes is never a candidate to copy and never counts as `unused`
    either. Every other signal reads healthy -- "copied N, 0 unused" -- while the model trains
    with part of the checkpoint thrown away.

    It is not hypothetical. A pseudo-labelling arm meant to warm-start from the model that
    produced its labels ran with `prefix = "model."` against an algorithm checkpoint, which
    filtered out the trained affinity head and left the run relearning it from random.
    """
    path, _ = _released_checkpoint(tmp_path, layerscale_init=1e-5, mask_k_bias=True)
    model = DinoVisionTransformer(in_chans=3, layerscale_init=1e-5, mask_k_bias=True, **DINO)

    unfiltered = load_pretrained(model, path)
    assert not unfiltered.filtered_by_prefix
    assert "filtered out by prefix" not in unfiltered.summary(), (
        "a load with no prefix must read exactly as it always has"
    )

    # A prefix that matches only part of the checkpoint: everything else is silently discarded
    # unless it is reported.
    nested = tmp_path / "nested.pt"
    state = torch.load(path, map_location="cpu", weights_only=False)
    tensors = state["model"] if isinstance(state.get("model"), dict) else state
    torch.save(
        {f"enc.{k}": v for k, v in tensors.items()} | {"head.weight": torch.zeros(2, 2)}, nested
    )

    report = load_pretrained(model, nested, prefix="enc.")
    assert report.filtered_by_prefix == ["head.weight"]
    assert "1 filtered out by prefix" in report.summary()
    assert report.copied, "the prefix should still have matched the encoder"


# ---------------------------------------------------------------- shared tensors


class _TwoBranches(nn.Module):
    """Two branches holding one layer, the way muvit2's blocks hold one rotary embedding."""

    def __init__(self) -> None:
        super().__init__()
        shared = nn.Linear(4, 4)
        self.first = nn.Sequential(shared)
        self.second = nn.Sequential(shared)
        self.head = nn.Linear(4, 2)


@pytest.mark.unit
def test_a_checkpoint_that_repeats_a_shared_tensor_loads_it_as_one(tmp_path):
    """`state_dict` lists a shared layer under every branch and `named_parameters` once. Matched
    name by name, the second listing was a leftover, and a run's own checkpoint failed `[init]`."""
    torch.manual_seed(0)
    source, target = _TwoBranches(), _TwoBranches()
    assert set(source.state_dict()) - {name for name, _ in source.named_parameters()} == {
        "second.0.weight", "second.0.bias"
    }
    torch.save(source.state_dict(), tmp_path / "run.pth")

    report = load_pretrained(target, tmp_path / "run.pth")
    assert not report.unused and not report.kept_initial
    assert report.shared_copies == ["second.0.weight", "second.0.bias"]
    assert "2 further copies of shared tensors" in report.summary()
    for name, tensor in target.state_dict().items():
        assert torch.equal(tensor, source.state_dict()[name]), name


@pytest.mark.unit
def test_a_shared_tensor_loads_from_whichever_of_its_names_the_checkpoint_uses(tmp_path):
    torch.manual_seed(0)
    source, target = _TwoBranches(), _TwoBranches()
    state = {k: v for k, v in source.state_dict().items() if not k.startswith("first.")}
    torch.save(state, tmp_path / "other_name.pth")

    report = load_pretrained(target, tmp_path / "other_name.pth")
    assert not report.unused and not report.kept_initial
    assert torch.equal(target.first[0].weight, source.first[0].weight)


@pytest.mark.unit
def test_copies_of_a_shared_tensor_that_disagree_are_refused(tmp_path):
    """A checkpoint whose model kept the two apart computes another function than this one."""
    state = _TwoBranches().state_dict()
    state["second.0.weight"] = state["second.0.weight"] + 1.0
    torch.save(state, tmp_path / "untied.pth")

    with pytest.raises(ValueError, match="shares as one tensor"):
        load_pretrained(_TwoBranches(), tmp_path / "untied.pth", strict=False)
