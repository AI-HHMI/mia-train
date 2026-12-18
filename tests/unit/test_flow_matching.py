"""Unit tests for flow matching: the loss, the noise, the moving average and the sampler."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
import torch.utils.data as data

from algorithms.flow_matching import (
    MIN_NOISE_LEVEL,
    VALIDATION_NOISE_LEVELS,
    FlowMatching,
    unpatchify,
)
from algorithms.registry import AlgorithmRegistry
from algorithms.simmim import patchify
from data.base import BaseDataset
from engine.config import TrainerConfig
from engine.trainer import Trainer
from models.base import BaseModel
from models.dinov3_vit import DinoVisionTransformer
from models.dinov3_vit3d import DinoVisionTransformer3D
from models.vit import ViT3D
from utils.pretrained import load_pretrained

KINDS = ["dinov3_2d", "dinov3_3d", "vit3d"]
EVERY_ENCODER = pytest.mark.parametrize("kind", KINDS)
NEEDS_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _encoder(kind: str, **overrides: Any) -> BaseModel:
    if kind == "vit3d":
        plain: dict[str, Any] = dict(
            img_size=(16, 16, 16), patch_size=(8, 8, 8), in_channels=1, embed_dim=32, depth=2,
            num_heads=4, attention_backend="sdpa",
        )
        plain.update(overrides)
        return ViT3D(**plain)
    common: dict[str, Any] = dict(patch_size=8, in_chans=1, embed_dim=96, depth=2, num_heads=4,
                                  pos_embed_rope_dtype="fp32")
    common.update(overrides)
    if kind == "dinov3_2d":
        return DinoVisionTransformer(img_size=32, **common)
    return DinoVisionTransformer3D(img_size=16, **common)


def _axes(kind: str) -> str:
    return "lcxy" if kind == "dinov3_2d" else "lcxyz"


def _algorithm(kind: str = "dinov3_3d", *, encoder: BaseModel | None = None,
               **overrides: Any) -> FlowMatching:
    kwargs: dict[str, Any] = dict(input_axes=_axes(kind))
    kwargs.update(overrides)
    return FlowMatching(encoder if encoder is not None else _encoder(kind), **kwargs)


def _batch(kind: str, batch_size: int = 2) -> dict[str, torch.Tensor]:
    spatial = (32, 32) if kind == "dinov3_2d" else (16, 16, 16)
    return {"img": torch.rand(batch_size, 1, 1, *spatial)}


# ---------------------------------------------------------------- patches


@pytest.mark.unit
@pytest.mark.parametrize("rank", [2, 3])
def test_unpatchify_inverts_patchify(rank):
    patch, grid = (4,) * rank, (2,) * rank
    volumes = torch.randn(3, 2, *((8,) * rank))
    patches = patchify(volumes, patch)
    assert torch.equal(unpatchify(patches, patch, grid), volumes)


# ---------------------------------------------------------------- construction


@pytest.mark.unit
def test_registered_under_its_config_name():
    assert AlgorithmRegistry.get("flow_matching") is FlowMatching


@pytest.mark.unit
@EVERY_ENCODER
def test_one_algorithm_serves_every_single_scale_encoder(kind):
    algorithm = _algorithm(kind)
    rank = 2 if kind == "dinov3_2d" else 3
    assert algorithm.spatial_rank == rank
    assert algorithm.spatial_size == ((32, 32) if rank == 2 else (16, 16, 16))
    assert algorithm.head.out_features == math.prod(algorithm.patch_size) * algorithm.in_chans

    out = algorithm.training_step(_batch(kind))
    assert set(out) == {"loss", "mse"}
    assert torch.isfinite(out["loss"]) and torch.isfinite(out["mse"])


class _NoPatchFeatures(BaseModel):
    """A fixed patch grid, but no `patch_features`."""

    grid_size = (2, 2, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def flops(self, input_shape: tuple[int, ...]) -> int:
        return 0


class _NoGrid(BaseModel):
    """`patch_features`, but no fixed patch grid."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def flops(self, input_shape: tuple[int, ...]) -> int:
        return 0

    def patch_features(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
        return x, (1,)


@pytest.mark.unit
@pytest.mark.parametrize("encoder", [_NoPatchFeatures, _NoGrid])
def test_rejects_an_encoder_without_a_token_per_patch(encoder):
    with pytest.raises(TypeError, match="one token per patch"):
        FlowMatching(encoder(), input_axes="lcxyz")


@pytest.mark.unit
@pytest.mark.parametrize(
    "setting", [dict(noise_level_std=0.0), dict(noise_scale=0.0), dict(ema_decay=1.0)]
)
def test_rejects_settings_that_cannot_train(setting):
    with pytest.raises(ValueError, match=next(iter(setting))):
        _algorithm(**setting)


@pytest.mark.unit
def test_rejects_input_axes_contradicting_the_dataset():
    class _Dataset:
        sample_axes = "lcxyz"

    with pytest.raises(ValueError, match="contradicts"):
        FlowMatching(_encoder("dinov3_3d"), _Dataset(), input_axes="lcxy")


# ---------------------------------------------------------------- noise and loss


@pytest.mark.unit
def test_noise_levels_follow_the_logit_normal():
    torch.manual_seed(0)
    algorithm = _algorithm(noise_level_mean=0.8, noise_level_std=0.8)
    level = algorithm._noise_levels(200_000, torch.device("cpu"))
    assert level.shape == (200_000,)
    assert 0.0 < level.min() and level.max() < 1.0
    logit = torch.logit(level.double())
    assert logit.mean().item() == pytest.approx(0.8, abs=0.01)
    assert logit.std().item() == pytest.approx(0.8, abs=0.01)


@pytest.mark.unit
def test_noise_is_the_unit_gaussian_of_a_zero_to_one_range():
    torch.manual_seed(0)
    noise = _algorithm(noise_scale=2.0)._noise((200_000,), torch.device("cpu"))
    assert noise.mean().item() == pytest.approx(0.5, abs=0.01)
    assert noise.std().item() == pytest.approx(1.0, abs=0.01)  # 0.5 * noise_scale


@pytest.mark.unit
def test_the_blend_is_clean_at_level_zero_and_noise_at_level_one():
    volumes, noise = torch.rand(3, 1, 8, 8, 8), torch.randn(3, 1, 8, 8, 8)
    blend = FlowMatching._blend(volumes, noise, torch.tensor([0.0, 1.0, 0.25]))
    assert torch.equal(blend[0], volumes[0])
    assert torch.equal(blend[1], noise[1])
    assert torch.allclose(blend[2], 0.75 * volumes[2] + 0.25 * noise[2])


@pytest.mark.unit
def test_the_loss_is_the_velocity_loss_of_the_paper():
    """Written out as the reference code has it, with `t = 1 - s` and both velocities clipped."""
    torch.manual_seed(0)
    x, noise, x_pred = (torch.randn(4, 1, 8, 8, 8) for _ in range(3))
    level = torch.tensor([0.9, 0.5, 0.2, 0.01])  # the last one is below the clip
    z = FlowMatching._blend(x, noise, level)

    one_minus_t = level.reshape(-1, 1, 1, 1, 1).clamp_min(MIN_NOISE_LEVEL)
    velocity, predicted = (x - z) / one_minus_t, (x_pred - z) / one_minus_t
    reference = (velocity - predicted).pow(2).mean(dim=(1, 2, 3, 4)).mean()

    loss, mse = FlowMatching._errors(x_pred, x, level)
    assert loss.item() == pytest.approx(reference.item(), rel=1e-5)
    assert mse.item() == pytest.approx((x_pred - x).pow(2).mean().item(), rel=1e-5)


@pytest.mark.unit
def test_a_perfect_prediction_scores_zero():
    x = torch.rand(2, 1, 8, 8, 8)
    loss, mse = FlowMatching._errors(x, x, torch.tensor([0.3, 0.9]))
    assert loss.item() == 0.0 and mse.item() == 0.0


class _KeepsLevels(ViT3D):
    """Hands the level axis on, as a multi-scale encoder's `prepare_input` does."""

    def prepare_input(self, batch: torch.Tensor, axes: str) -> torch.Tensor:
        return batch


@pytest.mark.unit
def test_a_multi_scale_batch_is_refused():
    two_levels = {"img": torch.rand(2, 2, 1, 16, 16, 16)}
    with pytest.raises(ValueError, match="single-scale"):  # the encoder's own contract
        _algorithm("vit3d").training_step(two_levels)

    keeps_levels = _KeepsLevels(img_size=(16, 16, 16), patch_size=(8, 8, 8), in_channels=1,
                                embed_dim=32, depth=1, num_heads=4)
    with pytest.raises(ValueError, match="multi-scale encoder is not supported"):
        FlowMatching(keeps_levels, input_axes="lcxyz").training_step(two_levels)


# ---------------------------------------------------------------- training and the average


@pytest.mark.unit
@EVERY_ENCODER
def test_gradient_reaches_the_encoder_and_the_head_but_not_the_average(kind):
    algorithm = _algorithm(kind)
    algorithm.training_step(_batch(kind))["loss"].backward()

    assert algorithm.model.blocks[0].attn.qkv.weight.grad is not None
    assert algorithm.head.weight.grad is not None
    assert all(p.grad is None and not p.requires_grad for p in algorithm.ema.parameters())


@pytest.mark.unit
def test_the_average_starts_as_a_copy_of_encoder_and_head():
    algorithm = _algorithm()
    online = [*algorithm.model.parameters(), *algorithm.head.parameters()]
    average = list(algorithm.ema.parameters())
    assert len(average) == len(online)
    for ours, theirs in zip(average, online, strict=True):
        assert torch.equal(ours, theirs) and ours is not theirs


@pytest.mark.unit
def test_the_average_moves_only_by_its_own_step():
    algorithm = _algorithm(ema_decay=0.9)
    before = [p.detach().clone() for p in algorithm.ema.parameters()]
    with torch.no_grad():  # pretend the optimizer moved encoder and head
        for parameter in [*algorithm.model.parameters(), *algorithm.head.parameters()]:
            parameter.add_(1.0)
    assert all(torch.equal(p, b) for p, b in zip(algorithm.ema.parameters(), before, strict=True))

    algorithm.after_optimizer_step()
    for parameter, old in zip(algorithm.ema.parameters(), before, strict=True):
        assert torch.allclose(parameter, old + 0.1, atol=1e-6)  # 0.9 * old + 0.1 * (old + 1)


class _Volumes(data.Dataset):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        generator = torch.Generator().manual_seed(index)
        return {"img": torch.rand(1, 1, 16, 16, 16, generator=generator)}


class _VolumeDataset(BaseDataset):
    def build_dataset(self) -> data.Dataset:
        return _Volumes()


@pytest.mark.unit
def test_the_trainer_moves_the_average(tmp_path):
    decay = 0.9
    algorithm = _algorithm(ema_decay=decay)
    before = {name: p.detach().clone() for name, p in algorithm.ema.named_parameters()}
    trainer = Trainer(
        algorithm=algorithm,
        train_dataset=_VolumeDataset(),
        config=TrainerConfig(max_steps=1, batch_size=2, lr=1e-2, log_every=1000, seed=0),
        output_dir=tmp_path,
    )
    trainer.train()

    online = {f"model.{name}": p for name, p in algorithm.model.named_parameters()}
    online.update({f"head.{name}": p for name, p in algorithm.head.named_parameters()})
    for name, average in algorithm.ema.named_parameters():
        expected = decay * before[name] + (1 - decay) * online[name].detach()
        assert torch.allclose(average, expected, atol=1e-6), name
    assert any(
        not torch.equal(average, before[name])
        for name, average in algorithm.ema.named_parameters()
    )


@pytest.mark.unit
def test_the_average_stays_in_eval_mode():
    algorithm = _algorithm()
    algorithm.train()
    assert algorithm.model.training and not algorithm.ema.training


# ---------------------------------------------------------------- validation


@pytest.mark.unit
def test_validation_reports_the_error_at_each_fixed_noise_level():
    algorithm = _algorithm().eval()
    with torch.no_grad():
        metrics = algorithm.validation_step(_batch("dinov3_3d"))
    names = {f"mse_s{round(100 * level):02d}" for level in VALIDATION_NOISE_LEVELS}
    assert set(metrics) == names | {"mse"}
    assert metrics["mse"].item() == pytest.approx(
        sum(metrics[name].item() for name in names) / len(names), rel=1e-5
    )


@pytest.mark.unit
def test_every_validation_pass_sees_the_same_noise():
    algorithm = _algorithm()
    batches = [_batch("dinov3_3d"), _batch("dinov3_3d")]

    def one_pass() -> list[float]:
        algorithm.eval()  # as `Trainer.validate` does before each pass
        with torch.no_grad():
            return [algorithm.validation_step(batch)["mse"].item() for batch in batches]

    first = one_pass()
    torch.manual_seed(123)  # the global stream must not matter
    assert one_pass() == first
    # Two batches of one pass draw different noise: the same batch twice scores differently.
    algorithm.eval()
    with torch.no_grad():
        repeated = [algorithm.validation_step(batches[0])["mse"].item() for _ in range(2)]
    assert repeated[0] != repeated[1]


@pytest.mark.unit
def test_validation_leaves_the_training_random_stream_alone():
    algorithm = _algorithm().eval()
    batch = _batch("dinov3_3d")
    torch.manual_seed(0)
    expected = torch.rand(4)
    torch.manual_seed(0)
    with torch.no_grad():
        algorithm.validation_step(batch)
    assert torch.equal(torch.rand(4), expected)


# ---------------------------------------------------------------- sampling


def _always(target: torch.Tensor) -> Any:
    """A denoiser that predicts `target` whatever it is shown."""
    return lambda noised, weights="online": target.expand_as(noised)


@pytest.mark.unit
def test_initial_noise_has_the_sample_shape_and_follows_its_generator():
    algorithm = _algorithm("dinov3_2d")
    first = algorithm.initial_noise(3, torch.Generator().manual_seed(7))
    again = algorithm.initial_noise(3, torch.Generator().manual_seed(7))
    other = algorithm.initial_noise(3, torch.Generator().manual_seed(8))
    assert first.shape == (3, 1, 32, 32)
    assert torch.equal(first, again) and not torch.equal(first, other)


@pytest.mark.unit
@pytest.mark.parametrize("steps", [1, 2, 10])
def test_the_sampler_reaches_what_the_denoiser_predicts(steps, monkeypatch):
    """With one fixed prediction the path is a straight line, which Euler and Heun follow exactly
    while no step ends below the divisor's clip."""
    algorithm = _algorithm().eval()
    target = torch.rand(1, 1, 16, 16, 16)
    monkeypatch.setattr(algorithm, "denoise", _always(target))
    sample = algorithm.sample(algorithm.initial_noise(2), steps=steps)
    assert torch.allclose(sample, target.expand_as(sample), atol=1e-5)


@pytest.mark.unit
def test_the_last_steps_keep_the_clip_of_the_reference_sampler(monkeypatch):
    """At 50 steps the levels 0.04 and 0.02 are divided as if they were 0.05, in a Heun step, a
    Heun step and the closing Euler step: 0.06 * 0.7 * 0.68 * 0.6 of the noise's offset remains."""
    algorithm = _algorithm().eval()
    target = torch.full((1, 1, 16, 16, 16), 0.5)
    monkeypatch.setattr(algorithm, "denoise", _always(target))
    noise = algorithm.initial_noise(2, torch.Generator().manual_seed(0))
    sample = algorithm.sample(noise, steps=50)
    expected = (target + 0.017136 * (noise - target)).clamp(0.0, 1.0)
    assert torch.allclose(sample, expected, atol=1e-5)


@pytest.mark.unit
def test_a_sample_is_a_function_of_its_noise():
    torch.manual_seed(0)
    algorithm = _algorithm("dinov3_2d").eval()
    noise = algorithm.initial_noise(2, torch.Generator().manual_seed(0))
    sample = algorithm.sample(noise, steps=3)
    assert sample.shape == noise.shape and sample.dtype == torch.float32
    assert 0.0 <= sample.min() and sample.max() <= 1.0
    assert torch.equal(algorithm.sample(noise, steps=3), sample)
    assert not torch.equal(algorithm.sample(noise.flip(0), steps=3), sample)


@pytest.mark.unit
def test_sampling_uses_the_average_unless_told_otherwise():
    algorithm = _algorithm("dinov3_2d").eval()
    with torch.no_grad():  # make the trained weights differ from their average
        algorithm.head.weight.mul_(2.0)
    noise = algorithm.initial_noise(1, torch.Generator().manual_seed(0))
    default = algorithm.sample(noise, steps=2)
    assert torch.equal(default, algorithm.sample(noise, steps=2, weights="ema"))
    assert not torch.equal(default, algorithm.sample(noise, steps=2, weights="online"))
    with pytest.raises(ValueError, match="weights"):
        algorithm.denoise(noise, weights="teacher")


# ---------------------------------------------------------------- fine-tuning from a checkpoint


@pytest.mark.unit
@pytest.mark.parametrize(("prefix", "source"), [("model.", "online"), ("ema.model.", "ema")])
def test_a_checkpoint_loads_into_a_bare_encoder_through_either_prefix(tmp_path, prefix, source):
    """What `[init] prefix = ...` does at fine-tuning: the encoder alone, every tensor placed."""
    torch.manual_seed(0)
    algorithm = _algorithm()
    with torch.no_grad():  # the average must differ from the trained weights to tell them apart
        for parameter in algorithm.ema.parameters():
            parameter.add_(0.5)
    path = tmp_path / "checkpoint.pth"
    torch.save({"model": algorithm.state_dict()}, path)

    encoder = _encoder("dinov3_3d")
    report = load_pretrained(encoder, path, prefix=prefix, strict=True)
    assert not report.unused and not report.mismatched

    trained = algorithm.model if source == "online" else algorithm.ema["model"]
    for name, parameter in encoder.named_parameters():
        assert torch.equal(parameter, trained.get_parameter(name)), name


# ---------------------------------------------------------------- windowed encoders


def _windowed_vit(**overrides: Any) -> ViT3D:
    kwargs: dict[str, Any] = dict(
        img_size=(32, 32, 16), patch_size=(8, 8, 8), in_channels=1, embed_dim=32, depth=4,
        num_heads=4, attention_backend="sdpa", attn_global_blocks=[3],
    )
    kwargs.update(overrides)
    return ViT3D(**kwargs)


@pytest.mark.unit
def test_a_vit3d_with_block_windows_trains():
    algorithm = FlowMatching(_windowed_vit(attn_window=2), input_axes="lcxyz")
    algorithm.training_step({"img": torch.rand(2, 1, 1, 32, 32, 16)})["loss"].backward()
    assert algorithm.model.blocks[0].attn.qkv.weight.grad is not None


@pytest.mark.unit
def test_a_vit3d_with_sliding_windows_steps_and_samples():
    """Without gradients: FlexAttention has no backward on a CPU (the CUDA case is below)."""
    algorithm = FlowMatching(
        _windowed_vit(attn_window=3, attn_window_mode="sliding"), input_axes="lcxyz"
    ).eval()
    with torch.no_grad():
        out = algorithm.training_step({"img": torch.rand(2, 1, 1, 32, 32, 16)})
    assert torch.isfinite(out["loss"])
    assert algorithm.sample(algorithm.initial_noise(1), steps=2).shape == (1, 1, 32, 32, 16)


# ---------------------------------------------------------------- on a CUDA device


@pytest.fixture
def compiler_reset_afterwards():
    """Compiled code and Dynamo's record of the input sizes it compiled for last for the process.
    Left behind, they change what a later test compiles: it traced another algorithm's step with
    symbolic sizes."""
    yield
    torch.compiler.reset()


@pytest.mark.unit
@NEEDS_CUDA
@EVERY_ENCODER
def test_a_half_precision_step_keeps_the_loss_in_float32(kind):
    torch.manual_seed(0)
    algorithm = _algorithm(kind).cuda()
    batch = {"img": _batch(kind)["img"].cuda()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = algorithm.training_step(batch)
    assert out["loss"].dtype == torch.float32 and torch.isfinite(out["loss"])
    out["loss"].backward()
    assert algorithm.head.weight.grad is not None


@pytest.mark.unit
@NEEDS_CUDA
@pytest.mark.usefixtures("compiler_reset_afterwards")
def test_a_compiled_half_precision_run_trains_and_moves_the_average(tmp_path, monkeypatch):
    import torch._inductor.config as inductor_config

    # As every training job sets it: off, or a small graph's layout rewrite can break cuDNN SDPA.
    monkeypatch.setattr(inductor_config, "layout_optimization", False)
    algorithm = _algorithm(ema_decay=0.9)
    before = [p.detach().clone() for p in algorithm.ema.parameters()]
    trainer = Trainer(
        algorithm=algorithm,
        train_dataset=_VolumeDataset(),
        config=TrainerConfig(
            max_steps=3, batch_size=2, lr=1e-3, log_every=1000, seed=0, precision="bf16",
            compile=True,
        ),
        output_dir=tmp_path,
        device=torch.device("cuda"),
    )
    assert trainer.train() == 3
    average = [p.cpu() for p in algorithm.ema.parameters()]
    assert any(not torch.equal(now, old) for now, old in zip(average, before, strict=True))
    assert all(torch.isfinite(p).all() for p in algorithm.parameters())


@pytest.mark.unit
@NEEDS_CUDA
@pytest.mark.usefixtures("compiler_reset_afterwards")
def test_a_vit3d_with_sliding_windows_trains_on_the_fused_kernel():
    """In float32, which every CUDA device runs; in bf16 the sliding layout needs a B300."""
    torch.manual_seed(0)
    # 16 values per head: the fused kernel takes no fewer.
    encoder = _windowed_vit(attn_window=3, attn_window_mode="sliding", embed_dim=64)
    algorithm = FlowMatching(encoder, input_axes="lcxyz").cuda()
    out = algorithm.training_step({"img": torch.rand(2, 1, 1, 32, 32, 16, device="cuda")})
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    assert algorithm.model.blocks[0].attn.qkv.weight.grad is not None
    sample = algorithm.eval().sample(algorithm.initial_noise(1), steps=2, weights="online")
    assert sample.shape == (1, 1, 32, 32, 16)
