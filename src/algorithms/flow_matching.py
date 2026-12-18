"""Flow matching on raw voxels: learn to denoise an input, generate one by integrating the denoiser.

From "Back to Basics: Let Denoising Generative Models Denoise" (Li & He; JiT). A clean input `x`
and noise `e` are blended at a noise level `s`, `z = (1 - s) * x + s * e`, and the encoder plus one
linear layer predict `x` from `z`. `s` runs from 0 (clean) to 1 (pure noise); the paper writes
`t = 1 - s`. Sampling starts from pure noise and steps `s` down to 0 along the predicted velocity.

Inputs are taken to be in [0, 1], and the noise is the paper's unit Gaussian written for that
range: mean 0.5, standard deviation `0.5 * noise_scale`.

The encoder is used as it is, through `patch_features`, so a trained encoder loads for fine-tuning
like any other. That leaves out three things the paper's network has: the noise level as an input,
class labels with guidance, and the low-rank patch embedding.
"""

from __future__ import annotations

import copy
import itertools
import math
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn

from models.base import BaseModel

from .base import BaseAlgorithm
from .registry import AlgorithmRegistry

if TYPE_CHECKING:  # annotation only: algorithms must not depend on data/ at runtime
    from data.base import BaseDataset

#: Divisors of the loss and of the sampler's velocity are no smaller than this (the paper's 0.05).
MIN_NOISE_LEVEL = 0.05

#: The noise levels validation measures the denoising error at.
VALIDATION_NOISE_LEVELS = (0.1, 0.3, 0.5, 0.7, 0.9)

#: Seeds validation's noise, so every validation pass draws the same noise.
VALIDATION_SEED = 0

#: Which copy of the network a call uses: the trained weights, or their moving average.
WEIGHTS = ("online", "ema")


def unpatchify(
    patches: torch.Tensor, patch_size: tuple[int, ...], grid: tuple[int, ...]
) -> torch.Tensor:
    """(B, N, C * prod(patch_size)) on `grid` -> (B, C, *spatial): inverts `simmim.patchify`."""
    rank = len(patch_size)
    batch = patches.shape[0]
    channels = patches.shape[-1] // math.prod(patch_size)
    x = patches.reshape(batch, *grid, channels, *patch_size)

    # (B, g0, g1, ..., C, p0, p1, ...) -> (B, C, g0, p0, g1, p1, ...)
    permutation = [0, rank + 1]
    for axis in range(rank):
        permutation += [1 + axis, rank + 2 + axis]
    x = x.permute(permutation)
    spatial = [count * patch for count, patch in zip(grid, patch_size, strict=True)]
    return x.reshape(batch, channels, *spatial)


@AlgorithmRegistry.register("flow_matching")
class FlowMatching(BaseAlgorithm):
    """Predict the clean input from a noised one, with one linear head; sample by integration.

    `noise_level_mean` and `noise_level_std` are the mean and standard deviation of the logit of
    the noise level a training sample gets (the paper's -0.8 and 0.8 on `t = 1 - s`).
    `noise_scale` multiplies the noise's standard deviation. `ema_decay` is the decay of the
    moving average of encoder and head that `sample` uses by default.

    Works with any single-scale encoder that implements `patch_features`: `dinov3_vit`,
    `dinov3_vit3d` and `vit3d`, with global, windowed or sliding attention.
    """

    def __init__(
        self,
        model: BaseModel,
        dataset: BaseDataset | None = None,
        input_axes: str | None = None,
        input_key: str = "img",
        noise_level_mean: float = 0.8,
        noise_level_std: float = 0.8,
        noise_scale: float = 1.0,
        ema_decay: float = 0.9999,
    ) -> None:
        super().__init__(model, dataset)
        implemented = getattr(type(model), "patch_features", BaseModel.patch_features)
        if implemented is BaseModel.patch_features or not hasattr(model, "grid_size"):
            raise TypeError(
                f"{type(model).__name__} cannot be trained with flow matching, which needs one "
                "token per patch of one input (patch_features on a fixed patch grid). Use a "
                "dinov3_vit, dinov3_vit3d or vit3d encoder."
            )
        if noise_level_std <= 0.0:
            raise ValueError(f"noise_level_std must be positive, got {noise_level_std}")
        if noise_scale <= 0.0:
            raise ValueError(f"noise_scale must be positive, got {noise_scale}")
        if not 0.0 < ema_decay < 1.0:
            raise ValueError(f"ema_decay must be in (0, 1), got {ema_decay}")

        self.input_axes = self._resolve_input_axes(input_axes, dataset)
        self.input_key = input_key
        self.noise_level_mean = noise_level_mean
        self.noise_level_std = noise_level_std
        self.noise_scale = noise_scale
        self.ema_decay = ema_decay

        backbone = cast(Any, model)
        grid = tuple(backbone.grid_size)
        self.spatial_rank = len(grid)
        patch = backbone.patch_size
        self.patch_size: tuple[int, ...] = (
            (patch,) * self.spatial_rank if isinstance(patch, int) else tuple(patch)
        )
        self.in_chans = int(backbone.in_chans)
        #: The input size the encoder is configured for, which is the size `sample` generates.
        self.spatial_size: tuple[int, ...] = tuple(
            count * size for count, size in zip(grid, self.patch_size, strict=True)
        )

        # One linear layer from a token to the voxels of its patch, as in SimMIM.
        self.head = nn.Linear(int(backbone.embed_dim), self.in_chans * math.prod(self.patch_size))

        # The moving average of encoder and head. `after_optimizer_step` is its only writer.
        self.ema = copy.deepcopy(nn.ModuleDict({"model": model, "head": self.head}))
        for parameter in self.ema.parameters():
            parameter.requires_grad_(False)

        # Validation batches seen since the last switch to eval mode: each seeds its own noise.
        self._validation_batches = 0

    @staticmethod
    def _resolve_input_axes(input_axes: str | None, dataset: BaseDataset | None) -> str:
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

    def train(self, mode: bool = True) -> FlowMatching:
        """The average stays in eval mode, and a switch to eval restarts validation's noise."""
        super().train(mode)
        self.ema.eval()
        if not mode:
            self._validation_batches = 0
        return self

    # ------------------------------------------------------------------ noise and denoising

    def _volumes(self, batch: Any) -> torch.Tensor:
        """The batch as the encoder takes it: (B, C, *spatial), one volume per sample."""
        volumes = cast(Any, self.model).prepare_input(batch[self.input_key], self.input_axes)
        if volumes.ndim != 2 + self.spatial_rank:
            raise ValueError(
                f"flow matching noises one input per sample, (B, C, *spatial), but "
                f"{type(self.model).__name__} prepared a batch of shape {tuple(volumes.shape)}; "
                "a multi-scale encoder is not supported"
            )
        return volumes

    def _noise(
        self,
        shape: tuple[int, ...] | torch.Size,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Pure noise in input units: mean 0.5, standard deviation `0.5 * noise_scale`."""
        unit = torch.randn(shape, device=device, generator=generator)
        return 0.5 + 0.5 * self.noise_scale * unit

    def _noise_levels(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """One training noise level per sample, (B,): the logit is normally distributed."""
        logit = torch.randn(batch_size, device=device) * self.noise_level_std
        return torch.sigmoid(logit + self.noise_level_mean)

    @staticmethod
    def _blend(volumes: torch.Tensor, noise: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        """The noised input at noise level `level` (B,): the clean one at 0, the noise at 1."""
        level = level.reshape(-1, *([1] * (volumes.ndim - 1)))
        return (1 - level) * volumes + level * noise

    def initial_noise(
        self, batch_size: int, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Noise for `sample` to start from: (batch_size, C, *spatial_size)."""
        device = self.head.weight.device
        return self._noise((batch_size, self.in_chans, *self.spatial_size), device, generator)

    def denoise(self, noised: torch.Tensor, weights: str = "online") -> torch.Tensor:
        """One network pass: a noised input (B, C, *spatial) -> the predicted clean one, float32."""
        if weights not in WEIGHTS:
            raise ValueError(f"weights must be one of {WEIGHTS}, got {weights!r}")
        encoder = cast(Any, self.model if weights == "online" else self.ema["model"])
        head = self.head if weights == "online" else self.ema["head"]
        tokens, grid = encoder.patch_features(noised)
        return unpatchify(head(tokens).float(), self.patch_size, tuple(grid))

    @staticmethod
    def _errors(
        prediction: torch.Tensor, target: torch.Tensor, level: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The paper's velocity loss at noise levels `level` (B,), and the plain mean squared error.

        Predicted and true velocity are `(x_pred - z) / s` and `(x - z) / s`, so their squared
        difference is the squared error of `x_pred` over `s**2`.
        """
        per_sample = (prediction - target).pow(2).flatten(1).mean(dim=1)
        weight = level.clamp_min(MIN_NOISE_LEVEL).pow(-2)
        return (per_sample * weight).mean(), per_sample.mean()

    # ------------------------------------------------------------------ steps

    def training_step(self, batch: Any) -> dict[str, torch.Tensor]:
        volumes = self._volumes(batch)
        level = self._noise_levels(volumes.shape[0], volumes.device)
        noised = self._blend(volumes, self._noise(volumes.shape, volumes.device), level)
        loss, mse = self._errors(self.denoise(noised), volumes, level)
        return {"loss": loss, "mse": mse.detach()}

    def validation_step(self, batch: Any) -> dict[str, torch.Tensor]:
        """The denoising error at each of `VALIDATION_NOISE_LEVELS`, and their mean as `mse`.

        Each batch's noise comes from its own seeded generator, so every validation pass sees the
        same noise and training's random stream is left alone.
        """
        volumes = self._volumes(batch)
        generator = torch.Generator(device=volumes.device)
        generator.manual_seed(VALIDATION_SEED + self._validation_batches)
        self._validation_batches += 1

        metrics: dict[str, torch.Tensor] = {}
        for value in VALIDATION_NOISE_LEVELS:
            level = volumes.new_full((volumes.shape[0],), value)
            noise = self._noise(volumes.shape, volumes.device, generator)
            prediction = self.denoise(self._blend(volumes, noise, level))
            metrics[f"mse_s{round(100 * value):02d}"] = self._errors(prediction, volumes, level)[1]
        metrics["mse"] = torch.stack(list(metrics.values())).mean()
        return metrics

    @torch.no_grad()
    def after_optimizer_step(self) -> None:
        """One step of the moving average, over the parameters of encoder and head."""
        online: list[torch.Tensor] = [*self.model.parameters(), *self.head.parameters()]
        average: list[torch.Tensor] = list(self.ema.parameters())
        torch._foreach_mul_(average, self.ema_decay)
        torch._foreach_add_(average, online, alpha=1 - self.ema_decay)

    # ------------------------------------------------------------------ sampling

    @torch.no_grad()
    def sample(
        self, noise: torch.Tensor, *, steps: int = 50, weights: str = "ema"
    ) -> torch.Tensor:
        """Integrate the denoiser from `noise` (as `initial_noise` draws it) to inputs in [0, 1].

        The paper's sampler: `steps` equal steps of the noise level from 1 to 0, by Heun's method
        on all but the last, which is an Euler step. That is `2 * steps - 1` network passes.
        """
        if steps < 1:
            raise ValueError(f"steps must be at least 1, got {steps}")
        z = noise
        levels = torch.linspace(1.0, 0.0, steps + 1).tolist()
        for index, (level, following) in enumerate(itertools.pairwise(levels)):
            velocity = self._velocity(z, level, weights)
            euler = z + (following - level) * velocity
            if index == steps - 1:
                z = euler
            else:
                slope = 0.5 * (velocity + self._velocity(euler, following, weights))
                z = z + (following - level) * slope
        return z.clamp(0.0, 1.0)

    def _velocity(self, noised: torch.Tensor, level: float, weights: str) -> torch.Tensor:
        """dz/ds at noise level `level`: away from the predicted clean input."""
        return (noised - self.denoise(noised, weights)) / max(level, MIN_NOISE_LEVEL)
