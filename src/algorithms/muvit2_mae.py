# Follows the masked autoencoder of the Weigert lab's `muvit` package (repository muvit-dev, commit
# ff4c38b): Copyright (c) 2025-2026, Albert Dominguez Mantes, Martin Weigert, BSD 3-Clause License.
# Their notice, with the license's conditions and disclaimer, is in src/layers/muvit2/LICENSE.
"""Masked autoencoding for the muvit2 encoder: hide patches on every scale level, encode the rest.

The Weigert lab's pretraining objective for this encoder (`muvit.mae.MuViTMAE`), under mia-train's
algorithm contract. It is its own algorithm because the encoder is its own: `mae` drives a
single-level `ViT3D`, and `muvit_mae` the older `muvit`, with its per-level decoders and measured
bounding boxes.

What it does. Every level of a sample is cut into patches, and a mask hides a share of them across
all levels. The encoder runs on the visible patches alone, each at its physical position, so a
hidden patch costs it nothing. One decoder then sees every patch of every level -- the encoded
visible ones, and where a patch is hidden a mask token carrying its level's scale embedding -- and
predicts the hidden patches' voxels. The loss is the squared error on the hidden patches, pooled
over the levels.

Masking has two independent settings:

  * `mask_granularity` is the unit that is hidden: single patches (1), or blocks of that many
    patches per axis, as `mae` and `simmim` hide them.
  * `level_split` is how the visible units are shared out between the levels. "dirichlet", the
    Weigert lab's, draws a weight per level for each sample and picks that sample's visible units
    in proportion to it, so one level is often mostly hidden and has to be rebuilt from the other.
    "equal" hides the same share of every level.

Either way every sample keeps the same number of visible tokens, which is what lets a batch run
through the encoder as one tensor.
"""

from __future__ import annotations

import math
from typing import Any, cast

import torch
import torch.nn as nn

from data.base import BaseDataset
from layers.muvit2.blocks import ContinuousScaleEmbedding, TransformerRoPELayer
from layers.muvit2.rope import AxialRoPE
from models.base import batch_voxel_sizes
from models.muvit2 import SPATIAL_RANK, MuViT2Encoder3D

from .base import BaseAlgorithm
from .masking.masks import random_mask
from .registry import AlgorithmRegistry

LEVEL_SPLITS = ("dirichlet", "equal")


def visible_units(grid: tuple[int, ...], levels: int, ratio: float, granularity: int) -> int:
    """How many units stay visible in a sample, over all levels: `random_mask`'s count per level."""
    # A list, not a generator: `torch.compile` cannot trace `math.prod` over one, and breaks the
    # compiled step's graph at every call.
    units = math.prod([extent // granularity for extent in grid])
    return levels * (units - max(1, int(round(units * ratio))))


def level_masks(
    grid: tuple[int, ...],
    levels: int,
    batch: int,
    ratio: float,
    *,
    granularity: int = 1,
    split: str = "equal",
    alpha: float = 0.5,
    device: torch.device | None = None,
) -> torch.Tensor:
    """A random mask over the patch grids of `levels` scale levels -> (batch, levels * prod(grid))
    bool, True where hidden, level after level in the encoder's token order.

    A unit is `granularity` patches per axis, and every sample hides the same number of units in
    all (`visible_units` stay). `split` decides how they fall on the levels: "equal" hides the same
    number on each, drawn as `random_mask` draws them; "dirichlet" draws each sample a weight per
    level from a symmetric Dirichlet(`alpha`) and its visible units without replacement in
    proportion to their level's weight.
    """
    if split not in LEVEL_SPLITS:
        raise ValueError(f"level_split must be one of {LEVEL_SPLITS}, got {split!r}")
    if any(extent % granularity for extent in grid):
        raise ValueError(
            f"mask_granularity {granularity} does not divide the patch grid {tuple(grid)} on every "
            "axis, so samples would keep different numbers of visible patches"
        )
    if split == "equal":
        return torch.cat(
            [
                random_mask(grid, batch, ratio, granularity=granularity, device=device)
                for _ in range(levels)
            ],
            dim=1,
        )

    coarse = tuple(extent // granularity for extent in grid)
    units = math.prod(coarse)
    concentration = torch.full((levels,), alpha, device=device)
    weight = torch.distributions.Dirichlet(concentration).sample((batch,))
    # A near-zero weight means "hide this level almost entirely"; an exact zero would divide to NaN.
    weight = weight.clamp_min(torch.finfo(weight.dtype).tiny).repeat_interleave(units, dim=1)
    # Weighted sampling without replacement, as `muvit_mae` does it: rank by log(u) / weight.
    uniform = torch.rand(batch, levels * units, device=device)
    keys = uniform.clamp_min(torch.finfo(uniform.dtype).tiny).log() / weight
    order = keys.argsort(dim=1, descending=True)
    flat = torch.ones(batch, levels * units, dtype=torch.bool, device=device)
    flat.scatter_(1, order[:, : visible_units(grid, levels, ratio, granularity)], False)

    mask = flat.reshape(batch, levels, *coarse)
    for axis in range(len(grid)):
        mask = mask.repeat_interleave(granularity, dim=axis + 2)
    return mask.reshape(batch, levels * math.prod(grid))


@AlgorithmRegistry.register("muvit2_mae")
class MuViT2MAE(BaseAlgorithm):
    """Encode the visible patches of every level, decode all of them jointly, score the hidden ones.

    The decoder lives here, not on the model, as in `mae`: it serves the pretraining objective only.
    Its blocks are the encoder's kind, positioned by the same physical coordinates through a rotary
    module of their own. The defaults are the Weigert lab's settings for their isoorg checkpoints.

    The scale embeddings and the coordinates, the encoder's and the decoder's, are computed from
    each sample's own level voxel sizes, read from the batch under `pixel_size_key` (miao's
    `pixel_size`), unless the encoder is built with `data_voxel_sizes = false`.
    """

    def __init__(
        self,
        model: MuViT2Encoder3D,
        dataset: BaseDataset | None = None,
        input_axes: str | None = None,
        input_key: str = "img",
        pixel_size_key: str = "pixel_size",
        mask_ratio: float = 0.75,
        mask_granularity: int = 1,
        level_split: str = "dirichlet",
        dirichlet_alpha: float = 0.5,
        decoder_embed_dim: int = 384,
        decoder_depth: int = 2,
        decoder_num_heads: int = 12,
        norm_pix_loss: bool = False,
    ) -> None:
        super().__init__(model, dataset)
        if not 0.0 < mask_ratio < 1.0:
            raise ValueError(f"mask_ratio must be in (0, 1), got {mask_ratio}")
        if mask_granularity < 1:
            raise ValueError(f"mask_granularity must be at least 1 patch, got {mask_granularity}")
        if level_split not in LEVEL_SPLITS:
            raise ValueError(f"level_split must be one of {LEVEL_SPLITS}, got {level_split!r}")
        if dirichlet_alpha <= 0.0:
            raise ValueError(f"dirichlet_alpha must be positive, got {dirichlet_alpha}")
        if decoder_embed_dim % decoder_num_heads:
            raise ValueError(
                f"decoder_embed_dim {decoder_embed_dim} must divide by decoder_num_heads "
                f"{decoder_num_heads}"
            )

        self.input_axes = self._resolve_input_axes(input_axes, dataset)
        self.input_key = input_key
        self.pixel_size_key = pixel_size_key
        self.mask_ratio = mask_ratio
        self.mask_granularity = mask_granularity
        self.level_split = level_split
        self.dirichlet_alpha = dirichlet_alpha
        self.norm_pix_loss = norm_pix_loss
        self.encoder: MuViT2Encoder3D = model

        self.decoder_embed = nn.Linear(model.embed_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, decoder_embed_dim))
        # The scale embedding a hidden patch's mask token carries: which level it stands in for.
        self.mask_scale = ContinuousScaleEmbedding(decoder_embed_dim, SPATIAL_RANK)
        rope = AxialRoPE(
            SPATIAL_RANK, decoder_embed_dim // decoder_num_heads,
            model.rotary_lambda_min, model.rotary_lambda_max,
        )
        self.decoder_blocks = nn.ModuleList(
            TransformerRoPELayer(decoder_embed_dim, decoder_num_heads, model.ff_mult, rope)
            for _ in range(decoder_depth)
        )
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        self.decoder_head = nn.Linear(decoder_embed_dim, model.patch_volume)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def checkpointable_modules(self) -> tuple[nn.Module, ...]:
        """The decoder's transformer blocks, for the same reason the encoder's qualify."""
        return tuple(self.decoder_blocks)

    @staticmethod
    def _resolve_input_axes(input_axes: str | None, dataset: BaseDataset | None) -> str:
        """The sample axis order: the dataset's own answer, as `MAE._resolve_input_axes`."""
        from_dataset = dataset.sample_axes if dataset is not None else None
        if input_axes is not None and from_dataset is not None and input_axes != from_dataset:
            raise ValueError(
                f"input_axes={input_axes!r} contradicts the dataset's sample_axes="
                f"{from_dataset!r}; drop input_axes and let the dataset define the layout"
            )
        resolved = input_axes or from_dataset
        if resolved is None:
            raise ValueError(
                "cannot determine the sample axis order: either pass input_axes explicitly or "
                "use a dataset that exposes sample_axes"
            )
        return resolved

    def _decode(
        self,
        latent: torch.Tensor,
        keep: torch.Tensor,
        levels: int,
        coords: torch.Tensor,
        voxel_sizes: torch.Tensor,
    ) -> torch.Tensor:
        """The encoded visible tokens -> a prediction for every patch, (B, L * n, patch_volume).

        Every position starts as its level's mask token, and the visible tokens are dropped back
        where they came from, so the sequence is in grid order and `coords` line up with it.
        `voxel_sizes` are the ones the encoder computed with, (L, 3) or per sample (B, L, 3): they
        give each level's mask tokens their scale embedding, and `coords` come from them.
        """
        visible = self.decoder_embed(latent)
        batch, width = visible.shape[0], visible.shape[-1]
        per_level = coords.shape[-2] // levels
        x = self.mask_scale(
            self.mask_token.expand(batch, levels, per_level, width), voxel_sizes
        ).flatten(1, 2)
        # Cast to the mask tokens' dtype: scatter refuses to mix two under autocast.
        x = x.scatter(1, keep.unsqueeze(-1).expand(-1, -1, width), visible.to(x.dtype))
        first = cast(TransformerRoPELayer, self.decoder_blocks[0])  # untyped in a ModuleList
        rotary = first.attn.rope.prepare(coords)
        for block in self.decoder_blocks:
            x = block(x, rotary)
        return self.decoder_head(self.decoder_norm(x))

    def _loss(self, batch: Any) -> dict[str, torch.Tensor]:
        volumes = self.encoder.prepare_input(batch[self.input_key], self.input_axes)
        # Each sample's own level voxel sizes, as the dataset reports them; None when the encoder
        # is configured to use its own for every sample.
        sizes = batch_voxel_sizes(self.encoder, batch, self.pixel_size_key)
        batch_size, levels = volumes.shape[:2]
        grid = tuple(
            s // p for s, p in zip(volumes.shape[3:], self.encoder.patch_size, strict=True)
        )
        hidden = level_masks(
            grid, levels, batch_size, self.mask_ratio, granularity=self.mask_granularity,
            split=self.level_split, alpha=self.dirichlet_alpha, device=volumes.device,
        )
        kept = visible_units(grid, levels, self.mask_ratio, self.mask_granularity)
        kept *= self.mask_granularity**SPATIAL_RANK  # units -> tokens
        if kept < 1:
            raise ValueError(
                f"mask_ratio {self.mask_ratio} at mask_granularity {self.mask_granularity} hides "
                f"every unit of the patch grid {grid}; nothing would be left to encode"
            )
        # The visible tokens first, in grid order. The same indices place them in the decoder.
        keep = torch.argsort(hidden.to(torch.uint8), dim=1, stable=True)[:, :kept]

        latent, _ = self.encoder.encode(volumes, keep=keep, voxel_sizes=sizes)
        coords = self.encoder.patch_coords(volumes.shape[3:], sizes)
        prediction = self._decode(
            latent, keep, levels, coords, self.encoder._sizes(sizes, batch_size)
        )

        target = self.encoder.patchify(volumes)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / torch.sqrt(var + 1e-6)

        per_patch = (prediction.float() - target).pow(2).mean(dim=-1)  # (B, L * n)
        # Only the hidden patches count: scoring visible ones would reward copying the input.
        mask = hidden.to(per_patch.dtype)
        metrics = {
            "loss": (per_patch * mask).sum() / mask.sum(),
            "masked_fraction": mask.mean().detach(),
        }
        with torch.no_grad():
            by_level = mask.unflatten(1, (levels, -1))
            error = (per_patch * mask).unflatten(1, (levels, -1)).sum(dim=(0, 2))
            for level in range(levels):
                count = by_level[:, level].sum().clamp_min(1.0)
                metrics[f"loss_level{level}"] = error[level] / count
            # How lopsided the split was: the share of the visible tokens on the finest level.
            metrics["finest_visible_share"] = (1.0 - by_level[:, 0]).sum(dim=-1).mean() / kept
        return metrics

    def training_step(self, batch: Any) -> dict[str, torch.Tensor]:
        return self._loss(batch)

    def validation_step(self, batch: Any) -> dict[str, torch.Tensor]:
        return self._loss(batch)
