# Ported from the Weigert lab's `muvit` package (repository muvit-dev, commit ff4c38b):
# Copyright (c) 2025-2026, Albert Dominguez Mantes, Martin Weigert, BSD 3-Clause License.
# Their notice, with the license's conditions and disclaimer, is in src/layers/muvit2/LICENSE.
"""muvit2: the Weigert lab's multi-resolution encoder, ported so its checkpoints load and fine-tune.

A port of `muvit.encoders.MuViTEncoder3d` (muvit-dev ff4c38b, a private repository), restricted to
the variant their isoorg MAE checkpoints use: continuous scale embedding, axial trainable RoPE
shared by every layer, attention over all tokens, nanometre units. It is not the paper
reimplementation in `models.muvit` -- that one has per-level projections, learned level embeddings,
a final norm and coordinates in finest-level pixels, and cannot load these weights.

What the architecture does, in one paragraph. Each scale level is a crop of the same voxel count at
its own voxel size, all centred on one point, so a coarser level covers a proportionally larger
region. Every level is cut into patches and embedded by ONE shared projection; a small MLP of
`log10(voxel size)` is added to each level's tokens to say which level they came from; and all
levels' tokens attend jointly, with a rotary embedding on each patch centre's physical position in
nanometres. Two patches at the same place therefore share a position whatever their level, which is
what lets fine tokens draw on the coarse level's wider context. There is no final norm: the encoder
hands out the last layer's residual stream, and `layer_patch_features` the residual stream after
each requested layer, as their segmentation decoders read it.

Geometry. The crops are taken as concentric -- each level's box centred on the origin, `voxel size x
crop size` wide -- which is what miao's multi-scale samples are up to its floor rounding of the
coarser read origins (0-3 voxels of the finest level for a 4x level), and exactly what
`prediction.grid` reads. Their pipeline passes measured world boxes instead; RoPE sees only
position differences, so the two agree wherever the crops are concentric.

Parameter names follow this repo's conventions where they carry meaning -- the stack is `blocks` and
the stem `patch_embed` plus `level_embed`, which the layerwise learning rate and the frozen-backbone
warm-up read (`engine.optimizer`) -- and are theirs inside a block (`attn.to_q`, `ff.ff.0.0`, ...).
Their encoder's `proj`, `scale_embed` and `layers` are renamed to those three when their `model.pth`
is converted for `[init]`, which also keeps one copy of the shared rotary frequencies: their state
dict repeats them under every layer, and here they are one set of parameters.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import cast

import torch
import torch.nn as nn

from layers.muvit2.blocks import ContinuousScaleEmbedding, TransformerRoPELayer
from layers.muvit2.rope import AxialRoPE

from .base import BaseModel, multi_scale_volumes
from .registry import ModelRegistry

SPATIAL_RANK = 3


@ModelRegistry.register("muvit2")
class MuViT2Encoder3D(BaseModel):
    """The muvit2 encoder over `len(voxel_sizes)` concentric levels, finest first.

    The scale embedding and the rotary coordinates are computed from the levels' voxel sizes, per
    spatial axis in `spatial_axes` order and in the unit of the rotary wavelengths (nanometres for
    the isoorg checkpoints). With `data_voxel_sizes` (the default) they are each sample's own, as
    the dataset reports them (miao's `pixel_size`, which is in its data config's unit): every
    method that reads a volume takes them as `voxel_sizes`, (B, L, 3), and an algorithm or a
    predictor must hand them over (`models.base.batch_voxel_sizes`). The configured `voxel_sizes`
    then say how many levels there are and stand in when a caller passes none. With
    `data_voxel_sizes = false` the configured `voxel_sizes` are used for every sample, whatever
    the dataset delivers. `spatial_axes` is the order the
    checkpoint was trained in (their stores are z, y, x): the patch projection and the per-axis
    rotary frequencies are not symmetric in the axes, so `prepare_input` refuses a batch laid out
    otherwise.
    """

    voxel_sizes: torch.Tensor

    def __init__(
        self,
        voxel_sizes: Sequence[Sequence[float]],
        rotary_lambda_min: float,
        rotary_lambda_max: float,
        patch_size: int = 8,
        in_chans: int = 1,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        ff_mult: int = 4,
        spatial_axes: str = "zyx",
        data_voxel_sizes: bool = True,
    ) -> None:
        super().__init__()
        sizes = torch.tensor(
            [[float(v) for v in level] for level in voxel_sizes], dtype=torch.float32
        )
        if sizes.ndim != 2 or sizes.shape[1] != SPATIAL_RANK or not len(sizes):
            raise ValueError(
                f"voxel_sizes must be one [z, y, x]-style triple per level, got {voxel_sizes}"
            )
        if (
            (sizes <= 0).any()
            or (sizes[1:] < sizes[:-1]).any()
            or (sizes[1:] == sizes[:-1]).all(dim=1).any()
        ):
            raise ValueError(
                f"voxel_sizes must be positive and strictly coarser level by level, finest first "
                f"(miao's order), got {sizes.tolist()}"
            )
        if sorted(spatial_axes) != ["x", "y", "z"]:
            raise ValueError(f"spatial_axes must order x, y and z, got {spatial_axes!r}")
        if embed_dim % num_heads:
            raise ValueError(f"embed_dim {embed_dim} must divide by num_heads {num_heads}")
        self.patch_size = (patch_size,) * SPATIAL_RANK
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_mult = ff_mult
        self.spatial_axes = spatial_axes
        self.rotary_lambda_min = rotary_lambda_min
        self.rotary_lambda_max = rotary_lambda_max
        #: Read by `models.base.batch_voxel_sizes`: whether a batch's own voxel sizes are wanted.
        self.uses_voxel_sizes = bool(data_voxel_sizes)
        # Configuration, not weights: non-persistent, so checkpoints carry only what was learned.
        self.register_buffer("voxel_sizes", sizes, persistent=False)

        self.patch_embed = nn.Sequential(
            nn.Linear(in_chans * patch_size**SPATIAL_RANK, embed_dim), nn.LayerNorm(embed_dim)
        )
        self.level_embed = ContinuousScaleEmbedding(embed_dim, SPATIAL_RANK)
        rope = AxialRoPE(
            SPATIAL_RANK, embed_dim // num_heads, rotary_lambda_min, rotary_lambda_max
        )
        self.blocks = nn.ModuleList(
            TransformerRoPELayer(embed_dim, num_heads, ff_mult, rope) for _ in range(depth)
        )

    @property
    def num_levels(self) -> int:
        return int(self.voxel_sizes.shape[0])

    @property
    def patch_volume(self) -> int:
        """Number of values in one patch, i.e. the width of a per-patch reconstruction."""
        return self.in_chans * math.prod(self.patch_size)

    def prepare_input(self, batch: torch.Tensor, axes: str) -> torch.Tensor:
        """(B, *axes) -> (B, L, C, D, H, W); refuses a level count or axis order not built for."""
        spatial = "".join(axis for axis in axes if axis in "xyz")
        if spatial != self.spatial_axes:
            raise ValueError(
                f"{type(self).__name__} was trained on {self.spatial_axes!r} crops, but the batch "
                f"is {axes!r}; set the dataset's output_axes to put the spatial axes in that order"
            )
        return multi_scale_volumes(self, batch, axes, self.num_levels)

    def _check(self, volumes: torch.Tensor) -> tuple[int, ...]:
        """The patch grid of a (B, L, C, D, H, W) input, refusing one this model cannot embed."""
        expected = (self.num_levels, self.in_chans)
        if volumes.dim() != 3 + SPATIAL_RANK or volumes.shape[1:3] != expected:
            raise ValueError(
                f"expected (B, {self.num_levels}, {self.in_chans}, D, H, W), got "
                f"{tuple(volumes.shape)}"
            )
        spatial = volumes.shape[3:]
        if any(s % p for s, p in zip(spatial, self.patch_size, strict=True)):
            raise ValueError(
                f"crop {tuple(spatial)} is not a whole number of {self.patch_size} patches"
            )
        return tuple(s // p for s, p in zip(spatial, self.patch_size, strict=True))

    def _sizes(self, voxel_sizes: torch.Tensor | None, batch: int | None = None) -> torch.Tensor:
        """The voxel sizes to compute with: the configured (L, 3), or a batch's own (B, L, 3)."""
        if voxel_sizes is None:
            return self.voxel_sizes
        expected = (self.num_levels, SPATIAL_RANK)
        if voxel_sizes.ndim != 3 or tuple(voxel_sizes.shape[1:]) != expected or (
            batch is not None and voxel_sizes.shape[0] != batch
        ):
            raise ValueError(
                f"voxel_sizes must be (B, {self.num_levels}, {SPATIAL_RANK}): one size per sample, "
                f"level and spatial axis in {self.spatial_axes!r} order, for a batch of "
                f"{'any size' if batch is None else batch}; got {tuple(voxel_sizes.shape)}"
            )
        return voxel_sizes.to(self.voxel_sizes)

    def patch_coords(
        self, spatial: Sequence[int], voxel_sizes: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Patch-centre positions in nanometres for concentric levels -> (L * patches, 3) float64,
        or (B, L * patches, 3) from a batch's own `voxel_sizes`, (B, L, 3).

        Their `get_patch_coords` on their default box: level l spans `voxel size x crop` about the
        origin and its patch grid is laid evenly over that span, patch centres at (i + 0.5) / n.
        """
        sizes = self._sizes(voxel_sizes)
        device = sizes.device
        extent = sizes.double() * torch.tensor(
            list(spatial), dtype=torch.float64, device=device
        )
        grids = [
            (torch.arange(s // p, dtype=torch.float64, device=device) + 0.5) / (s // p)
            for s, p in zip(spatial, self.patch_size, strict=True)
        ]
        fractions = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).reshape(1, -1, 3)
        coords = extent[..., None, :] * (fractions - 0.5)  # (..., L, patches, 3)
        return coords.flatten(-3, -2)

    def patchify(self, volumes: torch.Tensor) -> torch.Tensor:
        """(B, L, C, D, H, W) -> (B, L * patches, patch_volume): every level cut into its patches.

        Their patch layout, (p1 p2 p3 c): the patch's own axes first, the channel last. It is what
        the patch projection reads, and the target a masked autoencoder reconstructs.
        """
        gd, gh, gw = self._check(volumes)
        pd, ph, pw = self.patch_size
        batch, levels, channels = volumes.shape[:3]
        x = volumes.reshape(batch, levels, channels, gd, pd, gh, ph, gw, pw)
        return x.permute(0, 1, 3, 5, 7, 4, 6, 8, 2).reshape(batch, levels * gd * gh * gw, -1)

    def embed(self, volumes: torch.Tensor, voxel_sizes: torch.Tensor | None = None) -> torch.Tensor:
        """(B, L, C, D, H, W) -> (B, L * patches, D): the shared patch projection, plus each level's
        scale embedding, from the sample's own `voxel_sizes` (B, L, 3) when they are given."""
        x = self.patchify(volumes).unflatten(1, (volumes.shape[1], -1))
        x = self.level_embed(self.patch_embed(x), self._sizes(voxel_sizes, volumes.shape[0]))
        return x.flatten(1, 2)

    def encode(
        self,
        volumes: torch.Tensor,
        layers: Sequence[int] = (),
        keep: torch.Tensor | None = None,
        voxel_sizes: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """(B, L, C, D, H, W) -> every level's final tokens (B, N, D), and the tokens after each
        block in `layers`.

        `voxel_sizes`, (B, L, 3), are each sample's own level voxel sizes: the scale embedding and
        the rotary positions are computed from them. Without them the configured ones are used.

        `keep`, (B, K) indices into the joint sequence, runs the blocks on those tokens alone, each
        at its own position: the visible patches of masked autoencoding. Their tokens come back in
        `keep`'s order.
        """
        x = self.embed(volumes, voxel_sizes)
        coords = self.patch_coords(volumes.shape[3:], voxel_sizes)
        if keep is not None:
            x = torch.gather(x, 1, keep.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
            coords = self.take_coords(coords, keep)
        first = cast(TransformerRoPELayer, self.blocks[0])  # `nn.ModuleList` items are untyped
        rotary = first.attn.rope.prepare(coords)
        taken = []
        for index, layer in enumerate(self.blocks):
            x = layer(x, rotary)
            if index in layers:
                taken.append(x)
        return x, taken

    @staticmethod
    def take_coords(coords: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        """`patch_coords` at the (B, K) token indices `keep` -> (B, K, 3), shared or per sample."""
        if coords.ndim == 2:
            return coords[keep]
        return torch.gather(coords, 1, keep.unsqueeze(-1).expand(-1, -1, coords.shape[-1]))

    def patch_features(
        self, x: torch.Tensor, voxel_sizes: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, tuple[int, ...]]:
        """The FINEST level's tokens and its patch grid; every level was attended over for them.

        As `MuViT3D.patch_features`: a dense head predicts into the volume it was given, and only
        the finest level is co-registered with it at its resolution.
        """
        grid = self._check(x)
        tokens, _ = self.encode(x, voxel_sizes=voxel_sizes)
        return tokens[:, : math.prod(grid)], grid

    def layer_patch_features(
        self, x: torch.Tensor, layers: Sequence[int], voxel_sizes: torch.Tensor | None = None
    ) -> tuple[list[torch.Tensor], tuple[int, ...]]:
        """The finest level's tokens after each block in `layers`: raw residual stream, no norm."""
        grid = self._check(x)
        _, taken = self.encode(x, tuple(layers), voxel_sizes=voxel_sizes)
        return [tokens[:, : math.prod(grid)] for tokens in taken], grid

    def forward(self, x: torch.Tensor, voxel_sizes: torch.Tensor | None = None) -> torch.Tensor:
        """Every level's final tokens, (B, L * patches, D)."""
        return self.encode(x, voxel_sizes=voxel_sizes)[0]

    def extra_forward_methods(self) -> tuple[str, ...]:
        """`encode` is what the dense heads reach the weights through, not `forward`."""
        return ("encode",)

    def checkpointable_modules(self) -> tuple[nn.Module, ...]:
        return tuple(self.blocks)

    def flops(self, input_shape: tuple[int, ...]) -> int:
        """Forward FLOPs for one (L, C, D, H, W) sample: patch projection, attention, MLP."""
        levels_and_channels = (self.num_levels, self.in_chans)
        if len(input_shape) != 2 + SPATIAL_RANK or tuple(input_shape[:2]) != levels_and_channels:
            raise ValueError(
                f"input_shape must be (levels, channels, D, H, W) = ({self.num_levels}, "
                f"{self.in_chans}, ...), got {tuple(input_shape)}"
            )
        grid = [s // p for s, p in zip(input_shape[2:], self.patch_size, strict=True)]
        n = self.num_levels * math.prod(grid)
        d = self.embed_dim
        patch_volume = self.in_chans * math.prod(self.patch_size)
        hidden = d * self.ff_mult
        per_block = 2 * (4 * n * d * d) + 2 * (2 * n * n * d) + 2 * (2 * n * d * hidden)
        return int(2 * n * patch_volume * d + len(self.blocks) * per_block)
