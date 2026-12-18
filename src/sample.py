"""Generate inputs from a trained flow-matching run and write each as an OME-Zarr artifact.

    python src/sample.py <run_dir> --out <dir> [--step N] [--num-samples 16] [--batch-size 4]
                         [--steps 50] [--seed 0] [--weights ema|online]

Writes `<dir>/sample_<seed>_<index>.zarr` for every sample: uint8, at the input size the run's
encoder is configured for and at the run's voxel size, so a viewer opens it like a prediction. A
run trained at each volume's own resolution has no single voxel size; its samples get 1 nm voxels.

A sample depends only on the checkpoint, the weights, the step count and its own seed and index,
not on the batch size or on how many samples were asked for. More GPUs is therefore an LSF array
over `--seed`, one process per GPU.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import torch

from algorithms.flow_matching import WEIGHTS
from engine.rebuild import load_algorithm
from prediction.artifact import write_ome_artifact
from utils.provenance import code_version

#: Sample `index` under `--seed` draws its noise from seed `seed * SAMPLES_PER_SEED + index`.
SAMPLES_PER_SEED = 1_000_000


def noise_seed(seed: int, index: int) -> int:
    """The seed of one sample's starting noise: its own stream, whatever else is generated."""
    if not 0 <= index < SAMPLES_PER_SEED:
        raise ValueError(f"sample index must be in [0, {SAMPLES_PER_SEED}), got {index}")
    return seed * SAMPLES_PER_SEED + index


def geometry(resolved: dict[str, Any]) -> tuple[str, list[float]]:
    """The spatial axes the run's data came in, and their voxel size in nm (1 if it has none)."""
    data = resolved["data"]["kwargs"]
    axes = "".join(axis for axis in data["output_axes"] if axis in "xyz")
    resolutions = data.get("resolutions")
    voxel = [float(v) for v in resolutions[0]] if resolutions else [1.0] * len(axes)
    return axes, voxel


def generate(
    run_dir: Path,
    out_dir: Path,
    *,
    step: int | None = None,
    num_samples: int = 16,
    batch_size: int = 4,
    steps: int = 50,
    seed: int = 0,
    weights: str = "ema",
    device: torch.device | None = None,
) -> list[Path]:
    """Sample `num_samples` inputs from the run's checkpoint and write them. Returns their paths."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    algorithm, loaded_step, resolved = load_algorithm(run_dir, device, step)
    if not hasattr(algorithm, "sample"):
        raise SystemExit(
            f"{resolved['algorithm']['name']!r} has no sampler: sample.py generates from "
            "flow_matching runs"
        )
    axes, voxel_nm = geometry(resolved)
    attrs = {
        "kind": "sample",
        "axes": axes,
        "run": run_dir.name,
        "run_dir": str(run_dir),
        "step": loaded_step,
        "weights": weights,
        "seed": seed,
        "steps": steps,
        "network_passes": 2 * steps - 1,
        "code_version": code_version(Path(__file__).resolve().parents[1]),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for first in range(0, num_samples, batch_size):
        indices = range(first, min(first + batch_size, num_samples))
        started = time.perf_counter()
        noise = torch.cat([
            algorithm.initial_noise(
                1, torch.Generator(device=device).manual_seed(noise_seed(seed, index))
            )
            for index in indices
        ])
        with torch.autocast(device.type, dtype=torch.bfloat16):
            samples = algorithm.sample(noise, steps=steps, weights=weights)
        stored = (samples * 255).round().to(torch.uint8).cpu().numpy()

        for index, volume in zip(indices, stored, strict=True):
            paths.append(write_ome_artifact(
                out_dir / f"sample_{seed}_{index:04d}.zarr",
                volume[0] if volume.shape[0] == 1 else volume,  # one channel: no channel axis
                axes=axes,
                voxel_nm=voxel_nm,
                translation_nm=[0.0] * len(axes),
                attrs={**attrs, "index": index, "noise_seed": noise_seed(seed, index)},
            ))
        seconds = (time.perf_counter() - started) / len(indices)
        print(
            f"samples {indices[0]}-{indices[-1]} of {num_samples}: {seconds:.1f} s per sample",
            flush=True,
        )
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="a mia-train flow_matching run directory")
    parser.add_argument("--out", type=Path, required=True, help="directory to write samples to")
    parser.add_argument("--step", type=int, default=None,
                        help="checkpoint step to sample from (default: the latest)")
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4, help="samples generated together")
    parser.add_argument("--steps", type=int, default=50,
                        help="sampler steps; a sample takes 2 * steps - 1 network passes")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--weights", choices=WEIGHTS, default="ema",
                        help="the moving average of the weights, or the trained weights")
    args = parser.parse_args(argv)

    generate(
        args.run_dir, args.out, step=args.step, num_samples=args.num_samples,
        batch_size=args.batch_size, steps=args.steps, seed=args.seed, weights=args.weights,
    )


if __name__ == "__main__":
    main()
