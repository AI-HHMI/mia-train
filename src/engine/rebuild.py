"""Rebuilding a trained algorithm from its run directory, for whatever uses it after training.

`load_algorithm` builds the model and the algorithm from the run's `resolved_config.json` and
loads a checkpoint into them; `apply_overrides` patches that record first, with settings decided
after training. `src/predict.py` and `src/sample.py` both start from here.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

import torch


def assert_checkpoint_is_fully_consumed(algorithm: Any, checkpoint_dir: Path) -> None:
    """Fail if the checkpoint holds model tensors this rebuild has nowhere to put.

    **DCP loads *into* a state dict, and skips whatever the template does not ask for, silently.**
    That makes an incomplete rebuild the worst kind of bug here: a model reconstructed without its
    LoRA adapter loads every base weight, ignores every `lora_a`/`lora_b`, and predicts with the
    *un-adapted* encoder -- which scores near the released-checkpoint baseline it started from. A
    plausible number, attributed to the wrong model, and nothing anywhere says so.

    Compared against `get_model_state_dict`, the same function `CheckpointManager` saves through,
    rather than against `named_parameters()`: an algorithm may hold one module under two names
    (`affinity_seg` exposes its encoder as both `model` and `encoder`), `named_parameters()`
    deduplicates by tensor identity and would report only one of them, and the other would then look
    orphaned. Only the `model.` half of the checkpoint is checked -- `optim.` and `train_state.` are
    not rebuilt here and are not meant to be.
    """
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.state_dict import get_model_state_dict

    stored = set(FileSystemReader(checkpoint_dir).read_metadata().state_dict_metadata)
    have = {f"model.{key}" for key in get_model_state_dict(algorithm)}
    orphaned = sorted(key for key in stored if key.startswith("model.") and key not in have)
    if not orphaned:
        return

    hint = ""
    if any(".lora_" in key for key in orphaned):
        hint = (
            "\nThese are LoRA adapter tensors. The run trained an adapted encoder, so its "
            "resolved_config.json must carry a [lora] section for this rebuild to reproduce it. If "
            "the section is present and this still fires, the model and the checkpoint disagree "
            "about which projections were adapted."
        )
    raise SystemExit(
        f"{len(orphaned)} tensor(s) in {checkpoint_dir} have no slot in the rebuilt model, so DCP "
        f"would load the rest and ignore these without a word: {orphaned[:6]}"
        f"{' ...' if len(orphaned) > 6 else ''}{hint}"
    )


OVERRIDABLE_SECTIONS = ("algorithm", "model")


def _accepted_keys(section: str, name: str) -> set[str]:
    """Constructor keywords the registered `section` implementation named `name` takes.

    Checked against the class rather than only against the run's recorded kwargs, because a knob
    added to a strategy *after* a run was trained is exactly the case `--override` exists for --
    mask-generation thresholds on a checkpoint that predates them -- and the recorded kwargs cannot
    know about it. The class signature can. A typo still fails, against the real menu.
    """
    import inspect

    import components  # noqa: F401  (populates the registries)
    from algorithms.registry import AlgorithmRegistry
    from models.registry import ModelRegistry

    registry = AlgorithmRegistry if section == "algorithm" else ModelRegistry
    parameters = inspect.signature(registry.get(name).__init__).parameters
    return {k for k in parameters if k not in ("self", "model", "dataset", "args", "kwargs")}


def apply_overrides(resolved: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """`section.key=value` settings patched into a run's resolved record -> the patched record.

    For knobs that are legitimately decided *after* training. The clearest case is a promptable
    model's mask-generation thresholds -- how confident a mask must be to keep, how much two must
    overlap to be one -- which have to be tuned against a score on a held-out volume and would
    otherwise need a retrain per value. Restricted to `[algorithm]` and `[model]`: `[data]` is
    supplied by `--data-config`, and nothing under `[trainer]` bears on inference.

    Values are parsed as TOML, so `0.7`, `true`, `"whole"` and `[1, 2]` all mean what they would in
    the config file that set them originally. A key the run never used is refused rather than
    silently added, since a typo would otherwise read as a setting that took effect.
    """
    patched = json.loads(json.dumps(resolved))  # a copy; the caller's record stays as written
    for override in overrides:
        target, separator, literal = override.partition("=")
        section, dot, key = target.partition(".")
        if not separator or not dot or not key:
            raise SystemExit(
                f"--override {override!r}: expected section.key=value, e.g. "
                "algorithm.pred_iou_thresh=0.7"
            )
        if section not in OVERRIDABLE_SECTIONS:
            raise SystemExit(
                f"--override {override!r}: only {OVERRIDABLE_SECTIONS} may be overridden at "
                "prediction time"
            )
        kwargs = patched[section]["kwargs"]
        accepted = _accepted_keys(section, patched[section]["name"])
        if key not in kwargs and key not in accepted:
            raise SystemExit(
                f"--override {override!r}: {patched[section]['name']!r} accepts no {key!r}; the "
                f"run set {sorted(kwargs)} and the class also takes "
                f"{sorted(accepted - set(kwargs))}"
            )
        try:
            kwargs[key] = tomllib.loads(f"value = {literal}")["value"]
        except tomllib.TOMLDecodeError as error:
            raise SystemExit(
                f"--override {override!r}: {literal!r} is not a TOML value ({error}); quote "
                'strings, e.g. algorithm.prefer="whole"'
            ) from None
    return patched


def load_algorithm(
    run_dir: Path,
    device: torch.device,
    step: int | None = None,
    overrides: list[str] | None = None,
) -> tuple[Any, int, dict[str, Any]]:
    """Rebuild the trained algorithm from a run directory. Returns (algorithm, step, resolved).

    `resolved_config.json` records each section as {"name": ..., "kwargs": {...}}, which is exactly
    what the registries take -- so the model is rebuilt from what the run really used rather than
    from a config file that may since have moved on. The resolved settings are returned too, because
    a caller needs them to know what the run's patch size was. `overrides` patches that record
    first; see `apply_overrides`.
    """
    import components  # noqa: F401  (populates the registries)
    from algorithms.registry import AlgorithmRegistry
    from engine.checkpoint import CheckpointManager
    from engine.config import LoRAConfig
    from engine.lora import apply_lora
    from models.registry import ModelRegistry

    resolved = json.loads((run_dir / "resolved_config.json").read_text())
    if overrides:
        resolved = apply_overrides(resolved, overrides)
    model_cfg, algo_cfg, data_cfg = resolved["model"], resolved["algorithm"], resolved["data"]
    model = ModelRegistry.build(model_cfg["name"], **model_cfg["kwargs"])

    # Low-rank adaptation, in the same position `engine.run.build_trainer` applies it: on the bare
    # model, before the algorithm wraps it. `[lora]` is a top-level section rather than part of
    # `[model]`, so rebuilding from `model_cfg` alone produces a *plain* encoder -- see
    # `assert_checkpoint_is_fully_consumed` for what that costs. Absent from every run predating the
    # feature, hence the default: `LoRAConfig()` has rank 0 and is disabled.
    lora_cfg = LoRAConfig(**resolved.get("lora", {}))
    if lora_cfg.enabled():
        print(f"[lora] {apply_lora(model, lora_cfg).summary()}", flush=True)

    algorithm = AlgorithmRegistry.build(
        algo_cfg["name"], model, None,
        input_axes=data_cfg["kwargs"]["output_axes"],
        **algo_cfg["kwargs"],
    )
    algorithm.to(device).eval()

    optimizer = torch.optim.AdamW(algorithm.parameters(), lr=1e-4)
    manager = CheckpointManager(algorithm, optimizer, run_dir / "checkpoints")

    # Checked before loading, so a mismatch costs a second rather than a long job whose output is
    # quietly wrong. Only when the directory is actually there: a missing checkpoint is reported
    # below, and `load_step` names the steps that *do* exist, which is the more useful message.
    path = manager.latest_checkpoint() if step is None else run_dir / "checkpoints" / f"step_{step}"
    if path is not None and path.is_dir():
        assert_checkpoint_is_fully_consumed(algorithm, path)

    # The weights alone: prediction never steps the optimizer, and a checkpoint saved during a
    # frozen-backbone warm-up holds no optimizer state for the backbone, which a full load of a
    # fresh optimizer's template would refuse.
    loaded = (manager.load_latest(model_only=True) if step is None
              else manager.load_step(step, model_only=True))
    if loaded == 0:
        raise SystemExit(f"no checkpoint found under {run_dir / 'checkpoints'}")
    print(f"loaded step {loaded} from {run_dir.name}", flush=True)
    return algorithm, loaded, resolved
