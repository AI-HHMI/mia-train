from __future__ import annotations

import dataclasses
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from distributed.parallel_dims import ParallelDims
from engine.config import AugmentConfig, InitConfig, LoRAConfig, TrainerConfig

_COMPONENT_SECTIONS = ("model", "algorithm", "data")
# Every top-level key `load_run_config` reads; anything else in a config is a mistake.
_TOP_LEVEL = frozenset(
    {"experiment_name", *_COMPONENT_SECTIONS, "trainer", "parallelism", "val_data", "init",
     "augment", "val_augment", "lora"}
)


@dataclass(frozen=True)
class ComponentConfig:
    """A registry lookup key plus the keyword arguments to construct it with."""

    name: str
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RunConfig:
    """One fully resolved training run, assembled from a .toml file."""

    experiment_name: str
    model: ComponentConfig
    algorithm: ComponentConfig
    data: ComponentConfig
    trainer: TrainerConfig
    parallelism: ParallelDims = field(default_factory=ParallelDims)
    val_data: ComponentConfig | None = None
    init: InitConfig = field(default_factory=InitConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    val_augment: AugmentConfig = field(default_factory=AugmentConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)

    def __post_init__(self) -> None:
        """Validation that spans sections, and so cannot live in either one's own `__post_init__`.

        `[lora]` and `[trainer].freeze_backbone_steps` are mutually exclusive, and the reason is a
        measured silent failure rather than a matter of taste. LoRA freezes the base weights before
        the Trainer is built, so `build_param_groups` -- which skips anything not requiring grad --
        leaves them out of the optimizer permanently. `Trainer._set_backbone_frozen(False)` at the
        warm-up boundary then sets `requires_grad = True` on all of them, and the run:

          - reports `[freeze] unfroze 302.1M params`, which is false;
          - begins allocating gradients for 302M frozen tensors, which are never applied because no
            param group holds them;
          - carries on training only the adapters, exactly as before the boundary.

        Nothing raises. The two mechanisms also answer the same question -- how to keep a randomly
        initialised head from disturbing a pretrained encoder -- and LoRA answers it more strongly,
        since a zero-initialised delta means the encoder starts as an exact identity to its
        pretrained self rather than merely being held still for a while.

        `[lora]` and `[trainer].freeze_encoder` are mutually exclusive too. The adapters live
        inside the model, so the freeze holds them at zero and only the head trains.

        `[val_augment]` needs a `[val_data]` to apply to.
        """
        if self.val_augment.enabled() and self.val_data is None:
            raise ValueError(
                "[val_augment] is set but the config has no [val_data], so it would apply to "
                "nothing. Add [val_data], or drop the section."
            )
        if self.lora.enabled() and self.trainer.freeze_encoder:
            raise ValueError(
                "[lora] and [trainer].freeze_encoder cannot both be set. freeze_encoder holds "
                "every tensor of the model fixed, the adapters included, so the run would train "
                "the head alone and the adapters would stay at zero."
            )
        if self.lora.enabled() and self.trainer.freeze_backbone_steps > 0:
            raise ValueError(
                "[lora] and [trainer].freeze_backbone_steps cannot both be set. LoRA freezes the "
                "base weights before the optimizer is built, so they are never in it; the warm-up "
                "boundary would then flip requires_grad back on for tensors no param group holds, "
                "which allocates their gradients, reports a large unfreeze that never happened, "
                "changes nothing about what trains. Drop freeze_backbone_steps -- a zero-"
                "initialised adapter already starts the encoder at its pretrained function, which "
                "is what the warm-up was approximating."
            )


def _component(raw: dict[str, Any], section: str) -> ComponentConfig:
    body = dict(raw[section])
    if "name" not in body:
        raise ValueError(f"[{section}] must set 'name' to select a registered implementation")
    return ComponentConfig(name=body.pop("name"), kwargs=body)


def _dataclass_from_section(cls: Any, body: dict[str, Any], section: str) -> Any:
    """Build a dataclass from a config section, naming unknown keys instead of raising TypeError."""
    valid = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(body) - valid)
    if unknown:
        raise ValueError(
            f"[{section}] has unknown key(s) {unknown}; valid keys are {sorted(valid)}"
        )
    return cls(**body)


def load_run_config(path: Path) -> RunConfig:
    """Parse a run configuration. Raises ValueError with the offending section named on any
    missing section, missing 'name', or unrecognized key."""
    with path.open("rb") as handle:
        raw = tomllib.load(handle)

    if "experiment_name" not in raw:
        raise ValueError("config must set a top-level 'experiment_name'")
    missing = [section for section in (*_COMPONENT_SECTIONS, "trainer") if section not in raw]
    if missing:
        raise ValueError(f"config is missing required section(s): {missing}")
    # A misspelled optional section is otherwise dropped and its defaults used without a word:
    # `[LoRA]` fine-tunes the whole encoder, `[intit]` trains from scratch, `[augmnet]` trains with
    # no augmentation. A stray key above the first header goes the same way.
    unknown = sorted(set(raw) - _TOP_LEVEL)
    if unknown:
        raise ValueError(
            f"config has unknown top-level key(s) or section(s) {unknown}; valid ones are "
            f"{sorted(_TOP_LEVEL)}"
        )

    return RunConfig(
        experiment_name=raw["experiment_name"],
        model=_component(raw, "model"),
        algorithm=_component(raw, "algorithm"),
        data=_component(raw, "data"),
        trainer=_dataclass_from_section(TrainerConfig, dict(raw["trainer"]), "trainer"),
        parallelism=_dataclass_from_section(
            ParallelDims, dict(raw.get("parallelism", {})), "parallelism"
        ),
        val_data=_component(raw, "val_data") if "val_data" in raw else None,
        init=_dataclass_from_section(InitConfig, dict(raw.get("init", {})), "init"),
        augment=_dataclass_from_section(
            AugmentConfig, dict(raw.get("augment", {})), "augment"
        ),
        val_augment=_dataclass_from_section(
            AugmentConfig, dict(raw.get("val_augment", {})), "val_augment"
        ),
        lora=_dataclass_from_section(LoRAConfig, dict(raw.get("lora", {})), "lora"),
    )


def as_plain_dict(config: RunConfig) -> dict[str, Any]:
    """Fully resolved settings, including defaults absent from the source file."""
    return dataclasses.asdict(config)


def flatten_resolved(config: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Nested resolved settings as dotted paths, e.g. {"model.kwargs.embed_dim": 768}."""
    flat: dict[str, Any] = {}
    for key, value in config.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten_resolved(value, f"{path}."))
        else:
            # Tuples are normalised to lists because the two sides of a comparison come from
            # different places: the live config holds tuples (several `__post_init__`s freeze
            # sequences so a config stays hashable), while a stored `resolved_config.json` read them
            # back as lists, JSON having no tuple type. Without this the round trip itself looks
            # like a change, and for a key under `_INCOMPATIBLE_ON_RESUME` that is fatal:
            # `[lora].targets`
            # made every LoRA run unresumable, reported as "the architecture changed
            # (['attn_qkv'] -> ('attn_qkv',))". `[init].skip` had the same shape, harmlessly, and
            # printed a spurious "continuing with changed settings" line on every resume.
            flat[path] = list(value) if isinstance(value, tuple) else value
    return flat


def diff_resolved(old: dict[str, Any], new: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Settings that differ between two resolved configs, as path -> (old, new).

    Used when resuming, to say plainly what changed since the run was started rather than
    letting a silent difference alter training half way through.
    """
    before, after = flatten_resolved(old), flatten_resolved(new)
    return {
        path: (before.get(path), after.get(path))
        for path in sorted(set(before) | set(after))
        if before.get(path) != after.get(path)
    }
