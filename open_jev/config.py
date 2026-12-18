"""Typed experiment configuration loaded from YAML, with dotted command-line overrides."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    name: str = "Qwen/Qwen3-0.6B"
    num_layers: int | None = 20          # keep only the first N decoder layers (None = all)
    dtype: str = "bfloat16"              # weights of the frozen backbone: bfloat16 | float32
    attn_implementation: str = "sdpa"    # sdpa | eager
    gradient_checkpointing: bool = False


@dataclass
class LoraConfig:
    last_k_layers: int = 4               # 0 = frozen backbone, only the head trains
    r: int = 8
    alpha: int = 16
    dropout: float = 0.0
    include_mlp: bool = False            # also adapt gate/up/down projections


@dataclass
class HeadConfig:
    dim: int = 512
    num_layers: int = 2
    num_heads: int = 8
    dropout: float = 0.1
    pooling: str = "last+mean"           # last | last+mean


@dataclass
class DataConfig:
    dataset: str = "avbiswas/bev-decision-150K"
    max_train_questions: int | None = None
    max_eval_questions: int | None = 5000   # 0 disables evaluation, None = full split
    max_state_tokens: int = 512
    max_option_tokens: int = 64
    head_fraction: float = 0.75          # share of the state budget kept from the start when truncating
    batch_size: int = 16
    num_workers: int = 2
    group_by_length: bool = True


@dataclass
class LossConfig:
    label_smoothing: float = 0.0
    ordinal_weight: float = 0.5          # extra expected-distance penalty for score questions
    task_weights: dict[str, float] = field(default_factory=lambda: {"choice": 1.0, "noul": 1.0, "score": 1.0})


@dataclass
class OptimConfig:
    epochs: int = 1
    lr_lora: float = 1e-4
    lr_head: float = 5e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    grad_clip: float = 1.0
    grad_accum_steps: int = 1


@dataclass
class LoggingConfig:
    log_every: int = 20
    eval_every: int = 500
    save_every: int = 500
    out_dir: str = "runs"


@dataclass
class Config:
    seed: int = 0
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    head: HeadConfig = field(default_factory=HeadConfig)
    data: DataConfig = field(default_factory=DataConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Config":
        return _build(cls, raw or {}, "config")

    @classmethod
    def from_yaml(cls, path: str | Path, overrides: list[str] | None = None) -> "Config":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        for item in overrides or []:
            key, sep, value = item.partition("=")
            if not sep:
                raise ValueError(f"override must look like section.key=value, got {item!r}")
            node = raw
            *parents, leaf = key.split(".")
            for part in parents:
                node = node.setdefault(part, {})
            node[leaf] = yaml.safe_load(value)
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def architecture(self) -> dict[str, Any]:
        """The parts of the config that must match for saved weights to load."""
        def shape_only(section):
            return {k: v for k, v in dataclasses.asdict(section).items() if k != "dropout"}

        return {"model": {"name": self.model.name, "num_layers": self.model.num_layers},
                "lora": shape_only(self.lora), "head": shape_only(self.head)}


def _build(cls, raw: dict[str, Any], where: str):
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(raw) - set(known)
    if unknown:
        raise ValueError(f"unknown key(s) in {where}: {sorted(unknown)}")
    kwargs = {}
    for name, value in raw.items():
        default = known[name].default_factory() if known[name].default_factory is not dataclasses.MISSING else None
        if dataclasses.is_dataclass(default) and isinstance(value, dict):
            kwargs[name] = _build(type(default), value, f"{where}.{name}")
        elif isinstance(known[name].default, float) and isinstance(value, (int, str)) and not isinstance(value, bool):
            kwargs[name] = float(value)  # PyYAML reads "1e-4" as a string
        else:
            kwargs[name] = value
    return cls(**kwargs)
