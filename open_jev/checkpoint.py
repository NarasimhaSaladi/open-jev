"""Self-contained checkpoints: LoRA adapter + head weights (safetensors) + the full config.

Base backbone weights are not copied; they are re-downloaded from the model hub on load. Nothing is
unpickled when loading, so a checkpoint from an untrusted source cannot execute code.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .config import Config
from .model import JevModel, build_model, load_backbone

FORMAT_VERSION = 1


def save_checkpoint(model: JevModel, config: Config, directory: str | Path, step: int,
                    metrics: dict | None = None) -> Path:
    from peft import PeftModel, get_peft_model_state_dict

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    head = {k: v.detach().cpu().contiguous() for k, v in model.head.state_dict().items()}
    save_file(head, directory / "head.safetensors")
    if isinstance(model.backbone, PeftModel):
        adapter = {k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(model.backbone).items()}
        save_file(adapter, directory / "adapter.safetensors")
    (directory / "meta.json").write_text(json.dumps(
        {"format_version": FORMAT_VERSION, "step": step, "metrics": metrics or {}, "config": config.to_dict()},
        indent=2))
    return directory


def resolve_checkpoint(location: str | Path) -> Path:
    """Returns a local checkpoint directory, downloading ``user/repo`` (or ``user/repo@revision``) from the Hub."""
    path = Path(location)
    if path.exists() or isinstance(location, Path) or str(location).count("/") != 1 or "\\" in str(location):
        return path
    from huggingface_hub import snapshot_download

    repo_id, _, revision = str(location).partition("@")
    return Path(snapshot_download(repo_id, revision=revision or None,
                                  allow_patterns=["meta.json", "*.safetensors"]))


def read_meta(directory: str | Path) -> dict:
    path = Path(directory) / "meta.json"
    if not path.exists():
        raise FileNotFoundError(f"{directory} is not a checkpoint (no meta.json)")
    meta = json.loads(path.read_text())
    if meta.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"unsupported checkpoint format {meta.get('format_version')}")
    return meta


def load_weights_into(model: JevModel, directory: str | Path, config: Config) -> dict:
    """Loads saved adapter + head weights into a freshly built model with the same architecture."""
    from peft import PeftModel, set_peft_model_state_dict

    directory = resolve_checkpoint(directory)
    meta = read_meta(directory)
    saved = Config.from_dict(meta["config"]).architecture()
    if saved != config.architecture():
        raise ValueError(f"checkpoint architecture does not match the config:\n saved:   {saved}\n "
                         f"current: {config.architecture()}")
    model.head.load_state_dict(load_file(directory / "head.safetensors"))
    if isinstance(model.backbone, PeftModel):
        result = set_peft_model_state_dict(model.backbone, load_file(directory / "adapter.safetensors"))
        missing = [k for k in result.missing_keys if "lora_" in k]
        if missing or result.unexpected_keys:
            raise ValueError(f"adapter mismatch: missing={missing[:3]} unexpected={result.unexpected_keys[:3]}")
    return meta


def load_checkpoint(directory: str | Path, device: torch.device | str = "cpu") -> tuple[JevModel, Config, dict]:
    directory = resolve_checkpoint(directory)
    meta = read_meta(directory)
    config = Config.from_dict(meta["config"])
    config.model.gradient_checkpointing = False
    model = build_model(config, load_backbone(config))
    load_weights_into(model, directory, config)
    return model.to(device).eval(), config, meta
