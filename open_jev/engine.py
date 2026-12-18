"""Device selection, mixed precision, evaluation loop and a typed single-question predictor."""

from __future__ import annotations

import contextlib
from functools import partial
from typing import Any

import torch
from torch.utils.data import DataLoader

from .config import Config
from .data import TASK_INDEX, TASKS, LengthGroupedBatchSampler, QuestionDataset, collate, to_options
from .metrics import summarize
from .packing import PromptPacker


def pick_device(preferred: str | None = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device: torch.device):
    """bf16 autocast where the hardware supports it; bf16 keeps fp32's range so no loss scaling is needed."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    if device.type == "mps":
        return torch.autocast("mps", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def make_packer(config: Config, tokenizer) -> PromptPacker:
    return PromptPacker(tokenizer, config.data.max_state_tokens, config.data.max_option_tokens,
                        config.data.head_fraction)


def make_loader(dataset: QuestionDataset, config: Config, pad_id: int, shuffle: bool, device: torch.device,
                batch_size: int | None = None, num_workers: int | None = None) -> DataLoader:
    batch_size = batch_size or config.data.batch_size
    workers = config.data.num_workers if num_workers is None else num_workers
    common = dict(collate_fn=partial(collate, pad_id=pad_id), num_workers=workers,
                  persistent_workers=workers > 0, pin_memory=device.type == "cuda")
    if config.data.group_by_length:
        sampler = LengthGroupedBatchSampler(dataset.approx_lengths(), batch_size, shuffle=shuffle, seed=config.seed)
        return DataLoader(dataset, batch_sampler=sampler, **common)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, **common)


@torch.no_grad()
def evaluate(model, loader: DataLoader, device: torch.device) -> dict[str, float]:
    was_training = model.training
    model.eval()
    probabilities, labels, tasks = [], [], []
    for batch in loader:
        batch = to_device(batch, device)
        with autocast(device):
            logits = model(**batch)
        probs = torch.softmax(logits.float(), dim=-1).cpu()
        counts = batch["option_mask"].sum(-1).tolist()
        probabilities += [p[:n].tolist() for p, n in zip(probs, counts)]
        labels += batch["labels"].tolist()
        tasks += batch["task"].tolist()
    model.train(was_training)
    return summarize(probabilities, labels, tasks)


class Predictor:
    """Answers raw dataset-format questions with typed outputs."""

    def __init__(self, model, config: Config, tokenizer, device: torch.device):
        self.model = model.eval()
        self.packer = make_packer(config, tokenizer)
        self.pad_id = tokenizer.pad_token_id
        self.device = device

    @classmethod
    def from_checkpoint(cls, directory: str, device: str | None = None) -> "Predictor":
        from transformers import AutoTokenizer

        from .checkpoint import load_checkpoint

        device = pick_device(device)
        model, config, _ = load_checkpoint(directory, device)
        return cls(model, config, AutoTokenizer.from_pretrained(config.model.name), device)

    @torch.no_grad()
    def predict(self, state: str, question: dict[str, Any]) -> dict[str, Any]:
        options, _ = to_options(question)
        kind = question["type"]
        packed = self.packer.pack(kind, question["instructions"], state, options)
        batch = to_device(collate([{"packed": packed, "task": TASK_INDEX[kind], "label": None}], self.pad_id),
                          self.device)
        with autocast(self.device):
            probs = torch.softmax(self.model(**batch)[0].float(), dim=-1).tolist()

        if kind == "choice":
            keys = list(question["criteria"])
            ranked = dict(zip(keys, probs))
            return {"type": kind, "answer": max(ranked, key=ranked.get), "probabilities": ranked}
        if kind == "score":
            expected = sum(level * p for level, p in enumerate(probs))
            return {"type": kind, "answer": int(max(range(len(probs)), key=probs.__getitem__)),
                    "expected_score": expected, "probabilities": probs}
        return {"type": kind, "answer": probs[1] >= 0.5, "p_yes": probs[1]}


__all__ = ["TASKS", "Predictor", "autocast", "evaluate", "make_loader", "make_packer", "pick_device", "to_device"]
