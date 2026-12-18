"""Dataset loading, question flattening, length-grouped batching and collation."""

from __future__ import annotations

import json
import random
from typing import Any, Iterator

import torch
from torch.utils.data import Dataset, Sampler

from .packing import PAD, PromptPacker

TASKS = ("choice", "noul", "score")
TASK_INDEX = {name: i for i, name in enumerate(TASKS)}


def to_options(question: dict[str, Any]) -> tuple[list[str], int | None]:
    """Maps a raw question to its option strings and (if labelled) the index of the correct option."""
    kind = question["type"]
    if kind == "choice":
        keys = list(question["criteria"])
        options = [f"{key}: {text}" if text else key for key, text in question["criteria"].items()]
        label = keys.index(question["label"]) if "label" in question else None
    elif kind == "score":
        # Options share position ids, so the level number is spelled out to keep the scale ordered
        options = [f"{level}: {text}" for level, text in enumerate(question["criteria"])]
        label = question.get("label")
    elif kind == "noul":
        options = ["no", "yes"]
        label = int(question["label"]) if "label" in question else None
    else:
        raise ValueError(f"unknown question type {kind!r}")
    return options, label


def flatten_rows(rows: dict[str, list]) -> dict[str, list]:
    """Each dataset row holds several questions about one state; emit one record per question."""
    out: dict[str, list] = {"state": [], "task": [], "instructions": [], "options": [], "label": []}
    for state, questions in zip(rows["state"], rows["questions_json"]):
        for question in json.loads(questions).values():
            options, label = to_options(question)
            out["state"].append(state)
            out["task"].append(TASK_INDEX[question["type"]])
            out["instructions"].append(question["instructions"])
            out["options"].append(options)
            out["label"].append(label)
    return out


def load_questions(dataset: str, split: str, limit: int | None = None, seed: int = 0):
    from datasets import load_dataset

    rows = load_dataset(dataset, split=split).shuffle(seed=seed)
    if limit is not None:
        rows = rows.select(range(min(limit, len(rows))))  # every row has at least one question
    questions = rows.map(flatten_rows, batched=True, remove_columns=rows.column_names)
    if limit is not None:
        questions = questions.select(range(min(limit, len(questions))))
    return questions


class QuestionDataset(Dataset):
    def __init__(self, questions, packer: PromptPacker):
        self.questions = questions
        self.packer = packer

    def __len__(self) -> int:
        return len(self.questions)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.questions[index]
        packed = self.packer.pack(TASKS[row["task"]], row["instructions"], row["state"], row["options"])
        return {"packed": packed, "task": row["task"], "label": row["label"]}

    def approx_lengths(self) -> list[int]:
        """Cheap token-count estimate (about 4 characters per token) used only for batching."""
        cap = self.packer.max_state_tokens
        states, instructions, options = (self.questions[c] for c in ("state", "instructions", "options"))
        return [min(len(s) // 4, cap) + len(i) // 4 + sum(len(o) // 4 + 3 for o in opts)
                for s, i, opts in zip(states, instructions, options)]


class LengthGroupedBatchSampler(Sampler[list[int]]):
    """Shuffles, then sorts within large windows so each batch holds similar lengths (much less padding)."""

    def __init__(self, lengths: list[int], batch_size: int, shuffle: bool = True, seed: int = 0, window: int = 64):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.window = window * batch_size
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        order = list(range(len(self.lengths)))
        if self.shuffle:
            rng.shuffle(order)
        batches = []
        for start in range(0, len(order), self.window):
            chunk = sorted(order[start:start + self.window], key=self.lengths.__getitem__, reverse=True)
            batches += [chunk[i:i + self.batch_size] for i in range(0, len(chunk), self.batch_size)]
        if self.shuffle:
            rng.shuffle(batches)
        yield from batches


def collate(batch: list[dict[str, Any]], pad_id: int) -> dict[str, torch.Tensor]:
    size = len(batch)
    length = max(len(item["packed"]) for item in batch)
    num_options = max(len(item["packed"].option_last) for item in batch)

    input_ids = torch.full((size, length), pad_id, dtype=torch.long)
    position_ids = torch.zeros((size, length), dtype=torch.long)
    segment_ids = torch.full((size, length), PAD, dtype=torch.long)
    option_last = torch.zeros((size, num_options), dtype=torch.long)
    option_mask = torch.zeros((size, num_options), dtype=torch.bool)
    answer_last = torch.zeros(size, dtype=torch.long)

    for row, item in enumerate(batch):
        packed = item["packed"]
        n, c = len(packed), len(packed.option_last)
        input_ids[row, :n] = torch.tensor(packed.input_ids)
        position_ids[row, :n] = torch.tensor(packed.position_ids)
        segment_ids[row, :n] = torch.tensor(packed.segment_ids)
        option_last[row, :c] = torch.tensor(packed.option_last)
        option_mask[row, :c] = True
        answer_last[row] = packed.answer_last

    out = {
        "input_ids": input_ids,
        "position_ids": position_ids,
        "segment_ids": segment_ids,
        "option_last": option_last,
        "option_mask": option_mask,
        "answer_last": answer_last,
        "task": torch.tensor([item["task"] for item in batch], dtype=torch.long),
    }
    if all(item["label"] is not None for item in batch):
        out["labels"] = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    return out
