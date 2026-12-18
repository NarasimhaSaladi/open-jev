"""Training loop with gradient accumulation, bf16 autocast, cosine schedule and best-checkpoint tracking."""

from __future__ import annotations

import json
import math
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from .checkpoint import load_weights_into, save_checkpoint
from .config import Config
from .data import LengthGroupedBatchSampler, QuestionDataset, load_questions
from .engine import autocast, evaluate, make_loader, make_packer, pick_device, to_device
from .losses import jev_loss
from .model import build_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class RunLog:
    def __init__(self, root: str, name: str, config: Config):
        self.dir = Path(root) / f"{name}-{datetime.now():%Y%m%d-%H%M%S}"
        self.dir.mkdir(parents=True)
        (self.dir / "config.yaml").write_text(yaml.safe_dump(config.to_dict(), sort_keys=False))
        self.start = time.time()
        print(f"run directory: {self.dir}")

    def write(self, step: int, split: str, **values) -> None:
        record = {"step": step, "split": split, "elapsed_s": round(time.time() - self.start, 1), **values}
        with open(self.dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        shown = " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()
                         if not k.startswith("count_"))
        print(shown, flush=True)


def lr_lambda(warmup: int, total: int):
    def schedule(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return schedule


def train(config: Config, name: str, init_from: str | None = None, device: str | None = None) -> Path:
    from transformers import AutoTokenizer

    seed_everything(config.seed)
    device = pick_device(device)
    tokenizer = AutoTokenizer.from_pretrained(config.model.name)
    packer = make_packer(config, tokenizer)

    model = build_model(config)
    if init_from:
        meta = load_weights_into(model, init_from, config)
        print(f"initialised from {init_from} (step {meta['step']})")
    model.to(device)

    log = RunLog(config.logging.out_dir, name, config)
    adapter_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = list(model.head.parameters())
    print(f"device={device} trainable: adapter={sum(p.numel() for p in adapter_params):,} "
          f"head={sum(p.numel() for p in head_params):,}")

    data = config.data
    train_set = QuestionDataset(load_questions(data.dataset, "train", data.max_train_questions, config.seed), packer)
    train_loader = make_loader(train_set, config, tokenizer.pad_token_id, shuffle=True, device=device)
    eval_loader = None
    if data.max_eval_questions != 0:
        eval_set = QuestionDataset(load_questions(data.dataset, "test", data.max_eval_questions, config.seed), packer)
        eval_loader = make_loader(eval_set, config, tokenizer.pad_token_id, shuffle=False, device=device)
    print(f"train questions={len(train_set):,} eval questions={len(eval_loader.dataset) if eval_loader else 0:,}")

    opt = config.optim
    groups = [{"params": head_params, "lr": opt.lr_head}]
    if adapter_params:
        groups.append({"params": adapter_params, "lr": opt.lr_lora})
    optimizer = torch.optim.AdamW(groups, weight_decay=opt.weight_decay)

    accum = max(1, opt.grad_accum_steps)
    micro_per_epoch = len(train_loader)
    steps_per_epoch = math.ceil(micro_per_epoch / accum)
    total_steps = steps_per_epoch * opt.epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda(int(opt.warmup_ratio * total_steps), total_steps))
    last_group = micro_per_epoch - (steps_per_epoch - 1) * accum

    def run_eval(step: int, best: float) -> float:
        metrics = evaluate(model, eval_loader, device)
        log.write(step, "eval", **metrics)
        if metrics["accuracy"] > best:
            save_checkpoint(model, config, log.dir / "checkpoints" / "best", step, metrics)
            return metrics["accuracy"]
        return best

    step, best = 0, -1.0
    if init_from and eval_loader is not None:
        best = run_eval(step, best)
    model.train()
    seen = {"loss": 0.0, "correct": 0, "count": 0}
    for epoch in range(opt.epochs):
        if isinstance(train_loader.batch_sampler, LengthGroupedBatchSampler):
            train_loader.batch_sampler.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)
        for micro, batch in enumerate(train_loader):
            batch = to_device(batch, device)
            with autocast(device):
                logits = model(**batch)
            loss, parts = jev_loss(logits, batch["labels"], batch["task"], batch["option_mask"], config.loss)
            in_last_group = micro >= (steps_per_epoch - 1) * accum
            (loss / (last_group if in_last_group else accum)).backward()

            correct = (logits.argmax(-1) == batch["labels"]).sum().item()
            seen["loss"] += loss.item() * len(logits)
            seen["correct"] += correct
            seen["count"] += len(logits)
            if (micro + 1) % accum and micro + 1 != micro_per_epoch:
                continue

            grad_norm = torch.nn.utils.clip_grad_norm_(head_params + adapter_params, opt.grad_clip).item()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % config.logging.log_every == 0 or step == total_steps:
                log.write(step, "train", epoch=epoch, loss=seen["loss"] / seen["count"],
                          accuracy=seen["correct"] / seen["count"], grad_norm=grad_norm,
                          lr_head=scheduler.get_last_lr()[0], **parts)
                seen = {"loss": 0.0, "correct": 0, "count": 0}
            if step % config.logging.save_every == 0:
                save_checkpoint(model, config, log.dir / "checkpoints" / "last", step)
            if eval_loader is not None and step % config.logging.eval_every == 0:
                best = run_eval(step, best)

    final_metrics = {}
    if eval_loader is not None:
        if step % config.logging.eval_every:
            best = run_eval(step, best)
        final_metrics = {"best_eval_accuracy": best}
    final = save_checkpoint(model, config, log.dir / "checkpoints" / "final", step, final_metrics)
    (log.dir / "summary.json").write_text(json.dumps(
        {"steps": step, "duration_s": round(time.time() - log.start, 1), "checkpoint": str(final), **final_metrics},
        indent=2))
    print(f"saved final checkpoint to {final}")
    return log.dir
