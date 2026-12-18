"""Multi-task objective: cross-entropy over the real options, plus an ordinal penalty for score questions."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import LossConfig
from .data import TASK_INDEX, TASKS


def jev_loss(logits: torch.Tensor, labels: torch.Tensor, task: torch.Tensor, option_mask: torch.Tensor,
             config: LossConfig) -> tuple[torch.Tensor, dict[str, float]]:
    """Returns the weighted batch loss and its per-task means (for logging)."""
    logits = logits.float()
    log_probs = F.log_softmax(logits, dim=-1).masked_fill(~option_mask, 0.0)
    num_options = option_mask.sum(-1, keepdim=True)

    # Label smoothing spread over the *real* options only (padded options would otherwise dominate)
    target = F.one_hot(labels, logits.shape[-1]).float()
    if config.label_smoothing > 0:
        uniform = option_mask.float() / num_options
        target = (1 - config.label_smoothing) * target + config.label_smoothing * uniform
    per_example = -(target * log_probs).sum(-1)

    # Score levels are ordered: predicting 3 when the answer is 4 should cost less than predicting 0
    is_score = task == TASK_INDEX["score"]
    if config.ordinal_weight > 0 and is_score.any():
        levels = torch.arange(logits.shape[-1], device=logits.device).float()
        distance = (levels[None] - labels[:, None].float()).abs() / (num_options - 1).clamp(min=1)
        expected_distance = (log_probs.exp() * option_mask * distance).sum(-1)
        per_example = per_example + config.ordinal_weight * expected_distance * is_score

    weights = torch.tensor([float(config.task_weights.get(name, 1.0)) for name in TASKS],
                           device=logits.device)[task]
    loss = (weights * per_example).sum() / weights.sum().clamp(min=1e-8)

    parts = {}
    for name, index in TASK_INDEX.items():
        selected = task == index
        if selected.any():
            parts[f"loss_{name}"] = per_example[selected].mean().item()
    return loss, parts
