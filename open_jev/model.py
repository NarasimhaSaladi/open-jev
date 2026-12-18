"""Backbone + option scorer.

The backbone reads the packed sequence once. For every option we take the hidden state of its final
token (which has seen the whole option and the context) and, with ``pooling="last+mean"``, the mean of
all its tokens. A small transformer then lets the options, the answer slot and a task token exchange
information. It has no positional encoding, so it is permutation-equivariant over the options.
Finally the answer slot scores each option with a scaled dot product, which works for any number of options.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from transformers import AutoModel

from .config import Config
from .data import TASKS
from .packing import segment_attention_mask

MASKED_LOGIT = -1e9


class OptionScorer(nn.Module):
    TASK_ROLE, ANSWER_ROLE, OPTION_ROLE = range(3)

    def __init__(self, hidden_size: int, num_tasks: int, dim: int = 512, num_layers: int = 2, num_heads: int = 8,
                 dropout: float = 0.1, pooling: str = "last+mean"):
        super().__init__()
        if pooling not in ("last", "last+mean"):
            raise ValueError(f"unknown pooling {pooling!r}")
        self.pooling = pooling
        self.dim = dim
        option_in = hidden_size * (2 if pooling == "last+mean" else 1)
        self.option_in = nn.Sequential(nn.LayerNorm(option_in), nn.Linear(option_in, dim))
        self.answer_in = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, dim))
        self.task_embedding = nn.Embedding(num_tasks, dim)
        self.role_embedding = nn.Embedding(3, dim)
        layer = nn.TransformerEncoderLayer(dim, num_heads, 4 * dim, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)

    def forward(self, option_features, answer_features, option_mask, task):
        # option_features: [B, C, F], answer_features: [B, H], option_mask: [B, C] (True = real option), task: [B]
        roles = self.role_embedding.weight
        options = self.option_in(option_features) + roles[self.OPTION_ROLE]
        answer = self.answer_in(answer_features)[:, None] + roles[self.ANSWER_ROLE]
        task_token = self.task_embedding(task)[:, None] + roles[self.TASK_ROLE]

        x = torch.cat([task_token, answer, options], dim=1)
        always = torch.zeros(option_mask.shape[0], 2, dtype=torch.bool, device=option_mask.device)
        ignore = torch.cat([always, ~option_mask], dim=1)
        x = self.norm(self.encoder(x, src_key_padding_mask=ignore))

        logits = torch.einsum("bd,bcd->bc", self.query(x[:, 1]), self.key(x[:, 2:])) / math.sqrt(self.dim)
        return logits.masked_fill(~option_mask, MASKED_LOGIT)


class JevModel(nn.Module):
    def __init__(self, backbone: nn.Module, head: OptionScorer):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.bool_mask = getattr(backbone.config, "_attn_implementation", "sdpa") != "eager"

    @property
    def backbone_trainable(self) -> bool:
        return any(p.requires_grad for p in self.backbone.parameters())

    def forward(self, input_ids, position_ids, segment_ids, option_last, option_mask, answer_last, task, **_):
        mask = segment_attention_mask(segment_ids)
        if not self.bool_mask:  # eager attention adds the mask to the scores
            mask = torch.zeros(mask.shape, device=mask.device).masked_fill(~mask, MASKED_LOGIT)

        with torch.set_grad_enabled(torch.is_grad_enabled() and self.backbone_trainable):
            hidden = self.backbone(input_ids=input_ids, attention_mask=mask, position_ids=position_ids,
                                   use_cache=False).last_hidden_state

        # Pooling and the head run in fp32: bf16 logits are too coarse for a stable loss
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            hidden = hidden.float()
            rows = torch.arange(hidden.shape[0], device=hidden.device)
            features = hidden[rows[:, None], option_last]                           # [B, C, H]
            if self.head.pooling == "last+mean":
                numbers = torch.arange(1, option_last.shape[1] + 1, device=hidden.device)
                member = (segment_ids[:, None, :] == numbers[None, :, None]).float()  # [B, C, L]
                mean = member @ hidden / member.sum(-1, keepdim=True).clamp(min=1)
                features = torch.cat([features, mean], dim=-1)
            return self.head(features, hidden[rows, answer_last], option_mask, task)


def lora_target_pattern(num_layers: int, last_k: int, include_mlp: bool) -> str:
    layers = "|".join(str(i) for i in range(num_layers - last_k, num_layers))
    modules = r"self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    if include_mlp:
        modules = rf"({modules}|mlp\.(gate_proj|up_proj|down_proj))"
    return rf".*layers\.({layers})\.{modules}"


def load_backbone(config: Config) -> nn.Module:
    kwargs = {"dtype": getattr(torch, config.model.dtype), "attn_implementation": config.model.attn_implementation}
    if config.model.num_layers is not None:
        kwargs["num_hidden_layers"] = config.model.num_layers  # later layers are never loaded or run
    return AutoModel.from_pretrained(config.model.name, **kwargs)


def build_model(config: Config, backbone: nn.Module | None = None) -> JevModel:
    """Wraps a backbone (loaded from ``config.model`` unless given) with LoRA adapters and a fresh head."""
    from peft import LoraConfig, get_peft_model

    backbone = backbone if backbone is not None else load_backbone(config)
    backbone.requires_grad_(False)
    lora = config.lora
    if lora.last_k_layers > 0:
        num_layers = backbone.config.num_hidden_layers
        if lora.last_k_layers > num_layers:
            raise ValueError(f"lora.last_k_layers={lora.last_k_layers} exceeds the {num_layers} kept layers")
        if config.model.gradient_checkpointing:
            backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        backbone = get_peft_model(backbone, LoraConfig(
            r=lora.r, lora_alpha=lora.alpha, lora_dropout=lora.dropout,
            target_modules=lora_target_pattern(num_layers, lora.last_k_layers, lora.include_mlp)))
    head = OptionScorer(backbone.config.hidden_size, len(TASKS), dim=config.head.dim,
                        num_layers=config.head.num_layers, num_heads=config.head.num_heads,
                        dropout=config.head.dropout, pooling=config.head.pooling)
    return JevModel(backbone, head)
