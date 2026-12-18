import copy

import pytest
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3Model

from open_jev.config import Config
from open_jev.packing import PromptPacker

TOKENIZER_NAME = "Qwen/Qwen3-0.6B"


@pytest.fixture(scope="session")
def tokenizer():
    return AutoTokenizer.from_pretrained(TOKENIZER_NAME)


@pytest.fixture(scope="session")
def packer(tokenizer):
    return PromptPacker(tokenizer, max_state_tokens=64, max_option_tokens=16)


def tiny_backbone(vocab_size: int, attn: str = "sdpa", seed: int = 0) -> Qwen3Model:
    torch.manual_seed(seed)
    config = Qwen3Config(vocab_size=vocab_size, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=2048)
    config._attn_implementation = attn
    return Qwen3Model(config).eval()


def tiny_config(**lora) -> Config:
    config = Config.from_dict({"model": {"num_layers": 2, "dtype": "float32"},
                               "lora": {"last_k_layers": 1, "r": 4, "alpha": 8, **lora},
                               "head": {"dim": 32, "num_layers": 1, "num_heads": 4, "dropout": 0.0}})
    return config


@pytest.fixture
def make_tiny():
    def factory(tokenizer, attn="sdpa", **lora):
        from open_jev.model import build_model

        backbone = tiny_backbone(len(tokenizer), attn)
        return build_model(tiny_config(**lora), copy.deepcopy(backbone)).eval(), backbone
    return factory
