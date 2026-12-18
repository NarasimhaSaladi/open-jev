import copy

import pytest
import torch

from open_jev.checkpoint import load_weights_into, save_checkpoint
from open_jev.data import TASK_INDEX, collate, to_options
from open_jev.losses import jev_loss
from open_jev.model import build_model
from tests.conftest import tiny_config

QUESTION = {"type": "choice", "instructions": "What is the intent of this citation?",
            "criteria": {"background": "Prior work", "method": "A procedure", "result": "A finding", "other": ""},
            "label": "method"}
STATE = "We used GeneMarkS (Besemer et al., 2001) to annotate the genome."


def batch_for(packer, tokenizer, options, task="choice", label=None):
    packed = packer.pack(task, QUESTION["instructions"], STATE, options)
    return collate([{"packed": packed, "task": TASK_INDEX[task], "label": label}], tokenizer.pad_token_id)


@pytest.mark.parametrize("attn", ["sdpa", "eager"])
def test_option_order_does_not_change_scores(packer, tokenizer, make_tiny, attn):
    model, _ = make_tiny(tokenizer, attn)
    options, _ = to_options(QUESTION)
    order = [2, 0, 3, 1]
    with torch.no_grad():
        logits = model(**batch_for(packer, tokenizer, options))[0]
        shuffled = model(**batch_for(packer, tokenizer, [options[i] for i in order]))[0]
    torch.testing.assert_close(shuffled, logits[order], atol=1e-4, rtol=1e-4)


def test_option_cannot_see_other_options(packer, tokenizer, make_tiny):
    model, _ = make_tiny(tokenizer)
    a = batch_for(packer, tokenizer, ["alpha", "beta"])
    b = batch_for(packer, tokenizer, ["alpha", "a completely different second option"])
    with torch.no_grad():
        ha = model.backbone(input_ids=a["input_ids"], position_ids=a["position_ids"],
                            attention_mask=_mask(a), use_cache=False).last_hidden_state
        hb = model.backbone(input_ids=b["input_ids"], position_ids=b["position_ids"],
                            attention_mask=_mask(b), use_cache=False).last_hidden_state
    first = a["option_last"][0, 0]
    torch.testing.assert_close(ha[0, : first + 1], hb[0, : first + 1], atol=1e-5, rtol=1e-5)


def _mask(batch):
    from open_jev.packing import segment_attention_mask
    return segment_attention_mask(batch["segment_ids"])


def test_padding_in_batch_does_not_change_scores(packer, tokenizer, make_tiny):
    model, _ = make_tiny(tokenizer)
    short = packer.pack("noul", "Is it?", "Short.", ["no", "yes"])
    long = packer.pack("choice", "Which?", STATE * 3, ["a", "b", "c", "d"])
    pad = tokenizer.pad_token_id
    with torch.no_grad():
        alone = model(**collate([{"packed": short, "task": 1, "label": None}], pad))[0]
        together = model(**collate([{"packed": short, "task": 1, "label": None},
                                    {"packed": long, "task": 0, "label": None}], pad))[0, :2]
    torch.testing.assert_close(together, alone, atol=1e-4, rtol=1e-4)


def test_only_adapters_and_head_train_and_loss_drops(packer, tokenizer, make_tiny):
    torch.manual_seed(0)
    model, _ = make_tiny(tokenizer)
    model.train()
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all("lora_" in n or n.startswith("head.") for n in trainable)

    options, label = to_options(QUESTION)
    batch = batch_for(packer, tokenizer, options, label=label)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3)
    config = tiny_config().loss
    losses = []
    for _ in range(15):
        loss, _ = jev_loss(model(**batch), batch["labels"], batch["task"], batch["option_mask"], config)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.2


def test_checkpoint_round_trip(tmp_path, packer, tokenizer, make_tiny):
    model, backbone = make_tiny(tokenizer)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.05)  # make adapters non-trivial
    config = tiny_config()
    save_checkpoint(model, config, tmp_path / "ckpt", step=3)

    restored = build_model(config, copy.deepcopy(backbone)).eval()
    load_weights_into(restored, tmp_path / "ckpt", config)
    batch = batch_for(packer, tokenizer, to_options(QUESTION)[0])
    with torch.no_grad():
        torch.testing.assert_close(restored(**batch), model(**batch))

    with pytest.raises(ValueError, match="architecture"):
        load_weights_into(build_model(tiny_config(r=8), copy.deepcopy(backbone)), tmp_path / "ckpt", tiny_config(r=8))
