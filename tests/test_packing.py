import pytest
import torch

from open_jev.packing import ANSWER, CONTEXT, PAD, PromptPacker, segment_attention_mask


def test_options_share_start_position_and_answer_follows_longest(packer):
    packed = packer.pack("choice", "Which?", "Some state.", ["a", "a much longer option text here"])
    segments = torch.tensor(packed.segment_ids)
    positions = torch.tensor(packed.position_ids)
    starts = [positions[segments == k].min().item() for k in (1, 2)]
    context_len = (segments == CONTEXT).sum().item()
    assert starts == [context_len, context_len]

    longest = max((segments == k).sum().item() for k in (1, 2))
    assert positions[segments == ANSWER].min().item() == context_len + longest
    assert packed.answer_last == len(packed) - 1
    assert [packed.segment_ids[i] for i in packed.option_last] == [1, 2]


def test_mask_isolates_options_and_answer_sees_everything(packer):
    packed = packer.pack("choice", "Which?", "State.", ["first option", "second", "third one"])
    segments = torch.tensor([packed.segment_ids])
    mask = segment_attention_mask(segments)[0, 0]
    seg = segments[0]
    for q in range(len(seg)):
        for k in range(len(seg)):
            expected = k <= q and (seg[k] == CONTEXT or seg[k] == seg[q] or seg[q] == ANSWER)
            assert mask[q, k].item() == bool(expected), (q, k)


def test_padding_rows_only_see_themselves():
    segments = torch.tensor([[CONTEXT, 1, ANSWER, PAD, PAD]])
    mask = segment_attention_mask(segments)[0, 0]
    assert mask[3].tolist() == [False, False, False, True, False]
    assert not mask[:3, 3:].any()
    assert mask.any(-1).all()  # every row has something to attend to -> no NaN softmax


def test_long_state_keeps_head_and_tail(tokenizer):
    packer = PromptPacker(tokenizer, max_state_tokens=40, max_option_tokens=8, head_fraction=0.5)
    ids = list(range(1000, 1100))
    clipped = packer.clip_state(ids)
    assert len(clipped) == 40
    assert clipped[0] == 1000 and clipped[-1] == 1099


def test_rejects_bad_input(packer):
    with pytest.raises(ValueError):
        packer.pack("choice", "q", "s", ["only one"])
    with pytest.raises(ValueError):
        packer.pack("essay", "q", "s", ["a", "b"])
