"""Packs one question into a single sequence where the options are scored independently.

Layout (one row of the batch)::

    [ context: task hint, question, state, "Options:" ] [ option 1 ] [ option 2 ] ... [ "Answer:" ]

Every token carries a *segment id*: ``CONTEXT`` (0), the option number (1..C), or ``ANSWER``.
Two rules turn this into order-invariant scoring:

* all options start at the same position id, right after the context, so no option is "first";
* an option token may only attend to the context and to earlier tokens of its own option,
  while answer tokens attend to everything before them.

The mask itself is derived from segment ids at batch time (see :func:`segment_attention_mask`), so
workers only ship ``O(L)`` integers per example instead of an ``L x L`` matrix.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

CONTEXT = 0
ANSWER = -1
PAD = -2

TASK_HINTS = {
    "choice": "Pick the option that best answers the question.",
    "noul": "Decide whether the answer is yes or no.",
    "score": "Rate the input on the scale given by the options.",
}


@dataclass
class PackedQuestion:
    input_ids: list[int]
    position_ids: list[int]
    segment_ids: list[int]
    option_last: list[int]    # index of the final token of each option
    answer_last: int          # index of the final answer-prompt token

    def __len__(self) -> int:
        return len(self.input_ids)


class PromptPacker:
    def __init__(self, tokenizer, max_state_tokens: int = 512, max_option_tokens: int = 64,
                 head_fraction: float = 0.75):
        if max_state_tokens < 8 or max_option_tokens < 2:
            raise ValueError("token budgets are too small")
        self.tokenizer = tokenizer
        self.max_state_tokens = max_state_tokens
        self.max_option_tokens = max_option_tokens
        self.head_fraction = head_fraction
        # Fixed pieces are encoded once instead of for every example
        self._state_header = self._encode("\nInput:\n")
        self._options_header = self._encode("\nOptions:")
        self._answer_prompt = self._encode("\nAnswer:")
        self._ellipsis = self._encode(" [...] ")
        self._task_headers = {task: self._encode(f"Task: {hint}\nQuestion: ") for task, hint in TASK_HINTS.items()}

    def _encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def clip_state(self, ids: list[int]) -> list[int]:
        """Keeps the start and the end of an over-long state, the middle is replaced by an ellipsis."""
        budget = self.max_state_tokens
        if len(ids) <= budget:
            return ids
        keep = budget - len(self._ellipsis)
        head = int(keep * self.head_fraction)
        tail = keep - head
        return ids[:head] + self._ellipsis + (ids[-tail:] if tail > 0 else [])

    def pack(self, task: str, instructions: str, state: str, options: list[str]) -> PackedQuestion:
        if task not in TASK_HINTS:
            raise ValueError(f"unknown task type {task!r}, expected one of {sorted(TASK_HINTS)}")
        if len(options) < 2:
            raise ValueError(f"a question needs at least two options, got {len(options)}")

        context = (self._task_headers[task] + self._encode(instructions) + self._state_header
                   + self.clip_state(self._encode(state)) + self._options_header)
        input_ids = list(context)
        segment_ids = [CONTEXT] * len(context)
        position_ids = list(range(len(context)))

        start, longest, option_last = len(context), 0, []
        for number, option in enumerate(options, start=1):
            tokens = self._encode(f"\n- {option}")[: self.max_option_tokens]
            input_ids += tokens
            segment_ids += [number] * len(tokens)
            position_ids += range(start, start + len(tokens))
            option_last.append(len(input_ids) - 1)
            longest = max(longest, len(tokens))

        # The answer continues after the longest option, so every option token lies in its past
        answer_start = start + longest
        input_ids += self._answer_prompt
        segment_ids += [ANSWER] * len(self._answer_prompt)
        position_ids += range(answer_start, answer_start + len(self._answer_prompt))

        return PackedQuestion(input_ids, position_ids, segment_ids, option_last, len(input_ids) - 1)


def segment_attention_mask(segment_ids: torch.Tensor) -> torch.Tensor:
    """[B, L] segment ids -> [B, 1, L, L] boolean mask, True where a query may attend to a key."""
    length = segment_ids.shape[-1]
    query, key = segment_ids[:, :, None], segment_ids[:, None, :]
    causal = torch.ones(length, length, dtype=torch.bool, device=segment_ids.device).tril()
    visible = (key == CONTEXT) | (key == query) | (query == ANSWER)
    allowed = causal & visible & (key != PAD) & (query != PAD)
    # Padding queries attend to themselves only, so no softmax row is empty (which would produce NaN)
    eye = torch.eye(length, dtype=torch.bool, device=segment_ids.device)
    allowed |= (query == PAD) & eye
    return allowed[:, None]
