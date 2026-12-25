<div align="center">

# open-jev

**One forward pass. Any number of options. Same answer in any order.**

A small LLM (Qwen3-0.6B) that answers multiple-choice, yes/no and 1–5 rating questions about any text,
fine-tuned with LoRA on a **4 GB laptop GPU**.

[![Model on Hugging Face](https://img.shields.io/badge/🤗_Model-NarasimhaSaladi%2Fopen--jev-FFD21E)](https://huggingface.co/NarasimhaSaladi/open-jev)
![Python](https://img.shields.io/badge/python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗_Transformers-Qwen3--0.6B-FFD21E)
![PEFT](https://img.shields.io/badge/PEFT-LoRA-8A2BE2)
![Tests](https://img.shields.io/badge/tests-19_passing-2EA44F)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[Results](#results) · [How it works](#how-it-works) · [Try it](#try-it) · [Quick start](#quick-start) · [Engineering](#engineering-highlights) · [Credits](#acknowledgements)

<img src="docs/results.svg" width="760" alt="Bar chart of accuracy against random guessing: all questions 61.6 vs 34.7 percent, multiple choice 61.3 vs 26.3, yes/no 70.7 vs 50.0, 5-level rating 46.4 vs 23.0">

</div>

---

## At a glance

| | |
|---|---|
| 🎯 **61.6% accuracy** on 2,000 held-out questions | vs **34.7%** random guessing, across 3 question types |
| 📏 **77.8% within ±1** on 5-point ratings | an ordinal loss teaches the model that 4 is closer to 5 than 1 is |
| 🌡️ **0.043 calibration error (ECE)** | when it says 70% sure, it is right about 70% of the time |
| 💻 **2.7 GB peak GPU memory, 37 min** | trained on an RTX 3050 Laptop with bf16, LoRA and gradient checkpointing |
| 🔀 **Permutation invariant by construction** | reordering the options cannot change the scores, and unit tests prove it |

## The problem

Ask an LLM a multiple-choice question and the answer often changes when you **shuffle the options**:
models favour whatever comes first, or copy wording from a neighbouring option. Scoring each option
separately fixes that but costs one forward pass per option.

open-jev scores **all options in a single pass** while making the order **mathematically irrelevant**.

## How it works

```mermaid
flowchart LR
    subgraph Packed["One packed sequence"]
        C["Context<br/>task · question · input"]
        O1["Option 1"]
        O2["Option 2"]
        On["Option N"]
        A["Answer:"]
    end
    C --> O1 & O2 & On
    O1 & O2 & On --> A
    Packed --> B["Qwen3-0.6B<br/>first 20 layers<br/>LoRA on last 4"]
    B --> H["Option scorer<br/>2-layer transformer,<br/>no positional encoding"]
    H --> P["Probability per option"]

    classDef ctx fill:#1f3a5f,color:#e6f1ff,stroke:#58a6ff
    classDef opt fill:#4a2a10,color:#ffe8d6,stroke:#f0883e
    classDef model fill:#33235c,color:#efe6ff,stroke:#a371f7
    classDef out fill:#173d24,color:#dcffe4,stroke:#3fb950
    class C,A ctx
    class O1,O2,On opt
    class B,H model
    class P out
```

1. **Shared positions**: every option starts at the *same* position id, so no option is "first".
2. **Isolated attention**: a custom attention mask lets each option see the context and itself, **never
   another option**. Only the answer slot sees everything.
3. **Order-free head**: option vectors (last token + mean pool) pass through a small transformer with **no
   positional encoding**. The answer slot then scores each option with a dot product, so it handles any number
   of options.
4. **Task-aware loss**: cross-entropy over real options, plus an **ordinal penalty** for rating questions and
   optional per-task weights.

<details>
<summary><b>Token-level layout and mask rule</b></summary>

```
[ Task hint | Question | Input state | "Options:" ] [ - option 1 ] [ - option 2 ] ... [ "Answer:" ]
  segment 0 (context)                                 segment 1      segment 2         segment -1
```

```
allowed(q, k) = causal(q, k)
                AND (k is context OR seg(k) == seg(q) OR q is answer)
                AND neither q nor k is padding
```

The mask is derived on the GPU from one integer per token. Data workers send `O(L)` ints per example instead
of an `L×L` float matrix.
</details>

## Try it

The trained checkpoint is on the Hugging Face Hub at
[NarasimhaSaladi/open-jev](https://huggingface.co/NarasimhaSaladi/open-jev) and downloads automatically:

```bash
uv run python -m open_jev predict NarasimhaSaladi/open-jev \
  --state "The movie was a delight from start to finish, the cast is superb and I would happily watch it again." \
  --question '{"type": "score", "instructions": "How positive is this review?",
               "criteria": ["Very negative", "Negative", "Neutral", "Positive", "Very positive"]}'
```

Real output from the laptop checkpoint:

```json
{
  "type": "score",
  "answer": 3,
  "expected_score": 3.12,
  "probabilities": [0.017, 0.054, 0.043, 0.562, 0.324]
}
```

"Positive" gets 56% and "Very positive" 32%: a sensible, calibrated spread rather than an overconfident guess.

## Results

Laptop run: `configs/laptop.yaml`, RTX 3050 Laptop GPU (4 GB). It used 20K training questions (about 8% of
the training split), one epoch, 313 optimizer steps at an effective batch size of 64, and was evaluated on
2,000 held-out test questions.

| Metric | open-jev | Random guess | Majority label |
|---|---|---|---|
| Accuracy (all) | **61.6%** | 34.7% | – |
| Multiple-choice accuracy | **61.3%** | 26.3% | – |
| Yes/no accuracy | **70.7%** | 50.0% | 66.3% |
| Yes/no ROC-AUC | **0.714** | 0.5 | 0.5 |
| Rating accuracy (5 levels) | **46.4%** | 23.0% | 21.7% |
| Rating within ±1 level | **77.8%** | – | – |
| Rating MAE | **0.88** | – | – |
| Expected calibration error | **0.043** | – | – |

These come from a single seed on a small budget. `configs/full.yaml` trains on the full split on a larger GPU.

## Engineering highlights

- **Fits in 4 GB**: bf16 frozen weights, LoRA adapters, gradient checkpointing, a truncated 20-layer
  backbone and length-grouped batches that minimise padding.
- **Correctness tests**: 19 unit tests run on a tiny random Qwen3 in seconds. They cover permutation
  invariance (with both the SDPA and eager attention backends), option isolation, padding invariance,
  loss/metric maths and checkpoint round-trips.
- **Safe, small checkpoints**: only the LoRA adapter and head (a few MB) are saved, as **safetensors** with the
  full config. Loading checks that the architecture matches.
- **Reproducible configs**: typed dataclass configs in YAML, unknown keys are errors, and any value can be
  overridden with `--set optim.lr=3e-4`.
- **Beyond accuracy**: NLL, calibration (ECE), Brier score, ROC-AUC, rating MAE and within-1 accuracy,
  logged per step to `metrics.jsonl`.
- **Training details done right**: the head runs in fp32 inside bf16 autocast, the final partial
  gradient-accumulation group is stepped with the correct scale, and long inputs keep both their **start and
  end**.

## Quick start

```bash
# install (uv picks the CUDA 12.6 PyTorch build on Windows/Linux)
uv sync

# run the unit tests (CPU, ~5 s)
uv run pytest

# sanity check: overfit 16 questions to 100% in under a minute
uv run python -m open_jev train configs/smoke.yaml

# real training on a 4 GB GPU
uv run python -m open_jev train configs/laptop.yaml

# evaluate a checkpoint (local folder or Hub repo id)
uv run python -m open_jev eval NarasimhaSaladi/open-jev --max-questions 2000
```

| Config | Purpose |
|---|---|
| `smoke.yaml` | overfit a few questions to verify the pipeline |
| `laptop.yaml` | 4 GB GPU, 20K questions |
| `head_only.yaml` | ablation: frozen backbone, train only the head |
| `full.yaml` | full training split on a larger GPU |

The first run downloads Qwen3-0.6B and the dataset from the Hugging Face Hub. Set `HF_HOME` to put them on a
larger disk.

<details>
<summary><b>Question format</b></summary>

```json
{"type": "choice", "instructions": "What is the intent of this citation?",
 "criteria": {"background": "Background or prior work", "method": "Method or procedure", "result": "Result or finding"}}
{"type": "noul",   "instructions": "Is the answer yes, given the evidence?"}
{"type": "score",  "instructions": "How positive is this review?", "criteria": ["Very negative", "Negative", "Neutral", "Positive", "Very positive"]}
```
</details>

<details>
<summary><b>Project layout</b></summary>

```
open_jev/
  config.py      typed config + YAML/CLI overrides
  packing.py     prompt packing, segment ids, attention mask
  data.py        dataset flattening, length-grouped sampler, collation
  model.py       backbone loading, LoRA, option scorer
  losses.py      multi-task loss with ordinal penalty
  metrics.py     accuracy, NLL, ECE, AUC, Brier, rating MAE
  engine.py      device/autocast helpers, evaluation, Predictor
  trainer.py     training loop
  checkpoint.py  safetensors checkpoints
  cli.py         train / eval / predict
configs/         smoke, laptop, head_only, full
tests/           19 unit tests
```
</details>

## Acknowledgements

The shared-position / isolated-option attention idea and the
[bev-decision-150K](https://huggingface.co/datasets/avbiswas/bev-decision-150K) dataset come from
[avbiswas/bev-train](https://github.com/avbiswas/bev-train) (Neural Breakdown with AVB). open-jev is an
independent re-implementation that keeps that core design and adds a new head, objective, data pipeline,
metrics, tests and low-memory training.

<details>
<summary><b>Detailed comparison with bev-train</b></summary>

| Area | bev-train | open-jev |
|---|---|---|
| Attention mask | float32 `L×L` built per example in Python loops | int segment ids; boolean mask built on the GPU |
| Option features | last content token | last token **+ mean-pooled option tokens** |
| Head | custom attention blocks at backbone width | projected width, `nn.TransformerEncoder` with role/task embeddings |
| Rating questions | plain cross-entropy | cross-entropy **+ ordinal penalty**, MAE and within-1 metrics |
| Long inputs | keep the first N tokens | keep **head and tail** with an ellipsis |
| Batching | random | **length-grouped** |
| Backbone precision | fp32 weights | bf16 frozen weights, optional gradient checkpointing |
| Metrics | accuracy, per-task accuracy, yes/no AUC | + NLL, ECE, Brier, macro accuracy |
| Checkpoints | `torch.load` pickles | **safetensors**, config verified on load |
| Gradient accumulation | final partial group dropped | partial group stepped with correct scale |
| Config | raw dicts | typed dataclasses, `--set` overrides |
| Tests | none | 19, including permutation invariance |
</details>

## License

MIT, see [LICENSE](LICENSE). The dataset and Qwen3 weights have their own licenses.
