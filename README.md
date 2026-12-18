# open-jev

Answer **multiple-choice**, **yes/no** and **1–5 score** questions about a piece of text with a small LLM
(Qwen3-0.6B) and a lightweight option-scoring head. The model reads every option in **one forward pass**,
its scores **do not depend on the order the options are listed in**, and it trains on a **4 GB laptop GPU**.

> Inspired by [avbiswas/bev-train](https://github.com/avbiswas/bev-train) (Neural Breakdown with AVB), which
> introduced the shared-position / isolated-option attention idea and the
> [bev-decision-150K](https://huggingface.co/datasets/avbiswas/bev-decision-150K) dataset used here.
> open-jev is an independent re-implementation with a different head, objective, data pipeline and tooling.

## How it works

```
[ Task hint | Question | Input state | "Options:" ] [ - option 1 ] [ - option 2 ] ... [ "Answer:" ]
  segment 0 (context)                                 segment 1      segment 2         segment -1
```

1. **Packing** (`open_jev/packing.py`): every token gets a *segment id*. All options start at the **same
   position id** right after the context, and the answer prompt starts after the longest option.
2. **Attention mask**: built on the fly from segment ids. Options see the context and themselves but
   **never each other**; the answer prompt sees everything. So no option is "first" and none can copy from
   another. The mask is a compact boolean tensor (SDPA) instead of a float `L×L` matrix per example.
3. **Backbone**: the first 20 of Qwen3-0.6B's 28 layers, frozen in bf16, with **LoRA** on the attention
   projections of the last *k* layers (optionally the MLPs too).
4. **Option scorer** (`open_jev/model.py`): each option is represented by its last-token state **plus the mean
   of its tokens**, projected to a small width. A 2-layer transformer *without positional encoding* mixes a
   task token, the answer slot and the options (permutation-equivariant), then the answer slot scores every
   option with a scaled dot product, which works for any number of options.
5. **Objective** (`open_jev/losses.py`): cross-entropy with label smoothing over *real* options only, an
   **ordinal expected-distance penalty** for score questions (predicting 3 for a true 4 costs less than
   predicting 0), and optional per-task weights.

## What is different from the original

| Area | bev-train | open-jev |
|---|---|---|
| Attention mask | float32 `L×L` built per example in Python loops, shipped from workers | int segment ids per example; boolean mask built vectorised on the GPU |
| Option features | last content token | last token **+ mean-pooled option tokens** |
| Head | custom attention blocks at backbone width | projected to head width, `nn.TransformerEncoder` with role/task embeddings |
| Score questions | plain cross-entropy | cross-entropy **+ ordinal penalty**; reports MAE and within-1 accuracy |
| Long inputs | keep the first N tokens | keep **head and tail** with an ellipsis |
| Batching | random | **length-grouped** batches (less padding) |
| Backbone precision | fp32 weights | bf16 frozen weights, optional gradient checkpointing (fits 4 GB) |
| Metrics | accuracy, per-task accuracy, yes/no AUC | + NLL, calibration (ECE), yes/no Brier, macro accuracy |
| Checkpoints | `torch.load` pickles | **safetensors only**, full config saved and verified on load |
| Accumulation | final partial group dropped | partial group stepped with the correct scale |
| Config | raw dicts | typed dataclasses, unknown-key errors, `--set a.b=value` overrides |
| Tokenizer | hard-coded model name | follows `model.name` |
| Tests | none | packing, mask, **permutation invariance**, isolation, padding, loss, metrics, checkpoints |

## Setup

Install [uv](https://docs.astral.sh/uv/), then:

```bash
uv sync
```

On Windows and Linux this installs the CUDA 12.6 PyTorch build automatically. The first run downloads
Qwen3-0.6B and the dataset from the Hugging Face Hub. To keep them off a small system drive, set `HF_HOME`
(and `UV_CACHE_DIR`) to a folder on a larger disk.

## Usage

```bash
# unit tests (tiny random model, no GPU needed)
uv run pytest

# overfit 16 questions: train accuracy should reach 1.0
uv run python -m open_jev train configs/smoke.yaml

# 4 GB laptop GPU run (20K questions, LoRA + gradient checkpointing)
uv run python -m open_jev train configs/laptop.yaml

# larger GPU, full training split
uv run python -m open_jev train configs/full.yaml

# override any config value from the command line
uv run python -m open_jev train configs/laptop.yaml --set optim.epochs=2 loss.ordinal_weight=1.0

# evaluate a checkpoint
uv run python -m open_jev eval runs/<run>/checkpoints/best --max-questions 2000

# answer one question
uv run python -m open_jev predict runs/<run>/checkpoints/best \
  --state "The movie was a delight from start to finish." \
  --question '{"type": "score", "instructions": "How positive is this review?", "criteria": ["Very negative", "Negative", "Neutral", "Positive", "Very positive"]}'
```

Each run writes `config.yaml`, `metrics.jsonl`, `summary.json` and `checkpoints/{best,last,final}` under
`runs/<name>-<timestamp>/`. A checkpoint holds only the LoRA adapter and head (a few MB) plus the config. The
base model is loaded from the Hub.

## Results

`configs/laptop.yaml` trained on a single **RTX 3050 Laptop GPU (4 GB)**: 20K training questions, one epoch
(313 optimizer steps at an effective batch of 64), about 37 minutes, peak about 2.7 GB of GPU memory. Evaluation
used 2,000 held-out test questions. Best checkpoint at step 300:

| Metric | open-jev | Random guess | Majority label |
|---|---|---|---|
| Accuracy (all) | **61.6%** | 34.7% | – |
| Choice accuracy | **61.3%** | 26.3% | – |
| Yes/no accuracy | **70.7%** | 50.0% | 66.3% |
| Yes/no AUC | **0.714** | 0.5 | 0.5 |
| Score accuracy (5 levels) | **46.4%** | 23.0% | 21.7% |
| Score within ±1 level | **77.8%** | – | – |
| Score MAE (expected level) | **0.88** | – | – |
| Calibration error (ECE) | **0.043** | – | – |

These come from a single seed and a small budget (about 8% of the training data). The full config is expected to do
considerably better. The laptop run is meant to show that the method trains end-to-end on consumer hardware.

## Question format

```json
{"type": "choice", "instructions": "What is the intent of this citation?",
 "criteria": {"background": "Background or prior work", "method": "Method or procedure", "result": "Result or finding"}}
{"type": "noul",   "instructions": "Is the answer yes, given the evidence?"}
{"type": "score",  "instructions": "How positive is this review?", "criteria": ["Very negative", "Negative", "Neutral", "Positive", "Very positive"]}
```

## Project layout

```
open_jev/
  config.py      typed config + YAML/CLI overrides
  packing.py     prompt packing, segment ids, attention mask
  data.py        dataset flattening, length-grouped sampler, collation
  model.py       backbone loading, LoRA, option scorer
  losses.py      multi-task loss with ordinal penalty
  metrics.py     accuracy, NLL, ECE, AUC, Brier, score MAE
  engine.py      device/autocast helpers, evaluation, Predictor
  trainer.py     training loop
  checkpoint.py  safetensors checkpoints
  cli.py         train / eval / predict
configs/         smoke, laptop (4 GB), head_only (ablation), full
tests/
```

## License

MIT, see [LICENSE](LICENSE). The dataset and the Qwen3 weights have their own licenses.
