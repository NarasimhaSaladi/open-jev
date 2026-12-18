import math

import pytest
import torch

from open_jev.config import Config, LossConfig
from open_jev.data import TASK_INDEX, LengthGroupedBatchSampler, to_options
from open_jev.losses import jev_loss
from open_jev.metrics import expected_calibration_error, roc_auc, summarize


def test_ordinal_penalty_prefers_near_misses():
    config = LossConfig(ordinal_weight=1.0)
    labels = torch.tensor([4, 4])
    task = torch.full((2,), TASK_INDEX["score"])
    mask = torch.ones(2, 5, dtype=torch.bool)
    near = torch.tensor([[0, 0, 0, 5.0, 0]] * 2)   # confident in 3
    far = torch.tensor([[5.0, 0, 0, 0, 0]] * 2)    # confident in 0
    loss_near, _ = jev_loss(near, labels, task, mask, config)
    loss_far, _ = jev_loss(far, labels, task, mask, config)
    assert loss_near < loss_far


def test_label_smoothing_ignores_padded_options():
    config = LossConfig(label_smoothing=0.1, ordinal_weight=0.0)
    logits = torch.tensor([[2.0, -1.0, -1e9, -1e9]])
    mask = torch.tensor([[True, True, False, False]])
    loss, _ = jev_loss(logits, torch.tensor([0]), torch.tensor([0]), mask, config)
    assert math.isfinite(loss.item()) and loss.item() < 1.0


def test_task_weights_change_the_mix():
    logits = torch.tensor([[0.0, 3.0], [3.0, 0.0]])
    labels = torch.tensor([0, 0])
    task = torch.tensor([TASK_INDEX["choice"], TASK_INDEX["noul"]])
    mask = torch.ones(2, 2, dtype=torch.bool)
    base, _ = jev_loss(logits, labels, task, mask, LossConfig(ordinal_weight=0))
    upweighted, _ = jev_loss(logits, labels, task, mask, LossConfig(ordinal_weight=0, task_weights={"choice": 3.0}))
    assert upweighted > base


def test_auc_and_ece():
    assert roc_auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx(0.75)
    assert roc_auc([0.5, 0.5], [0, 1]) == pytest.approx(0.5)
    assert expected_calibration_error([1.0, 1.0], [1, 1]) == pytest.approx(0.0)
    assert expected_calibration_error([0.9, 0.9], [0, 0]) == pytest.approx(0.9)


def test_summarize_reports_task_metrics():
    probs = [[0.1, 0.9], [0.8, 0.2], [0.0, 0.1, 0.2, 0.7, 0.0], [0.6, 0.4, 0.0]]
    labels = [1, 1, 4, 0]
    tasks = [TASK_INDEX["noul"], TASK_INDEX["noul"], TASK_INDEX["score"], TASK_INDEX["choice"]]
    metrics = summarize(probs, labels, tasks)
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["accuracy_noul"] == pytest.approx(0.5)
    assert metrics["score_within_1"] == 1.0
    assert metrics["score_mae"] == pytest.approx(4 - (0.1 + 0.4 + 2.1))


def test_to_options_for_each_type():
    assert to_options({"type": "noul", "label": True}) == (["no", "yes"], 1)
    options, label = to_options({"type": "score", "criteria": ["bad", "ok", "good"], "label": 2})
    assert options == ["0: bad", "1: ok", "2: good"] and label == 2
    options, label = to_options({"type": "choice", "criteria": {"x": "", "y": "why"}, "label": "y"})
    assert options == ["x", "y: why"] and label == 1


def test_length_grouped_sampler_covers_everything_once():
    lengths = [i % 37 for i in range(1000)]
    sampler = LengthGroupedBatchSampler(lengths, batch_size=16, window=16)
    batches = list(sampler)
    assert sorted(i for b in batches for i in b) == list(range(1000))
    assert len(batches) == len(sampler)

    def mean_spread(groups):
        return sum(max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in groups) / len(groups)

    random_batches = list(LengthGroupedBatchSampler(lengths, batch_size=16, window=1))  # window of one batch = no grouping
    assert mean_spread(batches) < mean_spread(random_batches) / 3


def test_config_overrides_and_validation(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("optim:\n  lr_head: 1e-4\nlora:\n  last_k_layers: 2\n")
    config = Config.from_yaml(path, ["optim.epochs=3", "data.max_train_questions=null"])
    assert config.optim.lr_head == pytest.approx(1e-4) and isinstance(config.optim.lr_head, float)
    assert config.optim.epochs == 3 and config.data.max_train_questions is None
    assert config.lora.last_k_layers == 2
    with pytest.raises(ValueError, match="unknown"):
        Config.from_dict({"optim": {"learning_rate": 1}})
