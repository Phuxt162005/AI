
from datetime import datetime, timedelta, timezone

import pytest

from training import (
    ModelLifecycle,
    RetrainingManager,
    RetrainingPolicy,
    RetrainingTrigger,
    TrainingPipelineRunner,
    TrainingRegistry,
)


@pytest.fixture
def manager(tmp_path):
    registry = TrainingRegistry(tmp_path / "registry.json")
    lifecycle = ModelLifecycle(registry)
    runner = TrainingPipelineRunner(registry, lifecycle)
    policy = RetrainingPolicy(
        min_new_samples=100,
        max_days_since_training=30,
        performance_metric="loss",
        metric_mode="min",
        degradation_threshold=0.1,
    )
    return RetrainingManager(policy, runner)


def test_no_trigger(manager):
    decision = manager.evaluate(new_samples=20)
    assert decision.should_retrain is False
    assert decision.triggers == ()


def test_manual_trigger(manager):
    decision = manager.evaluate(force=True)
    assert decision.should_retrain is True
    assert RetrainingTrigger.MANUAL in decision.triggers


def test_dataset_changed_trigger(manager):
    decision = manager.evaluate(dataset_changed=True)
    assert RetrainingTrigger.DATA_CHANGED in decision.triggers


def test_new_data_trigger(manager):
    decision = manager.evaluate(new_samples=100)
    assert RetrainingTrigger.NEW_DATA in decision.triggers


def test_scheduled_trigger(manager):
    now = datetime.now(timezone.utc)
    decision = manager.evaluate(
        last_training_at=now - timedelta(days=31),
        now=now,
    )
    assert RetrainingTrigger.SCHEDULED in decision.triggers


def test_performance_degradation_trigger(manager):
    decision = manager.evaluate(current_metric=0.12, baseline_metric=0.10)
    assert RetrainingTrigger.PERFORMANCE_DEGRADATION in decision.triggers


def test_no_performance_degradation(manager):
    decision = manager.evaluate(current_metric=0.105, baseline_metric=0.10)
    assert RetrainingTrigger.PERFORMANCE_DEGRADATION not in decision.triggers


def test_invalid_performance_metric(manager):
    with pytest.raises(ValueError):
        manager.evaluate(current_metric=0.12)


def test_invalid_policy():
    with pytest.raises(ValueError):
        RetrainingPolicy(min_new_samples=0).validate()


def test_run_if_needed_skips_training(manager):
    result = manager.run_if_needed(
        model_version="model-skip",
        configuration={},
        dataset={},
        train=lambda run: {},
        evaluate=lambda model: {},
        evaluation_gate=lambda metrics: True,
        new_samples=10,
    )
    assert result.decision.should_retrain is False
    assert result.pipeline_result is None


def test_run_if_needed_executes_pipeline(manager):
    result = manager.run_if_needed(
        model_version="model-retrained",
        configuration={"epochs": 2},
        dataset={"name": "updated-dataset", "version": "2.0"},
        train=lambda run: {
            "checkpoint_path": "artifacts/retrained.pkl",
            "metrics": {"training_loss": 0.02},
        },
        evaluate=lambda model: {"loss": 0.03, "mae": 0.02},
        evaluation_gate=lambda metrics: metrics["loss"] < 0.1,
        dataset_changed=True,
    )

    assert result.decision.should_retrain is True
    assert result.pipeline_result is not None
    assert result.pipeline_result.success is True
    assert result.pipeline_result.final_status == "staging"
