
"""Retraining policies and trigger-based training management."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from math import isfinite
from typing import Any

from training.pipeline_runner import TrainingPipelineResult, TrainingPipelineRunner


class RetrainingTrigger(str, Enum):
    MANUAL = "manual"
    DATA_CHANGED = "data_changed"
    NEW_DATA = "new_data"
    PERFORMANCE_DEGRADATION = "performance_degradation"
    SCHEDULED = "scheduled"


@dataclass(frozen=True)
class RetrainingPolicy:
    """Conditions used to decide when a model should be retrained."""

    min_new_samples: int = 100
    max_days_since_training: int = 30
    performance_metric: str = "loss"
    metric_mode: str = "min"
    degradation_threshold: float = 0.1

    def validate(self) -> None:
        if not isinstance(self.min_new_samples, int) or isinstance(self.min_new_samples, bool) or self.min_new_samples < 1:
            raise ValueError("min_new_samples must be a positive integer.")
        if not isinstance(self.max_days_since_training, int) or isinstance(self.max_days_since_training, bool) or self.max_days_since_training < 1:
            raise ValueError("max_days_since_training must be a positive integer.")
        if not isinstance(self.performance_metric, str) or not self.performance_metric.strip():
            raise ValueError("performance_metric must be a non-empty string.")
        if self.metric_mode not in {"min", "max"}:
            raise ValueError("metric_mode must be 'min' or 'max'.")
        if not isinstance(self.degradation_threshold, (int, float)) or isinstance(self.degradation_threshold, bool) or not 0 <= self.degradation_threshold <= 1:
            raise ValueError("degradation_threshold must be between 0 and 1.")


@dataclass(frozen=True)
class RetrainingDecision:
    """Result of evaluating retraining conditions."""

    should_retrain: bool
    triggers: tuple[RetrainingTrigger, ...] = ()
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class RetrainingResult:
    """Result of a trigger-based retraining request."""

    decision: RetrainingDecision
    pipeline_result: TrainingPipelineResult | None = None


class RetrainingManager:
    """Evaluate retraining triggers and invoke the existing training pipeline."""

    def __init__(self, policy: RetrainingPolicy, runner: TrainingPipelineRunner) -> None:
        if not isinstance(policy, RetrainingPolicy):
            raise TypeError("policy must be a RetrainingPolicy.")
        if not isinstance(runner, TrainingPipelineRunner):
            raise TypeError("runner must be a TrainingPipelineRunner.")
        policy.validate()
        self.policy = policy
        self.runner = runner

    def evaluate(
        self,
        *,
        dataset_changed: bool = False,
        new_samples: int = 0,
        current_metric: float | None = None,
        baseline_metric: float | None = None,
        last_training_at: datetime | None = None,
        now: datetime | None = None,
        force: bool = False,
    ) -> RetrainingDecision:
        """Check all configured conditions and return the matching triggers."""
        if not isinstance(dataset_changed, bool) or not isinstance(force, bool):
            raise TypeError("dataset_changed and force must be booleans.")
        if not isinstance(new_samples, int) or isinstance(new_samples, bool) or new_samples < 0:
            raise ValueError("new_samples must be a non-negative integer.")

        current_time = now or datetime.now(timezone.utc)
        if current_time.tzinfo is None or current_time.utcoffset() is None:
            raise ValueError("now must be timezone-aware.")
        if last_training_at is not None:
            if not isinstance(last_training_at, datetime):
                raise TypeError("last_training_at must be a datetime or None.")
            if last_training_at.tzinfo is None or last_training_at.utcoffset() is None:
                raise ValueError("last_training_at must be timezone-aware.")

        triggers: list[RetrainingTrigger] = []
        reasons: list[str] = []

        if force:
            triggers.append(RetrainingTrigger.MANUAL)
            reasons.append("Manual retraining was requested.")

        if dataset_changed:
            triggers.append(RetrainingTrigger.DATA_CHANGED)
            reasons.append("The dataset has changed.")

        if new_samples >= self.policy.min_new_samples:
            triggers.append(RetrainingTrigger.NEW_DATA)
            reasons.append(f"New sample count reached {self.policy.min_new_samples}.")

        if last_training_at is not None and current_time - last_training_at >= timedelta(days=self.policy.max_days_since_training):
            triggers.append(RetrainingTrigger.SCHEDULED)
            reasons.append("The scheduled retraining interval has elapsed.")

        if current_metric is not None or baseline_metric is not None:
            if current_metric is None or baseline_metric is None:
                raise ValueError("Both current_metric and baseline_metric are required.")
            if not all(isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value) for value in (current_metric, baseline_metric)):
                raise ValueError("Performance metrics must be finite numbers.")
            if baseline_metric == 0:
                raise ValueError("baseline_metric must not be zero for relative degradation calculation.")

            degradation = (
                (baseline_metric - current_metric) / abs(baseline_metric)
                if self.policy.metric_mode == "max"
                else (current_metric - baseline_metric) / abs(baseline_metric)
            )
            if degradation >= self.policy.degradation_threshold:
                triggers.append(RetrainingTrigger.PERFORMANCE_DEGRADATION)
                reasons.append(
                    f"{self.policy.performance_metric} degraded by {degradation:.2%}."
                )

        return RetrainingDecision(
            should_retrain=bool(triggers),
            triggers=tuple(triggers),
            reasons=tuple(reasons),
        )

    def run_if_needed(
        self,
        *,
        model_version: str,
        configuration: dict[str, Any],
        dataset: dict[str, Any],
        train: Any,
        evaluate: Any,
        evaluation_gate: Any,
        dataset_changed: bool = False,
        new_samples: int = 0,
        current_metric: float | None = None,
        baseline_metric: float | None = None,
        last_training_at: datetime | None = None,
        now: datetime | None = None,
        force: bool = False,
    ) -> RetrainingResult:
        """Run the existing training pipeline only when a trigger is detected."""
        decision = self.evaluate(
            dataset_changed=dataset_changed,
            new_samples=new_samples,
            current_metric=current_metric,
            baseline_metric=baseline_metric,
            last_training_at=last_training_at,
            now=now,
            force=force,
        )
        if not decision.should_retrain:
            return RetrainingResult(decision=decision)

        result = self.runner.run(
            model_version=model_version,
            configuration=configuration,
            dataset=dataset,
            train=train,
            evaluate=evaluate,
            evaluation_gate=evaluation_gate,
        )
        return RetrainingResult(decision=decision, pipeline_result=result)
