
"""Training, evaluation and model promotion orchestration."""

from __future__ import annotations

from pathlib import Path
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from training.model_lifecycle import EvaluationGate, ModelLifecycle
from training.registry import ModelVersion, TrainingRegistry, TrainingRun

TrainingFunction = Callable[[TrainingRun], dict[str, Any]]
EvaluationFunction = Callable[[ModelVersion], dict[str, Any]]


@dataclass(frozen=True)
class TrainingPipelineResult:
    """Summary of one automated training pipeline execution."""

    success: bool
    run_id: str
    model_version: str | None = None
    evaluation_id: str | None = None
    final_status: str | None = None
    error: str | None = None


class TrainingPipelineRunner:
    """Coordinate training, evaluation, registration and promotion."""

    def __init__(self, registry: TrainingRegistry, lifecycle: ModelLifecycle) -> None:
        if not isinstance(registry, TrainingRegistry):
            raise TypeError("registry must be a TrainingRegistry.")
        if not isinstance(lifecycle, ModelLifecycle):
            raise TypeError("lifecycle must be a ModelLifecycle.")
        if lifecycle.registry is not registry:
            raise ValueError("Lifecycle and runner must use the same registry.")
        self.registry = registry
        self.lifecycle = lifecycle

    def run(
        self,
        model_version: str,
        configuration: dict[str, Any],
        dataset: dict[str, Any],
        train: TrainingFunction,
        evaluate: EvaluationFunction,
        evaluation_gate: EvaluationGate,
    ) -> TrainingPipelineResult:
        """Run training and promote the model to Staging when evaluation passes."""
        if not isinstance(model_version, str) or not model_version.strip():
            raise ValueError("model_version must be a non-empty string.")
        if not isinstance(configuration, dict) or not isinstance(dataset, dict):
            raise TypeError("configuration and dataset must be dictionaries.")
        if not callable(train) or not callable(evaluate) or not callable(evaluation_gate):
            raise TypeError("train, evaluate and evaluation_gate must be callable.")

        run = self.registry.create_run(configuration, dataset)
        registered_model: ModelVersion | None = None

        try:
            training_result = train(run)
            if not isinstance(training_result, dict):
                raise TypeError("train must return a dictionary.")

            checkpoint_path = training_result.get("checkpoint_path")
            if not isinstance(checkpoint_path, (str, Path)) or not str(checkpoint_path).strip():
                raise ValueError("Training result must contain a valid checkpoint_path.")
            checkpoint_path = str(checkpoint_path)

            training_metrics = training_result.get("metrics", {})
            if not isinstance(training_metrics, dict):
                raise TypeError("Training metrics must be a dictionary.")

            self.registry.complete_run(
                run_id=run.run_id,
                metrics=training_metrics,
                checkpoint_path=checkpoint_path,
            )
            registered_model = self.registry.register_model(
                model_version=model_version,
                run_id=run.run_id,
                checkpoint_path=checkpoint_path,
                metrics=training_metrics,
                description=training_result.get("description"),
            )

            evaluation_result = evaluate(registered_model)
            if not isinstance(evaluation_result, dict):
                raise TypeError("evaluate must return a dictionary.")

            saved_evaluation = self.registry.record_evaluation(model_version, evaluation_result)
            self.lifecycle.promote(model_version, "testing")
            promoted_model = self.lifecycle.promote(
                model_version,
                "staging",
                evaluation_gate=evaluation_gate,
            )

            return TrainingPipelineResult(
                success=True,
                run_id=run.run_id,
                model_version=model_version,
                evaluation_id=saved_evaluation.evaluation_id,
                final_status=promoted_model.status,
            )

        except Exception as exc:
            if registered_model is None:
                try:
                    self.registry.fail_run(run.run_id, f"{type(exc).__name__}: {exc}")
                except ValueError:
                    pass

            current_status = None
            if registered_model is not None:
                try:
                    current_status = self.registry.get_model(model_version).status
                except KeyError:
                    pass

            return TrainingPipelineResult(
                success=False,
                run_id=run.run_id,
                model_version=model_version if registered_model is not None else None,
                final_status=current_status,
                error=f"{type(exc).__name__}: {exc}",
            )
