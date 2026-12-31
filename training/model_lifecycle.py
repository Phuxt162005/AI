
"""Model lifecycle and promotion management."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from training.registry import MODEL_STATUSES, ModelVersion, TrainingRegistry

EvaluationGate = Callable[[dict[str, Any]], bool]


class ModelLifecycle:
    """Manage model status transitions and evaluation-based promotion."""

    TRANSITIONS = {
        "development": {"testing", "archived"},
        "testing": {"staging", "archived"},
        "staging": {"production", "archived"},
        "production": {"archived"},
        "archived": set(),
    }

    def __init__(self, registry: TrainingRegistry) -> None:
        if not isinstance(registry, TrainingRegistry):
            raise TypeError("registry must be a TrainingRegistry.")
        self.registry = registry

    def get_status(self, model_version: str) -> str:
        """Return the current status of a model version."""
        return self.registry.get_model(model_version).status

    def can_transition(self, current: str, target: str) -> bool:
        """Check whether a status transition is allowed."""
        if current not in MODEL_STATUSES or target not in MODEL_STATUSES:
            return False
        return target in self.TRANSITIONS[current]

    def promote(
        self,
        model_version: str,
        target_status: str,
        evaluation_gate: EvaluationGate | None = None,
    ) -> ModelVersion:
        """Promote a model after checking its lifecycle and evaluation gate."""
        model = self.registry.get_model(model_version)
        current_status = model.status

        if not self.can_transition(current_status, target_status):
            raise ValueError(
                f"Invalid model transition: {current_status} -> {target_status}"
            )

        if target_status in {"staging", "production"}:
            if not callable(evaluation_gate):
                raise ValueError(
                    "An evaluation_gate is required for this promotion."
                )

            evaluations = self.registry.list_evaluations(model_version)
            if not evaluations:
                raise ValueError("Model must have an evaluation result before promotion.")

            result = evaluation_gate(evaluations[-1].result)
            if not isinstance(result, bool):
                raise TypeError("evaluation_gate must return a boolean.")
            if not result:
                raise ValueError("Model did not pass the evaluation gate.")

        return self.registry.update_model_status(model_version, target_status)

    def archive(self, model_version: str) -> ModelVersion:
        """Archive a model version."""
        return self.promote(model_version, "archived")
