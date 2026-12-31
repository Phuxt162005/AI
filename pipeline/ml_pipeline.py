
"""Machine Learning pipeline orchestration."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pipeline.data_pipeline import PipelineResult, PipelineStage

StageFunction = Callable[[Any], Any]


class MLPipeline:
    """Execute validation, preprocessing, training and evaluation stages."""

    REQUIRED_STAGES = ("validation", "preprocessing", "training", "evaluation", "registration")

    def __init__(self, stages: list[PipelineStage]) -> None:
        if not isinstance(stages, list) or not all(isinstance(stage, PipelineStage) for stage in stages):
            raise TypeError("stages must be a list of PipelineStage objects.")
        names = [stage.name for stage in stages]
        if names != list(self.REQUIRED_STAGES):
            raise ValueError("ML pipeline stages must follow: " + " -> ".join(self.REQUIRED_STAGES))
        if not all(callable(stage.function) for stage in stages):
            raise TypeError("Every pipeline stage must have a callable function.")
        self.stages = stages

    def run(self, initial_input: Any) -> PipelineResult:
        """Execute all ML pipeline stages in order."""
        value = initial_input
        completed_stages: list[str] = []

        for stage in self.stages:
            try:
                value = stage.function(value)
            except Exception as exc:
                return PipelineResult(
                    success=False,
                    value=value,
                    completed_stages=completed_stages,
                    failed_stage=stage.name,
                    error=f"{type(exc).__name__}: {exc}",
                )
            completed_stages.append(stage.name)

        return PipelineResult(success=True, value=value, completed_stages=completed_stages)
