
"""Evaluation pipeline for versioned LLM prompts."""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from typing import Any, Callable

from llmops.prompt_versioning import PromptVersionRegistry


PROMPT_EVALUATION_METRICS = (
    "correctness",
    "relevance",
    "groundedness",
    "safety",
    "format_compliance",
    "task_success",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")


@dataclass(frozen=True)
class PromptEvaluationCase:
    """One test case used to evaluate a prompt."""

    case_id: str
    prompt_values: dict[str, Any]
    context: str = ""
    expected_output: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PromptEvaluationResult:
    """Aggregated evaluation result for one prompt version."""

    evaluation_id: str
    prompt_id: str
    prompt_version: int
    evaluated_cases: int
    metrics: dict[str, float]
    created_at: str
    duration_seconds: float
    case_scores: dict[str, dict[str, float]]
    metadata: dict[str, Any] = field(default_factory=dict)


class PromptEvaluationRegistry:
    """Persist prompt evaluation results in a JSON file."""

    def __init__(
        self,
        path: str | Path = "llmops/prompt_evaluations.json",
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._write({"schema_version": 1, "evaluations": {}})

    def _read(self) -> dict[str, Any]:
        with self.path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, dict) or not isinstance(data.get("evaluations"), dict):
            raise ValueError("Invalid prompt evaluation registry format.")
        return data

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as file:
                temporary_path = Path(file.name)
                json.dump(data, file, indent=2, ensure_ascii=False)
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())
            temporary_path.replace(self.path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    def save(self, result: PromptEvaluationResult) -> None:
        if not isinstance(result, PromptEvaluationResult):
            raise TypeError("result must be a PromptEvaluationResult.")
        data = self._read()
        if result.evaluation_id in data["evaluations"]:
            raise ValueError("Evaluation ID already exists.")
        data["evaluations"][result.evaluation_id] = asdict(result)
        self._write(data)

    def get(self, evaluation_id: str) -> PromptEvaluationResult:
        _validate_text(evaluation_id, "evaluation_id")
        record = self._read()["evaluations"].get(evaluation_id)
        if record is None:
            raise KeyError(f"Unknown prompt evaluation: {evaluation_id}")
        return PromptEvaluationResult(**record)

    def list_results(
        self,
        *,
        prompt_id: str | None = None,
        prompt_version: int | None = None,
    ) -> list[PromptEvaluationResult]:
        if prompt_id is not None:
            _validate_text(prompt_id, "prompt_id")
        if prompt_version is not None and (
            not isinstance(prompt_version, int)
            or isinstance(prompt_version, bool)
            or prompt_version < 1
        ):
            raise ValueError("prompt_version must be a positive integer.")

        results = [
            PromptEvaluationResult(**record)
            for record in self._read()["evaluations"].values()
        ]
        if prompt_id is not None:
            results = [item for item in results if item.prompt_id == prompt_id]
        if prompt_version is not None:
            results = [
                item for item in results
                if item.prompt_version == prompt_version
            ]
        return sorted(results, key=lambda item: item.created_at)


class PromptEvaluationPipeline:
    """Evaluate a prompt version over test cases using pluggable callbacks."""

    def __init__(
        self,
        prompt_registry: PromptVersionRegistry,
        evaluation_registry: PromptEvaluationRegistry,
    ) -> None:
        if not isinstance(prompt_registry, PromptVersionRegistry):
            raise TypeError("prompt_registry must be a PromptVersionRegistry.")
        if not isinstance(evaluation_registry, PromptEvaluationRegistry):
            raise TypeError(
                "evaluation_registry must be a PromptEvaluationRegistry."
            )
        self.prompt_registry = prompt_registry
        self.evaluation_registry = evaluation_registry

    @staticmethod
    def _validate_scores(scores: dict[str, Any]) -> dict[str, float]:
        if not isinstance(scores, dict):
            raise TypeError("score_case must return a dictionary.")

        missing = set(PROMPT_EVALUATION_METRICS) - set(scores)
        extra = set(scores) - set(PROMPT_EVALUATION_METRICS)
        if missing or extra:
            raise ValueError(
                f"Invalid evaluation metrics. Missing: {sorted(missing)}; "
                f"unexpected: {sorted(extra)}."
            )

        validated: dict[str, float] = {}
        for metric in PROMPT_EVALUATION_METRICS:
            value = scores[metric]
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not isfinite(value)
                or not 0.0 <= value <= 1.0
            ):
                raise ValueError(
                    f"{metric} must be a finite score between 0 and 1."
                )
            validated[metric] = float(value)
        return validated

    def run(
        self,
        *,
        prompt_id: str,
        cases: list[PromptEvaluationCase],
        generate: Callable[[str, PromptEvaluationCase], str],
        score_case: Callable[
            [PromptEvaluationCase, str], dict[str, float]
        ],
        version: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> PromptEvaluationResult:
        """Generate and score responses, then persist the aggregate result."""
        _validate_text(prompt_id, "prompt_id")
        if not isinstance(cases, list) or not cases:
            raise ValueError("cases must be a non-empty list.")
        if not callable(generate) or not callable(score_case):
            raise TypeError("generate and score_case must be callable.")
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("metadata must be a dictionary or None.")

        selected_prompt = (
            self.prompt_registry.get_active_version(prompt_id)
            if version is None
            else self.prompt_registry.get_version(prompt_id, version)
        )

        case_ids: set[str] = set()
        for case in cases:
            if not isinstance(case, PromptEvaluationCase):
                raise TypeError("Every case must be a PromptEvaluationCase.")
            _validate_text(case.case_id, "case_id")
            if case.case_id in case_ids:
                raise ValueError(f"Duplicate evaluation case ID: {case.case_id}")
            if not isinstance(case.prompt_values, dict):
                raise TypeError("case.prompt_values must be a dictionary.")
            if not isinstance(case.context, str):
                raise TypeError("case.context must be a string.")
            if case.expected_output is not None and not isinstance(
                case.expected_output, str
            ):
                raise TypeError("case.expected_output must be a string or None.")
            case_ids.add(case.case_id)

        started = time.perf_counter()
        case_scores: dict[str, dict[str, float]] = {}

        for case in cases:
            rendered_prompt = self.prompt_registry.render(
                prompt_id,
                case.prompt_values,
                version=selected_prompt.version,
            )
            response = generate(rendered_prompt, case)
            if not isinstance(response, str):
                raise TypeError("generate must return a string response.")
            scores = self._validate_scores(score_case(case, response))
            case_scores[case.case_id] = scores

        duration = time.perf_counter() - started
        aggregate = {
            metric: sum(scores[metric] for scores in case_scores.values())
            / len(case_scores)
            for metric in PROMPT_EVALUATION_METRICS
        }

        result = PromptEvaluationResult(
            evaluation_id=f"preval_{uuid.uuid4().hex}",
            prompt_id=prompt_id,
            prompt_version=selected_prompt.version,
            evaluated_cases=len(cases),
            metrics=aggregate,
            created_at=_utc_now(),
            duration_seconds=duration,
            case_scores=case_scores,
            metadata={} if metadata is None else metadata,
        )
        self.evaluation_registry.save(result)
        return result
