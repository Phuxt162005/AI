
"""Registry for LLM operational runs."""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from typing import Any

LLM_RUN_STATUSES = {"running", "completed", "failed"}

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return f"llmrun_{uuid.uuid4().hex}"


def _validate_text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")


def _validate_tokens(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer.")


@dataclass
class LLMRun:
    """Metadata for one LLM execution."""

    run_id: str
    provider: str
    model: str
    status: str
    started_at: str
    request_metadata: dict[str, Any] = field(default_factory=dict)
    completed_at: str | None = None
    duration_seconds: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    result_metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class LLMRunRegistry:
    """Persist LLM execution metadata in a JSON registry."""

    def __init__(self, path: str | Path = "llmops/registry.json") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._write({"schema_version": 1, "llm_runs": {}})

    def _read(self) -> dict[str, Any]:
        with self.path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, dict) or not isinstance(data.get("llm_runs"), dict):
            raise ValueError("Invalid LLM registry format.")
        return data

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.path.parent,
                prefix=f".{self.path.name}.", suffix=".tmp", delete=False,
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

    def create_run(
        self,
        provider: str,
        model: str,
        request_metadata: dict[str, Any] | None = None,
    ) -> LLMRun:
        """Create a running record without storing raw prompt content."""
        _validate_text(provider, "provider")
        _validate_text(model, "model")
        if request_metadata is not None and not isinstance(request_metadata, dict):
            raise TypeError("request_metadata must be a dictionary or None.")

        run = LLMRun(
            run_id=_new_id(),
            provider=provider.strip(),
            model=model.strip(),
            status="running",
            started_at=_utc_now(),
            request_metadata={} if request_metadata is None else request_metadata,
        )
        data = self._read()
        data["llm_runs"][run.run_id] = asdict(run)
        self._write(data)
        return run

    def complete_run(
        self,
        run_id: str,
        *,
        input_tokens: int,
        output_tokens: int,
        duration_seconds: float,
        result_metadata: dict[str, Any] | None = None,
    ) -> LLMRun:
        """Complete a run and record token usage and latency."""
        _validate_text(run_id, "run_id")
        _validate_tokens(input_tokens, "input_tokens")
        _validate_tokens(output_tokens, "output_tokens")
        if (
            not isinstance(duration_seconds, (int, float))
            or isinstance(duration_seconds, bool)
            or not isfinite(duration_seconds)
            or duration_seconds < 0
        ):
            raise ValueError("duration_seconds must be a finite non-negative number.")
        if result_metadata is not None and not isinstance(result_metadata, dict):
            raise TypeError("result_metadata must be a dictionary or None.")

        data = self._read()
        record = data["llm_runs"].get(run_id)
        if record is None:
            raise KeyError(f"Unknown LLM run: {run_id}")
        if record["status"] != "running":
            raise ValueError("Only running LLM runs can be completed.")

        completed_at = datetime.now(timezone.utc)
        record.update({
            "status": "completed",
            "completed_at": completed_at.isoformat(),
            "duration_seconds": float(duration_seconds),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "result_metadata": {} if result_metadata is None else result_metadata,
        })
        self._write(data)
        return LLMRun(**record)

    def fail_run(self, run_id: str, error: str) -> LLMRun:
        """Mark a running LLM execution as failed."""
        _validate_text(run_id, "run_id")
        _validate_text(error, "error")
        data = self._read()
        record = data["llm_runs"].get(run_id)
        if record is None:
            raise KeyError(f"Unknown LLM run: {run_id}")
        if record["status"] != "running":
            raise ValueError("Only running LLM runs can fail.")

        completed_at = datetime.now(timezone.utc)
        started_at = datetime.fromisoformat(record["started_at"])
        record.update({
            "status": "failed",
            "completed_at": completed_at.isoformat(),
            "duration_seconds": max(
                0.0, (completed_at - started_at).total_seconds()
            ),
            "error": error,
        })
        self._write(data)
        return LLMRun(**record)

    def get_run(self, run_id: str) -> LLMRun:
        record = self._read()["llm_runs"].get(run_id)
        if record is None:
            raise KeyError(f"Unknown LLM run: {run_id}")
        return LLMRun(**record)

    def list_runs(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
        status: str | None = None,
    ) -> list[LLMRun]:
        """List runs with optional provider, model and status filters."""
        if provider is not None:
            _validate_text(provider, "provider")
        if model is not None:
            _validate_text(model, "model")
        if status is not None and status not in LLM_RUN_STATUSES:
            raise ValueError(f"Invalid LLM run status: {status}")

        records = self._read()["llm_runs"].values()
        runs = [LLMRun(**record) for record in records]
        if provider is not None:
            runs = [run for run in runs if run.provider == provider]
        if model is not None:
            runs = [run for run in runs if run.model == model]
        if status is not None:
            runs = [run for run in runs if run.status == status]
        return sorted(runs, key=lambda run: run.started_at)
