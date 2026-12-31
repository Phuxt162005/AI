
"""Monitoring utilities for LLM operations."""

from __future__ import annotations

from dataclasses import dataclass

from llmops.registry import LLMRunRegistry

@dataclass(frozen=True)
class LLMOpsSummary:
    """Aggregated operational metrics for LLM executions."""

    total_runs: int
    running_runs: int
    completed_runs: int
    failed_runs: int
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    average_latency_seconds: float
    failure_rate: float

class LLMOpsMonitor:
    """Build operational summaries from the LLM run registry."""

    def __init__(self, registry: LLMRunRegistry) -> None:
        if not isinstance(registry, LLMRunRegistry):
            raise TypeError("registry must be an LLMRunRegistry.")
        self.registry = registry

    def summary(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
    ) -> LLMOpsSummary:
        runs = self.registry.list_runs(provider=provider, model=model)
        running = [run for run in runs if run.status == "running"]
        completed = [run for run in runs if run.status == "completed"]
        failed = [run for run in runs if run.status == "failed"]

        input_tokens = sum(run.input_tokens for run in completed)
        output_tokens = sum(run.output_tokens for run in completed)
        latencies = [
            run.duration_seconds for run in completed
            if run.duration_seconds is not None
        ]
        finished_count = len(completed) + len(failed)

        return LLMOpsSummary(
            total_runs=len(runs),
            running_runs=len(running),
            completed_runs=len(completed),
            failed_runs=len(failed),
            total_input_tokens=input_tokens,
            total_output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            average_latency_seconds=(
                sum(latencies) / len(latencies) if latencies else 0.0
            ),
            failure_rate=(
                len(failed) / finished_count if finished_count else 0.0
            ),
        )
