
from pathlib import Path

import pytest

from llmops import LLMRunRegistry


@pytest.fixture
def registry(tmp_path):
    return LLMRunRegistry(tmp_path / "llm_registry.json")


def test_create_run(registry):
    run = registry.create_run(
        provider="openai",
        model="gpt-model",
        request_metadata={"task": "chat"},
    )
    assert run.status == "running"
    assert run.provider == "openai"
    assert run.model == "gpt-model"
    assert registry.get_run(run.run_id).status == "running"


def test_complete_run_records_usage(registry):
    run = registry.create_run("openai", "gpt-model")
    completed = registry.complete_run(
        run.run_id,
        input_tokens=100,
        output_tokens=50,
        duration_seconds=1.25,
        result_metadata={"finish_reason": "stop"},
    )
    assert completed.status == "completed"
    assert completed.input_tokens == 100
    assert completed.output_tokens == 50
    assert completed.total_tokens == 150
    assert completed.duration_seconds == 1.25


def test_fail_run(registry):
    run = registry.create_run("provider-a", "model-a")
    failed = registry.fail_run(run.run_id, "Connection timeout")
    assert failed.status == "failed"
    assert failed.error == "Connection timeout"
    assert failed.completed_at is not None


def test_registry_persists_runs(tmp_path):
    path = tmp_path / "registry.json"
    first_registry = LLMRunRegistry(path)
    run = first_registry.create_run("openai", "gpt-model")

    second_registry = LLMRunRegistry(path)
    assert second_registry.get_run(run.run_id).model == "gpt-model"


def test_list_runs_with_filters(registry):
    registry.create_run("openai", "model-a")
    registry.create_run("provider-b", "model-b")
    run = registry.create_run("openai", "model-c")
    registry.complete_run(
        run.run_id,
        input_tokens=10,
        output_tokens=5,
        duration_seconds=0.5,
    )

    assert len(registry.list_runs(provider="openai")) == 2
    assert len(registry.list_runs(model="model-b")) == 1
    assert len(registry.list_runs(status="completed")) == 1
    assert len(registry.list_runs(status="running")) == 2


def test_invalid_provider(registry):
    with pytest.raises(ValueError):
        registry.create_run("", "model-a")


def test_invalid_model(registry):
    with pytest.raises(ValueError):
        registry.create_run("openai", " ")


def test_invalid_token_count(registry):
    run = registry.create_run("openai", "model-a")
    with pytest.raises(ValueError):
        registry.complete_run(
            run.run_id,
            input_tokens=-1,
            output_tokens=5,
            duration_seconds=1.0,
        )


def test_invalid_latency(registry):
    run = registry.create_run("openai", "model-a")
    with pytest.raises(ValueError):
        registry.complete_run(
            run.run_id,
            input_tokens=10,
            output_tokens=5,
            duration_seconds=float("inf"),
        )


def test_unknown_run(registry):
    with pytest.raises(KeyError):
        registry.get_run("unknown-run")


def test_cannot_complete_run_twice(registry):
    run = registry.create_run("openai", "model-a")
    registry.complete_run(
        run.run_id,
        input_tokens=10,
        output_tokens=5,
        duration_seconds=0.5,
    )
    with pytest.raises(ValueError):
        registry.complete_run(
            run.run_id,
            input_tokens=10,
            output_tokens=5,
            duration_seconds=0.5,
        )


def test_cannot_fail_completed_run(registry):
    run = registry.create_run("openai", "model-a")
    registry.complete_run(
        run.run_id,
        input_tokens=10,
        output_tokens=5,
        duration_seconds=0.5,
    )
    with pytest.raises(ValueError):
        registry.fail_run(run.run_id, "late failure")
