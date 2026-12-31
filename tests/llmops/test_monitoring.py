
import pytest

from llmops import LLMOpsMonitor, LLMRunRegistry

@pytest.fixture
def registry(tmp_path):
    return LLMRunRegistry(tmp_path / "llm_registry.json")

def test_monitor_summary(registry):
    first = registry.create_run("openai", "model-a")
    registry.complete_run(
        first.run_id,
        input_tokens=100,
        output_tokens=50,
        duration_seconds=2.0,
    )
    second = registry.create_run("openai", "model-a")
    registry.complete_run(
        second.run_id,
        input_tokens=200,
        output_tokens=100,
        duration_seconds=4.0,
    )
    third = registry.create_run("openai", "model-a")
    registry.fail_run(third.run_id, "Provider unavailable")
    fourth = registry.create_run("openai", "model-a")
    summary = LLMOpsMonitor(registry).summary()

    assert summary.total_runs == 4
    assert summary.running_runs == 1
    assert summary.completed_runs == 2
    assert summary.failed_runs == 1
    assert summary.total_input_tokens == 300
    assert summary.total_output_tokens == 150
    assert summary.total_tokens == 450
    assert summary.average_latency_seconds == 3.0
    assert summary.failure_rate == pytest.approx(1 / 3)

def test_monitor_empty_registry(registry):
    summary = LLMOpsMonitor(registry).summary()

    assert summary.total_runs == 0
    assert summary.total_tokens == 0
    assert summary.average_latency_seconds == 0.0
    assert summary.failure_rate == 0.0

def test_monitor_filters_by_provider(registry):
    first = registry.create_run("openai", "model-a")
    registry.complete_run(
        first.run_id,
        input_tokens=20,
        output_tokens=10,
        duration_seconds=1.0,
    )
    registry.create_run("provider-b", "model-b")

    summary = LLMOpsMonitor(registry).summary(provider="openai")

    assert summary.total_runs == 1
    assert summary.total_tokens == 30

def test_monitor_requires_registry():
    with pytest.raises(TypeError):
        LLMOpsMonitor("registry.json")
