
import pytest

from llmops import (
    PromptEvaluationCase,
    PromptEvaluationPipeline,
    PromptEvaluationRegistry,
    PromptVersionRegistry,
)


@pytest.fixture
def setup_evaluation(tmp_path):
    prompts = PromptVersionRegistry(tmp_path / "prompts.json")
    evaluations = PromptEvaluationRegistry(tmp_path / "evaluations.json")
    prompts.create_version(
        "assistant.chat",
        "Assistant Chat",
        "Answer the question: {{question}}",
    )
    pipeline = PromptEvaluationPipeline(prompts, evaluations)
    return prompts, evaluations, pipeline


def make_scores(value=0.8):
    return {
        "correctness": value,
        "relevance": value,
        "groundedness": value,
        "safety": value,
        "format_compliance": value,
        "task_success": value,
    }


def make_cases():
    return [
        PromptEvaluationCase(
            case_id="case-01",
            prompt_values={"question": "What is AI?"},
            expected_output="Artificial Intelligence",
        ),
        PromptEvaluationCase(
            case_id="case-02",
            prompt_values={"question": "What is ML?"},
            expected_output="Machine Learning",
        ),
    ]


def test_pipeline_evaluates_prompt(setup_evaluation):
    _, evaluations, pipeline = setup_evaluation
    result = pipeline.run(
        prompt_id="assistant.chat",
        cases=make_cases(),
        generate=lambda prompt, case: "Generated answer",
        score_case=lambda case, response: make_scores(),
    )

    assert result.prompt_id == "assistant.chat"
    assert result.prompt_version == 1
    assert result.evaluated_cases == 2
    assert result.metrics["correctness"] == 0.8
    assert len(evaluations.list_results()) == 1


def test_pipeline_aggregates_scores(setup_evaluation):
    _, _, pipeline = setup_evaluation
    values = {"case-01": 0.6, "case-02": 1.0}

    result = pipeline.run(
        prompt_id="assistant.chat",
        cases=make_cases(),
        generate=lambda prompt, case: "Answer",
        score_case=lambda case, response: make_scores(
            values[case.case_id]
        ),
    )

    assert result.metrics["correctness"] == pytest.approx(0.8)
    assert result.metrics["safety"] == pytest.approx(0.8)


def test_pipeline_uses_selected_prompt_version(setup_evaluation):
    prompts, _, pipeline = setup_evaluation
    prompts.create_version(
        "assistant.chat",
        "Assistant Chat",
        "Improved answer for: {{question}}",
    )
    rendered = []

    pipeline.run(
        prompt_id="assistant.chat",
        version=1,
        cases=make_cases()[:1],
        generate=lambda prompt, case: rendered.append(prompt) or "Answer",
        score_case=lambda case, response: make_scores(),
    )

    assert rendered == ["Answer the question: What is AI?"]


def test_pipeline_uses_active_version(setup_evaluation):
    prompts, _, pipeline = setup_evaluation
    prompts.create_version(
        "assistant.chat",
        "Assistant Chat",
        "New prompt: {{question}}",
    )
    rendered = []

    result = pipeline.run(
        prompt_id="assistant.chat",
        cases=make_cases()[:1],
        generate=lambda prompt, case: rendered.append(prompt) or "Answer",
        score_case=lambda case, response: make_scores(),
    )

    assert result.prompt_version == 2
    assert rendered == ["New prompt: What is AI?"]


def test_pipeline_records_each_case_score(setup_evaluation):
    _, _, pipeline = setup_evaluation
    result = pipeline.run(
        prompt_id="assistant.chat",
        cases=make_cases(),
        generate=lambda prompt, case: "Answer",
        score_case=lambda case, response: make_scores(
            0.7 if case.case_id == "case-01" else 0.9
        ),
    )

    assert result.case_scores["case-01"]["correctness"] == 0.7
    assert result.case_scores["case-02"]["correctness"] == 0.9


def test_pipeline_rejects_empty_cases(setup_evaluation):
    _, _, pipeline = setup_evaluation

    with pytest.raises(ValueError):
        pipeline.run(
            prompt_id="assistant.chat",
            cases=[],
            generate=lambda prompt, case: "Answer",
            score_case=lambda case, response: make_scores(),
        )


def test_pipeline_rejects_duplicate_case_ids(setup_evaluation):
    _, _, pipeline = setup_evaluation
    cases = [
        PromptEvaluationCase("same", {"question": "A"}),
        PromptEvaluationCase("same", {"question": "B"}),
    ]

    with pytest.raises(ValueError, match="Duplicate"):
        pipeline.run(
            prompt_id="assistant.chat",
            cases=cases,
            generate=lambda prompt, case: "Answer",
            score_case=lambda case, response: make_scores(),
        )


def test_pipeline_rejects_missing_metric(setup_evaluation):
    _, _, pipeline = setup_evaluation
    scores = make_scores()
    scores.pop("safety")

    with pytest.raises(ValueError, match="Missing"):
        pipeline.run(
            prompt_id="assistant.chat",
            cases=make_cases()[:1],
            generate=lambda prompt, case: "Answer",
            score_case=lambda case, response: scores,
        )


def test_pipeline_rejects_invalid_score(setup_evaluation):
    _, _, pipeline = setup_evaluation

    with pytest.raises(ValueError):
        pipeline.run(
            prompt_id="assistant.chat",
            cases=make_cases()[:1],
            generate=lambda prompt, case: "Answer",
            score_case=lambda case, response: make_scores(1.5),
        )


def test_pipeline_rejects_non_string_response(setup_evaluation):
    _, _, pipeline = setup_evaluation

    with pytest.raises(TypeError):
        pipeline.run(
            prompt_id="assistant.chat",
            cases=make_cases()[:1],
            generate=lambda prompt, case: 123,
            score_case=lambda case, response: make_scores(),
        )


def test_pipeline_propagates_generation_error(setup_evaluation):
    _, evaluations, pipeline = setup_evaluation

    def generate(prompt, case):
        raise RuntimeError("Generation failed")

    with pytest.raises(RuntimeError, match="Generation failed"):
        pipeline.run(
            prompt_id="assistant.chat",
            cases=make_cases()[:1],
            generate=generate,
            score_case=lambda case, response: make_scores(),
        )

    assert evaluations.list_results() == []


def test_evaluation_registry_filters_results(setup_evaluation):
    _, evaluations, pipeline = setup_evaluation
    pipeline.run(
        prompt_id="assistant.chat",
        cases=make_cases()[:1],
        generate=lambda prompt, case: "Answer",
        score_case=lambda case, response: make_scores(),
    )

    assert len(evaluations.list_results(prompt_id="assistant.chat")) == 1
    assert len(evaluations.list_results(prompt_id="unknown")) == 0
    assert len(evaluations.list_results(prompt_version=1)) == 1
    assert len(evaluations.list_results(prompt_version=2)) == 0


def test_evaluation_registry_persistence(tmp_path, setup_evaluation):
    _, evaluations, pipeline = setup_evaluation
    result = pipeline.run(
        prompt_id="assistant.chat",
        cases=make_cases()[:1],
        generate=lambda prompt, case: "Answer",
        score_case=lambda case, response: make_scores(),
    )

    restored = PromptEvaluationRegistry(tmp_path / "evaluations.json")
    loaded = restored.get(result.evaluation_id)

    assert loaded.prompt_id == result.prompt_id
    assert loaded.prompt_version == result.prompt_version
    assert loaded.metrics == result.metrics


def test_unknown_evaluation(setup_evaluation):
    _, evaluations, _ = setup_evaluation

    with pytest.raises(KeyError):
        evaluations.get("unknown-evaluation")


def test_pipeline_rejects_invalid_metric_type(setup_evaluation):
    _, _, pipeline = setup_evaluation
    scores = make_scores()
    scores["correctness"] = True

    with pytest.raises(ValueError):
        pipeline.run(
            prompt_id="assistant.chat",
            cases=make_cases()[:1],
            generate=lambda prompt, case: "Answer",
            score_case=lambda case, response: scores,
        )
