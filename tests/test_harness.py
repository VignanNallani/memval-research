"""Tests for evaluation harness metrics, integrity checks, and failure handling."""

from pathlib import Path

import pytest

from memval.eval.harness import (
    EvaluationIntegrityError,
    compute_metrics,
    evaluate_system,
    format_summary_table,
)
from memval.llm_client import LLMClient
from memval.schema import LABEL_TO_ACTION, Case, MemoryLabel, Prediction
from memval.systems.validator_llm import LLMValidator


def _make_case(case_id: str, label: MemoryLabel) -> Case:
    return Case(
        id=case_id,
        existing_memories=["User lives in Boston."],
        new_statement="Statement",
        label=label,
        source="manual",
        verified=True,
        target_memory_index=0 if label != "unrelated" else None,
    )


def _make_pred(
    case_id: str,
    label: MemoryLabel,
    latency_ms: float = 10.0,
    in_tok: int = 20,
    out_tok: int = 10,
) -> Prediction:
    return Prediction(
        case_id=case_id,
        system_name="dummy",
        label=label,
        action=LABEL_TO_ACTION[label],
        target_memory_index=0 if label != "unrelated" else None,
        reasoning="test",
        latency_ms=latency_ms,
        input_tokens=in_tok,
        output_tokens=out_tok,
    )


def test_compute_metrics_exact_values() -> None:
    cases = [
        _make_case("1", "duplicate"),
        _make_case("2", "update"),
        _make_case("3", "contradiction"),
        _make_case("4", "unrelated"),
    ]
    preds = [
        _make_pred("1", "duplicate", latency_ms=10.0, in_tok=10, out_tok=5),
        _make_pred("2", "contradiction", latency_ms=20.0, in_tok=20, out_tok=5),  # false conflict!
        _make_pred("3", "contradiction", latency_ms=30.0, in_tok=30, out_tok=5),
        _make_pred("4", "unrelated", latency_ms=40.0, in_tok=40, out_tok=5),
    ]
    m = compute_metrics(cases, preds)
    assert m["num_cases"] == 4
    assert m["accuracy"] == pytest.approx(0.75)
    # 1 false conflict out of 3 non-contradiction cases
    assert m["false_conflicts"] == 1
    assert m["non_conflict_cases"] == 3
    assert m["false_conflict_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["mean_latency_ms"] == pytest.approx(25.0)
    assert m["total_input_tokens"] == 100
    assert m["total_output_tokens"] == 20
    assert m["total_tokens"] == 120
    assert len(m["confusion_matrix"]) == 4
    assert len(m["confusion_matrix"][0]) == 4


def test_compute_metrics_rejects_prediction_id_mismatch() -> None:
    cases = [_make_case("c1", "unrelated"), _make_case("c2", "duplicate")]
    preds = [_make_pred("c1", "unrelated"), _make_pred("c_wrong", "duplicate")]
    with pytest.raises(EvaluationIntegrityError, match="does not match case id"):
        compute_metrics(cases, preds)


def test_compute_metrics_rejects_count_mismatch() -> None:
    cases = [_make_case("c1", "unrelated"), _make_case("c2", "duplicate")]
    preds = [_make_pred("c1", "unrelated")]
    with pytest.raises(EvaluationIntegrityError, match="Mismatched lengths"):
        compute_metrics(cases, preds)


def test_compute_metrics_rejects_failed_predictions() -> None:
    cases = [_make_case("c1", "unrelated")]
    failed_pred = Prediction(
        case_id="c1",
        system_name="system_c_validator",
        status="validation_failed",
        label=None,
        action=None,
        target_memory_index=None,
        error="Validator response is not valid JSON",
        raw_response="garbage",
    )
    with pytest.raises(EvaluationIntegrityError, match="failed validation"):
        compute_metrics(cases, [failed_pred])


def test_evaluate_system_marks_incomplete_when_validation_fails(tmp_path: Path) -> None:
    def bad_on_second(_sys: str, user_prompt: str) -> str:
        if "play chess" in user_prompt:
            return "not valid json"
        return '{"label": "duplicate", "target_memory_index": 0, "reasoning": "Same city."}'

    client = LLMClient(provider="mock", log_path=tmp_path / "llm.jsonl", mock_fn=bad_on_second)
    validator = LLMValidator(llm_client=client)
    cases = [
        Case(
            id="c1",
            existing_memories=["User lives in Boston."],
            new_statement="I live in Boston.",
            label="duplicate",
            source="manual",
            verified=True,
            target_memory_index=0,
        ),
        Case(
            id="c2",
            existing_memories=["User lives in Boston."],
            new_statement="I play chess.",
            label="unrelated",
            source="manual",
            verified=True,
        ),
    ]

    result = evaluate_system(validator, cases, dataset_name="toy_fail")
    assert result["status"] == "incomplete"
    assert result["evaluation_complete"] is False
    assert result["total_cases"] == 2
    assert result["valid_cases"] == 1
    assert result["validation_failure_count"] == 1
    assert result["metrics"] is None
    assert len(result["predictions"]) == 2
    assert result["predictions"][1]["status"] == "validation_failed"
    assert result["predictions"][1]["label"] is None
    assert result["predictions"][1]["action"] is None
    assert result["validation_failures"][0]["case_id"] == "c2"

    table = format_summary_table([result])
    assert "incomplete" in table

    with pytest.raises(EvaluationIntegrityError, match="Evaluation incomplete"):
        evaluate_system(validator, cases, dataset_name="toy_fail", fail_on_incomplete=True)


def test_evaluate_system_and_format_table() -> None:
    class EchoUnrelatedSystem:
        name = "echo_unrelated"

        def predict(self, case: Case) -> Prediction:
            return _make_pred(case.id, "unrelated")

    cases = [_make_case("1", "unrelated"), _make_case("2", "duplicate")]
    res = evaluate_system(EchoUnrelatedSystem(), cases, dataset_name="toy")
    assert res["status"] == "complete"
    assert res["evaluation_complete"] is True
    assert res["metrics"]["accuracy"] == pytest.approx(0.5)
    assert res["metrics"]["false_conflict_rate"] == 0.0
    table = format_summary_table([res])
    assert "echo_unrelated" in table
    assert "toy" in table
