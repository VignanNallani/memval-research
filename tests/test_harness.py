"""Tests for evaluation harness metrics and pipeline execution."""

from pathlib import Path

import pytest

from memval.eval.harness import compute_metrics, evaluate_system, format_summary_table
from memval.schema import LABEL_TO_ACTION, Case, MemoryLabel, Prediction


def _make_case(case_id: str, label: MemoryLabel) -> Case:
    return Case(
        id=case_id,
        existing_memories=["User lives in Boston."],
        new_statement="Statement",
        label=label,
        source="manual",
        verified=True,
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


def test_evaluate_system_and_format_table(tmp_path: Path) -> None:
    class EchoUnrelatedSystem:
        name = "echo_unrelated"

        def predict(self, case: Case) -> Prediction:
            return _make_pred(case.id, "unrelated")

    cases = [_make_case("1", "unrelated"), _make_case("2", "duplicate")]
    res = evaluate_system(EchoUnrelatedSystem(), cases, dataset_name="toy")
    assert res["metrics"]["accuracy"] == pytest.approx(0.5)
    assert res["metrics"]["false_conflict_rate"] == 0.0
    table = format_summary_table([res])
    assert "echo_unrelated" in table
    assert "toy" in table
