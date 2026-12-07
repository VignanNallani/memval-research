"""Tests for evaluation harness metrics, failure isolation, overwrite protection, and metadata."""

import json
from pathlib import Path

import pytest

from memval.eval.harness import (
    EvaluationIntegrityError,
    compute_file_sha256,
    compute_metrics,
    evaluate_system,
    format_summary_table,
    run_harness,
)
from memval.llm_client import LLMClient
from memval.schema import LABEL_TO_ACTION, Case, MemoryLabel, Prediction, save_cases
from memval.systems.validator_llm import (
    VALIDATOR_PROMPT_SHA256,
    VALIDATOR_PROMPT_VERSION,
    LLMValidator,
)


def _make_case(case_id: str, label: MemoryLabel, verified: bool = True) -> Case:
    return Case(
        id=case_id,
        existing_memories=["User lives in Boston."],
        new_statement="Statement",
        label=label,
        source="manual" if verified else "llm_seed",
        verified=verified,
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
    assert m["contradiction_precision"] == pytest.approx(0.5)
    assert m["contradiction_recall"] == pytest.approx(1.0)
    assert m["mean_latency_ms"] == pytest.approx(25.0)
    assert m["total_input_tokens"] == 100
    assert m["total_output_tokens"] == 20
    assert m["total_tokens"] == 120
    assert len(m["confusion_matrix"]) == 4
    assert len(m["confusion_matrix"][0]) == 4


def test_compute_metrics_contradiction_zero_division() -> None:
    cases = [_make_case("1", "duplicate"), _make_case("2", "unrelated")]
    preds = [_make_pred("1", "duplicate"), _make_pred("2", "unrelated")]
    m = compute_metrics(cases, preds)
    assert m["contradiction_precision"] == 0.0
    assert m["contradiction_recall"] == 0.0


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
    with pytest.raises(EvaluationIntegrityError, match="failed"):
        compute_metrics(cases, [failed_pred])


def test_evaluate_system_isolates_middle_exception_and_preserves_successes() -> None:
    class FlakySystem:
        name = "flaky_sys"

        def predict(self, case: Case) -> Prediction:
            if case.id == "c2":
                raise TimeoutError("API request timed out after 30s")
            return _make_pred(case.id, case.label)

    cases = [
        _make_case("c1", "duplicate"),
        _make_case("c2", "unrelated"),
        _make_case("c3", "update"),
    ]
    result = evaluate_system(FlakySystem(), cases, dataset_name="flaky_ds")

    assert result["status"] == "incomplete"
    assert result["evaluation_complete"] is False
    assert result["metrics"] is None
    assert result["total_cases"] == 3
    assert result["valid_cases"] == 2
    assert result["execution_failure_count"] == 1
    assert result["validation_failure_count"] == 0
    assert result["failure_count"] == 1

    preds = result["predictions"]
    assert len(preds) == 3
    assert preds[0]["status"] == "ok" and preds[0]["label"] == "duplicate"
    assert preds[1]["status"] == "execution_failed"
    assert preds[1]["label"] is None
    assert preds[1]["action"] is None
    assert "TimeoutError" in preds[1]["error"]
    assert preds[2]["status"] == "ok" and preds[2]["label"] == "update"

    with pytest.raises(EvaluationIntegrityError) as exc_info:
        evaluate_system(FlakySystem(), cases, dataset_name="flaky_ds", fail_on_incomplete=True)
    assert exc_info.value.incomplete_result is not None
    assert exc_info.value.incomplete_result["valid_cases"] == 2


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
    assert result["execution_failure_count"] == 0
    assert result["metrics"] is None
    assert len(result["predictions"]) == 2
    assert result["predictions"][1]["status"] == "validation_failed"
    assert result["predictions"][1]["label"] is None
    assert result["predictions"][1]["action"] is None
    assert result["validation_failures"][0]["case_id"] == "c2"

    # Metadata captures System C prompt hash and mock provider
    meta = result["metadata"]
    assert meta["llm_provider"] == "mock"
    assert meta["is_mock_llm"] is True
    assert meta["prompt_version"] == VALIDATOR_PROMPT_VERSION
    assert meta["prompt_sha256"] == VALIDATOR_PROMPT_SHA256
    assert meta["dataset_sha256"] is None

    table = format_summary_table([result])
    assert "incomplete" in table

    with pytest.raises(EvaluationIntegrityError, match="Evaluation incomplete"):
        evaluate_system(validator, cases, dataset_name="toy_fail", fail_on_incomplete=True)


def test_run_harness_never_overwrites_existing_results_or_summary(tmp_path: Path) -> None:
    ds_path = tmp_path / "toy.jsonl"
    save_cases([_make_case("c1", "unrelated"), _make_case("c2", "duplicate")], ds_path)
    out_dir = tmp_path / "results"

    # First run succeeds
    results = run_harness(
        dataset_paths=[ds_path],
        system_keys=["C"],
        out_dir=out_dir,
        prefix="exp1",
    )
    assert len(results) == 1
    res_file = out_dir / "exp1_toy_system_c_validator.json"
    sum_file = out_dir / "exp1_summary.json"
    assert res_file.exists()
    assert sum_file.exists()
    original_res_bytes = res_file.read_bytes()
    original_sum_bytes = sum_file.read_bytes()

    # Re-running with the same prefix raises FileExistsError and preserves existing files
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_harness(
            dataset_paths=[ds_path],
            system_keys=["C"],
            out_dir=out_dir,
            prefix="exp1",
        )
    assert res_file.read_bytes() == original_res_bytes
    assert sum_file.read_bytes() == original_sum_bytes

    # Even if only the summary file exists, overwrite protection still blocks the run
    res_file.unlink()
    with pytest.raises(FileExistsError, match="exp1_summary.json"):
        run_harness(
            dataset_paths=[ds_path],
            system_keys=["C"],
            out_dir=out_dir,
            prefix="exp1",
        )
    assert sum_file.read_bytes() == original_sum_bytes


def test_run_harness_preserves_incomplete_artifact_when_fail_on_incomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds_path = tmp_path / "toy.jsonl"
    save_cases([_make_case("c1", "unrelated")], ds_path)
    out_dir = tmp_path / "results"

    def broken_complete(self, **_kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr(LLMClient, "complete", broken_complete)
    with pytest.raises(EvaluationIntegrityError):
        run_harness(
            dataset_paths=[ds_path],
            system_keys=["C"],
            out_dir=out_dir,
            prefix="fail_exp",
            fail_on_incomplete=True,
        )

    saved = json.loads((out_dir / "fail_exp_toy_system_c_validator.json").read_text(encoding="utf-8"))
    assert saved["status"] == "incomplete"
    assert saved["execution_failure_count"] == 1
    assert saved["predictions"][0]["status"] == "execution_failed"
    assert saved["predictions"][0]["label"] is None
    assert (out_dir / "fail_exp_summary.json").exists()


def test_dataset_hash_is_deterministic_and_verification_statuses_are_distinct(tmp_path: Path) -> None:
    gold_path = Path("data/gold_manual.jsonl")
    h1 = compute_file_sha256(gold_path)
    h2 = compute_file_sha256(gold_path)
    assert h1 == h2
    assert len(h1) == 64

    ds_verified = tmp_path / "verified.jsonl"
    ds_unverified = tmp_path / "unverified.jsonl"
    ds_mixed = tmp_path / "mixed.jsonl"
    save_cases([_make_case("v1", "unrelated", verified=True)], ds_verified)
    save_cases([_make_case("u1", "unrelated", verified=False)], ds_unverified)
    save_cases(
        [_make_case("m1", "unrelated", verified=True), _make_case("m2", "duplicate", verified=False)],
        ds_mixed,
    )

    out_dir = tmp_path / "results"
    results = run_harness(
        dataset_paths=[ds_verified, ds_unverified, ds_mixed],
        system_keys=["C"],
        out_dir=out_dir,
        prefix="meta_check",
    )

    by_name = {r["dataset"]: r for r in results}
    assert by_name["verified"]["metadata"]["dataset_verification_status"] == "verified_gold"
    assert by_name["verified"]["metadata"]["is_gold_standard"] is True
    assert by_name["verified"]["metadata"]["dataset_sha256"] == compute_file_sha256(ds_verified)

    assert by_name["unverified"]["metadata"]["dataset_verification_status"] == "unverified_exploratory"
    assert by_name["unverified"]["metadata"]["is_gold_standard"] is False

    assert by_name["mixed"]["metadata"]["dataset_verification_status"] == "mixed_exploratory"
    assert by_name["mixed"]["metadata"]["is_gold_standard"] is False
    assert by_name["mixed"]["metadata"]["verified_cases"] == 1
    assert by_name["mixed"]["metadata"]["unverified_cases"] == 1
    assert by_name["mixed"]["metadata"]["timestamp_utc"]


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
