"""Tests for evaluation harness metrics, failure isolation, overwrite protection, and metadata."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from memval.eval.harness import (
    EvaluationIntegrityError,
    _write_json_no_overwrite,
    compute_file_sha256,
    compute_metrics,
    evaluate_system,
    format_summary_table,
    generate_default_prefix,
    run_harness,
    validate_experiment_prefix,
)
from memval.llm_client import LLMClient
from memval.schema import LABEL_TO_ACTION, Case, MemoryLabel, Prediction, save_cases, validate_dataset
from memval.systems.baseline_fixed_rule import FixedRuleBaseline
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
    assert (
        by_name["verified"]["metadata"]["dataset_verification_status"]
        == "all_marked_verified_flag"
    )
    assert by_name["verified"]["metadata"]["is_gold_standard"] is False
    assert by_name["verified"]["metadata"]["all_cases_marked_verified"] is True
    assert (
        "not independent proof of human review"
        in by_name["verified"]["metadata"]["verified_flag_note"]
    )
    assert by_name["verified"]["metadata"]["dataset_sha256"] == compute_file_sha256(ds_verified)

    assert by_name["unverified"]["metadata"]["dataset_verification_status"] == "all_unverified_flag"
    assert by_name["unverified"]["metadata"]["is_gold_standard"] is False
    assert by_name["unverified"]["metadata"]["all_cases_marked_verified"] is False

    assert by_name["mixed"]["metadata"]["dataset_verification_status"] == "mixed_verification_flags"
    assert by_name["mixed"]["metadata"]["is_gold_standard"] is False
    assert by_name["mixed"]["metadata"]["all_cases_marked_verified"] is False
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


def test_evaluate_system_records_invalid_target_index_and_continues() -> None:
    class BadTargetThenValidSystem:
        name = "bad_target_sys"

        def predict(self, case: Case) -> Prediction:
            if case.id == "c1":
                return Prediction(
                    case_id="c1",
                    system_name=self.name,
                    label="update",
                    action="REPLACE",
                    target_memory_index=5,  # out of bounds for 1 existing memory
                    reasoning="Bad target",
                )
            return _make_pred(case.id, "unrelated")

    cases = [_make_case("c1", "update"), _make_case("c2", "unrelated")]
    res = evaluate_system(BadTargetThenValidSystem(), cases, dataset_name="oob_ds")

    assert res["status"] == "incomplete"
    assert res["evaluation_complete"] is False
    assert res["metrics"] is None
    assert res["validation_failure_count"] == 1
    assert res["execution_failure_count"] == 0
    assert res["valid_cases"] == 1

    p0, p1 = res["predictions"]
    assert p0["case_id"] == "c1"
    assert p0["system_name"] == "bad_target_sys"
    assert p0["status"] == "validation_failed"
    assert p0["label"] is None
    assert p0["action"] is None
    assert p0["target_memory_index"] is None
    assert "out of bounds" in p0["error"]

    assert p1["case_id"] == "c2"
    assert p1["status"] == "ok"
    assert p1["label"] == "unrelated"


def test_evaluate_system_records_wrong_prediction_case_id_and_continues() -> None:
    class WrongIdThenValidSystem:
        name = "wrong_id_sys"

        def predict(self, case: Case) -> Prediction:
            if case.id == "c1":
                return _make_pred("wrong_case_id", "duplicate")
            return _make_pred(case.id, "duplicate")

    cases = [_make_case("c1", "duplicate"), _make_case("c2", "duplicate")]
    res = evaluate_system(WrongIdThenValidSystem(), cases, dataset_name="id_ds")

    assert res["status"] == "incomplete"
    assert res["evaluation_complete"] is False
    assert res["metrics"] is None
    assert res["validation_failure_count"] == 1
    assert res["execution_failure_count"] == 0
    assert res["predictions"][0]["case_id"] == "c1"
    assert res["predictions"][0]["status"] == "validation_failed"
    assert res["predictions"][0]["label"] is None
    assert res["predictions"][0]["action"] is None
    assert "does not match case id" in res["predictions"][0]["error"]
    assert res["predictions"][1]["status"] == "ok"
    assert res["predictions"][1]["label"] == "duplicate"


def test_dataset_integrity_rejects_duplicates_empty_and_whitespace() -> None:
    with pytest.raises(ValidationError, match="id cannot be empty or whitespace-only"):
        Case(
            id="   ",
            existing_memories=[],
            new_statement="I play tennis.",
            label="unrelated",
            source="manual",
            verified=True,
        )

    with pytest.raises(ValidationError, match="new_statement cannot be empty or whitespace-only"):
        Case(
            id="c_ws_stmt",
            existing_memories=[],
            new_statement="  \t\n ",
            label="unrelated",
            source="manual",
            verified=True,
        )

    with pytest.raises(ValidationError, match="existing_memories\\[0\\] cannot be empty or whitespace-only"):
        Case(
            id="c_ws_mem",
            existing_memories=["   "],
            new_statement="I play tennis.",
            label="unrelated",
            source="manual",
            verified=True,
        )

    with pytest.raises(ValueError, match="Dataset cannot be empty"):
        validate_dataset([])

    dup_cases = [_make_case("dup_id", "unrelated"), _make_case("dup_id", "duplicate")]
    with pytest.raises(ValueError, match="Duplicate case ID"):
        validate_dataset(dup_cases)

    class DummySys:
        name = "dummy"

        def predict(self, case: Case) -> Prediction:
            return _make_pred(case.id, "unrelated")

    with pytest.raises(EvaluationIntegrityError, match="Dataset cannot be empty"):
        evaluate_system(DummySys(), [], dataset_name="empty_ds")

    with pytest.raises(EvaluationIntegrityError, match="Duplicate case ID"):
        evaluate_system(DummySys(), dup_cases, dataset_name="dup_ds")


def test_run_harness_rejects_invalid_configs_before_any_system_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_counter = {"llm": 0, "baseline": 0}

    def fail_if_called_llm(self, **_kwargs):
        call_counter["llm"] += 1
        raise AssertionError("LLMClient.complete should not be called during failed preflight")

    def fail_if_called_baseline(self, _case):
        call_counter["baseline"] += 1
        raise AssertionError("FixedRuleBaseline.predict should not be called during failed preflight")

    monkeypatch.setattr(LLMClient, "complete", fail_if_called_llm)
    monkeypatch.setattr(FixedRuleBaseline, "predict", fail_if_called_baseline)

    ds_a = tmp_path / "dir_a" / "shared.jsonl"
    ds_b = tmp_path / "dir_b" / "shared.jsonl"
    save_cases([_make_case("c1", "unrelated")], ds_a)
    save_cases([_make_case("c2", "unrelated")], ds_b)
    out_dir = tmp_path / "results"

    # Empty datasets
    with pytest.raises(ValueError, match="dataset_paths cannot be empty"):
        run_harness([], ["C"], out_dir=out_dir, prefix="p1")

    # Empty systems
    with pytest.raises(ValueError, match="system_keys cannot be empty"):
        run_harness([ds_a], [], out_dir=out_dir, prefix="p2")

    # Duplicate system keys (case/whitespace normalized)
    with pytest.raises(ValueError, match="Duplicate system key"):
        run_harness([ds_a], ["c", " C "], out_dir=out_dir, prefix="p3")

    # Duplicate dataset stems
    with pytest.raises(ValueError, match="Planned output path collision"):
        run_harness([ds_a, ds_b], ["B", "C"], out_dir=out_dir, prefix="p4")

    # Existing output file collision checked before execution
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "existing_shared_system_c_validator.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_harness([ds_a], ["C"], out_dir=out_dir, prefix="existing")

    # Invalid dataset (duplicate case IDs) rejected before execution
    dup_ds = tmp_path / "dup.jsonl"
    save_cases([_make_case("same", "unrelated"), _make_case("same", "duplicate")], dup_ds)
    with pytest.raises(EvaluationIntegrityError, match="Duplicate case ID"):
        run_harness([dup_ds], ["C"], out_dir=out_dir, prefix="p_dup")

    assert call_counter["llm"] == 0
    assert call_counter["baseline"] == 0


@pytest.mark.parametrize(
    "bad_prefix",
    [
        "",
        "   ",
        " lead",
        "trail ",
        ".",
        "..",
        "../escape",
        "sub/dir",
        "sub\\dir",
        "bad:name",
        "bad*name",
        "bad?name",
    ],
)
def test_invalid_experiment_prefixes_rejected(bad_prefix: str, tmp_path: Path) -> None:
    ds_path = tmp_path / "ds.jsonl"
    save_cases([_make_case("c1", "unrelated")], ds_path)

    with pytest.raises(ValueError):
        validate_experiment_prefix(bad_prefix)

    with pytest.raises(ValueError):
        run_harness([ds_path], ["C"], out_dir=tmp_path / "results", prefix=bad_prefix)


def test_default_prefix_is_collision_resistant_and_explicit_prefix_preserved(tmp_path: Path) -> None:
    p1 = generate_default_prefix()
    p2 = generate_default_prefix()
    assert p1 != p2
    assert p1.startswith("exp_")
    validate_experiment_prefix(p1)
    validate_experiment_prefix(p2)

    ds_path = tmp_path / "ds.jsonl"
    save_cases([_make_case("c1", "unrelated")], ds_path)
    out_dir = tmp_path / "results"
    run_harness([ds_path], ["C"], out_dir=out_dir, prefix="explicit_tag_v1")
    assert (out_dir / "explicit_tag_v1_ds_system_c_validator.json").exists()
    assert (out_dir / "explicit_tag_v1_summary.json").exists()


def test_evaluate_system_separates_mixed_validation_and_execution_failures() -> None:
    class MixedFailureSystem:
        name = "mixed_fail_sys"

        def predict(self, case: Case) -> Prediction:
            if case.id == "c2":
                # Triggers validation_failed (out-of-range target index)
                return Prediction(
                    case_id="c2",
                    system_name=self.name,
                    label="update",
                    action="REPLACE",
                    target_memory_index=9,
                    reasoning="OOB target",
                )
            if case.id == "c3":
                # Triggers execution_failed
                raise RuntimeError("upstream connection reset")
            return _make_pred(case.id, case.label)

    cases = [
        _make_case("c1", "duplicate"),
        _make_case("c2", "update"),
        _make_case("c3", "contradiction"),
        _make_case("c4", "unrelated"),
    ]
    res = evaluate_system(MixedFailureSystem(), cases, dataset_name="mixed_fail_ds")

    assert res["status"] == "incomplete"
    assert res["evaluation_complete"] is False
    assert res["metrics"] is None
    assert res["total_cases"] == 4
    assert res["valid_cases"] == 2
    assert res["failure_count"] == 2
    assert res["validation_failure_count"] == 1
    assert res["execution_failure_count"] == 1

    assert [r["case_id"] for r in res["failures"]] == ["c2", "c3"]
    assert [r["case_id"] for r in res["validation_failures"]] == ["c2"]
    assert res["validation_failures"][0]["status"] == "validation_failed"
    assert [r["case_id"] for r in res["execution_failures"]] == ["c3"]
    assert res["execution_failures"][0]["status"] == "execution_failed"

    meta = res["metadata"]
    assert meta["failure_count"] == 2
    assert meta["validation_failure_count"] == 1
    assert meta["execution_failure_count"] == 1
    assert meta["status"] == "incomplete"
    assert meta["evaluation_complete"] is False

    # Valid cases remain preserved
    assert res["predictions"][0]["status"] == "ok" and res["predictions"][0]["label"] == "duplicate"
    assert res["predictions"][3]["status"] == "ok" and res["predictions"][3]["label"] == "unrelated"


def test_write_json_no_overwrite_posix_propagates_errors_and_cleans_temp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import memval.eval.harness as harness_mod

    target = tmp_path / "artifact.json"
    target.write_text('{"existing": true}', encoding="utf-8")

    # Existing target raises FileExistsError and leaves no temp files
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        _write_json_no_overwrite(target, {"new": 1})
    assert target.read_text(encoding="utf-8") == '{"existing": true}'
    assert list(tmp_path.glob("*.tmp")) == []

    # Simulate POSIX where os.link raises PermissionError -> must propagate without os.replace()
    fresh_target = tmp_path / "fresh.json"

    def fail_link(_src, _dst):
        raise PermissionError("hard links disabled")

    def forbid_replace(_src, _dst):
        raise AssertionError("os.replace must never be called on POSIX")

    monkeypatch.setattr(harness_mod.sys, "platform", "linux")
    monkeypatch.setattr(harness_mod.os, "link", fail_link)
    monkeypatch.setattr(harness_mod.os, "replace", forbid_replace)

    with pytest.raises(PermissionError, match="hard links disabled"):
        _write_json_no_overwrite(fresh_target, {"ok": True})
    assert not fresh_target.exists()
    assert list(tmp_path.glob("*.tmp")) == []

    # Simulate race condition where os.link raises FileExistsError
    def race_link(_src, _dst):
        raise FileExistsError("target appeared concurrently")

    monkeypatch.setattr(harness_mod.os, "link", race_link)
    with pytest.raises(FileExistsError, match="target appeared concurrently"):
        _write_json_no_overwrite(fresh_target, {"ok": True})
    assert not fresh_target.exists()
    assert list(tmp_path.glob("*.tmp")) == []
