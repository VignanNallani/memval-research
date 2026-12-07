"""Tests for Case and Prediction schemas and manual gold dataset."""

from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from memval.schema import (
    LABEL_TO_ACTION,
    VALID_LABELS,
    Case,
    Prediction,
    load_cases,
    save_cases,
    validate_prediction_against_case,
)


def test_case_auto_derives_gold_action() -> None:
    case = Case(
        id="c1",
        existing_memories=["User lives in Paris."],
        new_statement="I live in Paris.",
        label="duplicate",
        source="manual",
        verified=True,
    )
    assert case.gold_action == "SKIP"


def test_case_rejects_mismatched_action() -> None:
    with pytest.raises(ValueError, match="does not match label"):
        Case(
            id="c2",
            existing_memories=["User lives in Paris."],
            new_statement="I live in Paris.",
            label="duplicate",
            gold_action="ADD",
            source="manual",
            verified=True,
        )


def test_case_rejects_out_of_bounds_target_index() -> None:
    with pytest.raises(ValueError, match="out of bounds"):
        Case(
            id="c3",
            existing_memories=["User lives in Paris."],
            new_statement="I moved to Lyon.",
            label="update",
            source="manual",
            verified=True,
            target_memory_index=2,
        )


@pytest.mark.parametrize("bad_bool", [True, False])
def test_case_rejects_boolean_target_index(bad_bool: bool) -> None:
    with pytest.raises(ValidationError, match="cannot be a boolean"):
        Case(
            id="c_bool",
            existing_memories=["User lives in Paris."],
            new_statement="I moved to Lyon.",
            label="update",
            source="manual",
            verified=True,
            target_memory_index=bad_bool,
        )


def test_case_rejects_non_unrelated_when_memories_empty() -> None:
    with pytest.raises(ValueError, match="only 'unrelated' is valid"):
        Case(
            id="c_empty",
            existing_memories=[],
            new_statement="I live in Paris.",
            label="duplicate",
            source="manual",
            verified=True,
        )


def test_case_rejects_non_null_target_for_unrelated() -> None:
    with pytest.raises(ValueError, match="target_memory_index=None"):
        Case(
            id="c_unr_idx",
            existing_memories=["User lives in Paris."],
            new_statement="I play tennis.",
            label="unrelated",
            source="manual",
            verified=True,
            target_memory_index=0,
        )


def test_prediction_rejects_inconsistent_action_and_label() -> None:
    with pytest.raises(ValueError, match="does not match label"):
        Prediction(
            case_id="c1",
            system_name="sys",
            label="duplicate",
            action="ADD",
            target_memory_index=0,
        )


@pytest.mark.parametrize("label,action", [("duplicate", "SKIP"), ("update", "REPLACE"), ("contradiction", "FLAG_CONFLICT")])
def test_prediction_rejects_null_target_for_non_unrelated(label: str, action: str) -> None:
    with pytest.raises(ValueError, match="non-null target_memory_index"):
        Prediction(
            case_id="c1",
            system_name="sys",
            label=label,  # type: ignore[arg-type]
            action=action,  # type: ignore[arg-type]
            target_memory_index=None,
        )


def test_prediction_rejects_boolean_target_index() -> None:
    with pytest.raises(ValidationError, match="cannot be a boolean"):
        Prediction(
            case_id="c1",
            system_name="sys",
            label="update",
            action="REPLACE",
            target_memory_index=True,
        )


def test_validate_prediction_against_case_checks_bounds_and_id() -> None:
    case = Case(
        id="c1",
        existing_memories=["User lives in Paris."],
        new_statement="I live in Berlin.",
        label="contradiction",
        source="manual",
        verified=True,
        target_memory_index=0,
    )
    bad_id = Prediction(
        case_id="wrong_id",
        system_name="sys",
        label="contradiction",
        action="FLAG_CONFLICT",
        target_memory_index=0,
    )
    with pytest.raises(ValueError, match="does not match case id"):
        validate_prediction_against_case(case, bad_id)

    oob_pred = Prediction(
        case_id="c1",
        system_name="sys",
        label="contradiction",
        action="FLAG_CONFLICT",
        target_memory_index=3,
    )
    with pytest.raises(ValueError, match="out of bounds"):
        validate_prediction_against_case(case, oob_pred)


def test_gold_manual_dataset_integrity() -> None:
    gold_path = Path("data/gold_manual.jsonl")
    cases = load_cases(gold_path)
    assert len(cases) == 12
    counts = Counter(c.label for c in cases)
    for label in VALID_LABELS:
        assert counts[label] == 3
    assert all(c.source == "manual" for c in cases)
    assert all(c.verified is True for c in cases)
    assert all(c.gold_action == LABEL_TO_ACTION[c.label] for c in cases)


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    cases = load_cases("data/gold_manual.jsonl")
    out = tmp_path / "roundtrip.jsonl"
    save_cases(cases, out)
    reloaded = load_cases(out)
    assert reloaded == cases
