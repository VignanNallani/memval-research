"""Tests for Case schema and manual gold dataset."""

from collections import Counter
from pathlib import Path

import pytest

from memval.schema import LABEL_TO_ACTION, VALID_LABELS, Case, load_cases, save_cases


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
