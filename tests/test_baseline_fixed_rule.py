"""Tests for System B (fixed similarity-rule baseline)."""

from typing import Sequence

import numpy as np

from memval.schema import Case
from memval.systems.baseline_fixed_rule import FixedRuleBaseline


class KeywordMockEmbedder:
    """Deterministic bag-of-dimensions embedder for fast unit testing."""

    VOCAB = ("user", "lives", "city", "seattle", "boston", "guitar", "plays", "allergic", "peanuts")

    def encode(self, sentences: Sequence[str]) -> np.ndarray:
        rows = []
        for text in sentences:
            lower = text.lower()
            vec = np.array([1.0 if term in lower else 0.0 for term in self.VOCAB], dtype=np.float32)
            rows.append(vec)
        return np.vstack(rows)


def test_baseline_above_threshold_predicts_update_replace() -> None:
    baseline = FixedRuleBaseline(threshold=0.6, embedder=KeywordMockEmbedder())
    case = Case(
        id="b1",
        existing_memories=["User plays guitar.", "User lives in Boston city."],
        new_statement="User lives in Seattle city.",
        label="contradiction",
        source="manual",
        verified=True,
        target_memory_index=1,
    )
    pred = baseline.predict(case)
    assert pred.label == "update"
    assert pred.action == "REPLACE"
    assert pred.target_memory_index == 1
    assert pred.input_tokens == 0
    assert pred.output_tokens == 0


def test_baseline_below_threshold_predicts_unrelated_add() -> None:
    baseline = FixedRuleBaseline(threshold=0.6, embedder=KeywordMockEmbedder())
    case = Case(
        id="b2",
        existing_memories=["User lives in Boston."],
        new_statement="User plays guitar.",
        label="unrelated",
        source="manual",
        verified=True,
    )
    pred = baseline.predict(case)
    assert pred.label == "unrelated"
    assert pred.action == "ADD"
    assert pred.target_memory_index is None


def test_baseline_empty_memories_predicts_unrelated_add() -> None:
    baseline = FixedRuleBaseline(threshold=0.6, embedder=KeywordMockEmbedder())
    case = Case(
        id="b3",
        existing_memories=[],
        new_statement="User is allergic to peanuts.",
        label="unrelated",
        source="manual",
        verified=True,
    )
    pred = baseline.predict(case)
    assert pred.label == "unrelated"
    assert pred.action == "ADD"
    assert pred.target_memory_index is None
