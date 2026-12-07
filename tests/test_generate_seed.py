"""Tests for seed dataset generation in mock mode."""

from collections import Counter
from pathlib import Path

from memval.data.generate_seed import generate_seed_dataset
from memval.llm_client import LLMClient
from memval.schema import VALID_LABELS, load_cases


def test_generate_seed_mock_mode_balanced(tmp_path: Path) -> None:
    out_file = tmp_path / "seed.jsonl"
    client = LLMClient(provider="mock", log_path=tmp_path / "llm.jsonl")
    cases, is_mock = generate_seed_dataset(
        output_path=out_file,
        per_label=5,
        seed=42,
        client=client,
    )
    assert is_mock is True
    assert len(cases) == 20
    loaded = load_cases(out_file)
    assert len(loaded) == 20
    counts = Counter(c.label for c in loaded)
    for label in VALID_LABELS:
        assert counts[label] == 5
    assert all(c.source == "llm_seed" for c in loaded)
    assert all(c.verified is False for c in loaded)
    assert all("[MOCK]" in c.notes for c in loaded)
    assert out_file.with_suffix(".meta.json").exists()
