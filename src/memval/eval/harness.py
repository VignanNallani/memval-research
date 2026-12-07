"""Evaluation harness for comparing memory-write systems."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Protocol, Sequence

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from memval.llm_client import LLMClient
from memval.schema import VALID_LABELS, Case, Prediction, load_cases
from memval.systems.baseline_fixed_rule import FixedRuleBaseline
from memval.systems.validator_llm import LLMValidator


class MemorySystem(Protocol):
    """Protocol implemented by evaluable memory-write systems."""

    name: str

    def predict(self, case: Case) -> Prediction:
        """Return a Prediction for a single Case."""


def compute_metrics(cases: Sequence[Case], predictions: Sequence[Prediction]) -> dict[str, Any]:
    """Compute accuracy, macro-F1, 4x4 confusion matrix, false-conflict rate, latency, and tokens."""
    if len(cases) != len(predictions):
        raise ValueError(
            f"Mismatched lengths: {len(cases)} cases vs {len(predictions)} predictions"
        )
    if not cases:
        raise ValueError("Cannot compute metrics on an empty dataset")

    y_true = [c.label for c in cases]
    y_pred = [p.label for p in predictions]
    labels = list(VALID_LABELS)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    non_conflict_idx = [i for i, label in enumerate(y_true) if label != "contradiction"]
    false_conflicts = sum(1 for i in non_conflict_idx if y_pred[i] == "contradiction")
    false_conflict_rate = (
        false_conflicts / len(non_conflict_idx) if non_conflict_idx else 0.0
    )

    mean_latency_ms = sum(p.latency_ms for p in predictions) / len(predictions)
    total_input_tokens = sum(p.input_tokens for p in predictions)
    total_output_tokens = sum(p.output_tokens for p in predictions)
    parse_fallback_count = sum(1 for p in predictions if p.parse_fallback_used)

    return {
        "num_cases": len(cases),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "false_conflict_rate": round(false_conflict_rate, 4),
        "false_conflicts": false_conflicts,
        "non_conflict_cases": len(non_conflict_idx),
        "mean_latency_ms": round(mean_latency_ms, 3),
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_tokens": total_input_tokens + total_output_tokens,
        "parse_fallback_count": parse_fallback_count,
        "labels": labels,
        "confusion_matrix": cm,
    }


def evaluate_system(
    system: MemorySystem,
    cases: Sequence[Case],
    dataset_name: str,
    mode_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a system across all cases and return metrics + per-case predictions."""
    predictions = [system.predict(case) for case in cases]
    metrics = compute_metrics(cases, predictions)
    return {
        "dataset": dataset_name,
        "system": system.name,
        "verified_cases": sum(1 for c in cases if c.verified),
        "unverified_cases": sum(1 for c in cases if not c.verified),
        "mock_dataset_cases": sum(1 for c in cases if "[MOCK]" in c.notes),
        "mode_info": mode_info or {},
        "metrics": metrics,
        "predictions": [p.model_dump() for p in predictions],
    }


def format_summary_table(results: Sequence[dict[str, Any]]) -> str:
    """Format a compact pandas table summarizing evaluation runs."""
    rows = []
    for res in results:
        m = res["metrics"]
        rows.append(
            {
                "dataset": res["dataset"],
                "system": res["system"],
                "n": m["num_cases"],
                "acc": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "false_conflict_rate": m["false_conflict_rate"],
                "mean_ms": m["mean_latency_ms"],
                "total_tokens": m["total_tokens"],
            }
        )
    df = pd.DataFrame(rows)
    return df.to_string(index=False)


def run_harness(
    dataset_paths: Sequence[str | Path],
    system_keys: Sequence[str],
    out_dir: str | Path = "results",
    prefix: str = "day1",
    threshold: float = 0.6,
) -> list[dict[str, Any]]:
    """Run requested systems over requested datasets and persist JSON artifacts."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    llm_client = LLMClient()
    systems: list[tuple[MemorySystem, dict[str, Any]]] = []
    for key in system_keys:
        norm = key.strip().upper()
        if norm == "B":
            systems.append(
                (
                    FixedRuleBaseline(threshold=threshold),
                    {"llm_provider": "none", "embedding_model": "all-MiniLM-L6-v2", "threshold": threshold},
                )
            )
        elif norm == "C":
            systems.append(
                (
                    LLMValidator(llm_client=llm_client),
                    {
                        "llm_provider": llm_client.provider,
                        "llm_model": llm_client.model,
                        "is_mock_llm": llm_client.provider == "mock",
                    },
                )
            )
        else:
            raise ValueError(f"Unsupported system key '{key}'. Day 1 supports B and C.")

    all_results: list[dict[str, Any]] = []
    for ds_path in dataset_paths:
        path_obj = Path(ds_path)
        cases = load_cases(path_obj)
        ds_stem = path_obj.stem
        for system, mode_info in systems:
            result = evaluate_system(
                system=system,
                cases=cases,
                dataset_name=ds_stem,
                mode_info=mode_info,
            )
            all_results.append(result)
            file_name = f"{prefix}_{ds_stem}_{system.name}.json"
            (out_path / file_name).write_text(
                json.dumps(result, indent=2),
                encoding="utf-8",
            )

    summary_rows = [
        {
            "dataset": r["dataset"],
            "system": r["system"],
            "mode_info": r["mode_info"],
            "verified_cases": r["verified_cases"],
            "mock_dataset_cases": r["mock_dataset_cases"],
            "metrics": r["metrics"],
        }
        for r in all_results
    ]
    (out_path / f"{prefix}_summary.json").write_text(
        json.dumps(summary_rows, indent=2),
        encoding="utf-8",
    )
    return all_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MemVal evaluation harness.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["data/gold_manual.jsonl", "data/seed.jsonl"],
        help="Dataset JSONL files to evaluate.",
    )
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["B", "C"],
        help="Systems to run (B, C).",
    )
    parser.add_argument("--out-dir", default="results", help="Output directory.")
    parser.add_argument("--prefix", default="day1", help="Result filename prefix.")
    parser.add_argument("--threshold", type=float, default=0.6, help="System B threshold.")
    args = parser.parse_args()

    results = run_harness(
        dataset_paths=args.datasets,
        system_keys=args.systems,
        out_dir=args.out_dir,
        prefix=args.prefix,
        threshold=args.threshold,
    )
    print(format_summary_table(results))


if __name__ == "__main__":
    main()
