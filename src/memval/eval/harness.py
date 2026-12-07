"""Evaluation harness for comparing memory-write systems."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, Sequence

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from memval.llm_client import LLMClient
from memval.schema import (
    VALID_LABELS,
    Case,
    Prediction,
    load_cases,
    validate_prediction_against_case,
)
from memval.systems.baseline_fixed_rule import FixedRuleBaseline
from memval.systems.validator_llm import (
    VALIDATOR_PROMPT_SHA256,
    VALIDATOR_PROMPT_VERSION,
    LLMValidator,
)


class EvaluationIntegrityError(ValueError):
    """Raised when evaluation predictions fail integrity or completeness checks."""

    def __init__(
        self,
        message: str,
        incomplete_result: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.incomplete_result = incomplete_result


class MemorySystem(Protocol):
    """Protocol implemented by evaluable memory-write systems."""

    name: str

    def predict(self, case: Case) -> Prediction:
        """Return a Prediction for a single Case."""


def compute_file_sha256(path: str | Path) -> str:
    """Compute deterministic SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def classify_dataset_verification(cases: Sequence[Case]) -> tuple[str, bool, int, int]:
    """Classify dataset verification status without blending verified and exploratory claims."""
    verified_count = sum(1 for c in cases if c.verified)
    unverified_count = len(cases) - verified_count
    if verified_count == len(cases):
        return "verified_gold", True, verified_count, unverified_count
    if verified_count == 0:
        return "unverified_exploratory", False, verified_count, unverified_count
    return "mixed_exploratory", False, verified_count, unverified_count


def validate_predictions(cases: Sequence[Case], predictions: Sequence[Prediction]) -> None:
    """Verify prediction count, ID alignment, label/action consistency, and target bounds."""
    if len(cases) != len(predictions):
        raise EvaluationIntegrityError(
            f"Mismatched lengths: {len(cases)} cases vs {len(predictions)} predictions"
        )
    if not cases:
        raise EvaluationIntegrityError("Cannot evaluate an empty dataset")

    for case, pred in zip(cases, predictions):
        try:
            validate_prediction_against_case(case, pred)
        except ValueError as exc:
            raise EvaluationIntegrityError(str(exc)) from exc


def compute_metrics(cases: Sequence[Case], predictions: Sequence[Prediction]) -> dict[str, Any]:
    """Compute accuracy, 4-class macro-F1, 4x4 confusion matrix, false-conflict rate,
    contradiction precision/recall, latency, and token totals.

    False-conflict rate definition:
        False-conflict rate = non-contradiction cases predicted as contradiction
                              / all non-contradiction cases.
        (Returns 0.0 when there are no non-contradiction gold cases.)
    """
    validate_predictions(cases, predictions)

    failed = [p for p in predictions if p.status != "ok" or p.label is None or p.action is None]
    if failed:
        failed_ids = ", ".join(p.case_id for p in failed)
        raise EvaluationIntegrityError(
            f"Cannot compute complete metrics: {len(failed)} prediction(s) failed "
            f"({failed_ids})"
        )

    y_true = [c.label for c in cases]
    y_pred = [p.label for p in predictions if p.label is not None]
    labels = list(VALID_LABELS)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    # False-conflict rate = non-contradiction cases predicted as contradiction / all non-contradiction cases
    non_conflict_idx = [i for i, label in enumerate(y_true) if label != "contradiction"]
    false_conflicts = sum(1 for i in non_conflict_idx if y_pred[i] == "contradiction")
    false_conflict_rate = (
        false_conflicts / len(non_conflict_idx) if non_conflict_idx else 0.0
    )

    tp_con = sum(
        1 for yt, yp in zip(y_true, y_pred) if yt == "contradiction" and yp == "contradiction"
    )
    fn_con = sum(
        1 for yt, yp in zip(y_true, y_pred) if yt == "contradiction" and yp != "contradiction"
    )
    contradiction_precision = (
        tp_con / (tp_con + false_conflicts) if (tp_con + false_conflicts) > 0 else 0.0
    )
    contradiction_recall = tp_con / (tp_con + fn_con) if (tp_con + fn_con) > 0 else 0.0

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
        "contradiction_precision": round(contradiction_precision, 4),
        "contradiction_recall": round(contradiction_recall, 4),
        "mean_latency_ms": round(mean_latency_ms, 3),
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_tokens": total_input_tokens + total_output_tokens,
        "parse_fallback_count": parse_fallback_count,
        "labels": labels,
        "confusion_matrix": cm,
    }


def _build_metadata(
    system: MemorySystem,
    cases: Sequence[Case],
    dataset_name: str,
    dataset_path: str | Path | None,
    mode_info: dict[str, Any] | None,
    status: str,
    validation_failure_count: int,
    execution_failure_count: int,
) -> dict[str, Any]:
    """Assemble reproducible experiment metadata without inventing unavailable fields."""
    info = dict(mode_info or {})
    ver_status, is_gold, verified_count, unverified_count = classify_dataset_verification(cases)
    mock_dataset_cases = sum(1 for c in cases if "[MOCK]" in c.notes)

    llm_client = getattr(system, "llm_client", None)
    llm_provider = info.get(
        "llm_provider",
        getattr(llm_client, "provider", None) if llm_client is not None else None,
    )
    llm_model = info.get(
        "llm_model",
        getattr(llm_client, "model", None) if llm_client is not None else None,
    )
    if "is_mock_llm" in info:
        is_mock_llm = info["is_mock_llm"]
    elif llm_provider is not None:
        is_mock_llm = str(llm_provider).lower() == "mock"
    else:
        is_mock_llm = None

    embedding_model = info.get("embedding_model", getattr(system, "model_name", None))
    threshold = info.get("threshold", getattr(system, "threshold", None))
    prompt_version = info.get("prompt_version", getattr(system, "prompt_version", None))
    prompt_sha256 = info.get("prompt_sha256", getattr(system, "prompt_sha256", None))

    dataset_sha256: str | None = None
    dataset_path_str: str | None = None
    if dataset_path is not None:
        path_obj = Path(dataset_path)
        dataset_path_str = str(path_obj)
        if path_obj.is_file():
            dataset_sha256 = compute_file_sha256(path_obj)

    total_failures = validation_failure_count + execution_failure_count
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": dataset_name,
        "dataset_path": dataset_path_str,
        "dataset_sha256": dataset_sha256,
        "dataset_verification_status": ver_status,
        "is_gold_standard": is_gold,
        "total_cases": len(cases),
        "verified_cases": verified_count,
        "unverified_cases": unverified_count,
        "mock_dataset_cases": mock_dataset_cases,
        "system_name": getattr(system, "name", type(system).__name__),
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "is_mock_llm": is_mock_llm,
        "embedding_model": embedding_model,
        "threshold": threshold,
        "prompt_version": prompt_version,
        "prompt_sha256": prompt_sha256,
        "status": status,
        "evaluation_complete": status == "complete",
        "validation_failure_count": validation_failure_count,
        "execution_failure_count": execution_failure_count,
        "failure_count": total_failures,
    }


def evaluate_system(
    system: MemorySystem,
    cases: Sequence[Case],
    dataset_name: str,
    mode_info: dict[str, Any] | None = None,
    fail_on_incomplete: bool = False,
    dataset_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run a system across all cases independently, preserve failures, and compute metrics."""
    if not cases:
        raise EvaluationIntegrityError("Cannot evaluate an empty dataset")

    system_name = getattr(system, "name", type(system).__name__)
    predictions: list[Prediction] = []
    for case in cases:
        start = time.perf_counter()
        try:
            pred = system.predict(case)
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
            pred = Prediction(
                case_id=case.id,
                system_name=system_name,
                status="execution_failed",
                label=None,
                action=None,
                target_memory_index=None,
                reasoning="",
                error=f"{type(exc).__name__}: {exc}",
                latency_ms=elapsed_ms,
                input_tokens=0,
                output_tokens=0,
                raw_response=None,
                parse_fallback_used=False,
            )
        predictions.append(pred)

    validate_predictions(cases, predictions)

    failures = [p for p in predictions if p.status != "ok" or p.label is None or p.action is None]
    validation_failure_count = sum(1 for p in failures if p.status == "validation_failed")
    execution_failure_count = sum(1 for p in failures if p.status == "execution_failed")
    other_failure_count = len(failures) - validation_failure_count - execution_failure_count

    status = "incomplete" if failures else "complete"
    metadata = _build_metadata(
        system=system,
        cases=cases,
        dataset_name=dataset_name,
        dataset_path=dataset_path,
        mode_info=mode_info,
        status=status,
        validation_failure_count=validation_failure_count + other_failure_count,
        execution_failure_count=execution_failure_count,
    )

    if failures:
        failure_records = [
            {
                "case_id": p.case_id,
                "status": p.status,
                "error": p.error,
                "raw_response": p.raw_response,
            }
            for p in failures
        ]
        result = {
            "dataset": dataset_name,
            "system": system_name,
            "status": "incomplete",
            "evaluation_complete": False,
            "dataset_verification_status": metadata["dataset_verification_status"],
            "is_gold_standard": metadata["is_gold_standard"],
            "total_cases": len(cases),
            "valid_cases": len(cases) - len(failures),
            "validation_failure_count": validation_failure_count + other_failure_count,
            "execution_failure_count": execution_failure_count,
            "failure_count": len(failures),
            "failures": failure_records,
            "validation_failures": failure_records,
            "verified_cases": metadata["verified_cases"],
            "unverified_cases": metadata["unverified_cases"],
            "mock_dataset_cases": metadata["mock_dataset_cases"],
            "mode_info": mode_info or {},
            "metadata": metadata,
            "metrics": None,
            "predictions": [p.model_dump() for p in predictions],
        }
        if fail_on_incomplete:
            raise EvaluationIntegrityError(
                f"Evaluation incomplete for '{system_name}' on '{dataset_name}': "
                f"{len(failures)} failure(s)",
                incomplete_result=result,
            )
        return result

    metrics = compute_metrics(cases, predictions)
    return {
        "dataset": dataset_name,
        "system": system_name,
        "status": "complete",
        "evaluation_complete": True,
        "dataset_verification_status": metadata["dataset_verification_status"],
        "is_gold_standard": metadata["is_gold_standard"],
        "total_cases": len(cases),
        "valid_cases": len(cases),
        "validation_failure_count": 0,
        "execution_failure_count": 0,
        "failure_count": 0,
        "failures": [],
        "validation_failures": [],
        "verified_cases": metadata["verified_cases"],
        "unverified_cases": metadata["unverified_cases"],
        "mock_dataset_cases": metadata["mock_dataset_cases"],
        "mode_info": mode_info or {},
        "metadata": metadata,
        "metrics": metrics,
        "predictions": [p.model_dump() for p in predictions],
    }


def format_summary_table(results: Sequence[dict[str, Any]]) -> str:
    """Format a compact pandas table summarizing evaluation runs."""
    rows = []
    for res in results:
        m = res.get("metrics")
        ver_status = res.get(
            "dataset_verification_status",
            res.get("metadata", {}).get("dataset_verification_status", "unknown"),
        )
        if m is None:
            preds = res.get("predictions", [])
            mean_ms = (
                round(sum(p["latency_ms"] for p in preds) / len(preds), 3)
                if preds
                else 0.0
            )
            total_tokens = sum(p["input_tokens"] + p["output_tokens"] for p in preds)
            rows.append(
                {
                    "dataset": res["dataset"],
                    "split": ver_status,
                    "system": res["system"],
                    "status": res.get("status", "incomplete"),
                    "n": res.get("total_cases", len(preds)),
                    "failures": res.get("failure_count", res.get("validation_failure_count", 0)),
                    "acc": None,
                    "macro_f1": None,
                    "false_conflict_rate": None,
                    "mean_ms": mean_ms,
                    "total_tokens": total_tokens,
                }
            )
        else:
            rows.append(
                {
                    "dataset": res["dataset"],
                    "split": ver_status,
                    "system": res["system"],
                    "status": res.get("status", "complete"),
                    "n": m["num_cases"],
                    "failures": res.get("failure_count", res.get("validation_failure_count", 0)),
                    "acc": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                    "false_conflict_rate": m["false_conflict_rate"],
                    "mean_ms": m["mean_latency_ms"],
                    "total_tokens": m["total_tokens"],
                }
            )
    df = pd.DataFrame(rows)
    return df.to_string(index=False)


def _write_json_no_overwrite(path: Path, payload: Any) -> None:
    """Write JSON atomically using exclusive creation to prevent silent overwrites."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing result file '{path}'. Use a unique prefix."
        )
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def run_harness(
    dataset_paths: Sequence[str | Path],
    system_keys: Sequence[str],
    out_dir: str | Path = "results",
    prefix: str | None = None,
    threshold: float = 0.6,
    fail_on_incomplete: bool = False,
) -> list[dict[str, Any]]:
    """Run requested systems over requested datasets and persist JSON artifacts without overwriting."""
    resolved_prefix = (
        prefix
        if prefix is not None
        else f"exp_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    )
    if not resolved_prefix.strip():
        raise ValueError("Experiment prefix must be non-empty")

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
                    {
                        "llm_provider": None,
                        "llm_model": None,
                        "is_mock_llm": None,
                        "embedding_model": "all-MiniLM-L6-v2",
                        "threshold": threshold,
                        "prompt_version": None,
                        "prompt_sha256": None,
                    },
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
                        "embedding_model": None,
                        "threshold": None,
                        "prompt_version": VALIDATOR_PROMPT_VERSION,
                        "prompt_sha256": VALIDATOR_PROMPT_SHA256,
                    },
                )
            )
        else:
            raise ValueError(f"Unsupported system key '{key}'. Supported keys: B, C.")

    # Pre-check all output paths before executing any system calls
    summary_path = out_path / f"{resolved_prefix}_summary.json"
    planned_paths = [
        out_path / f"{resolved_prefix}_{Path(ds_path).stem}_{system.name}.json"
        for ds_path in dataset_paths
        for system, _ in systems
    ]
    planned_paths.append(summary_path)
    existing = [str(p) for p in planned_paths if p.exists()]
    if existing:
        raise FileExistsError(
            f"Refusing to overwrite existing result file(s): {', '.join(existing)}. "
            "Specify a unique experiment prefix."
        )

    all_results: list[dict[str, Any]] = []
    pending_integrity_error: EvaluationIntegrityError | None = None

    for ds_path in dataset_paths:
        path_obj = Path(ds_path)
        cases = load_cases(path_obj)
        ds_stem = path_obj.stem
        for system, mode_info in systems:
            file_path = out_path / f"{resolved_prefix}_{ds_stem}_{system.name}.json"
            try:
                result = evaluate_system(
                    system=system,
                    cases=cases,
                    dataset_name=ds_stem,
                    mode_info=mode_info,
                    fail_on_incomplete=fail_on_incomplete,
                    dataset_path=path_obj,
                )
            except EvaluationIntegrityError as exc:
                if exc.incomplete_result is not None:
                    _write_json_no_overwrite(file_path, exc.incomplete_result)
                    all_results.append(exc.incomplete_result)
                pending_integrity_error = exc
                continue

            all_results.append(result)
            _write_json_no_overwrite(file_path, result)

    summary_rows = [
        {
            "dataset": r["dataset"],
            "system": r["system"],
            "status": r["status"],
            "evaluation_complete": r["evaluation_complete"],
            "dataset_verification_status": r["dataset_verification_status"],
            "is_gold_standard": r["is_gold_standard"],
            "validation_failure_count": r["validation_failure_count"],
            "execution_failure_count": r["execution_failure_count"],
            "failure_count": r["failure_count"],
            "metadata": r["metadata"],
            "mode_info": r["mode_info"],
            "verified_cases": r["verified_cases"],
            "unverified_cases": r["unverified_cases"],
            "mock_dataset_cases": r["mock_dataset_cases"],
            "metrics": r["metrics"],
        }
        for r in all_results
    ]
    _write_json_no_overwrite(summary_path, summary_rows)

    if pending_integrity_error is not None:
        raise pending_integrity_error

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
    parser.add_argument(
        "--prefix",
        default=None,
        help="Unique result filename prefix (defaults to UTC timestamp exp_YYYYMMDDTHHMMSSZ).",
    )
    parser.add_argument("--threshold", type=float, default=0.6, help="System B threshold.")
    parser.add_argument(
        "--fail-on-incomplete",
        action="store_true",
        help="Raise an error if any prediction fails validation or execution.",
    )
    args = parser.parse_args()

    results = run_harness(
        dataset_paths=args.datasets,
        system_keys=args.systems,
        out_dir=args.out_dir,
        prefix=args.prefix,
        threshold=args.threshold,
        fail_on_incomplete=args.fail_on_incomplete,
    )
    print(format_summary_table(results))


if __name__ == "__main__":
    main()
