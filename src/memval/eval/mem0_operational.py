"""Operational evaluation runner for System A (Mem0).

Evaluates Mem0's operational insertion/extraction behavior in isolated per-case
stores without forcing Mem0 events into MemVal's four-class classification schema
or computing four-class accuracy / macro-F1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from memval.schema import Case, load_cases, validate_dataset
from memval.systems.mem0_adapter import (
    Mem0CaseOperationalResult,
    Mem0ConfigOptions,
    Mem0Factory,
    Mem0OperationalAdapter,
    disable_mem0_telemetry,
    get_effective_mem0_telemetry_state,
    get_mem0_package_version,
    redact_secrets,
)

_INVALID_PREFIX_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

_FAILURE_STATUSES = frozenset(
    {
        "extraction_parse_failure",
        "final_state_mismatch",
        "llm_api_failure",
        "storage_failure",
        "execution_failure",
    }
)


def generate_mem0_default_prefix() -> str:
    """Generate a collision-resistant UTC experiment prefix for Mem0 operational runs."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    return f"mem0_{ts}_{uuid.uuid4().hex[:6]}"


def _validate_prefix(prefix: str) -> str:
    if not isinstance(prefix, str) or not prefix or not prefix.strip():
        raise ValueError("Experiment prefix must be a non-empty string")
    if prefix != prefix.strip():
        raise ValueError("Experiment prefix must not have leading or trailing whitespace")
    if prefix in {".", ".."} or ".." in prefix:
        raise ValueError(f"Invalid experiment prefix '{prefix}': path traversal is not allowed")
    if _INVALID_PREFIX_CHARS_RE.search(prefix) or Path(prefix).name != prefix:
        raise ValueError(
            f"Invalid experiment prefix '{prefix}': invalid filename component"
        )
    return prefix


def _compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _classify_dataset_verification(cases: Sequence[Case]) -> tuple[str, bool, int, int]:
    """Summarize `Case.verified` metadata flags without claiming human review."""
    verified_count = sum(1 for c in cases if c.verified)
    unverified_count = len(cases) - verified_count
    if verified_count == len(cases):
        return "all_marked_verified_flag", True, verified_count, unverified_count
    if verified_count == 0:
        return "all_unverified_flag", False, verified_count, unverified_count
    return "mixed_verification_flags", False, verified_count, unverified_count


def _write_json_no_overwrite(path: Path, payload: Any) -> None:
    """Stage JSON to a same-directory temp file, fsync, and commit without overwriting."""
    serialized = json.dumps(payload, indent=2)
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing result file '{path}'. Use a unique prefix."
        )

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(serialized)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())

        try:
            os.link(tmp_path, path)
        except FileExistsError:
            raise
        except OSError:
            if sys.platform != "win32":
                raise
            os.rename(tmp_path, path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


def evaluate_mem0_operational(
    adapter: Mem0OperationalAdapter,
    cases: Sequence[Case],
    dataset_name: str,
    dataset_path: str | Path | None = None,
    execution_mode: str | None = None,
) -> dict[str, Any]:
    """Run System A operationally over `cases` and return deterministic JSON-safe results.

    Completeness semantics:
    - `evaluation_complete`: True iff `failure_count == 0` and `cleanup_failure_count == 0`
      (operational execution, final-state reconciliation, and resource cleanup succeeded).
    - `outcome_attribution_complete`: True iff `unattributed_empty_extraction_count == 0`
      (kept distinct from `evaluation_complete` because Mem0 2.2.1 returns `[]` across
      multiple indistinguishable paths without failing execution).
    """
    validate_dataset(cases)

    dataset_sha256: str | None = None
    dataset_path_str: str | None = None
    if dataset_path is not None:
        path_obj = Path(dataset_path)
        if not path_obj.exists() or not path_obj.is_file():
            raise FileNotFoundError(
                f"Supplied dataset_path does not exist or is not a file: '{path_obj}'"
            )
        dataset_path_str = str(path_obj)
        dataset_sha256 = _compute_file_sha256(path_obj)

    actual_mode = adapter.execution_mode_label
    execution_mode_override = execution_mode if execution_mode is not None else None

    disable_mem0_telemetry()
    results: list[Mem0CaseOperationalResult] = [adapter.run_case(case) for case in cases]
    telemetry_state = get_effective_mem0_telemetry_state()

    status_counts = Counter(r.status for r in results)
    failure_count = sum(1 for r in results if r.status in _FAILURE_STATUSES)
    cleanup_failure_count = sum(1 for r in results if not r.cleanup_ok)
    unattributed_empty_extraction_count = sum(
        1
        for r in results
        if r.status == "empty_extraction"
        and r.outcome_ambiguity == "unattributed_empty_extraction"
    )
    reconciled_insertion_count = sum(
        1
        for r in results
        if r.status == "inserted" and r.final_state_reconciled is True
    )
    mean_total_case_latency_ms = round(
        sum(r.total_case_latency_ms for r in results) / len(results), 3
    )
    infer_latencies = [
        r.inference_latency_ms for r in results if r.inference_latency_ms is not None
    ]
    mean_inference_latency_ms = (
        round(sum(infer_latencies) / len(infer_latencies), 3) if infer_latencies else None
    )

    ver_status, all_marked_verified, verified_count, unverified_count = (
        _classify_dataset_verification(cases)
    )
    opts = adapter.config_options
    metadata: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mem0_version": get_mem0_package_version(),
        "embedding_provider": opts.embedding_provider,
        "embedding_model": opts.embedding_model,
        "embedding_dims": opts.embedding_dims,
        "llm_provider": opts.llm_provider,
        "llm_model": opts.llm_model,
        "execution_mode": actual_mode,
        "execution_mode_override": execution_mode_override,
        "uses_custom_factory": adapter.uses_custom_factory,
        "mem0_telemetry_env": telemetry_state["env_var"],
        "mem0_telemetry_effective_enabled": telemetry_state["effective_enabled"],
        "mem0_telemetry_state": telemetry_state,
        "dataset_name": dataset_name,
        "dataset_path": dataset_path_str,
        "dataset_sha256": dataset_sha256,
        "dataset_verification_status": ver_status,
        "all_cases_marked_verified": all_marked_verified,
        "verified_flag_note": (
            "Case.verified=true reflects a dataset metadata flag only and is not "
            "independent proof of human review."
        ),
        "total_cases": len(cases),
        "verified_cases": verified_count,
        "unverified_cases": unverified_count,
    }

    is_complete = failure_count == 0 and cleanup_failure_count == 0
    outcome_attribution_complete = unattributed_empty_extraction_count == 0

    operational_summary: dict[str, Any] = {
        "total_cases": len(results),
        "evaluation_complete": is_complete,
        "outcome_attribution_complete": outcome_attribution_complete,
        "completeness_definitions": {
            "evaluation_complete": (
                "True iff failure_count == 0 and cleanup_failure_count == 0 "
                "(operational execution, reconciliation, and resource cleanup succeeded)."
            ),
            "outcome_attribution_complete": (
                "True iff unattributed_empty_extraction_count == 0 "
                "(no empty_extraction outcomes remain unattributed across Mem0 2.2.1's "
                "ambiguous empty-list paths)."
            ),
        },
        "failure_count": failure_count,
        "cleanup_failure_count": cleanup_failure_count,
        "inserted_count": status_counts["inserted"],
        "reconciled_insertion_count": reconciled_insertion_count,
        "empty_extraction_count": status_counts["empty_extraction"],
        "unattributed_empty_extraction_count": unattributed_empty_extraction_count,
        "extraction_parse_failure_count": status_counts["extraction_parse_failure"],
        "final_state_mismatch_count": status_counts["final_state_mismatch"],
        "llm_api_failure_count": status_counts["llm_api_failure"],
        "storage_failure_count": status_counts["storage_failure"],
        "execution_failure_count": status_counts["execution_failure"],
        "mean_total_case_latency_ms": mean_total_case_latency_ms,
        "mean_inference_latency_ms": mean_inference_latency_ms,
    }

    return {
        "system": adapter.name,
        "dataset": dataset_name,
        "status": "complete" if is_complete else "incomplete",
        "evaluation_complete": is_complete,
        "outcome_attribution_complete": outcome_attribution_complete,
        "metadata": metadata,
        "operational_summary": operational_summary,
        "case_results": [r.model_dump() for r in results],
    }


def run_mem0_operational(
    dataset_paths: Sequence[str | Path],
    out_dir: str | Path = "results",
    prefix: str | None = None,
    config_options: Mem0ConfigOptions | None = None,
    memory_factory: Mem0Factory | None = None,
    execution_mode: str | None = None,
) -> dict[str, Any]:
    """Run System A operational evaluation over datasets and persist a complete manifest safely."""
    if not dataset_paths:
        raise ValueError("dataset_paths cannot be empty")

    resolved_prefix = _validate_prefix(
        prefix if prefix is not None else generate_mem0_default_prefix()
    )
    out_path = Path(out_dir)

    loaded: list[tuple[Path, str, list[Case]]] = []
    for ds_path in dataset_paths:
        path_obj = Path(ds_path)
        if not path_obj.exists() or not path_obj.is_file():
            raise FileNotFoundError(
                f"Supplied dataset_path does not exist or is not a file: '{path_obj}'"
            )
        cases = load_cases(path_obj)
        validate_dataset(cases)
        loaded.append((path_obj, path_obj.stem, cases))

    planned_paths: list[Path] = [
        out_path / f"{resolved_prefix}_{ds_stem}_{Mem0OperationalAdapter.name}.json"
        for _, ds_stem, _ in loaded
    ]
    summary_path = out_path / f"{resolved_prefix}_mem0_summary.json"
    planned_paths.append(summary_path)

    seen_targets: set[Path] = set()
    for target in planned_paths:
        resolved_target = target.resolve()
        if resolved_target in seen_targets:
            raise ValueError(f"Planned output path collision detected: '{target}'")
        seen_targets.add(resolved_target)

    existing = [str(p) for p in planned_paths if p.exists()]
    if existing:
        raise FileExistsError(
            f"Refusing to overwrite existing result file(s): {', '.join(existing)}. "
            "Use a unique prefix."
        )

    adapter = Mem0OperationalAdapter(
        config_options=config_options,
        memory_factory=memory_factory,
    )
    out_path.mkdir(parents=True, exist_ok=True)

    dataset_results: list[dict[str, Any]] = []
    manifest_entries: list[dict[str, Any]] = []
    completed_datasets: list[str] = []
    incomplete_datasets: list[str] = []
    failed_datasets: list[str] = []
    not_started_datasets: list[str] = []
    aborted_exc: Exception | None = None

    for idx, (path_obj, ds_stem, cases) in enumerate(loaded):
        file_path = out_path / f"{resolved_prefix}_{ds_stem}_{adapter.name}.json"
        try:
            result = evaluate_mem0_operational(
                adapter=adapter,
                cases=cases,
                dataset_name=ds_stem,
                dataset_path=path_obj,
                execution_mode=execution_mode,
            )
            _write_json_no_overwrite(file_path, result)
            dataset_results.append(result)
            if result["evaluation_complete"]:
                completed_datasets.append(ds_stem)
            else:
                incomplete_datasets.append(ds_stem)
            manifest_entries.append(
                {
                    "system": result["system"],
                    "dataset": ds_stem,
                    "dataset_path": str(path_obj),
                    "result_file": str(file_path),
                    "status": result["status"],
                    "evaluation_complete": result["evaluation_complete"],
                    "outcome_attribution_complete": result["outcome_attribution_complete"],
                    "metadata": result["metadata"],
                    "operational_summary": result["operational_summary"],
                }
            )
        except Exception as exc:
            aborted_exc = exc
            failed_datasets.append(ds_stem)
            secret = adapter.config_options.llm_api_key
            manifest_entries.append(
                {
                    "system": adapter.name,
                    "dataset": ds_stem,
                    "dataset_path": str(path_obj),
                    "result_file": None,
                    "status": "failed",
                    "evaluation_complete": False,
                    "outcome_attribution_complete": False,
                    "error_type": type(exc).__name__,
                    "error_message": redact_secrets(str(exc), extra_secrets=(secret,)),
                }
            )
            for rem_path, rem_stem, _ in loaded[idx + 1 :]:
                not_started_datasets.append(rem_stem)
                manifest_entries.append(
                    {
                        "system": adapter.name,
                        "dataset": rem_stem,
                        "dataset_path": str(rem_path),
                        "result_file": None,
                        "status": "not_started",
                        "evaluation_complete": False,
                        "outcome_attribution_complete": False,
                    }
                )
            break

    all_complete = (
        aborted_exc is None
        and len(incomplete_datasets) == 0
        and len(failed_datasets) == 0
        and len(completed_datasets) == len(loaded)
    )
    all_outcomes_attributed = (
        aborted_exc is None
        and len(failed_datasets) == 0
        and len(not_started_datasets) == 0
        and all(r["outcome_attribution_complete"] for r in dataset_results)
    )
    if aborted_exc is not None:
        manifest_status = "partial_failure" if completed_datasets or incomplete_datasets else "failed"
    elif incomplete_datasets:
        manifest_status = "incomplete"
    else:
        manifest_status = "complete"

    manifest = {
        "system": adapter.name,
        "prefix": resolved_prefix,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": manifest_status,
        "all_datasets_complete": all_complete,
        "all_outcomes_attributed": all_outcomes_attributed,
        "completed_datasets": completed_datasets,
        "incomplete_datasets": incomplete_datasets,
        "failed_datasets": failed_datasets,
        "not_started_datasets": not_started_datasets,
        "summary_file": str(summary_path),
        "datasets": manifest_entries,
    }
    try:
        _write_json_no_overwrite(summary_path, manifest)
    except Exception as manifest_exc:
        if aborted_exc is not None:
            raise aborted_exc from manifest_exc
        raise

    if aborted_exc is not None:
        raise aborted_exc

    return {
        "manifest": manifest,
        "results": dataset_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run System A (Mem0) operational evaluation.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["data/gold_manual.jsonl"],
        help="Dataset JSONL files to evaluate operationally.",
    )
    parser.add_argument("--out-dir", default="results", help="Output directory.")
    parser.add_argument(
        "--prefix",
        default=None,
        help="Unique output filename prefix (defaults to UTC microsecond timestamp).",
    )
    args = parser.parse_args()

    run_output = run_mem0_operational(
        dataset_paths=args.datasets,
        out_dir=args.out_dir,
        prefix=args.prefix,
    )
    for res in run_output["results"]:
        print(
            f"{res['dataset']} | {res['system']} | status={res['status']} | "
            f"{json.dumps(res['operational_summary'])}"
        )


if __name__ == "__main__":
    main()
