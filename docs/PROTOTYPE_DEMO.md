# Prototype Demonstration Guide

## 1. Purpose

This guide provides a repeatable offline demonstration of MemVal's dataset validation, Systems B/C classification, evaluation metrics, and result artifacts.

The current reference demonstration uses deterministic mock mode for System C. It does not demonstrate real LLM performance.

## 2. Environment

Activate the project's Python 3.11 virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
python --version
```

Expected Python version in the development environment: `3.11.9`.

Confirm dependencies:

```powershell
python -m pip show mem0ai sentence-transformers
```

## 3. Configure mock mode

The `.env.example` file provides:

```env
LLM_PROVIDER=mock
LLM_MODEL=
LLM_API_KEY=
```

If using a local `.env`, ensure it contains the mock configuration for this offline demonstration.

Do not display or paste API keys during the demonstration.

## 4. Run the tests

```powershell
python -m pytest -v
```

The latest verified full-suite run passed 123 tests. Re-run the command to verify the current working tree before presenting.

## 5. Run the benchmark

Generate a unique output prefix for every run:

```powershell
$prefix = "prototype_mock_$(Get-Date -Format 'yyyyMMdd_HHmmss')"

python -m memval.eval.harness `
    --datasets data/gold_manual.jsonl `
    --systems B C `
    --out-dir results `
    --prefix $prefix `
    --threshold 0.6 `
    --fail-on-incomplete
```

The harness should create one result JSON per system and a summary JSON.

Do not reuse a prefix if the output files already exist.

## 5.1 Verify dataset provenance

The `verified=true` field is a dataset metadata flag. It does not independently establish human review or gold-standard status.

For the provenance-corrected reference run on 2026-12-09, verify:

- `dataset_verification_status`: `all_marked_verified_flag`
- `is_gold_standard`: `false`
- `all_cases_marked_verified`: `true`
- `verified_cases`: 12
- `unverified_cases`: 0

The result metadata must include a note explaining that the verification flag is not independent proof of human review. Do not describe this 12-case dataset as an independently reviewed gold standard.


## 6. Inspect the summary

```powershell
Get-Content ".\results\${prefix}_summary.json"
```

Inspect the per-system predictions:

```powershell
Get-Content ".\results\${prefix}_gold_manual_system_b_fixed_rule.json"
Get-Content ".\results\${prefix}_gold_manual_system_c_validator.json"
```

Actual filenames should be confirmed from the harness output. Do not assume an artifact was created unless it exists.

## 7. Explain the four decisions

Use these examples from the current dataset:

### Duplicate

Existing:
`User lives in Austin, Texas.`

New:
`I live in Austin, TX.`

Expected:
`duplicate` / `SKIP`

### Update

Existing:
`User lives in Boston.`

New:
`I moved to Seattle last month for a new role.`

Expected:
`update` / `REPLACE`

### Contradiction

Use a case from `gold_manual.jsonl` where the same attribute has incompatible claims without temporal grounding.

Expected:
`contradiction` / `FLAG_CONFLICT`

### Unrelated

Use a case from `gold_manual.jsonl` where the new statement introduces a different attribute.

Expected:
`unrelated` / `ADD`

## 8. Explain the benchmark honestly

The current reference metrics are:

- System B accuracy: 33.33%.
- System C mock accuracy: 75.00%.
- System B macro-F1: 0.2125.
- System C mock macro-F1: 0.7429.

System B is a restricted two-outcome similarity baseline. System C is using a deterministic mock provider. These are preliminary offline results on 12 cases.

## 9. System A demonstration status

System A has an operational adapter and a separate evaluator.

Its CLI can be inspected with:

```powershell
python -m memval.eval.mem0_operational --help
```

Do not run a live evaluation unless a valid provider configuration is available and approved. Do not describe System A's live experimental performance as complete.

## 10. Suggested coordinator explanation

"MemVal is a prototype for explicit validation of long-term memory writes. It compares an existing memory framework, a similarity-based baseline, and an explicit validator. We have implemented the evaluation pipeline, schema validation, failure handling, and provenance tracking. Across the tested offline v2 and v3 runs, System B and System C produced identical case-level predictions. A provenance-corrected rerun reproduced the classification metrics. Latency varied between runs and is not yet established as repeatable. The 12-case dataset has verification flags but is not an independently reviewed gold standard. The current System C results use a deterministic mock provider, so the next major step is real-LLM validation and operational evaluation of Mem0."

## 11. Fixed demonstration case IDs

Use these exact records from `data/gold_manual.jsonl`:

| Category | Case ID | Expected action |
|---|---|---|
| Duplicate | gold_dup_01 | SKIP |
| Update | gold_upd_01 | REPLACE |
| Contradiction | gold_con_01 | FLAG_CONFLICT |
| Unrelated | gold_unr_01 | ADD |

These examples illustrate the four decision categories. They do not represent the complete benchmark.
