# Experimental Results

## 1. Reference experiment

**Experiment:** `prototype_mock_20261209_v3`

**Date:** 2026-12-09

**Dataset:** `data/gold_manual.jsonl`

**Dataset SHA-256:**

`3779638380960fb9606fa7ab635e17de3b894a34300661f2008495d562c2b592`

Dataset composition:
- 12 total cases.
- 3 duplicate.
- 3 update.
- 3 contradiction.
- 3 unrelated.

All 12 records carry `verified=true` and `source="manual"`. Independent annotation review and inter-annotator agreement have not been established.

## 1.1 Provenance-corrected verification run

**Run:** `provenance_audit_20261209_173852`

**Timestamp:** `2026-12-09T12:09:52 UTC`

Both System B and System C completed all 12 cases with zero validation failures and zero execution failures.

| Metric | System B | System C |
|---|---:|---:|
| Accuracy | 0.3333 | 0.7500 |
| Macro-F1 | 0.2125 | 0.7429 |
| False-conflict rate | 0.0000 | 0.2222 |
| Mean latency (ms) | 4509.950 | 0.264 |

The rerun used the same dataset SHA-256 recorded in Section 1. Its classification metrics and confusion matrices match the v3 reference run.

The corrected metadata records:
- `dataset_verification_status="all_marked_verified_flag"`
- `is_gold_standard=false`
- `all_cases_marked_verified=true`
- 12 marked-verified records and zero unverified records.

**Interpretation:** `Case.verified=true` is a dataset metadata flag, not independent proof of human review. Independent annotation review and inter-annotator agreement remain unestablished. This dataset must not be described as an independently verified gold standard.

The rerun's latency measurements differ from v3. They are separate run observations and do not establish latency repeatability.

The v3 artifacts remain unchanged. The new artifacts are:
- `results/provenance_audit_20261209_173852_gold_manual_system_b_fixed_rule.json`
- `results/provenance_audit_20261209_173852_gold_manual_system_c_validator.json`
- `results/provenance_audit_20261209_173852_summary.json`

## 2. Aggregate results

| Metric | System B | System C |
|---|---:|---:|
| Accuracy | 0.3333 | 0.7500 |
| Macro-F1 | 0.2125 | 0.7429 |
| False-conflict rate | 0.0000 | 0.2222 |
| False conflicts | 0 | 2 |
| Non-conflict cases | 9 | 9 |
| Contradiction precision | 0.0000 | 0.5000 |
| Contradiction recall | 0.0000 | 0.6667 |
| Validation/execution failures | 0 | 0 |

System B uses `all-MiniLM-L6-v2` with threshold 0.6.

System C uses:
- Provider: `mock`
- Model: `mock-deterministic-v1`
- Prompt version: `v1`
- Prompt SHA-256: `55bcb08335b1a575cd6b6c338a964c1c2368f09bc9d469cc0aeb7f6d23e3aca1`

System C's token counts are mock telemetry, not provider billing measurements.

## 3. Confusion matrices

Label order for rows and columns:

`duplicate`, `update`, `contradiction`, `unrelated`

### System B

```text
[
  [0, 3, 0, 0],
  [0, 1, 0, 2],
  [0, 1, 0, 2],
  [0, 0, 0, 3]
]
```

System B predicts only `update` or `unrelated`. It classifies all three duplicate cases as updates and fails to identify any contradiction cases.

### System C

```text
[
  [1, 0, 2, 0],
  [0, 3, 0, 0],
  [1, 0, 2, 0],
  [0, 0, 0, 3]
]
```

System C correctly classifies all update and unrelated cases. It incorrectly classifies two duplicate cases as contradictions and one contradiction case as a duplicate.

## 4. Reproducibility check

The v2 and v3 experiments used the same dataset hash and configuration.

A case-level comparison found:

| Reproducibility check | System B | System C |
|---|---:|---:|
| v2 predictions | 12 | 12 |
| v3 predictions | 12 | 12 |
| Same case IDs | Yes | Yes |
| Decision/content differences | 0 | 0 |
| Cases with different latency | 12 | 12 |

The comparison included case ID, status, label, action, target index, reasoning, token telemetry, raw response, and parse fallback status. Latency was excluded from deterministic content comparison.

This supports repeatability of the current offline implementation under the tested configuration. It does not establish real-provider reproducibility.

## 5. Interpretation

### System B

The fixed threshold baseline is structurally limited. Its two possible outcomes cannot express the full label space. Its 33.33% accuracy and 0.2125 macro-F1 demonstrate the limitations of this particular baseline on this dataset, not the performance of all embedding-based approaches.

### System C

The mock validator achieved 75% accuracy and 0.7429 macro-F1 on the current 12 cases. Because it uses deterministic mock behavior, these metrics are pipeline-level observations only. They must not be presented as real LLM results.

Its two false conflicts are particularly important because false conflict flags can incorrectly preserve incompatible memory entries.

### Latency

In the v3 reference run, System B's mean latency was 2125.848 ms and System C's mock mean latency was 0.274 ms. In the provenance-corrected rerun, the corresponding measurements were 4509.950 ms and 0.264 ms.

These figures are not directly comparable across systems: System C is a local mock implementation, while System B performs embedding inference. The difference between the two System B run measurements also shows that latency is not established as repeatable. System B's mean may be sensitive to model initialization. A dedicated warm-up and repeated latency experiment is still needed.

## 6. Current evidence boundaries

Established:
- Both B and C completed the v3 benchmark and the provenance-corrected rerun.
- The provenance-corrected rerun had no validation or execution failures.
- Case-level predictions were identical across v2 and v3.
- The provenance-corrected rerun reproduced the v3 classification metrics and confusion matrices.
- The corrected run records verification flags without claiming independent gold-standard status.

Not established:
- Real LLM accuracy or latency.
- Real LLM repeatability.
- System A live operational performance.
- Generalization beyond the 12 cases.
- Independent gold annotation reliability.
- Statistical significance of the observed differences.

## 7. Next experiments

1. Run System C with a real configured LLM provider.
2. Run System A with a valid provider and inspect operational outcomes.
3. Increase the independently reviewed gold dataset.
4. Perform error analysis and threshold sensitivity experiments.
5. Repeat real-provider evaluations to measure variability.
