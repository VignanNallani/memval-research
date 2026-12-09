# Day 1 Progress Report

## What Was Built

1. **Repository & Environment**:
   - Python 3.11.9 `.venv` with `pydantic`, `pytest`, `pandas`, `scikit-learn`, `sentence-transformers`, `mem0ai`, `python-dotenv`, and `httpx` (`requirements.txt`, `pyproject.toml`, `.env.example`, `README.md`, `DECISIONS.md`).
2. **Annotation Specification**:
   - [LABELING_GUIDE.md](LABELING_GUIDE.md) containing verbatim label definitions (`duplicate` -> `SKIP`, `update` -> `REPLACE`, `contradiction` -> `FLAG_CONFLICT`, `unrelated` -> `ADD`), explicit scope boundaries, the update-vs-contradiction boundary rule, and 3 worked examples per label.
3. **Data Schema & Gold Cases**:
   - [src/memval/schema.py](src/memval/schema.py): Pydantic v2 `Case` and `Prediction` models with label-action consistency validation, target index bounds checks, and JSONL I/O helpers.
   - [data/gold_manual.jsonl](data/gold_manual.jsonl): 12 hand-written, human-verified (`verified=true`, `source="manual"`) cases balanced across all 4 labels (3 per label).
4. **Provider-Agnostic LLM Client**:
   - [src/memval/llm_client.py](src/memval/llm_client.py): Supports `mock`, `openai`, `openrouter`, and `gemini`, with retries, JSONL per-call telemetry logging (`latency_ms`, `input_tokens`, `output_tokens`), and deterministic `temperature=0.0` defaults.
5. **Memory-Write Systems**:
   - **System A** ([src/memval/systems/mem0_adapter.py](src/memval/systems/mem0_adapter.py)): Documented stub with `ADD`/`UPDATE`/`DELETE`/`NONE` -> MemVal label mapping and Day 2 integration TODOs.
   - **System B** ([src/memval/systems/baseline_fixed_rule.py](src/memval/systems/baseline_fixed_rule.py)): Real `sentence-transformers/all-MiniLM-L6-v2` cosine-similarity threshold (`0.6`) baseline (no LLM).
   - **System C** ([src/memval/systems/validator_llm.py](src/memval/systems/validator_llm.py)): Explicit LLM validator enforcing strict JSON `{label, target_memory_index, reasoning}` output with fence/substring fallback parsing and bounds validation.
6. **Seed Dataset Generator**:
   - [src/memval/data/generate_seed.py](src/memval/data/generate_seed.py): Generated [data/seed.jsonl](data/seed.jsonl) (60 cases, 15 per label, `source="llm_seed"`, `verified=false`, fixed seed `42`). **Generated in `MOCK` mode** (no API key configured); all records carry `[MOCK]` in `notes` and companion metadata in [data/seed.meta.json](data/seed.meta.json).
7. **Evaluation Harness**:
   - [src/memval/eval/harness.py](src/memval/eval/harness.py): Computes accuracy, macro-F1, 4x4 confusion matrix, false-conflict rate, mean latency, token totals, and parse-fallback count, saving outputs to `results/day1_*.json`.

## What Was Run & Observed Results

- **Test suite**: `pytest -v` passed **19/19** unit tests (covering schema, LLM client mock/retries, System B rules, System C strict/fallback JSON parsing, seed generation, and harness metrics).
- **Evaluation harness**: `python -m memval.eval.harness --datasets data/gold_manual.jsonl data/seed.jsonl --systems B C --out-dir results --prefix day1`
  - **System B** ran with real `all-MiniLM-L6-v2` embeddings (`threshold=0.6`, no LLM).
  - **System C** ran in **`MOCK` mode** (`LLM_PROVIDER=mock`, `mock-deterministic-v1`). System C's accuracy, macro-F1, latency, and token figures below reflect offline mock behavior, **not** real LLM performance.
  - **Seed dataset** (`seed`) is **`MOCK`** synthetic data (`verified=false`), **not** real LLM-generated or human-verified ground truth.

| Dataset | System | Mode | N | Accuracy | Macro-F1 | False-Conflict Rate | Mean Latency (ms) | Total Tokens |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gold_manual` (verified) | `system_b_fixed_rule` | real embeddings (`all-MiniLM-L6-v2`), no LLM | 12 | 0.2500 | 0.1250 | 0.0000 | 3266.466 | 0 |
| `gold_manual` (verified) | `system_c_validator` | **MOCK LLM** (`mock-deterministic-v1`) | 12 | 0.8333 | 0.8125 | 0.2222 | 0.320 | 2782 |
| `seed` (**MOCK**, unverified) | `system_b_fixed_rule` | real embeddings (`all-MiniLM-L6-v2`), no LLM | 60 | 0.3833 | 0.2515 | 0.0000 | 61.851 | 0 |
| `seed` (**MOCK**, unverified) | `system_c_validator` | **MOCK LLM** (`mock-deterministic-v1`) | 60 | 0.8000 | 0.7715 | 0.2444 | 0.316 | 14002 |

## Known Issues & Observations

1. **System B cold-start latency**: `SentenceTransformerEmbedder` lazy-loads `all-MiniLM-L6-v2` inside the first `predict()` call, inflating `gold_manual` mean latency (`3266.466 ms`) compared to warm inference on `seed` (`61.851 ms`).
2. **System B structural blind spots**: By design, System B only predicts `update` (`REPLACE`) or `unrelated` (`ADD`). On `gold_manual`, it mapped all 3 `duplicate` cases to `update` and missed all 3 `update` and 3 `contradiction` cases below the `0.6` cosine threshold.
3. **Mock-mode placeholders**: Both `data/seed.jsonl` and System C's Day 1 metrics were produced under `LLM_PROVIDER=mock` because no API key is configured in `.env`.
4. **System A unimplemented**: `Mem0Adapter` is currently a stub raising `NotImplementedError`.

## Next 3 Steps

1. **Configure a real base LLM** in `.env` (`LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY`), regenerate `data/seed.jsonl` from the real LLM, and manually audit/verify a larger gold split (`verified=true`) using `LABELING_GUIDE.md`.
2. **Implement System A (`Mem0Adapter`)** using `mem0.Memory.from_config(...)` with the same base LLM and evaluate Systems A, B, and C side-by-side on the verified gold dataset (separating model warm-up from per-case latency timing in System B).
3. **Run error & threshold analysis**: Sweep System B's cosine threshold (e.g., `0.4`–`0.8`) and inspect System C's confusion matrix on `update` vs. `contradiction` and `duplicate` vs. `contradiction` to refine the validator prompt.

---

## Validation & Evaluation Integrity Update

### Changes Made & Rationale
1. **Strict System C output validation** ([src/memval/systems/validator_llm.py](src/memval/systems/validator_llm.py)):
   - Enforced `ValidatorOutput` with `extra="forbid"` and required fields (`label`, `target_memory_index`, `reasoning`), rejecting booleans, non-integers, missing/extra keys, and invalid labels.
   - Enforced label-target semantics: `duplicate`/`update`/`contradiction` require a non-null `target_memory_index` within `[0, len(existing_memories))`; `unrelated` requires `target_memory_index=null`; empty `existing_memories` only permits `unrelated`.
   - Removed silent index-to-null repair and silent `unrelated`/`ADD` fallback. `parse_validator_response` raises `ValidatorResponseError`, and `LLMValidator.predict` records `status="validation_failed"` with `label=None`, `action=None`, `error`, and `raw_response`.
2. **Schema validation** ([src/memval/schema.py](src/memval/schema.py)):
   - Added `reject_bool_index` (`BeforeValidator`) to reject boolean and non-integer target indices on `Case` and `Prediction` in Pydantic v2.
   - Added `PredictionStatus` (`"ok" | "validation_failed"`) and model validation enforcing `label`/`action`/`target_memory_index` consistency and explicit failure invariants, plus `validate_prediction_against_case`.
   - Enforced empty-memory (`unrelated`-only) and `unrelated` (`target_memory_index=None`) constraints on `Case`.
3. **Evaluation harness integrity** ([src/memval/eval/harness.py](src/memval/eval/harness.py)):
   - Added `validate_predictions` and `EvaluationIntegrityError` verifying prediction count, `case_id` alignment, label/action consistency, and target index bounds.
   - Prevented failed predictions from being omitted or scored as `unrelated`: `compute_metrics` raises `EvaluationIntegrityError` on failed predictions, and `evaluate_system` preserves all failure details while marking the run `status="incomplete"` (`evaluation_complete=False`, `metrics=None`) or raising when `fail_on_incomplete=True`.
   - Documented the false-conflict rate formula (`non-contradiction cases predicted as contradiction / all non-contradiction cases`).
4. **Preserved artifacts**: `data/gold_manual.jsonl`, historical `results/day1_*.json`, System B (`baseline_fixed_rule.py`), and System A (`mem0_adapter.py` stub) remain unmodified.

### Updated Verification
- `.\.venv\Scripts\pytest.exe -v`: **52 passed** (33 new/expanded regression checks across `tests/test_schema.py`, `tests/test_validator_llm.py`, and `tests/test_harness.py`).

---

## Harness Hardening & Experiment Integrity Update

### Changes Made & Rationale
1. **Per-case failure isolation** ([src/memval/eval/harness.py](src/memval/eval/harness.py), [src/memval/schema.py](src/memval/schema.py)):
   - Added `execution_failed` to `PredictionStatus` alongside `validation_failed`.
   - `evaluate_system()` executes every case independently in a loop; any raised exception is recorded as `status="execution_failed"` with `label=None`, `action=None`, and `error="{Type}: {msg}"` while preserving all successful predictions.
   - Incomplete runs omit classification metrics (`metrics=None`, `status="incomplete"`, `evaluation_complete=False`); when `fail_on_incomplete=True`, `run_harness()` persists the incomplete artifact/summary before raising `EvaluationIntegrityError`.
2. **Overwrite protection** ([src/memval/eval/harness.py](src/memval/eval/harness.py)):
   - `run_harness()` defaults `prefix` to a UTC timestamp (`exp_YYYYMMDDTHHMMSSZ`), pre-checks all per-system and `*_summary.json` output paths, and writes with exclusive creation (`"x"`), raising `FileExistsError` rather than overwriting historical Day 1 or prior experiment files.
3. **Structured metadata & split separation** ([src/memval/eval/harness.py](src/memval/eval/harness.py), [src/memval/systems/validator_llm.py](src/memval/systems/validator_llm.py)):
   - Added `VALIDATOR_PROMPT_VERSION` and `VALIDATOR_PROMPT_SHA256` on `LLMValidator`.
   - Recorded `metadata` per evaluation run: `timestamp_utc`, `dataset_name`, `dataset_path`, deterministic `dataset_sha256`, `dataset_verification_status` (`all_marked_verified_flag` | `all_unverified_flag` | `mixed_verification_flags`), `is_gold_standard` (false unless independent gold-standard review is established), `all_cases_marked_verified` (metadata flags only), `verified_flag_note`, and case counts, `system_name`, `llm_provider`, `llm_model`, `is_mock_llm`, `embedding_model`, `threshold`, `prompt_version`, `prompt_sha256`, `status`, and failure counts (using `null` when unavailable).
4. **Metrics consistency** ([src/memval/eval/harness.py](src/memval/eval/harness.py)):
   - Added zero-division-safe `contradiction_precision` and `contradiction_recall` to `compute_metrics()` while preserving `accuracy`, 4-class `macro_f1`, 4x4 `confusion_matrix`, and `false_conflict_rate`.
5. **Preserved artifacts**: `data/gold_manual.jsonl`, `data/seed.jsonl`, historical `results/day1_*.json`, System B (`baseline_fixed_rule.py`), and System A (`mem0_adapter.py` stub) remain unmodified.

### Updated Verification
- `.\.venv\Scripts\pytest.exe -v`: **69 passed** (covering `Case`/`Prediction` invariants, System B, System C strict validation, and harness failure isolation, overwrite protection, deterministic SHA-256 hashing, dataset split classification, and metrics).
