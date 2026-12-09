# MemVal Architecture

## 1. High-level architecture

```text
                  Incoming evaluation case
                            |
                            v
                 Dataset loader and schema
                            |
                            v
                 Existing memories + new fact
                            |
             +--------------+--------------+
             |              |              |
             v              v              v
        System A         System B        System C
         Mem0           Fixed rule      LLM validator
             |              |              |
             v              v              v
       Final memory     Similarity      Structured JSON
          state          decision         decision
             |              |              |
             +--------------+--------------+
                            |
                            v
                 Prediction / outcome checks
                            |
                            v
                Metrics, metadata, artifacts
```

## 2. Core modules

| Module | Responsibility |
|---|---|
| `schema.py` | Case and prediction models, label/action consistency, target index validation, JSONL helpers |
| `llm_client.py` | Provider dispatch, mock mode, response handling, retries, telemetry |
| `systems/baseline_fixed_rule.py` | Embedding-based similarity baseline |
| `systems/validator_llm.py` | Explicit LLM classification and strict response parsing |
| `systems/mem0_adapter.py` | Isolated Mem0 operational execution and final-state reconciliation |
| `eval/harness.py` | Systems B/C evaluation, metrics, integrity validation, provenance, result persistence |
| `eval/mem0_operational.py` | System A operational evaluation and result persistence |

## 3. Data contract

An evaluation case contains:
- Case identifier.
- Existing memory statements.
- New statement.
- Gold label and action.
- Optional target memory index.
- Source and verification metadata.

A successful classification prediction contains:
- Case identifier.
- System name.
- Status.
- Predicted label.
- Action.
- Target memory index.
- Reasoning.
- Latency and token telemetry where available.

Failed predictions must preserve failure status and diagnostic information. They must not be converted into successful `unrelated` predictions.

## 4. System A execution

The operational adapter:
1. Creates an isolated temporary environment for a case.
2. Creates a Mem0 instance using the configured provider and storage settings.
3. Seeds initial memories without inference.
4. Checks that the initial state matches the supplied case.
5. Adds the new statement using Mem0 inference.
6. Retrieves the final state.
7. Reconciles the final state with initial and inserted records.
8. Records operational status, failures, and cleanup diagnostics.
9. Closes resources and removes temporary storage.

The implementation includes handling for empty extraction, extraction parse failure, final-state mismatch, API failures, storage failures, and execution failures.

Mem0's native outcomes are operational observations. They are not automatically equivalent to MemVal's four classification labels.

## 5. System B execution

1. Encode the new statement.
2. Encode existing memories.
3. Compute cosine similarity.
4. Find the highest-scoring memory.
5. Apply the configured threshold.
6. Produce either `update` / `REPLACE` or `unrelated` / `ADD`.

The baseline does not contain explicit duplicate or contradiction classification logic.

## 6. System C execution

1. Construct the validator prompt from the case.
2. Request structured JSON from the configured LLM client.
3. Extract and parse the JSON response.
4. Validate required fields and permitted label.
5. Validate target memory index and label/action semantics.
6. Produce a prediction or explicit validation failure.

Mock mode uses a deterministic local response implementation. Its output is useful for offline integration tests but does not establish real model capability.

## 7. Evaluation and artifact flow

The harness:
- Loads and validates dataset cases.
- Computes a deterministic dataset SHA-256.
- Records dataset verification status and execution mode.
- Executes cases independently.
- Validates prediction alignment and target indices.
- Computes metrics only for complete valid predictions.
- Persists per-system JSON and summary artifacts.
- Protects existing output paths from accidental overwrite.

System A has a separate operational evaluator because its native behavior is not a four-class prediction interface.

## 8. Technology stack

- Python 3.11.
- Pydantic v2.
- sentence-transformers.
- scikit-learn.
- Mem0 (`mem0ai==2.2.1`).
- Qdrant local storage and SQLite history in the operational adapter.
- httpx-based LLM client.
- pytest.

## 9. Security and integrity

- API keys must remain in local environment configuration.
- Secrets should not appear in persisted errors or reports.
- Temporary per-case storage must be isolated.
- Cleanup failures must be recorded.
- Experiment outputs must not overwrite prior results.
- Mock and real execution modes must remain distinguishable.
