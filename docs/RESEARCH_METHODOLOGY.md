# Research Methodology

## 1. Research problem

Conversational AI systems can retain information across interactions. When new information arrives, the memory system must decide whether to retain it, replace an older memory, ignore a duplicate, or preserve an apparent conflict.

A memory-write decision that silently overwrites an incompatible fact can destroy useful context. A system that treats every new statement as independent can accumulate redundant or inconsistent memories.

MemVal studies an explicit validation stage for these decisions.

## 2. Research question

Can an explicit LLM-based validator classify new statements against existing memories into duplicate, update, contradiction, and unrelated categories, and how does its behavior compare with a fixed similarity baseline and an existing memory system?

## 3. Scope

The current scope is explicit same-attribute conflicts.

Included:
- Same fact and same value.
- Same attribute with a changed value and temporal grounding.
- Same attribute with incompatible values and no temporal grounding.
- New information concerning a different attribute.

Excluded:
- Implicit conflicts requiring external world knowledge.
- Propagated conflicts across multiple memories.
- General truth verification of user statements.
- Automatic resolution of ambiguous conflicts without clarification.

## 4. Label definitions

| Label | Condition | Action |
|---|---|---|
| `duplicate` | Same fact and same value | `SKIP` |
| `update` | Same attribute, changed value, explicit or clear temporal marker | `REPLACE` |
| `contradiction` | Same attribute, incompatible values, no temporal-change indication | `FLAG_CONFLICT` |
| `unrelated` | Different attribute | `ADD` |

The update-versus-contradiction boundary is temporal grounding. The system must not silently infer that an incompatible value represents a later state.

The complete annotation rules and examples are in `LABELING_GUIDE.md`.

## 5. Systems under comparison

### System A: Mem0 as-is

Mem0 performs its native memory extraction and insertion workflow. The adapter measures its operational behavior rather than pretending that its native operations are equivalent to the four MemVal labels.

Operational outcomes include:
- Newly inserted records.
- Unchanged state.
- Empty extraction.
- Extraction parse failure.
- Final-state mismatch.
- LLM, storage, and execution failures.

The current implementation targets `mem0ai==2.2.1`. Its observed behavior should not be generalized to every Mem0 release.

### System B: fixed similarity baseline

The baseline embeds the incoming statement and existing memories using `all-MiniLM-L6-v2`.

It computes cosine similarities and selects the maximum similarity.

At threshold 0.6:
- Similarity >= 0.6: predict `update`, action `REPLACE`.
- Similarity < 0.6: predict `unrelated`, action `ADD`.
- Empty existing memories: predict `unrelated`, action `ADD`.

This is intentionally a limited baseline. It cannot explicitly distinguish duplicate from update or contradiction.

### System C: explicit LLM validator

The validator receives the incoming statement and existing memories and requests structured JSON containing:
- `label`
- `target_memory_index`
- `reasoning`

The output is parsed and checked against the permitted labels, target index constraints, and label/action consistency rules.

Malformed or invalid output is recorded as a failed prediction. It must not be silently treated as `unrelated`.

## 6. Dataset

The current reference dataset is `data/gold_manual.jsonl`.

- Total cases: 12.
- Duplicate: 3.
- Update: 3.
- Contradiction: 3.
- Unrelated: 3.
- Source metadata: `manual`.
- Dataset records currently carry `verified=true`.

The dataset is small and balanced for an initial prototype. It is not sufficient to establish generalization.

The `verified` metadata flag must not be interpreted as proof of independent annotation review or inter-annotator agreement.

The LLM/mock seed dataset is exploratory and must remain separate from verified evaluation data.

## 7. Evaluation metrics

For Systems B and C:

- Accuracy.
- Macro-F1.
- Four-class confusion matrix.
- False-conflict rate.
- Contradiction precision.
- Contradiction recall.
- Latency.
- Input and output token telemetry.
- Parse fallback count.
- Validation and execution failures.

False-conflict rate:

`False-conflict rate = non-contradiction cases predicted as contradiction / all gold non-contradiction cases`

System B's absent duplicate and contradiction predictions must remain visible. Its metrics should not be interpreted as evidence that it can classify all four categories.

For System A, use operational state and failure metrics rather than forcing its native behavior into the classification metrics.

## 8. Experimental integrity

Each evaluation should preserve:
- Dataset path and SHA-256.
- Dataset verification classification.
- System name.
- LLM provider and model, where applicable.
- Mock versus real execution mode.
- Embedding model and threshold, where applicable.
- Prompt version and hash, where applicable.
- UTC timestamp.
- Prediction and failure records.

Use unique experiment prefixes and retain prior results.

## 9. Current limitations

1. The gold dataset contains only 12 cases.
2. Independent annotation review and inter-annotator agreement have not been established.
3. System C's current reference metrics are from deterministic mock mode.
4. System B has only two possible predicted classes.
5. System A's operational implementation has not yet been validated through a completed live-provider experiment.
6. Latency from mock execution is not representative of real LLM latency or cost.
7. Results from this small dataset should be treated as preliminary.

## 10. Planned experiments

1. Increase the dataset size with independent annotation review.
2. Run System C with a real LLM provider and record model/version details.
3. Run System A operationally with a real configured provider.
4. Perform error analysis for duplicate-versus-contradiction and update-versus-contradiction.
5. Conduct a threshold sensitivity study for System B.
6. Compare repeated real-provider executions and quantify variability.
