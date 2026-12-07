"""Pydantic data models and JSONL I/O utilities for MemVal."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Literal, Sequence

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

MemoryLabel = Literal["duplicate", "update", "contradiction", "unrelated"]
MemoryAction = Literal["SKIP", "REPLACE", "FLAG_CONFLICT", "ADD"]
CaseSource = Literal["manual", "llm_seed"]
PredictionStatus = Literal["ok", "validation_failed", "execution_failed"]

VALID_LABELS: tuple[MemoryLabel, ...] = (
    "duplicate",
    "update",
    "contradiction",
    "unrelated",
)

LABEL_TO_ACTION: dict[MemoryLabel, MemoryAction] = {
    "duplicate": "SKIP",
    "update": "REPLACE",
    "contradiction": "FLAG_CONFLICT",
    "unrelated": "ADD",
}


def reject_bool_index(value: Any) -> int | None:
    """Reject boolean or non-integer values for target_memory_index."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("target_memory_index cannot be a boolean")
    if not isinstance(value, int):
        raise ValueError(
            f"target_memory_index must be an integer or null, got {type(value).__name__}"
        )
    return value


StrictOptionalIndex = Annotated[int | None, BeforeValidator(reject_bool_index)]


class Case(BaseModel):
    """A single labeled memory-write evaluation case."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    existing_memories: list[str] = Field(default_factory=list)
    new_statement: str = Field(..., min_length=1)
    label: MemoryLabel
    gold_action: MemoryAction | None = None
    source: CaseSource
    verified: bool = False
    notes: str = ""
    target_memory_index: StrictOptionalIndex = None

    @model_validator(mode="after")
    def _validate_action_and_target(self) -> Case:
        expected_action = LABEL_TO_ACTION[self.label]
        if not self.id.strip():
            raise ValueError("id cannot be empty or whitespace-only")
        if not self.new_statement.strip():
            raise ValueError("new_statement cannot be empty or whitespace-only")
        for idx, mem in enumerate(self.existing_memories):
            if not mem.strip():
                raise ValueError(
                    f"existing_memories[{idx}] cannot be empty or whitespace-only"
                )

        if self.gold_action is None:
            self.gold_action = expected_action
        elif self.gold_action != expected_action:
            raise ValueError(
                f"gold_action '{self.gold_action}' does not match label '{self.label}' "
                f"(expected '{expected_action}')"
            )

        if not self.existing_memories and self.label != "unrelated":
            raise ValueError(
                f"label '{self.label}' is invalid when existing_memories is empty; "
                "only 'unrelated' is valid"
            )

        if self.label == "unrelated":
            if self.target_memory_index is not None:
                raise ValueError("'unrelated' case must have target_memory_index=None")
            return self

        if self.target_memory_index is None:
            raise ValueError(
                f"'{self.label}' case must have a non-null target_memory_index"
            )

        if self.target_memory_index < 0 or self.target_memory_index >= len(self.existing_memories):
            raise ValueError(
                f"target_memory_index {self.target_memory_index} out of bounds for "
                f"{len(self.existing_memories)} existing memories"
            )
        return self


class Prediction(BaseModel):
    """Structured prediction (or explicit validation failure) returned by a memory-write system."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(..., min_length=1)
    system_name: str = Field(..., min_length=1)
    status: PredictionStatus = "ok"
    label: MemoryLabel | None = None
    action: MemoryAction | None = None
    target_memory_index: StrictOptionalIndex = None
    reasoning: str = ""
    error: str | None = None
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    raw_response: str | None = None
    parse_fallback_used: bool = False

    @model_validator(mode="after")
    def _validate_prediction_consistency(self) -> Prediction:
        if self.status != "ok":
            if (
                self.label is not None
                or self.action is not None
                or self.target_memory_index is not None
            ):
                raise ValueError(
                    f"Failed predictions (status='{self.status}') must not set "
                    "label, action, or target_memory_index"
                )
            if not self.error or not self.error.strip():
                raise ValueError("Failed predictions must include a non-empty error description")
            return self

        if self.label is None or self.action is None:
            raise ValueError("Valid predictions (status='ok') must set both label and action")

        expected_action = LABEL_TO_ACTION[self.label]
        if self.action != expected_action:
            raise ValueError(
                f"prediction action '{self.action}' does not match label '{self.label}' "
                f"(expected '{expected_action}')"
            )

        if self.label == "unrelated" and self.target_memory_index is not None:
            raise ValueError("'unrelated' prediction must have target_memory_index=None")

        if self.label != "unrelated" and self.target_memory_index is None:
            raise ValueError(
                f"'{self.label}' prediction must have a non-null target_memory_index"
            )

        if self.target_memory_index is not None and self.target_memory_index < 0:
            raise ValueError(
                f"target_memory_index {self.target_memory_index} must be non-negative"
            )
        return self


def validate_prediction_against_case(case: Case, prediction: Prediction) -> None:
    """Validate prediction ID, label/action consistency, and target index bounds against case."""
    if prediction.case_id != case.id:
        raise ValueError(
            f"Prediction case_id '{prediction.case_id}' does not match case id '{case.id}'"
        )

    if prediction.status != "ok":
        return

    assert prediction.label is not None
    assert prediction.action is not None
    expected_action = LABEL_TO_ACTION[prediction.label]
    if prediction.action != expected_action:
        raise ValueError(
            f"Prediction action '{prediction.action}' does not match label '{prediction.label}'"
        )

    num_memories = len(case.existing_memories)
    if num_memories == 0 and prediction.label != "unrelated":
        raise ValueError(
            f"Prediction label '{prediction.label}' is invalid for case '{case.id}' "
            "with no existing memories"
        )

    if prediction.label == "unrelated":
        if prediction.target_memory_index is not None:
            raise ValueError(
                f"Prediction for case '{case.id}' with label 'unrelated' must have "
                "target_memory_index=None"
            )
        return

    if prediction.target_memory_index is None:
        raise ValueError(
            f"Prediction for case '{case.id}' with label '{prediction.label}' "
            "must have a non-null target_memory_index"
        )
    if prediction.target_memory_index < 0 or prediction.target_memory_index >= num_memories:
        raise ValueError(
            f"Prediction target_memory_index {prediction.target_memory_index} out of bounds for "
            f"case '{case.id}' with {num_memories} existing memories"
        )


def validate_dataset(cases: Sequence[Case]) -> None:
    """Reject empty datasets and duplicate case IDs."""
    if not cases:
        raise ValueError("Dataset cannot be empty")
    seen_ids: set[str] = set()
    duplicates: list[str] = []
    for case in cases:
        if case.id in seen_ids and case.id not in duplicates:
            duplicates.append(case.id)
        seen_ids.add(case.id)
    if duplicates:
        raise ValueError(f"Duplicate case ID(s) found in dataset: {', '.join(duplicates)}")


def load_cases(path: str | Path) -> list[Case]:
    """Load Case records from a JSONL file."""
    file_path = Path(path)
    cases: list[Case] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                data = json.loads(line)
                cases.append(Case.model_validate(data))
            except Exception as exc:
                raise ValueError(f"Invalid case on line {line_num} of {file_path}: {exc}") from exc
    return cases


def save_cases(cases: Sequence[Case], path: str | Path) -> None:
    """Save Case records to a JSONL file."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(case.model_dump_json() + "\n")
