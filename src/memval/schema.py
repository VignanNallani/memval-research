"""Pydantic data models and JSONL I/O utilities for MemVal."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Sequence

from pydantic import BaseModel, Field, model_validator

MemoryLabel = Literal["duplicate", "update", "contradiction", "unrelated"]
MemoryAction = Literal["SKIP", "REPLACE", "FLAG_CONFLICT", "ADD"]
CaseSource = Literal["manual", "llm_seed"]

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


class Case(BaseModel):
    """A single labeled memory-write evaluation case."""

    id: str = Field(..., min_length=1)
    existing_memories: list[str] = Field(default_factory=list)
    new_statement: str = Field(..., min_length=1)
    label: MemoryLabel
    gold_action: MemoryAction | None = None
    source: CaseSource
    verified: bool = False
    notes: str = ""
    target_memory_index: int | None = None

    @model_validator(mode="after")
    def _validate_action_and_target(self) -> Case:
        expected_action = LABEL_TO_ACTION[self.label]
        if self.gold_action is None:
            self.gold_action = expected_action
        elif self.gold_action != expected_action:
            raise ValueError(
                f"gold_action '{self.gold_action}' does not match label '{self.label}' "
                f"(expected '{expected_action}')"
            )

        if self.target_memory_index is not None:
            if self.target_memory_index < 0 or self.target_memory_index >= len(self.existing_memories):
                raise ValueError(
                    f"target_memory_index {self.target_memory_index} out of bounds for "
                    f"{len(self.existing_memories)} existing memories"
                )
        return self


class Prediction(BaseModel):
    """Structured prediction returned by a memory-write system."""

    case_id: str
    system_name: str
    label: MemoryLabel
    action: MemoryAction
    target_memory_index: int | None = None
    reasoning: str = ""
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    raw_response: str | None = None
    parse_fallback_used: bool = False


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
