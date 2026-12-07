"""System C: Explicit LLM-based validator with strict JSON parsing and fallback."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from memval.llm_client import LLMClient
from memval.schema import LABEL_TO_ACTION, VALID_LABELS, Case, MemoryLabel, Prediction

VALIDATOR_SYSTEM_PROMPT = """You are an explicit memory-write validator for a conversational agent.
Your task is to compare a new user statement against existing stored memories and decide whether the new statement is a duplicate, a temporally grounded update, an explicit contradiction, or unrelated.

Scope: Explicit same-attribute conflicts only. Implicit or propagated world-knowledge conflicts are out of scope.

Label definitions:
- "duplicate": same fact and same value restated -> action SKIP
- "update": same attribute, value changed over time, with an explicit or clear temporal-change marker (e.g., moved, now, switched, started, no longer, recently, used to) -> action REPLACE
- "contradiction": same attribute, incompatible claims, with NO indication of change over time -> action FLAG_CONFLICT
- "unrelated": different attribute from all existing memories -> action ADD

Important boundary rule:
If two statements make incompatible claims about the same attribute and there is NO explicit or clear temporal-change marker, you MUST label it "contradiction", NOT "update".

Output ONLY a valid JSON object with exact keys:
{
  "label": "duplicate" | "update" | "contradiction" | "unrelated",
  "target_memory_index": <integer index of the matching/conflicting memory, or null if unrelated>,
  "reasoning": "<concise 1-sentence justification>"
}
Do not include markdown fences, commentary, or extra keys."""


class ValidatorOutput(BaseModel):
    """Schema for structured JSON returned by System C."""

    label: MemoryLabel
    target_memory_index: int | None = None
    reasoning: str = Field(default="")


def build_validator_user_prompt(case: Case) -> str:
    """Format existing memories and new statement into a deterministic prompt."""
    if case.existing_memories:
        formatted_memories = "\n".join(
            f"[{idx}] {mem}" for idx, mem in enumerate(case.existing_memories)
        )
    else:
        formatted_memories = "(none)"

    return (
        f"Existing memories:\n{formatted_memories}\n\n"
        f"New statement: {case.new_statement}\n\n"
        "Return ONLY the JSON object."
    )


def _extract_json_candidate(raw_text: str) -> dict[str, Any] | None:
    """Extract a JSON dict from fenced markdown or surrounding prose."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    candidates: list[str] = []
    if fenced:
        candidates.append(fenced.group(1))

    start = raw_text.find("{")
    end = raw_text.rfind("}")
    if start != -1 and end > start:
        candidates.append(raw_text[start : end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _normalize_and_validate(
    payload: dict[str, Any],
    num_memories: int,
) -> tuple[ValidatorOutput, bool]:
    """Validate parsed JSON dict and repair minor index issues if needed."""
    repaired = False
    normalized = dict(payload)

    if isinstance(normalized.get("label"), str):
        normalized["label"] = normalized["label"].strip().lower()

    label_val = normalized.get("label")
    if label_val not in VALID_LABELS:
        raise ValueError(f"Invalid label: {label_val!r}")

    idx = normalized.get("target_memory_index")
    if idx is not None and not isinstance(idx, int):
        if isinstance(idx, str) and idx.strip().isdigit():
            idx = int(idx.strip())
            normalized["target_memory_index"] = idx
            repaired = True
        else:
            normalized["target_memory_index"] = None
            idx = None
            repaired = True

    if isinstance(idx, bool):
        normalized["target_memory_index"] = None
        idx = None
        repaired = True

    if label_val == "unrelated" and idx is not None:
        normalized["target_memory_index"] = None
        repaired = True
    elif idx is not None and (idx < 0 or idx >= num_memories):
        normalized["target_memory_index"] = None
        repaired = True

    validated = ValidatorOutput.model_validate(normalized)
    return validated, repaired


def parse_validator_response(
    raw_text: str,
    num_memories: int,
) -> tuple[ValidatorOutput, bool]:
    """Parse LLM output strictly first, falling back gracefully on formatting or schema errors."""
    stripped = raw_text.strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            validated, repaired = _normalize_and_validate(parsed, num_memories)
            return validated, repaired
    except (json.JSONDecodeError, ValidationError, ValueError):
        pass

    extracted = _extract_json_candidate(raw_text)
    if extracted is not None:
        try:
            validated, _ = _normalize_and_validate(extracted, num_memories)
            return validated, True
        except (ValidationError, ValueError):
            pass

    return (
        ValidatorOutput(
            label="unrelated",
            target_memory_index=None,
            reasoning="Fallback: failed to parse valid validator JSON; defaulting to ADD.",
        ),
        True,
    )


class LLMValidator:
    """System C: Explicit LLM-based memory validator."""

    name = "system_c_validator"

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client or LLMClient()

    def predict(self, case: Case) -> Prediction:
        """Classify a candidate memory write using deterministic temperature=0."""
        user_prompt = build_validator_user_prompt(case)
        response = self.llm_client.complete(
            system_prompt=VALIDATOR_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.0,
            json_mode=True,
            call_type="validator",
        )
        parsed, fallback_used = parse_validator_response(
            response.content,
            num_memories=len(case.existing_memories),
        )
        return Prediction(
            case_id=case.id,
            system_name=self.name,
            label=parsed.label,
            action=LABEL_TO_ACTION[parsed.label],
            target_memory_index=parsed.target_memory_index,
            reasoning=parsed.reasoning,
            latency_ms=response.latency_ms,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            raw_response=response.content,
            parse_fallback_used=fallback_used,
        )
