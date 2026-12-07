"""System C: Explicit LLM-based validator with strict JSON validation and safe failure."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from memval.llm_client import LLMClient
from memval.schema import (
    LABEL_TO_ACTION,
    Case,
    MemoryLabel,
    Prediction,
    StrictOptionalIndex,
)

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

VALIDATOR_PROMPT_VERSION = "v1"
VALIDATOR_PROMPT_SHA256 = hashlib.sha256(VALIDATOR_SYSTEM_PROMPT.encode("utf-8")).hexdigest()


class ValidatorResponseError(ValueError):
    """Raised when System C produces malformed or semantically invalid output."""


class ValidatorOutput(BaseModel):
    """Strict schema for structured JSON returned by System C."""

    model_config = ConfigDict(extra="forbid")

    label: MemoryLabel
    target_memory_index: StrictOptionalIndex
    reasoning: str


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


def _validate_payload(payload: dict[str, Any], num_memories: int) -> ValidatorOutput:
    """Validate structure, types, label semantics, and index bounds without silent repair."""
    normalized = dict(payload)
    if isinstance(normalized.get("label"), str):
        normalized["label"] = normalized["label"].strip().lower()

    try:
        validated = ValidatorOutput.model_validate(normalized)
    except ValidationError as exc:
        raise ValidatorResponseError(f"Invalid validator response schema: {exc}") from exc

    if num_memories == 0 and validated.label != "unrelated":
        raise ValidatorResponseError(
            f"Label '{validated.label}' is invalid when existing_memories is empty; "
            "only 'unrelated' is valid"
        )

    if validated.label == "unrelated":
        if validated.target_memory_index is not None:
            raise ValidatorResponseError(
                "'unrelated' label must have target_memory_index=null"
            )
    else:
        if validated.target_memory_index is None:
            raise ValidatorResponseError(
                f"'{validated.label}' label requires a non-null integer target_memory_index"
            )
        if validated.target_memory_index < 0 or validated.target_memory_index >= num_memories:
            raise ValidatorResponseError(
                f"target_memory_index {validated.target_memory_index} out of range for "
                f"{num_memories} existing memories"
            )

    return validated


def parse_validator_response(
    raw_text: str,
    num_memories: int,
) -> tuple[ValidatorOutput, bool]:
    """Parse and validate LLM output strictly; raise ValidatorResponseError on invalid output."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValidatorResponseError("Validator returned an empty response")

    stripped = raw_text.strip()
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        extracted = _extract_json_candidate(raw_text)
        if extracted is None:
            raise ValidatorResponseError("Validator response is not valid JSON")
        return _validate_payload(extracted, num_memories), True

    if not isinstance(parsed, dict):
        raise ValidatorResponseError(
            f"Validator response must be a JSON object, got {type(parsed).__name__}"
        )

    return _validate_payload(parsed, num_memories), False


class LLMValidator:
    """System C: Explicit LLM-based memory validator."""

    name = "system_c_validator"
    prompt_version = VALIDATOR_PROMPT_VERSION
    prompt_sha256 = VALIDATOR_PROMPT_SHA256

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        raise_on_error: bool = False,
    ) -> None:
        self.llm_client = llm_client or LLMClient()
        self.raise_on_error = raise_on_error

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
        try:
            parsed, fallback_used = parse_validator_response(
                response.content,
                num_memories=len(case.existing_memories),
            )
        except ValidatorResponseError as exc:
            if self.raise_on_error:
                raise
            return Prediction(
                case_id=case.id,
                system_name=self.name,
                status="validation_failed",
                label=None,
                action=None,
                target_memory_index=None,
                reasoning="",
                error=str(exc),
                latency_ms=response.latency_ms,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                raw_response=response.content,
                parse_fallback_used=True,
            )

        assert parsed.label in LABEL_TO_ACTION
        return Prediction(
            case_id=case.id,
            system_name=self.name,
            status="ok",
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
