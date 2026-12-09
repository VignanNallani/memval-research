"""System A: Operational adapter for mem0ai==2.2.1.

Operational Facts (verified against installed mem0ai==2.2.1)
-------------------------------------------------------------
In `mem0ai==2.2.1`, `Memory.add()` supports two distinct paths:
- `infer=False`: directly embeds and inserts the supplied text (`event="ADD"`).
- `infer=True`: runs `_add_to_vector_store()` using `ADDITIVE_EXTRACTION_PROMPT`,
  retrieves existing memories for context, extracts candidate memories via the
  configured LLM, deduplicates against existing/batch records via MD5 hashes, and
  inserts extracted items. In this inspected version, `_add_to_vector_store()`
  does not invoke `_update_memory()` or `_delete_memory()`.
- If LLM JSON extraction parsing fails inside `_add_to_vector_store()`, Mem0 2.2.1
  logs `"Error parsing extraction response: ..."` on logger `mem0.memory.main` and
  returns `[]` (`{"results": []}`). Empty `{"results": []}` can also occur from
  empty LLM extraction, MD5 hash deduplication, or embedding drops.

These facts are specific to `mem0ai==2.2.1` and must not be generalized to other
Mem0 releases. Mem0 is NOT represented here as a four-class classifier, and its
operational events are never forced into MemVal's four labels (`duplicate`,
`update`, `contradiction`, `unrelated`).
"""

from __future__ import annotations

import gc
import importlib.metadata
import logging
import os
import re
import shutil
import sqlite3
import ssl
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Protocol, Sequence

from pydantic import BaseModel, ConfigDict, Field

from memval.schema import Case

Mem0OperationalStatus = Literal[
    "inserted",
    "empty_extraction",
    "extraction_parse_failure",
    "final_state_mismatch",
    "llm_api_failure",
    "storage_failure",
    "execution_failure",
]

ReconciliationStatus = Literal[
    "not_applicable",
    "reconciled_exact",
    "reconciled_normalized",
    "reconciled_unchanged",
    "mismatch",
    "unverified_post_failure",
]

DEFAULT_MEM0_EMBEDDING_PROVIDER = "huggingface"
DEFAULT_MEM0_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MEM0_EMBEDDING_DIMS = 384
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Verified against mem0ai==2.2.1 LlmFactory.provider_to_class plus OpenRouter via OpenAILLM.
SUPPORTED_MEM0_DIRECT_PROVIDERS = frozenset(
    {
        "openai",
        "anthropic",
        "gemini",
        "groq",
        "together",
        "deepseek",
        "xai",
        "litellm",
    }
)
SUPPORTED_MEM0_LIVE_PROVIDERS = SUPPORTED_MEM0_DIRECT_PROVIDERS | {"openrouter"}

_KNOWN_LLM_MODULE_PREFIXES = (
    "openai",
    "anthropic",
    "google.genai",
    "groq",
    "together",
    "litellm",
)

_BEARER_TOKEN_RE = re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-]+")
_MEM0_MAIN_LOGGER_NAME = "mem0.memory.main"
_MEM0_PARSE_LOG_MARKER = "Error parsing extraction response:"
_MEM0_LOGGER_LOCK = threading.Lock()


class Mem0MemoryProtocol(Protocol):
    """Minimal protocol matching mem0ai==2.2.1 Memory methods used operationally."""

    def add(
        self,
        messages: Any,
        *,
        user_id: str | None = None,
        infer: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Add memory items with or without LLM inference."""

    def get_all(
        self,
        *,
        filters: dict[str, Any] | None = None,
        top_k: int = 20,
        show_expired: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """List stored memories matching `filters`."""


Mem0Factory = Callable[[dict[str, Any]], Mem0MemoryProtocol]


@dataclass(frozen=True)
class Mem0ConfigOptions:
    """Configuration options for isolated per-case Mem0 operational runs."""

    embedding_provider: str = DEFAULT_MEM0_EMBEDDING_PROVIDER
    embedding_model: str = DEFAULT_MEM0_EMBEDDING_MODEL
    embedding_dims: int = DEFAULT_MEM0_EMBEDDING_DIMS
    llm_provider: str | None = None
    llm_model: str | None = None
    llm_api_key: str | None = None
    openrouter_base_url: str = OPENROUTER_BASE_URL
    top_k: int = 100
    telemetry_enabled: bool = False

    def __repr__(self) -> str:
        # Never expose llm_api_key in repr or logs.
        redacted_key = "***" if self.llm_api_key else None
        return (
            f"Mem0ConfigOptions(embedding_provider={self.embedding_provider!r}, "
            f"embedding_model={self.embedding_model!r}, embedding_dims={self.embedding_dims!r}, "
            f"llm_provider={self.llm_provider!r}, llm_model={self.llm_model!r}, "
            f"llm_api_key={redacted_key!r}, openrouter_base_url={self.openrouter_base_url!r}, "
            f"top_k={self.top_k!r}, telemetry_enabled={self.telemetry_enabled!r})"
        )


class Mem0CaseOperationalResult(BaseModel):
    """Structured operational record for a single Mem0 test case.

    `total_case_latency_ms` measures end-to-end case execution (isolation setup,
    Mem0/embedder initialization, seeding, inference, and final retrieval),
    whereas `inference_latency_ms` measures only the `Memory.add(..., infer=True)` call.
    """

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(..., min_length=1)
    system_name: str = "system_a_mem0_operational"
    status: Mem0OperationalStatus
    outcome_ambiguity: str | None = None
    outcome_detail: str | None = None
    initial_memory_count: int | None
    initial_memories: list[str] = Field(default_factory=list)
    returned_events: list[str | None] = Field(default_factory=list)
    inserted_memory_records: list[dict[str, Any]] = Field(default_factory=list)
    final_memory_count: int | None
    final_memories: list[str] = Field(default_factory=list)
    memory_count_delta: int | None
    final_state_unchanged: bool | None = None
    final_state_reconciled: bool | None = None
    reconciliation_status: ReconciliationStatus = "not_applicable"
    insertion_reconciliation: list[dict[str, Any]] = Field(default_factory=list)
    total_case_latency_ms: float
    inference_latency_ms: float | None = None
    cleanup_ok: bool = True
    cleanup_errors: list[str] = Field(default_factory=list)
    post_failure_retrieval_error: str | None = None
    error_type: str | None = None
    error_message: str | None = None


class Mem0StorageError(RuntimeError):
    """Explicit storage-layer error (Qdrant / SQLite / filesystem / retrieval)."""


class Mem0LLMApiError(RuntimeError):
    """Explicit LLM / API-layer error raised by a Mem0 inference call."""


class _Mem0LogCaptureHandler(logging.Handler):
    """Scoped handler observing `mem0.memory.main` logs during `infer=True`."""

    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.parse_errors: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if _MEM0_PARSE_LOG_MARKER in msg:
            self.parse_errors.append(msg)


def disable_mem0_telemetry() -> dict[str, Any]:
    """Disable Mem0 telemetry in environment and any already-imported Mem0 modules."""
    os.environ["MEM0_TELEMETRY"] = "false"

    tel_mod = sys.modules.get("mem0.memory.telemetry")
    if tel_mod is not None and hasattr(tel_mod, "MEM0_TELEMETRY"):
        setattr(tel_mod, "MEM0_TELEMETRY", False)

    main_mod = sys.modules.get("mem0.memory.main")
    if main_mod is not None and hasattr(main_mod, "MEM0_TELEMETRY"):
        setattr(main_mod, "MEM0_TELEMETRY", False)

    return get_effective_mem0_telemetry_state()


def get_effective_mem0_telemetry_state() -> dict[str, Any]:
    """Inspect the effective Mem0 telemetry state across env and loaded modules."""
    env_raw = os.environ.get("MEM0_TELEMETRY")
    env_enabled = (env_raw.lower() in ("true", "1", "yes")) if isinstance(env_raw, str) else True

    tel_mod = sys.modules.get("mem0.memory.telemetry")
    main_mod = sys.modules.get("mem0.memory.main")
    tel_flag = getattr(tel_mod, "MEM0_TELEMETRY", None) if tel_mod is not None else None
    main_flag = getattr(main_mod, "MEM0_TELEMETRY", None) if main_mod is not None else None

    effective_enabled = any(
        flag is True
        for flag in (
            env_enabled if (tel_flag is None and main_flag is None) else None,
            tel_flag,
            main_flag,
        )
    )
    return {
        "env_var": env_raw,
        "telemetry_module_loaded": tel_mod is not None,
        "telemetry_module_flag": tel_flag,
        "main_module_flag": main_flag,
        "effective_enabled": effective_enabled,
    }


def get_mem0_package_version() -> str:
    """Return the installed mem0ai package version via importlib.metadata with a safe fallback."""
    try:
        return importlib.metadata.version("mem0ai")
    except Exception:
        return "unavailable"


def default_mem0_factory(config_dict: dict[str, Any]) -> Mem0MemoryProtocol:
    """Instantiate real `mem0.Memory.from_config(...)` with telemetry disabled."""
    disable_mem0_telemetry()
    from mem0 import Memory

    disable_mem0_telemetry()
    return Memory.from_config(config_dict)


def _build_mem0_llm_section(options: Mem0ConfigOptions) -> dict[str, Any]:
    """Translate MemVal provider options into a verified mem0ai==2.2.1 LLM config dict."""
    provider = (options.llm_provider or "").strip().lower()
    if not provider or provider == "mock":
        raise ValueError(
            "Live Mem0 operational execution requires a real non-mock LLM_PROVIDER and "
            "LLM_API_KEY (or an injected memory_factory for isolated testing). "
            "Silent fallback to mock LLM behavior is disabled."
        )
    if provider not in SUPPORTED_MEM0_LIVE_PROVIDERS:
        raise ValueError(
            f"Unsupported Mem0 LLM provider '{options.llm_provider}'. "
            f"Supported providers: {sorted(SUPPORTED_MEM0_LIVE_PROVIDERS)}."
        )
    if not options.llm_model or not options.llm_model.strip():
        raise ValueError(
            f"LLM_MODEL must be explicitly set for Mem0 provider '{provider}'; "
            "refusing to silently substitute a default model."
        )
    if not options.llm_api_key or not options.llm_api_key.strip():
        raise ValueError(
            f"LLM_API_KEY is required for live Mem0 execution with provider '{provider}'."
        )

    if provider == "openrouter":
        # mem0ai==2.2.1 LlmFactory has no 'openrouter' key; OpenRouter runs via OpenAILLM
        # + OpenAIConfig using openai_base_url / openrouter_base_url.
        return {
            "provider": "openai",
            "config": {
                "model": options.llm_model.strip(),
                "api_key": options.llm_api_key.strip(),
                "openai_base_url": options.openrouter_base_url,
                "openrouter_base_url": options.openrouter_base_url,
                "temperature": 0.0,
            },
        }

    llm_cfg: dict[str, Any] = {
        "model": options.llm_model.strip(),
        "api_key": options.llm_api_key.strip(),
        "temperature": 0.0,
    }
    if provider == "openai":
        openai_base = (os.getenv("OPENAI_BASE_URL") or "").strip()
        if openai_base:
            llm_cfg["openai_base_url"] = openai_base

    return {
        "provider": provider,
        "config": llm_cfg,
    }


def redact_secrets(text: str, extra_secrets: Sequence[str | None] = ()) -> str:
    """Scrub configured API keys and authorization tokens from error/diagnostic strings."""
    redacted = text
    candidate_secrets: set[str] = set()
    for val in extra_secrets:
        if val and val.strip():
            candidate_secrets.add(val.strip())
    for env_name in (
        "LLM_API_KEY",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "GEMINI_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        env_val = (os.getenv(env_name) or "").strip()
        if env_val:
            candidate_secrets.add(env_val)

    for secret in sorted(candidate_secrets, key=len, reverse=True):
        redacted = redacted.replace(secret, "[REDACTED]")
    redacted = _BEARER_TOKEN_RE.sub(r"\1[REDACTED]", redacted)
    return redacted


def _extract_memory_entries(get_all_response: Any) -> tuple[list[str], list[str | None]]:
    """Strictly extract memory texts and optional IDs from Mem0 `get_all` response."""
    if not isinstance(get_all_response, dict):
        raise Mem0StorageError(
            f"Expected dict from get_all(), got {type(get_all_response).__name__}"
        )
    if "results" not in get_all_response:
        raise Mem0StorageError("Malformed get_all() response: missing required 'results' key")
    results = get_all_response["results"]
    if not isinstance(results, list):
        raise Mem0StorageError(
            f"Malformed get_all() response: expected list for 'results', got {type(results).__name__}"
        )

    texts: list[str] = []
    record_ids: list[str | None] = []
    for idx, item in enumerate(results):
        if not isinstance(item, dict):
            raise Mem0StorageError(
                f"Malformed get_all() entry at index {idx}: expected dict, got {type(item).__name__}"
            )
        text = None
        for key in ("memory", "data", "text"):
            if key in item and item[key] is not None:
                text = item[key]
                break
        if text is None:
            raise Mem0StorageError(
                f"Malformed get_all() entry at index {idx}: missing memory text field"
            )
        texts.append(str(text))
        raw_id = item.get("id")
        record_ids.append(str(raw_id) if raw_id is not None else None)
    return texts, record_ids


def _extract_memory_texts(get_all_response: Any) -> list[str]:
    """Strictly extract memory text list from Mem0 `get_all` response."""
    texts, _ = _extract_memory_entries(get_all_response)
    return texts


def _extract_add_records(add_response: Any) -> list[dict[str, Any]]:
    """Strictly validate and normalize records returned by `Memory.add()`."""
    if not isinstance(add_response, dict):
        raise ValueError(
            f"Unexpected return type from Memory.add(): expected dict, got {type(add_response).__name__}"
        )
    if "results" not in add_response:
        raise ValueError("Malformed Memory.add() response: missing required 'results' key")

    raw_results = add_response["results"]
    if not isinstance(raw_results, list):
        raise ValueError(
            f"Malformed Memory.add() response: expected list for 'results', got {type(raw_results).__name__}"
        )

    sanitized: list[dict[str, Any]] = []
    for idx, record in enumerate(raw_results):
        if not isinstance(record, dict):
            raise ValueError(
                f"Malformed Memory.add() result item at index {idx}: expected dict, got {type(record).__name__}"
            )
        sanitized.append(_sanitize_json_value(record))
    return sanitized


def _sanitize_json_value(value: Any) -> Any:
    """Convert nested values deterministically to JSON-safe primitives."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {
            str(k): _sanitize_json_value(v)
            for k, v in sorted(value.items(), key=lambda x: str(x[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    return str(value)


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _reconcile_final_state(
    initial_memories: Sequence[str],
    inserted_records: Sequence[dict[str, Any]],
    final_memories: Sequence[str],
    final_record_ids: Sequence[str | None],
    initial_record_ids: Sequence[str | None] = (),
) -> tuple[bool, ReconciliationStatus, list[dict[str, Any]]]:
    """Verify whether every returned insertion record is reflected in the final retrieved state.

    When reliable record IDs are available on both the returned insertion records and all final
    retrieved records, each inserted record is reconciled against the *same* final record
    matching its ID (never matching ID against one record and text against another). Falls back
    to multiset (`Counter`) text reconciliation only when reliable IDs are unavailable.
    """
    if not inserted_records:
        return True, "not_applicable", []

    rec_ids = [
        (str(rec["id"]) if rec.get("id") is not None and str(rec.get("id")) != "" else None)
        for rec in inserted_records
    ]
    non_empty_final_ids = [rid for rid in final_record_ids if rid is not None and rid != ""]
    reliable_ids = (
        len(final_memories) > 0
        and len(final_record_ids) == len(final_memories)
        and len(non_empty_final_ids) == len(final_memories)
        and len(set(non_empty_final_ids)) == len(final_memories)
        and all(rid is not None for rid in rec_ids)
        and len(set(rid for rid in rec_ids if rid is not None)) == len(rec_ids)
    )

    per_record: list[dict[str, Any]] = []
    all_exact = True
    all_reconciled = True

    if reliable_ids:
        final_entries = list(zip(non_empty_final_ids, final_memories))
        id_to_slot = {fid: slot_idx for slot_idx, (fid, _) in enumerate(final_entries)}
        used_slots: set[int] = set()

        for idx, rec in enumerate(inserted_records):
            rec_id = rec_ids[idx]
            assert rec_id is not None
            raw_text = rec.get("memory", rec.get("data", rec.get("text")))
            rec_text = str(raw_text) if raw_text is not None else None
            rec_event = str(rec["event"]) if rec.get("event") is not None else None

            if rec_text is None:
                all_exact = False
                all_reconciled = False
                per_record.append(
                    {
                        "index": idx,
                        "id": rec_id,
                        "memory": None,
                        "event": rec_event,
                        "reconciled": False,
                        "match_type": "missing_memory_text",
                    }
                )
                continue

            slot_idx = id_to_slot.get(rec_id)
            if slot_idx is None or slot_idx in used_slots:
                all_exact = False
                all_reconciled = False
                per_record.append(
                    {
                        "index": idx,
                        "id": rec_id,
                        "memory": rec_text,
                        "event": rec_event,
                        "reconciled": False,
                        "match_type": "missing_id_in_final",
                    }
                )
                continue

            used_slots.add(slot_idx)
            _, final_text = final_entries[slot_idx]
            if final_text == rec_text:
                per_record.append(
                    {
                        "index": idx,
                        "id": rec_id,
                        "memory": rec_text,
                        "event": rec_event,
                        "reconciled": True,
                        "match_type": "id_and_exact_text",
                    }
                )
            elif _normalize_whitespace(final_text) == _normalize_whitespace(rec_text):
                all_exact = False
                per_record.append(
                    {
                        "index": idx,
                        "id": rec_id,
                        "memory": rec_text,
                        "event": rec_event,
                        "reconciled": True,
                        "match_type": "id_and_normalized_text",
                    }
                )
            else:
                all_exact = False
                all_reconciled = False
                per_record.append(
                    {
                        "index": idx,
                        "id": rec_id,
                        "memory": rec_text,
                        "event": rec_event,
                        "reconciled": False,
                        "match_type": "id_text_mismatch",
                    }
                )

        remaining_entries = [
            final_entries[j] for j in range(len(final_entries)) if j not in used_slots
        ]
        remaining_texts = [ftext for _, ftext in remaining_entries]
        if Counter(remaining_texts) != Counter(initial_memories):
            all_exact = False
            all_reconciled = False
        elif (
            len(initial_record_ids) == len(initial_memories)
            and all(iid is not None and iid != "" for iid in initial_record_ids)
        ):
            if Counter(remaining_entries) != Counter(zip(initial_record_ids, initial_memories)):
                all_exact = False
                all_reconciled = False
    else:
        if Counter(initial_memories) - Counter(final_memories):
            all_exact = False
            all_reconciled = False

        available_exact = Counter(final_memories) - Counter(initial_memories)
        available_norm = Counter(_normalize_whitespace(m) for m in final_memories) - Counter(
            _normalize_whitespace(m) for m in initial_memories
        )

        for idx, rec in enumerate(inserted_records):
            rec_id = rec_ids[idx]
            raw_text = rec.get("memory", rec.get("data", rec.get("text")))
            rec_text = str(raw_text) if raw_text is not None else None
            rec_event = str(rec["event"]) if rec.get("event") is not None else None

            if rec_text is None:
                all_exact = False
                all_reconciled = False
                per_record.append(
                    {
                        "index": idx,
                        "id": rec_id,
                        "memory": None,
                        "event": rec_event,
                        "reconciled": False,
                        "match_type": "missing_memory_text",
                    }
                )
                continue

            if available_exact[rec_text] > 0:
                available_exact[rec_text] -= 1
                norm_text = _normalize_whitespace(rec_text)
                if available_norm[norm_text] > 0:
                    available_norm[norm_text] -= 1
                per_record.append(
                    {
                        "index": idx,
                        "id": rec_id,
                        "memory": rec_text,
                        "event": rec_event,
                        "reconciled": True,
                        "match_type": "exact_text",
                    }
                )
            elif available_norm[_normalize_whitespace(rec_text)] > 0:
                available_norm[_normalize_whitespace(rec_text)] -= 1
                all_exact = False
                per_record.append(
                    {
                        "index": idx,
                        "id": rec_id,
                        "memory": rec_text,
                        "event": rec_event,
                        "reconciled": True,
                        "match_type": "normalized_text",
                    }
                )
            else:
                all_exact = False
                all_reconciled = False
                per_record.append(
                    {
                        "index": idx,
                        "id": rec_id,
                        "memory": rec_text,
                        "event": rec_event,
                        "reconciled": False,
                        "match_type": "missing_in_final",
                    }
                )

    if len(final_memories) != len(initial_memories) + len(inserted_records):
        all_exact = False
        all_reconciled = False

    if not all_reconciled:
        return False, "mismatch", per_record
    if all_exact:
        return True, "reconciled_exact", per_record
    return True, "reconciled_normalized", per_record


def _iter_exception_chain(exc: Exception) -> list[BaseException]:
    """Collect exception and its explicit __cause__/__context__ chain without cycles."""
    chain: list[BaseException] = []
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(cur)
        cur = cur.__cause__ or cur.__context__
    return chain


def _classify_exception(exc: Exception, phase: str) -> Mem0OperationalStatus:
    """Conservatively categorize an operational exception into storage, LLM API, or execution.

    Inspects the entire `__cause__` / `__context__` chain so wrapped Mem0 exceptions
    (e.g., `mem0.exceptions.LLMError` wrapping `openai.APITimeoutError` or
    `mem0.exceptions.VectorStoreError` wrapping `qdrant_client.http.exceptions.*`)
    are accurately distinguished while ambiguous errors remain `execution_failure`.
    """
    chain = _iter_exception_chain(exc)

    # 1. Explicit Qdrant/SQLite/Mem0 storage exceptions always classify as storage_failure
    #    (checked first so qdrant_client.http.exceptions is never mistaken for an LLM error).
    for item in chain:
        mod = type(item).__module__.lower()
        cls_name = type(item).__name__
        if isinstance(item, (Mem0StorageError, sqlite3.Error)):
            return "storage_failure"
        if mod == "mem0.exceptions" and cls_name in {
            "VectorStoreError",
            "VectorSearchError",
            "DatabaseError",
        }:
            return "storage_failure"
        if mod == "qdrant_client" or mod.startswith("qdrant_client."):
            return "storage_failure"
    # 2. Known LLM-provider or Mem0 LLMError exceptions during inference classify as llm_api_failure.
    if phase == "infer_add":
        for item in chain:
            mod = type(item).__module__.lower()
            cls_name = type(item).__name__
            if isinstance(item, Mem0LLMApiError):
                return "llm_api_failure"
            if mod == "mem0.exceptions" and cls_name in {
                "LLMError",
                "AuthenticationError",
                "RateLimitError",
            }:
                return "llm_api_failure"
            if any(mod == p or mod.startswith(f"{p}.") for p in _KNOWN_LLM_MODULE_PREFIXES):
                return "llm_api_failure"

    # 3. Generic filesystem/storage OSErrors are storage failures.
    #    SSL errors alone do not identify the failing subsystem and remain ambiguous.
    for item in chain:
        if isinstance(item, OSError) and not isinstance(
            item, (TimeoutError, ConnectionError, ssl.SSLError)
        ):
            return "storage_failure"

    # 4. Ambiguous exceptions (generic httpx, SSL, bare TimeoutError/RuntimeError,
    #    EmbeddingError) default conservatively to execution_failure.
    return "execution_failure"


def _close_mem0_resources(
    memory: Any,
    extra_secrets: Sequence[str | None] = (),
) -> list[str]:
    """Explicitly close Mem0 resources without double-closing shared or already-cleared handles.

    In `mem0ai==2.2.1`, `Memory.close()` closes `self.db` (which calls `SQLiteManager.close()`
    and clears `self.db = None` and `db.connection = None`), while leaving `vector_store.client`
    unclosed. Tracking closed object IDs and inspecting live attributes dynamically avoids closing
    the same handle multiple times across both real `mem0ai==2.2.1` and injected fakes.
    """
    errors: list[str] = []
    if memory is None:
        return errors

    closed_ids: set[int] = set()

    def _safe_close(label: str, target: Any) -> bool:
        if target is None or id(target) in closed_ids:
            return False
        close_fn = getattr(target, "close", None)
        if not callable(close_fn):
            return False
        closed_ids.add(id(target))
        try:
            close_fn()
            return True
        except Exception as exc:
            msg = redact_secrets(
                f"{label}.close() failed ({type(exc).__name__}: {exc})",
                extra_secrets=extra_secrets,
            )
            errors.append(msg)
            return False

    db_before = getattr(memory, "db", None)
    conn_before = getattr(db_before, "connection", None) if db_before is not None else None
    if _safe_close("memory", memory):
        # Memory.close() in mem0ai==2.2.1 closes self.db and clears self.db = None.
        if getattr(memory, "db", None) is None and db_before is not None:
            closed_ids.add(id(db_before))
            if conn_before is not None:
                closed_ids.add(id(conn_before))

    vector_store = getattr(memory, "vector_store", None)
    if vector_store is not None:
        client_before = getattr(vector_store, "client", None)
        if _safe_close("vector_store", vector_store):
            if getattr(vector_store, "client", None) is None and client_before is not None:
                closed_ids.add(id(client_before))
        client_after = getattr(vector_store, "client", None)
        _safe_close("vector_store.client", client_after)

    db_after = getattr(memory, "db", None)
    if db_after is not None:
        conn_in_db = getattr(db_after, "connection", None)
        if _safe_close("db", db_after):
            if getattr(db_after, "connection", None) is None and conn_in_db is not None:
                closed_ids.add(id(conn_in_db))
        conn_after = getattr(db_after, "connection", None)
        _safe_close("db.connection", conn_after)

    return errors


def _cleanup_temp_dir(
    temp_dir: Path,
    extra_secrets: Sequence[str | None] = (),
) -> tuple[bool, list[str]]:
    """Remove temporary per-case storage directory without silently ignoring errors."""
    if not temp_dir.exists():
        return True, []

    gc.collect()
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            shutil.rmtree(temp_dir)
            return True, []
        except Exception as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(0.05)
                gc.collect()

    assert last_exc is not None
    msg = redact_secrets(
        f"temp_dir cleanup failed for '{temp_dir}' ({type(last_exc).__name__}: {last_exc})",
        extra_secrets=extra_secrets,
    )
    return False, [msg]


class Mem0OperationalAdapter:
    """System A operational runner for `mem0ai==2.2.1` (not a four-class classifier)."""

    name = "system_a_mem0_operational"

    def __init__(
        self,
        config_options: Mem0ConfigOptions | None = None,
        memory_factory: Mem0Factory | None = None,
    ) -> None:
        self.config_options = config_options or self._load_env_options()
        self._uses_custom_factory = memory_factory is not None
        self.memory_factory: Mem0Factory = memory_factory or default_mem0_factory

        if not self._uses_custom_factory:
            _build_mem0_llm_section(self.config_options)
        elif self.config_options.llm_provider and self.config_options.llm_provider != "mock":
            provider = self.config_options.llm_provider.strip().lower()
            if provider not in SUPPORTED_MEM0_LIVE_PROVIDERS:
                raise ValueError(
                    f"Unsupported Mem0 LLM provider '{self.config_options.llm_provider}'. "
                    f"Supported providers: {sorted(SUPPORTED_MEM0_LIVE_PROVIDERS)}."
                )

    @property
    def uses_custom_factory(self) -> bool:
        """Whether this adapter uses an injected memory factory instead of live Mem0."""
        return self._uses_custom_factory

    @property
    def execution_mode_label(self) -> str:
        """Explicit execution mode label derived from factory configuration."""
        return "custom_factory" if self._uses_custom_factory else "live_mem0"

    @staticmethod
    def _load_env_options() -> Mem0ConfigOptions:
        provider = (os.getenv("LLM_PROVIDER") or "").strip().lower() or None
        model = (os.getenv("LLM_MODEL") or "").strip() or None
        api_key = (os.getenv("LLM_API_KEY") or "").strip() or None
        openrouter_base = (os.getenv("OPENROUTER_API_BASE") or "").strip() or OPENROUTER_BASE_URL
        return Mem0ConfigOptions(
            embedding_provider=DEFAULT_MEM0_EMBEDDING_PROVIDER,
            embedding_model=DEFAULT_MEM0_EMBEDDING_MODEL,
            embedding_dims=DEFAULT_MEM0_EMBEDDING_DIMS,
            llm_provider=provider,
            llm_model=model,
            llm_api_key=api_key,
            openrouter_base_url=openrouter_base,
            telemetry_enabled=False,
        )

    def build_case_config(self, case_dir: Path, collection_name: str) -> dict[str, Any]:
        """Build an isolated Mem0 config dict for a single test case."""
        qdrant_path = case_dir / "qdrant"
        history_db_path = case_dir / "history.db"
        config: dict[str, Any] = {
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": collection_name,
                    "path": str(qdrant_path),
                    "embedding_model_dims": self.config_options.embedding_dims,
                    "on_disk": True,
                },
            },
            "embedder": {
                "provider": self.config_options.embedding_provider,
                "config": {
                    "model": self.config_options.embedding_model,
                    "embedding_dims": self.config_options.embedding_dims,
                },
            },
            "history_db_path": str(history_db_path),
        }
        if not self._uses_custom_factory or (
            self.config_options.llm_provider
            and self.config_options.llm_provider.strip().lower() != "mock"
        ):
            if self.config_options.llm_provider is not None or not self._uses_custom_factory:
                config["llm"] = _build_mem0_llm_section(self.config_options)
        return config

    def run_case(self, case: Case) -> Mem0CaseOperationalResult:
        """Execute the 10-step isolated operational protocol for a single Case."""
        disable_mem0_telemetry()
        total_start = time.perf_counter()

        run_uid = uuid.uuid4().hex[:10]
        safe_case_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", case.id)
        user_id = f"memval_{safe_case_id}_{run_uid}"
        collection_name = f"memval_{safe_case_id}_{run_uid}"
        temp_dir = Path(tempfile.mkdtemp(prefix=f"memval_mem0_{safe_case_id}_"))

        # Ensure retrieval limit cannot silently truncate initial or final case state.
        effective_top_k = max(self.config_options.top_k, len(case.existing_memories) + 25)

        memory: Any = None
        initial_memories: list[str] = []
        initial_record_ids: list[str | None] = []
        initial_count: int | None = None
        returned_events: list[str | None] = []
        inserted_records: list[dict[str, Any]] = []
        final_memories: list[str] = []
        final_record_ids: list[str | None] = []
        final_count: int | None = None
        inference_latency_ms: float | None = None

        result_payload: dict[str, Any] | None = None
        phase = "init"
        try:
            config_dict = self.build_case_config(temp_dir, collection_name=collection_name)
            memory = self.memory_factory(config_dict)

            phase = "seed"
            for idx, existing_text in enumerate(case.existing_memories):
                seed_resp = memory.add(existing_text, user_id=user_id, infer=False)
                seed_records = _extract_add_records(seed_resp)
                if not seed_records:
                    raise Mem0StorageError(
                        f"Seed insertion returned empty results for existing_memories[{idx}]"
                    )

            phase = "get_all_initial"
            initial_resp = memory.get_all(
                filters={"user_id": user_id},
                top_k=effective_top_k,
            )
            initial_memories, initial_record_ids = _extract_memory_entries(initial_resp)
            initial_count = len(initial_memories)

            if initial_count >= effective_top_k:
                raise Mem0StorageError(
                    f"Initial get_all retrieval hit top_k limit ({effective_top_k}); "
                    "stored state may be truncated"
                )
            if Counter(initial_memories) != Counter(case.existing_memories):
                raise Mem0StorageError(
                    f"Seed verification failed: expected {len(case.existing_memories)} "
                    f"seeded memories, retrieved {initial_count} inconsistent record(s)"
                )

            phase = "infer_add"
            mem0_logger = logging.getLogger(_MEM0_MAIN_LOGGER_NAME)
            log_capture = _Mem0LogCaptureHandler()
            infer_start = time.perf_counter()
            with _MEM0_LOGGER_LOCK:
                mem0_logger.addHandler(log_capture)
                try:
                    add_resp = memory.add(case.new_statement, user_id=user_id, infer=True)
                finally:
                    inference_latency_ms = round((time.perf_counter() - infer_start) * 1000.0, 3)
                    mem0_logger.removeHandler(log_capture)

            inserted_records = _extract_add_records(add_resp)
            returned_events = [
                (str(rec["event"]) if rec.get("event") is not None else None)
                for rec in inserted_records
            ]

            phase = "get_all_final"
            final_resp = memory.get_all(
                filters={"user_id": user_id},
                top_k=effective_top_k,
            )
            final_memories, final_record_ids = _extract_memory_entries(final_resp)
            final_count = len(final_memories)
            if final_count >= effective_top_k:
                raise Mem0StorageError(
                    f"Final get_all retrieval hit top_k limit ({effective_top_k}); "
                    "stored state may be truncated"
                )

            total_latency_ms = round((time.perf_counter() - total_start) * 1000.0, 3)
            delta = (
                final_count - initial_count
                if (final_count is not None and initial_count is not None)
                else None
            )

            if not inserted_records:
                state_unchanged = Counter(initial_memories) == Counter(final_memories)
                if log_capture.parse_errors:
                    parse_detail = redact_secrets(
                        log_capture.parse_errors[0],
                        extra_secrets=(self.config_options.llm_api_key,),
                    )
                    result_payload = {
                        "case_id": case.id,
                        "system_name": self.name,
                        "status": "extraction_parse_failure",
                        "outcome_ambiguity": "observed_json_parse_failure",
                        "outcome_detail": (
                            "Mem0 2.2.1 logged an extraction JSON parsing error and returned []. "
                            f"Stored state unchanged={state_unchanged}."
                        ),
                        "initial_memory_count": initial_count,
                        "initial_memories": initial_memories,
                        "returned_events": returned_events,
                        "inserted_memory_records": inserted_records,
                        "final_memory_count": final_count,
                        "final_memories": final_memories,
                        "memory_count_delta": delta,
                        "final_state_unchanged": state_unchanged,
                        "final_state_reconciled": state_unchanged,
                        "reconciliation_status": (
                            "reconciled_unchanged" if state_unchanged else "mismatch"
                        ),
                        "insertion_reconciliation": [],
                        "total_case_latency_ms": total_latency_ms,
                        "inference_latency_ms": inference_latency_ms,
                        "post_failure_retrieval_error": None,
                        "error_type": "ExtractionJSONParseError",
                        "error_message": parse_detail,
                    }
                else:
                    result_payload = {
                        "case_id": case.id,
                        "system_name": self.name,
                        "status": "empty_extraction",
                        "outcome_ambiguity": "unattributed_empty_extraction",
                        "outcome_detail": (
                            "Unattributed empty extraction: Mem0 2.2.1 returns [] for empty "
                            "LLM extraction, swallowed JSON parse failures, MD5 hash "
                            "deduplication, or embedding drops; cause is not exposed in payload."
                        ),
                        "initial_memory_count": initial_count,
                        "initial_memories": initial_memories,
                        "returned_events": returned_events,
                        "inserted_memory_records": inserted_records,
                        "final_memory_count": final_count,
                        "final_memories": final_memories,
                        "memory_count_delta": delta,
                        "final_state_unchanged": state_unchanged,
                        "final_state_reconciled": (None if state_unchanged else False),
                        "reconciliation_status": (
                            "not_applicable" if state_unchanged else "mismatch"
                        ),
                        "insertion_reconciliation": [],
                        "total_case_latency_ms": total_latency_ms,
                        "inference_latency_ms": inference_latency_ms,
                        "post_failure_retrieval_error": None,
                        "error_type": None,
                        "error_message": None,
                    }
            else:
                reconciled, recon_status, per_record = _reconcile_final_state(
                    initial_memories=initial_memories,
                    inserted_records=inserted_records,
                    final_memories=final_memories,
                    final_record_ids=final_record_ids,
                    initial_record_ids=initial_record_ids,
                )
                state_unchanged = Counter(initial_memories) == Counter(final_memories)
                if reconciled:
                    result_payload = {
                        "case_id": case.id,
                        "system_name": self.name,
                        "status": "inserted",
                        "outcome_ambiguity": None,
                        "outcome_detail": (
                            f"Returned {len(inserted_records)} record(s); reconciled with final "
                            f"storage ({recon_status})."
                        ),
                        "initial_memory_count": initial_count,
                        "initial_memories": initial_memories,
                        "returned_events": returned_events,
                        "inserted_memory_records": inserted_records,
                        "final_memory_count": final_count,
                        "final_memories": final_memories,
                        "memory_count_delta": delta,
                        "final_state_unchanged": state_unchanged,
                        "final_state_reconciled": True,
                        "reconciliation_status": recon_status,
                        "insertion_reconciliation": per_record,
                        "total_case_latency_ms": total_latency_ms,
                        "inference_latency_ms": inference_latency_ms,
                        "post_failure_retrieval_error": None,
                        "error_type": None,
                        "error_message": None,
                    }
                else:
                    result_payload = {
                        "case_id": case.id,
                        "system_name": self.name,
                        "status": "final_state_mismatch",
                        "outcome_ambiguity": "final_state_reconciliation_mismatch",
                        "outcome_detail": (
                            "Mem0 returned insertion record(s) that could not be reconciled "
                            "against the final retrieved memory state."
                        ),
                        "initial_memory_count": initial_count,
                        "initial_memories": initial_memories,
                        "returned_events": returned_events,
                        "inserted_memory_records": inserted_records,
                        "final_memory_count": final_count,
                        "final_memories": final_memories,
                        "memory_count_delta": delta,
                        "final_state_unchanged": state_unchanged,
                        "final_state_reconciled": False,
                        "reconciliation_status": "mismatch",
                        "insertion_reconciliation": per_record,
                        "total_case_latency_ms": total_latency_ms,
                        "inference_latency_ms": inference_latency_ms,
                        "post_failure_retrieval_error": None,
                        "error_type": "FinalStateMismatchError",
                        "error_message": (
                            f"Expected final_memory_count={initial_count + len(inserted_records)}, "
                            f"observed {final_count}; returned insertions did not reconcile."
                        ),
                    }
        except Exception as exc:
            failure_status = _classify_exception(exc, phase=phase)
            post_fail_err: str | None = None
            state_unchanged_post_fail: bool | None = None
            if memory is not None and phase == "infer_add":
                try:
                    post_fail_resp = memory.get_all(
                        filters={"user_id": user_id},
                        top_k=effective_top_k,
                    )
                    final_memories, _ = _extract_memory_entries(post_fail_resp)
                    final_count = len(final_memories)
                    state_unchanged_post_fail = Counter(initial_memories) == Counter(final_memories)
                except Exception as post_exc:
                    post_fail_err = redact_secrets(
                        f"Post-failure get_all() failed ({type(post_exc).__name__}: {post_exc})",
                        extra_secrets=(self.config_options.llm_api_key,),
                    )

            total_latency_ms = round((time.perf_counter() - total_start) * 1000.0, 3)
            delta = (
                final_count - initial_count
                if (final_count is not None and initial_count is not None)
                else None
            )
            safe_error_msg = redact_secrets(
                str(exc),
                extra_secrets=(self.config_options.llm_api_key,),
            )
            result_payload = {
                "case_id": case.id,
                "system_name": self.name,
                "status": failure_status,
                "outcome_ambiguity": None,
                "outcome_detail": f"Failed during phase '{phase}'.",
                "initial_memory_count": initial_count,
                "initial_memories": initial_memories,
                "returned_events": returned_events,
                "inserted_memory_records": inserted_records,
                "final_memory_count": final_count,
                "final_memories": final_memories,
                "memory_count_delta": delta,
                "final_state_unchanged": state_unchanged_post_fail,
                "final_state_reconciled": None,
                "reconciliation_status": "unverified_post_failure",
                "insertion_reconciliation": [],
                "total_case_latency_ms": total_latency_ms,
                "inference_latency_ms": inference_latency_ms,
                "post_failure_retrieval_error": post_fail_err,
                "error_type": type(exc).__name__,
                "error_message": safe_error_msg,
            }
        finally:
            secrets = (self.config_options.llm_api_key,)
            close_errors = _close_mem0_resources(memory, extra_secrets=secrets)
            _, dir_errors = _cleanup_temp_dir(temp_dir, extra_secrets=secrets)
            all_cleanup_errors = [*close_errors, *dir_errors]

        assert result_payload is not None
        result_payload["cleanup_ok"] = len(all_cleanup_errors) == 0
        result_payload["cleanup_errors"] = all_cleanup_errors
        return Mem0CaseOperationalResult(**result_payload)
