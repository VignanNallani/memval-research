"""Focused tests for System A (Mem0) operational evaluation using fake factories."""

from __future__ import annotations

import importlib.metadata
import json
import logging
import os
import sqlite3
import ssl
import types
from pathlib import Path
from typing import Any

import httpx
import openai
import pytest
from mem0.configs.llms.openai import OpenAIConfig
from mem0.exceptions import EmbeddingError, LLMError, VectorStoreError
from qdrant_client.http.exceptions import ApiException, ResponseHandlingException

from memval.eval.harness import evaluate_system
from memval.eval.mem0_operational import evaluate_mem0_operational, run_mem0_operational
from memval.schema import Case, Prediction, save_cases
from memval.systems.mem0_adapter import (
    DEFAULT_MEM0_EMBEDDING_DIMS,
    DEFAULT_MEM0_EMBEDDING_MODEL,
    DEFAULT_MEM0_EMBEDDING_PROVIDER,
    OPENROUTER_BASE_URL,
    Mem0ConfigOptions,
    Mem0LLMApiError,
    Mem0OperationalAdapter,
    Mem0StorageError,
    _close_mem0_resources,
    _extract_add_records,
    _extract_memory_texts,
    _reconcile_final_state,
    disable_mem0_telemetry,
    get_mem0_package_version,
)


class FakeCloseable:
    def __init__(self, raise_on_close: Exception | None = None) -> None:
        self.closed = False
        self.raise_on_close = raise_on_close

    def close(self) -> None:
        if self.raise_on_close is not None:
            raise self.raise_on_close
        self.closed = True


class FakeVectorStore:
    def __init__(self, raise_on_close: Exception | None = None) -> None:
        self.client = FakeCloseable(raise_on_close=raise_on_close)


class FakeMemory:
    """Deterministic in-memory fake matching the inspected mem0ai==2.2.1 interface."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        infer_mode: str = "insert",
        extracted_text_override: str | None = None,
        stored_text_override: str | None = None,
        drop_from_final_store: bool = False,
        omit_add_on_duplicate: bool = False,
        log_parse_error_on_infer: bool = False,
        seed_response_override: Any = None,
        get_all_override: Any = None,
        raise_on_seed: Exception | None = None,
        raise_on_infer: Exception | None = None,
        raise_on_get_all: Exception | None = None,
        raise_on_close: Exception | None = None,
        truncate_get_all_to: int | None = None,
    ) -> None:
        self.config = config
        self.infer_mode = infer_mode
        self.extracted_text_override = extracted_text_override
        self.stored_text_override = stored_text_override
        self.drop_from_final_store = drop_from_final_store
        self.omit_add_on_duplicate = omit_add_on_duplicate
        self.log_parse_error_on_infer = log_parse_error_on_infer
        self.seed_response_override = seed_response_override
        self.get_all_override = get_all_override
        self.raise_on_seed = raise_on_seed
        self.raise_on_infer = raise_on_infer
        self.raise_on_get_all = raise_on_get_all
        self.truncate_get_all_to = truncate_get_all_to

        self.vector_store = FakeVectorStore(raise_on_close=raise_on_close)
        self.db = FakeCloseable()
        self.closed = False

        self.add_calls: list[dict[str, Any]] = []
        self.get_all_calls: list[dict[str, Any]] = []
        self._store: dict[str, list[dict[str, Any]]] = {}

    def close(self) -> None:
        self.closed = True

    def add(
        self,
        messages: Any,
        *,
        user_id: str | None = None,
        infer: bool = True,
        **kwargs: Any,
    ) -> Any:
        assert user_id is not None
        self.add_calls.append({"messages": messages, "user_id": user_id, "infer": infer})
        if not infer:
            if self.raise_on_seed is not None:
                raise self.raise_on_seed
            if self.seed_response_override is not None:
                return self.seed_response_override
            mem_id = f"seed_{len(self._store.get(user_id, []))}"
            rec = {"id": mem_id, "memory": str(messages), "event": "ADD"}
            self._store.setdefault(user_id, []).append({"id": mem_id, "memory": str(messages)})
            return {"results": [rec]}

        if self.log_parse_error_on_infer:
            logging.getLogger("mem0.memory.main").error(
                "Error parsing extraction response: Expecting value: line 1 column 1"
            )
            return {"results": []}

        if self.raise_on_infer is not None:
            raise self.raise_on_infer

        if self.infer_mode == "empty":
            return {"results": []}

        mem_id = f"inf_{len(self._store.get(user_id, []))}"
        returned_text = self.extracted_text_override or f"Extracted: {messages}"
        stored_text = self.stored_text_override if self.stored_text_override is not None else returned_text

        if not self.drop_from_final_store:
            existing_texts = [x["memory"] for x in self._store.get(user_id, [])]
            if not (self.omit_add_on_duplicate and stored_text in existing_texts):
                self._store.setdefault(user_id, []).append({"id": mem_id, "memory": stored_text})

        return {
            "results": [
                {
                    "id": mem_id,
                    "memory": returned_text,
                    "event": "ADD",
                }
            ]
        }

    def get_all(
        self,
        *,
        filters: dict[str, Any] | None = None,
        top_k: int = 20,
        show_expired: bool = False,
        **kwargs: Any,
    ) -> Any:
        self.get_all_calls.append({"filters": filters, "top_k": top_k})
        if self.raise_on_get_all is not None:
            raise self.raise_on_get_all
        if self.get_all_override is not None:
            return self.get_all_override
        assert filters and "user_id" in filters
        uid = filters["user_id"]
        items = list(self._store.get(uid, []))
        limit = self.truncate_get_all_to if self.truncate_get_all_to is not None else top_k
        return {"results": items[:limit]}


def _make_case(
    case_id: str,
    existing: list[str] | None = None,
    new_stmt: str = "I moved to Seattle last week.",
    label: str = "update",
    target_idx: int | None = 0,
    verified: bool = True,
) -> Case:
    mems = existing if existing is not None else ["User lives in Boston."]
    if label == "unrelated":
        target_idx = None
    return Case(
        id=case_id,
        existing_memories=mems,
        new_statement=new_stmt,
        label=label,  # type: ignore[arg-type]
        source="manual" if verified else "llm_seed",
        verified=verified,
        target_memory_index=target_idx,
    )


def test_openrouter_configuration_and_provider_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    with pytest.raises(ValueError, match="Silent fallback to mock LLM behavior is disabled"):
        Mem0OperationalAdapter()

    with pytest.raises(ValueError, match="Unsupported Mem0 LLM provider"):
        Mem0OperationalAdapter(
            config_options=Mem0ConfigOptions(
                llm_provider="unknown_provider",
                llm_model="some-model",
                llm_api_key="sk-test",
            )
        )

    with pytest.raises(ValueError, match="LLM_MODEL must be explicitly set"):
        Mem0OperationalAdapter(
            config_options=Mem0ConfigOptions(
                llm_provider="openrouter",
                llm_model="",
                llm_api_key="sk-or-test",
            )
        )

    captured_configs: list[dict[str, Any]] = []

    def factory(cfg: dict[str, Any]) -> FakeMemory:
        captured_configs.append(cfg)
        return FakeMemory(cfg)

    adapter = Mem0OperationalAdapter(
        config_options=Mem0ConfigOptions(
            llm_provider="openrouter",
            llm_model="openai/gpt-4o-mini",
            llm_api_key="sk-or-secret-key",
        ),
        memory_factory=factory,
    )
    assert "sk-or-secret-key" not in repr(adapter.config_options)
    assert adapter.uses_custom_factory is True
    assert adapter.execution_mode_label == "custom_factory"

    res = adapter.run_case(_make_case("or_01"))
    assert res.status == "inserted"
    assert res.final_state_reconciled is True
    assert res.reconciliation_status == "reconciled_exact"
    cfg = captured_configs[0]
    assert cfg["embedder"]["provider"] == DEFAULT_MEM0_EMBEDDING_PROVIDER
    assert cfg["embedder"]["config"]["model"] == DEFAULT_MEM0_EMBEDDING_MODEL
    assert cfg["embedder"]["config"]["embedding_dims"] == DEFAULT_MEM0_EMBEDDING_DIMS
    assert cfg["llm"]["provider"] == "openai"
    assert cfg["llm"]["config"]["model"] == "openai/gpt-4o-mini"
    assert cfg["llm"]["config"]["api_key"] == "sk-or-secret-key"
    assert cfg["llm"]["config"]["openai_base_url"] == OPENROUTER_BASE_URL
    assert cfg["llm"]["config"]["openrouter_base_url"] == OPENROUTER_BASE_URL
    validated_oai_cfg = OpenAIConfig(**cfg["llm"]["config"])
    assert validated_oai_cfg.model == "openai/gpt-4o-mini"
    assert validated_oai_cfg.openrouter_base_url == OPENROUTER_BASE_URL


def test_strict_response_validation_for_add_and_get_all() -> None:
    assert _extract_add_records({"results": []}) == []
    assert _extract_memory_texts({"results": []}) == []

    for bad_add in [None, [], "bad", {}, {"data": []}, {"results": "not-a-list"}, {"results": ["str"]}]:
        with pytest.raises(ValueError):
            _extract_add_records(bad_add)

    for bad_get in [
        None,
        [],
        {},
        {"memories": []},
        {"results": None},
        {"results": "bad"},
        {"results": ["not-dict"]},
        {"results": [{"id": "1"}]},
    ]:
        with pytest.raises(Mem0StorageError):
            _extract_memory_texts(bad_get)


def test_empty_response_ambiguity_and_observed_json_parse_failure() -> None:
    # 1. Plain empty extraction -> explicitly marked unattributed, never mapped to duplicate
    adapter_empty = Mem0OperationalAdapter(
        memory_factory=lambda cfg: FakeMemory(cfg, infer_mode="empty")
    )
    case_dup = _make_case(
        "dup_01",
        existing=["User lives in Austin, Texas."],
        new_stmt="I live in Austin, TX.",
        label="duplicate",
        target_idx=0,
    )
    res_empty = adapter_empty.run_case(case_dup)
    assert res_empty.status == "empty_extraction"
    assert res_empty.outcome_ambiguity == "unattributed_empty_extraction"
    assert res_empty.outcome_detail and "Unattributed empty extraction" in res_empty.outcome_detail
    assert res_empty.reconciliation_status == "not_applicable"
    assert res_empty.returned_events == []
    assert res_empty.memory_count_delta == 0
    assert not hasattr(res_empty, "label")
    assert not hasattr(res_empty, "action")

    # 2. Empty response accompanied by Mem0's extraction JSON parse error log -> distinguished
    adapter_parse_fail = Mem0OperationalAdapter(
        memory_factory=lambda cfg: FakeMemory(cfg, log_parse_error_on_infer=True)
    )
    res_parse = adapter_parse_fail.run_case(_make_case("parse_err_01"))
    assert res_parse.status == "extraction_parse_failure"
    assert res_parse.outcome_ambiguity == "observed_json_parse_failure"
    assert res_parse.error_type == "ExtractionJSONParseError"
    assert "Error parsing extraction response:" in (res_parse.error_message or "")


def test_final_state_reconciliation_mismatch_duplicate_text_and_normalization() -> None:
    # 1. Returned ADD record missing in final get_all() -> final_state_mismatch
    adapter_dropped = Mem0OperationalAdapter(
        memory_factory=lambda cfg: FakeMemory(cfg, drop_from_final_store=True)
    )
    res_mismatch = adapter_dropped.run_case(_make_case("mismatch_01"))
    assert res_mismatch.status == "final_state_mismatch"
    assert res_mismatch.final_state_reconciled is False
    assert res_mismatch.reconciliation_status == "mismatch"
    assert res_mismatch.error_type == "FinalStateMismatchError"
    assert res_mismatch.insertion_reconciliation[0]["reconciled"] is False
    assert res_mismatch.insertion_reconciliation[0]["match_type"] == "missing_id_in_final"

    # 2. Duplicate text: initial has "Fact X", ADD returns "Fact X", store must have 2 copies
    adapter_dup_ok = Mem0OperationalAdapter(
        memory_factory=lambda cfg: FakeMemory(
            cfg, extracted_text_override="Fact X", omit_add_on_duplicate=False
        )
    )
    res_dup_ok = adapter_dup_ok.run_case(
        _make_case("dup_text_ok", existing=["Fact X"], new_stmt="Fact X", label="duplicate")
    )
    assert res_dup_ok.status == "inserted"
    assert res_dup_ok.final_memory_count == 2
    assert res_dup_ok.final_state_reconciled is True
    assert res_dup_ok.reconciliation_status == "reconciled_exact"

    adapter_dup_missing = Mem0OperationalAdapter(
        memory_factory=lambda cfg: FakeMemory(
            cfg, extracted_text_override="Fact X", omit_add_on_duplicate=True
        )
    )
    res_dup_fail = adapter_dup_missing.run_case(
        _make_case("dup_text_fail", existing=["Fact X"], new_stmt="Fact X", label="duplicate")
    )
    assert res_dup_fail.status == "final_state_mismatch"
    assert res_dup_fail.final_state_reconciled is False

    # 3. Whitespace normalization difference is reconciled explicitly as reconciled_normalized
    adapter_ws = Mem0OperationalAdapter(
        memory_factory=lambda cfg: FakeMemory(
            cfg,
            extracted_text_override="User   likes  tea.",
            stored_text_override="User likes tea.",
        )
    )
    res_ws = adapter_ws.run_case(_make_case("norm_01"))
    assert res_ws.status == "inserted"
    assert res_ws.final_state_reconciled is True
    assert res_ws.reconciliation_status == "reconciled_normalized"
    assert res_ws.insertion_reconciliation[0]["match_type"] == "id_and_normalized_text"


def test_cleanup_failure_diagnostics_recorded_and_primary_error_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "sk-cleanup-secret-123"
    # 1. Resource close fails + temp dir removal fails on an otherwise successful case
    adapter_ok = Mem0OperationalAdapter(
        config_options=Mem0ConfigOptions(
            llm_provider="openai",
            llm_model="gpt-4o-mini",
            llm_api_key=secret,
        ),
        memory_factory=lambda cfg: FakeMemory(
            cfg, raise_on_close=OSError(f"close failed with {secret}")
        ),
    )

    import memval.systems.mem0_adapter as adapter_mod

    orig_rmtree = adapter_mod.shutil.rmtree

    def fail_rmtree(path, *args, **kwargs):
        raise PermissionError(f"locked file for {secret}")

    monkeypatch.setattr(adapter_mod.shutil, "rmtree", fail_rmtree)
    res_cleanup_fail = adapter_ok.run_case(_make_case("clean_fail_01"))
    monkeypatch.setattr(adapter_mod.shutil, "rmtree", orig_rmtree)

    assert res_cleanup_fail.status == "inserted"
    assert res_cleanup_fail.cleanup_ok is False
    assert len(res_cleanup_fail.cleanup_errors) == 2
    assert all(secret not in err for err in res_cleanup_fail.cleanup_errors)
    assert any("[REDACTED]" in err for err in res_cleanup_fail.cleanup_errors)

    # 2. Cleanup also fails after an LLM error -> primary llm_api_failure must be preserved
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    oai_exc = openai.APITimeoutError(request=req)
    adapter_both = Mem0OperationalAdapter(
        memory_factory=lambda cfg: FakeMemory(
            cfg,
            raise_on_infer=oai_exc,
            raise_on_close=OSError("qdrant close error"),
        )
    )
    res_both = adapter_both.run_case(_make_case("clean_and_llm_01"))
    assert res_both.status == "llm_api_failure"
    assert res_both.error_type == "APITimeoutError"
    assert res_both.cleanup_ok is False
    assert len(res_both.cleanup_errors) == 1
    assert "qdrant close error" in res_both.cleanup_errors[0]


def test_exception_classification_for_wrapped_provider_qdrant_and_ambiguous() -> None:
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    resp = httpx.Response(status_code=429, request=req)

    # 1. Wrapped LLM provider error: Mem0 LLMError(...) from openai.RateLimitError(...)
    try:
        try:
            raise openai.RateLimitError("rate limited", response=resp, body=None)
        except Exception as inner:
            raise LLMError(f"LLM extraction failed: {inner}") from inner
    except Exception as wrapped_llm:
        adapter_wrapped_llm = Mem0OperationalAdapter(
            memory_factory=lambda cfg: FakeMemory(cfg, raise_on_infer=wrapped_llm)
        )
        res_llm = adapter_wrapped_llm.run_case(_make_case("wrapped_llm_01"))
        assert res_llm.status == "llm_api_failure"
        assert res_llm.error_type == "LLMError"

    # 2. Wrapped Qdrant HTTP error: VectorStoreError(...) from ResponseHandlingException(...)
    try:
        try:
            raise ResponseHandlingException(httpx.ConnectError("qdrant unreachable"))
        except Exception as inner:
            raise VectorStoreError(f"Vector store failed: {inner}") from inner
    except Exception as wrapped_qdrant:
        adapter_wrapped_q = Mem0OperationalAdapter(
            memory_factory=lambda cfg: FakeMemory(cfg, raise_on_infer=wrapped_qdrant)
        )
        res_q = adapter_wrapped_q.run_case(_make_case("wrapped_qdrant_01"))
        assert res_q.status == "storage_failure"
        assert res_q.error_type == "VectorStoreError"

    # Direct Qdrant ApiException during infer=True -> storage_failure
    adapter_q_api = Mem0OperationalAdapter(
        memory_factory=lambda cfg: FakeMemory(cfg, raise_on_infer=ApiException("Qdrant 503"))
    )
    assert adapter_q_api.run_case(_make_case("qdrant_api_01")).status == "storage_failure"

    # 3. Ambiguous exceptions (EmbeddingError, generic httpx, bare RuntimeError) -> execution_failure
    for amb_exc in [
        EmbeddingError("embedder model error"),
        httpx.ConnectError("ambiguous transport error"),
        RuntimeError("ambiguous error"),
    ]:
        adapter_amb = Mem0OperationalAdapter(
            memory_factory=lambda cfg: FakeMemory(cfg, raise_on_infer=amb_exc)
        )
        assert adapter_amb.run_case(_make_case("amb_01")).status == "execution_failure"


def test_exception_classification_for_ssl_and_filesystem_errors() -> None:
    # A provider-level Mem0 LLMError wrapping an SSL failure must remain an LLM failure.
    try:
        try:
            raise ssl.SSLError("TLS handshake failed")
        except ssl.SSLError as inner:
            raise LLMError("LLM provider transport failed") from inner
    except Exception as wrapped_llm:
        adapter_wrapped = Mem0OperationalAdapter(
            memory_factory=lambda cfg: FakeMemory(
                cfg, raise_on_infer=wrapped_llm
            )
        )
        assert (
            adapter_wrapped.run_case(_make_case("wrapped_ssl_01")).status
            == "llm_api_failure"
        )

    # A standalone SSL error does not establish which subsystem failed.
    adapter_ssl = Mem0OperationalAdapter(
        memory_factory=lambda cfg: FakeMemory(
            cfg, raise_on_infer=ssl.SSLError("TLS handshake failed")
        )
    )
    assert (
        adapter_ssl.run_case(_make_case("standalone_ssl_01")).status
        == "execution_failure"
    )

    # A genuine filesystem-style OSError remains a storage failure.
    adapter_fs = Mem0OperationalAdapter(
        memory_factory=lambda cfg: FakeMemory(
            cfg, raise_on_infer=PermissionError("storage path unavailable")
        )
    )
    assert (
        adapter_fs.run_case(_make_case("filesystem_error_01")).status
        == "storage_failure"
    )


def test_error_message_redacts_api_keys_and_bearer_tokens(tmp_path: Path) -> None:
    secret = "sk-or-v1-super-secret-value-999"
    ds_path = tmp_path / "ds.jsonl"
    save_cases([_make_case("redact_01")], ds_path)

    leaking_exc = Mem0LLMApiError(
        f"401 Unauthorized for Authorization: Bearer {secret} using key={secret}"
    )
    opts = Mem0ConfigOptions(
        llm_provider="openrouter",
        llm_model="openai/gpt-4o-mini",
        llm_api_key=secret,
    )
    run_output = run_mem0_operational(
        dataset_paths=[ds_path],
        out_dir=tmp_path / "results",
        prefix="redact_test",
        config_options=opts,
        memory_factory=lambda cfg: FakeMemory(cfg, raise_on_infer=leaking_exc),
        execution_mode="injected_fake",
    )
    case_res = run_output["results"][0]["case_results"][0]
    assert case_res["status"] == "llm_api_failure"
    assert secret not in case_res["error_message"]
    assert "[REDACTED]" in case_res["error_message"]

    persisted = (tmp_path / "results" / "redact_test_ds_system_a_mem0_operational.json").read_text(
        encoding="utf-8"
    )
    assert secret not in persisted


def test_missing_dataset_path_rejected(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.jsonl"
    adapter = Mem0OperationalAdapter(memory_factory=lambda cfg: FakeMemory(cfg))

    with pytest.raises(FileNotFoundError, match="does not exist or is not a file"):
        evaluate_mem0_operational(
            adapter=adapter,
            cases=[_make_case("c1")],
            dataset_name="missing",
            dataset_path=missing,
        )

    with pytest.raises(FileNotFoundError, match="does not exist or is not a file"):
        run_mem0_operational(
            dataset_paths=[missing],
            out_dir=tmp_path / "results",
            prefix="missing_ds",
            memory_factory=lambda cfg: FakeMemory(cfg),
        )


def test_multi_dataset_partial_failure_writes_manifest_and_preserves_no_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds1 = tmp_path / "ds1.jsonl"
    ds2 = tmp_path / "ds2.jsonl"
    ds3 = tmp_path / "ds3.jsonl"
    save_cases([_make_case("a1", label="unrelated")], ds1)
    save_cases([_make_case("b1", label="unrelated")], ds2)
    save_cases([_make_case("c1", label="unrelated")], ds3)

    out_dir = tmp_path / "results"
    secret = "sk-partial-secret-777"
    opts = Mem0ConfigOptions(
        llm_provider="openai",
        llm_model="gpt-4o-mini",
        llm_api_key=secret,
    )

    import memval.eval.mem0_operational as op_mod

    orig_eval = op_mod.evaluate_mem0_operational

    def fail_on_ds2(adapter, cases, dataset_name, dataset_path=None, execution_mode=None):
        if dataset_name == "ds2":
            raise RuntimeError(f"unexpected runner crash with {secret}")
        return orig_eval(
            adapter=adapter,
            cases=cases,
            dataset_name=dataset_name,
            dataset_path=dataset_path,
            execution_mode=execution_mode,
        )

    monkeypatch.setattr(op_mod, "evaluate_mem0_operational", fail_on_ds2)

    with pytest.raises(RuntimeError, match="unexpected runner crash"):
        run_mem0_operational(
            dataset_paths=[ds1, ds2, ds3],
            out_dir=out_dir,
            prefix="partial_exp",
            config_options=opts,
            memory_factory=lambda cfg: FakeMemory(cfg),
            execution_mode="injected_fake",
        )

    ds1_file = out_dir / "partial_exp_ds1_system_a_mem0_operational.json"
    ds2_file = out_dir / "partial_exp_ds2_system_a_mem0_operational.json"
    ds3_file = out_dir / "partial_exp_ds3_system_a_mem0_operational.json"
    manifest_file = out_dir / "partial_exp_mem0_summary.json"

    assert ds1_file.exists()
    assert not ds2_file.exists()
    assert not ds3_file.exists()
    assert manifest_file.exists()

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["status"] == "partial_failure"
    assert manifest["all_datasets_complete"] is False
    assert manifest["completed_datasets"] == ["ds1"]
    assert manifest["failed_datasets"] == ["ds2"]
    assert manifest["not_started_datasets"] == ["ds3"]
    assert manifest["datasets"][0]["status"] == "complete"
    assert manifest["datasets"][1]["status"] == "failed"
    assert secret not in manifest["datasets"][1]["error_message"]
    assert "[REDACTED]" in manifest["datasets"][1]["error_message"]
    assert manifest["datasets"][2]["status"] == "not_started"

    # Re-running with same prefix refuses to overwrite partial_exp_mem0_summary.json or ds1
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_mem0_operational(
            dataset_paths=[ds1, ds2, ds3],
            out_dir=out_dir,
            prefix="partial_exp",
            config_options=opts,
            memory_factory=lambda cfg: FakeMemory(cfg),
        )


def test_seed_integrity_aborts_before_inference_on_incomplete_seed_or_truncation() -> None:
    instances_empty_seed: list[FakeMemory] = []

    def empty_seed_factory(cfg: dict[str, Any]) -> FakeMemory:
        mem = FakeMemory(cfg, seed_response_override={"results": []})
        instances_empty_seed.append(mem)
        return mem

    adapter = Mem0OperationalAdapter(memory_factory=empty_seed_factory)
    res_empty_seed = adapter.run_case(_make_case("seed_fail_01"))
    assert res_empty_seed.status == "storage_failure"
    assert "empty results" in (res_empty_seed.error_message or "")
    assert all(c["infer"] is False for c in instances_empty_seed[0].add_calls)

    instances_trunc: list[FakeMemory] = []

    def trunc_factory(cfg: dict[str, Any]) -> FakeMemory:
        mem = FakeMemory(cfg, truncate_get_all_to=1)
        instances_trunc.append(mem)
        return mem

    adapter_trunc = Mem0OperationalAdapter(memory_factory=trunc_factory)
    case_two = _make_case(
        "seed_trunc_01",
        existing=["User lives in Austin.", "User drinks oat milk."],
        new_stmt="I play guitar.",
        label="unrelated",
        target_idx=None,
    )
    res_trunc = adapter_trunc.run_case(case_two)
    assert res_trunc.status == "storage_failure"
    assert "Seed verification failed" in (res_trunc.error_message or "")
    assert all(c["infer"] is False for c in instances_trunc[0].add_calls)


def test_effective_telemetry_disabled_even_when_modules_preloaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_tel = types.ModuleType("mem0.memory.telemetry")
    fake_tel.MEM0_TELEMETRY = True  # type: ignore[attr-defined]
    fake_main = types.ModuleType("mem0.memory.main")
    fake_main.MEM0_TELEMETRY = True  # type: ignore[attr-defined]

    monkeypatch.setenv("MEM0_TELEMETRY", "true")
    monkeypatch.setitem(os.sys.modules, "mem0.memory.telemetry", fake_tel)
    monkeypatch.setitem(os.sys.modules, "mem0.memory.main", fake_main)

    state = disable_mem0_telemetry()
    assert os.environ["MEM0_TELEMETRY"] == "false"
    assert fake_tel.MEM0_TELEMETRY is False  # type: ignore[attr-defined]
    assert fake_main.MEM0_TELEMETRY is False  # type: ignore[attr-defined]
    assert state["effective_enabled"] is False

    fake_tel.MEM0_TELEMETRY = True  # type: ignore[attr-defined]
    fake_main.MEM0_TELEMETRY = True  # type: ignore[attr-defined]
    adapter = Mem0OperationalAdapter(memory_factory=lambda cfg: FakeMemory(cfg))
    run_res = evaluate_mem0_operational(adapter, [_make_case("tel_01")], dataset_name="tel_ds")
    assert run_res["metadata"]["mem0_telemetry_env"] == "false"
    assert run_res["metadata"]["mem0_telemetry_effective_enabled"] is False
    assert run_res["metadata"]["uses_custom_factory"] is True
    assert run_res["metadata"]["execution_mode"] == "custom_factory"
    assert "not independent proof of human review" in run_res["metadata"]["verified_flag_note"]
    assert fake_tel.MEM0_TELEMETRY is False  # type: ignore[attr-defined]
    assert fake_main.MEM0_TELEMETRY is False  # type: ignore[attr-defined]


def test_independent_storage_and_cleanup_across_separate_cases() -> None:
    configs: list[dict[str, Any]] = []
    user_ids: list[str] = []
    temp_roots: list[Path] = []
    instances: list[FakeMemory] = []

    def factory(cfg: dict[str, Any]) -> FakeMemory:
        configs.append(cfg)
        q_path = Path(cfg["vector_store"]["config"]["path"])
        q_path.mkdir(parents=True, exist_ok=True)
        temp_roots.append(q_path.parent)
        mem = FakeMemory(cfg)
        instances.append(mem)
        return mem

    adapter = Mem0OperationalAdapter(memory_factory=factory)
    cases = [
        _make_case("case_a", existing=["User lives in Oslo."], new_stmt="I live in Oslo.", label="duplicate"),
        _make_case("case_b", existing=["User lives in Madrid."], new_stmt="I play piano.", label="unrelated"),
    ]
    run_res = evaluate_mem0_operational(adapter, cases, dataset_name="isolated_ds")

    for mem in instances:
        user_ids.append(mem.add_calls[0]["user_id"])
        assert mem.closed is True
        assert mem.db.closed is True
        assert mem.vector_store.client.closed is True

    assert len({c["vector_store"]["config"]["collection_name"] for c in configs}) == 2
    assert len({c["vector_store"]["config"]["path"] for c in configs}) == 2
    assert len({c["history_db_path"] for c in configs}) == 2
    assert len(set(user_ids)) == 2
    assert all(not root.exists() for root in temp_roots)
    assert run_res["operational_summary"]["total_cases"] == 2
    assert run_res["operational_summary"]["inserted_count"] == 2
    assert run_res["operational_summary"]["reconciled_insertion_count"] == 2


def test_run_mem0_operational_persistence_no_overwrite_and_no_bc_metrics(tmp_path: Path) -> None:
    ds_path = tmp_path / "gold.jsonl"
    cases = [
        _make_case("c1", existing=["User lives in Paris."], new_stmt="I live in Paris.", label="duplicate"),
        _make_case("c2", existing=["User lives in Rome."], new_stmt="I play chess.", label="unrelated"),
    ]
    save_cases(cases, ds_path)
    out_dir = tmp_path / "results"

    opts = Mem0ConfigOptions(
        llm_provider="openai",
        llm_model="gpt-4o-mini",
        llm_api_key="sk-do-not-persist",
    )
    run_output = run_mem0_operational(
        dataset_paths=[ds_path],
        out_dir=out_dir,
        prefix="mem0_test",
        config_options=opts,
        memory_factory=lambda cfg: FakeMemory(cfg, infer_mode="empty"),
        execution_mode="injected_fake",
    )
    assert len(run_output["results"]) == 1
    assert run_output["manifest"]["status"] == "complete"
    assert run_output["manifest"]["all_datasets_complete"] is True
    assert run_output["manifest"]["completed_datasets"] == ["gold"]

    res_file = out_dir / "mem0_test_gold_system_a_mem0_operational.json"
    sum_file = out_dir / "mem0_test_mem0_summary.json"
    assert res_file.exists()
    assert sum_file.exists()

    raw_text = res_file.read_text(encoding="utf-8")
    assert "sk-do-not-persist" not in raw_text
    parsed = json.loads(raw_text)
    assert parsed["status"] == "complete"
    assert parsed["evaluation_complete"] is True
    assert parsed["outcome_attribution_complete"] is False
    assert parsed["operational_summary"]["evaluation_complete"] is True
    assert parsed["operational_summary"]["outcome_attribution_complete"] is False
    assert parsed["operational_summary"]["unattributed_empty_extraction_count"] == 2
    assert "evaluation_complete" in parsed["operational_summary"]["completeness_definitions"]
    assert "outcome_attribution_complete" in parsed["operational_summary"]["completeness_definitions"]
    assert run_output["manifest"]["all_outcomes_attributed"] is False
    assert parsed["metadata"]["execution_mode"] == "custom_factory"
    assert parsed["metadata"]["execution_mode_override"] == "injected_fake"
    assert parsed["metadata"]["mem0_telemetry_effective_enabled"] is False
    assert parsed["metadata"]["dataset_verification_status"] == "all_marked_verified_flag"
    assert "verified_gold" not in raw_text
    assert "mean_total_case_latency_ms" in parsed["operational_summary"]
    assert "mean_inference_latency_ms" in parsed["operational_summary"]
    assert "accuracy" not in parsed["operational_summary"]
    assert "macro_f1" not in parsed["operational_summary"]
    assert "confusion_matrix" not in parsed["operational_summary"]

    original_res_bytes = res_file.read_bytes()
    original_sum_bytes = sum_file.read_bytes()
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_mem0_operational(
            dataset_paths=[ds_path],
            out_dir=out_dir,
            prefix="mem0_test",
            config_options=opts,
            memory_factory=lambda cfg: FakeMemory(cfg, infer_mode="empty"),
        )
    assert res_file.read_bytes() == original_res_bytes
    assert sum_file.read_bytes() == original_sum_bytes


def test_dataset_verification_flag_terminology_never_claims_human_review() -> None:
    adapter = Mem0OperationalAdapter(memory_factory=lambda cfg: FakeMemory(cfg))

    all_true = evaluate_mem0_operational(
        adapter,
        [_make_case("t1", verified=True), _make_case("t2", label="unrelated", verified=True)],
        dataset_name="flag_true",
    )
    assert all_true["metadata"]["dataset_verification_status"] == "all_marked_verified_flag"
    assert all_true["metadata"]["all_cases_marked_verified"] is True
    assert all_true["metadata"]["verified_cases"] == 2
    assert all_true["metadata"]["unverified_cases"] == 0
    assert "not independent proof of human review" in all_true["metadata"]["verified_flag_note"]
    assert all_true["evaluation_complete"] is True
    assert all_true["outcome_attribution_complete"] is True
    assert all_true["operational_summary"]["unattributed_empty_extraction_count"] == 0

    all_false = evaluate_mem0_operational(
        adapter,
        [_make_case("f1", verified=False)],
        dataset_name="flag_false",
    )
    assert all_false["metadata"]["dataset_verification_status"] == "all_unverified_flag"
    assert all_false["metadata"]["all_cases_marked_verified"] is False
    assert all_false["metadata"]["verified_cases"] == 0
    assert all_false["metadata"]["unverified_cases"] == 1

    mixed = evaluate_mem0_operational(
        adapter,
        [_make_case("m1", verified=True), _make_case("m2", label="unrelated", verified=False)],
        dataset_name="flag_mixed",
    )
    assert mixed["metadata"]["dataset_verification_status"] == "mixed_verification_flags"
    assert mixed["metadata"]["all_cases_marked_verified"] is False
    assert mixed["metadata"]["verified_cases"] == 1
    assert mixed["metadata"]["unverified_cases"] == 1


def test_failure_accounting_marks_cleanup_parse_and_mismatch_incomplete(tmp_path: Path) -> None:
    # 1. Cleanup failure makes operational evaluation incomplete
    ds_clean = tmp_path / "clean_fail.jsonl"
    save_cases([_make_case("cf1", label="unrelated")], ds_clean)
    clean_out = evaluate_mem0_operational(
        Mem0OperationalAdapter(
            memory_factory=lambda cfg: FakeMemory(cfg, raise_on_close=OSError("handle locked"))
        ),
        [_make_case("cf1", label="unrelated")],
        dataset_name="clean_fail",
    )
    assert clean_out["status"] == "incomplete"
    assert clean_out["evaluation_complete"] is False
    assert clean_out["operational_summary"]["evaluation_complete"] is False
    assert clean_out["operational_summary"]["cleanup_failure_count"] == 1
    assert clean_out["operational_summary"]["failure_count"] == 0

    # 2. Extraction JSON parse failure makes evaluation incomplete
    parse_out = evaluate_mem0_operational(
        Mem0OperationalAdapter(
            memory_factory=lambda cfg: FakeMemory(cfg, log_parse_error_on_infer=True)
        ),
        [_make_case("pf1", label="unrelated")],
        dataset_name="parse_fail",
    )
    assert parse_out["status"] == "incomplete"
    assert parse_out["evaluation_complete"] is False
    assert parse_out["operational_summary"]["evaluation_complete"] is False
    assert parse_out["operational_summary"]["extraction_parse_failure_count"] == 1
    assert parse_out["operational_summary"]["failure_count"] == 1
    assert parse_out["operational_summary"]["unattributed_empty_extraction_count"] == 0

    # 3. Final-state mismatch makes evaluation incomplete and propagates into manifest
    ds_mis = tmp_path / "mismatch.jsonl"
    save_cases([_make_case("mm1", label="unrelated")], ds_mis)
    run_out = run_mem0_operational(
        dataset_paths=[ds_mis],
        out_dir=tmp_path / "results_mis",
        prefix="mis_exp",
        memory_factory=lambda cfg: FakeMemory(cfg, drop_from_final_store=True),
        execution_mode="injected_fake",
    )
    res_mis = run_out["results"][0]
    assert res_mis["status"] == "incomplete"
    assert res_mis["evaluation_complete"] is False
    assert res_mis["operational_summary"]["evaluation_complete"] is False
    assert res_mis["operational_summary"]["final_state_mismatch_count"] == 1
    assert res_mis["operational_summary"]["failure_count"] == 1
    assert run_out["manifest"]["status"] == "incomplete"
    assert run_out["manifest"]["all_datasets_complete"] is False
    assert run_out["manifest"]["incomplete_datasets"] == ["mismatch"]
    assert run_out["manifest"]["completed_datasets"] == []


def test_summary_manifest_write_failure_preserves_original_error_and_no_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import memval.eval.mem0_operational as op_mod

    ds1 = tmp_path / "ds1.jsonl"
    ds2 = tmp_path / "ds2.jsonl"
    save_cases([_make_case("a1", label="unrelated")], ds1)
    save_cases([_make_case("b1", label="unrelated")], ds2)

    # Case A: All datasets succeed, then summary manifest write raises PermissionError
    out_dir_a = tmp_path / "results_a"
    orig_write = op_mod._write_json_no_overwrite

    def fail_summary_write(path: Path, payload: Any) -> None:
        if path.name.endswith("_mem0_summary.json"):
            raise PermissionError("manifest directory read-only")
        orig_write(path, payload)

    monkeypatch.setattr(op_mod, "_write_json_no_overwrite", fail_summary_write)
    with pytest.raises(PermissionError, match="manifest directory read-only"):
        run_mem0_operational(
            dataset_paths=[ds1],
            out_dir=out_dir_a,
            prefix="sum_fail_a",
            memory_factory=lambda cfg: FakeMemory(cfg),
        )
    assert (out_dir_a / "sum_fail_a_ds1_system_a_mem0_operational.json").exists()
    assert not (out_dir_a / "sum_fail_a_mem0_summary.json").exists()

    # Case B: ds2 raises original RuntimeError AND manifest write also fails -> original error preserved
    out_dir_b = tmp_path / "results_b"
    orig_eval = op_mod.evaluate_mem0_operational

    def fail_ds2(adapter, cases, dataset_name, dataset_path=None, execution_mode=None):
        if dataset_name == "ds2":
            raise RuntimeError("primary ds2 evaluation crash")
        return orig_eval(
            adapter=adapter,
            cases=cases,
            dataset_name=dataset_name,
            dataset_path=dataset_path,
            execution_mode=execution_mode,
        )

    monkeypatch.setattr(op_mod, "evaluate_mem0_operational", fail_ds2)
    with pytest.raises(RuntimeError, match="primary ds2 evaluation crash") as exc_info:
        run_mem0_operational(
            dataset_paths=[ds1, ds2],
            out_dir=out_dir_b,
            prefix="sum_fail_b",
            memory_factory=lambda cfg: FakeMemory(cfg),
        )
    assert isinstance(exc_info.value.__cause__, PermissionError)
    assert (out_dir_b / "sum_fail_b_ds1_system_a_mem0_operational.json").exists()
    assert not (out_dir_b / "sum_fail_b_mem0_summary.json").exists()


def test_existing_bc_harness_remains_unmodified_and_operational() -> None:
    class EchoUnrelatedSystem:
        name = "echo_unrelated"

        def predict(self, case: Case) -> Prediction:
            return Prediction(
                case_id=case.id,
                system_name=self.name,
                label="unrelated",
                action="ADD",
                target_memory_index=None,
                reasoning="test",
            )

    cases = [_make_case("c1", label="unrelated")]
    res = evaluate_system(EchoUnrelatedSystem(), cases, dataset_name="bc_check")
    assert res["status"] == "complete"
    assert res["metrics"]["accuracy"] == 1.0


def test_reconcile_final_state_id_aware_and_duplicates() -> None:
    # Swapped (id, text) pairs must NOT reconcile even though IDs and texts both appear separately
    reconciled, status, details = _reconcile_final_state(
        initial_memories=[],
        inserted_records=[
            {"id": "inf_1", "memory": "User likes tea.", "event": "ADD"},
            {"id": "inf_2", "memory": "User likes coffee.", "event": "ADD"},
        ],
        final_memories=["User likes coffee.", "User likes tea."],
        final_record_ids=["inf_1", "inf_2"],
    )
    assert reconciled is False
    assert status == "mismatch"
    assert details[0]["reconciled"] is False
    assert details[0]["match_type"] == "id_text_mismatch"

    # Duplicate text with distinct IDs reconciles properly against each ID's own text
    reconciled_dup, status_dup, details_dup = _reconcile_final_state(
        initial_memories=["User lives in Paris."],
        inserted_records=[{"id": "inf_2", "memory": "  User lives   in Paris. ", "event": "ADD"}],
        final_memories=["User lives in Paris.", "User lives in Paris."],
        final_record_ids=["init_0", "inf_2"],
        initial_record_ids=["init_0"],
    )
    assert reconciled_dup is True
    assert status_dup == "reconciled_normalized"
    assert details_dup[0]["match_type"] == "id_and_normalized_text"

    # Missing IDs fall back explicitly to text-only multiset reconciliation
    reconciled_txt, status_txt, details_txt = _reconcile_final_state(
        initial_memories=["Old fact"],
        inserted_records=[{"id": None, "memory": "New fact", "event": "ADD"}],
        final_memories=["Old fact", "New fact"],
        final_record_ids=[None, None],
    )
    assert reconciled_txt is True
    assert status_txt == "reconciled_exact"
    assert details_txt[0]["match_type"] == "exact_text"

    # Text-only missing record reports missing_in_final
    reconciled_txt_miss, status_txt_miss, details_txt_miss = _reconcile_final_state(
        initial_memories=["Old fact"],
        inserted_records=[{"id": None, "memory": "Missing fact", "event": "ADD"}],
        final_memories=["Old fact"],
        final_record_ids=[None],
    )
    assert reconciled_txt_miss is False
    assert status_txt_miss == "mismatch"
    assert details_txt_miss[0]["match_type"] == "missing_in_final"

    # End-to-end adapter catches swapped (id, text) on final retrieval
    class TwoRecordSwappedMemory(FakeMemory):
        def add(self, messages: Any, user_id: str | None = None, infer: bool = True, **kwargs: Any) -> dict[str, Any]:
            if not infer:
                return super().add(messages, user_id=user_id, infer=False, **kwargs)
            assert user_id is not None
            self._store.setdefault(user_id, []).extend([
                {"id": "id_a", "memory": "Fact A"},
                {"id": "id_b", "memory": "Fact B"},
            ])
            return {
                "results": [
                    {"id": "id_a", "memory": "Fact A", "event": "ADD"},
                    {"id": "id_b", "memory": "Fact B", "event": "ADD"},
                ]
            }

        def get_all(self, user_id: str | None = None, filters: dict[str, Any] | None = None, limit: int | None = None, **kwargs: Any) -> dict[str, Any]:
            uid = (filters or {}).get("user_id") or user_id
            items = list(self._store.get(uid, []))
            if len(items) == 2:
                swapped = [
                    {"id": items[0]["id"], "memory": items[1]["memory"]},
                    {"id": items[1]["id"], "memory": items[0]["memory"]},
                ]
                return {"results": swapped}
            return {"results": items}

    case = _make_case("swap_1", existing=[], new_stmt="User likes tea.", label="unrelated", target_idx=None)
    swap_adapter = Mem0OperationalAdapter(memory_factory=lambda cfg: TwoRecordSwappedMemory(cfg))
    result = swap_adapter.run_case(case)
    assert result.status == "final_state_mismatch"
    assert result.reconciliation_status == "mismatch"
    assert result.insertion_reconciliation[0]["match_type"] == "id_text_mismatch"
    assert result.final_state_reconciled is False


def test_parse_failure_state_verification_distinguishes_changed_and_unchanged() -> None:
    class ParseFailMutatedMemory(FakeMemory):
        def add(self, messages: Any, user_id: str | None = None, infer: bool = True, **kwargs: Any) -> dict[str, Any]:
            if infer:
                logging.getLogger("mem0.memory.main").error("Error parsing extraction response: Expecting value")
                assert user_id is not None
                # Zero count delta, yet initial content was mutated!
                self._store[user_id] = [{"id": "mut_1", "memory": "Mutated memory"}]
                return {"results": []}
            return super().add(messages, user_id=user_id, infer=False, **kwargs)

    case = _make_case("pf_mut", existing=["Initial memory"], new_stmt="Any statement.")
    mutated_res = Mem0OperationalAdapter(memory_factory=lambda cfg: ParseFailMutatedMemory(cfg)).run_case(case)
    assert mutated_res.status == "extraction_parse_failure"
    assert mutated_res.memory_count_delta == 0
    assert mutated_res.final_state_unchanged is False
    assert mutated_res.final_state_reconciled is False
    assert mutated_res.reconciliation_status == "mismatch"

    class ParseFailUnchangedMemory(FakeMemory):
        def add(self, messages: Any, user_id: str | None = None, infer: bool = True, **kwargs: Any) -> dict[str, Any]:
            if infer:
                logging.getLogger("mem0.memory.main").error("Error parsing extraction response: Invalid JSON")
                return {"results": []}
            return super().add(messages, user_id=user_id, infer=False, **kwargs)

    unchanged_res = Mem0OperationalAdapter(memory_factory=lambda cfg: ParseFailUnchangedMemory(cfg)).run_case(case)
    assert unchanged_res.status == "extraction_parse_failure"
    assert unchanged_res.memory_count_delta == 0
    assert unchanged_res.final_state_unchanged is True
    assert unchanged_res.final_state_reconciled is True
    assert unchanged_res.reconciliation_status == "reconciled_unchanged"


def test_mem0_logger_handler_removed_when_inference_raises() -> None:
    logger = logging.getLogger("mem0.memory.main")
    handlers_before = list(logger.handlers)

    adapter = Mem0OperationalAdapter(
        memory_factory=lambda cfg: FakeMemory(
            cfg,
            raise_on_infer=openai.APITimeoutError(request=httpx.Request("POST", "https://example.test")),
        )
    )
    res = adapter.run_case(_make_case("log_err"))
    assert res.status == "llm_api_failure"
    assert logger.handlers == handlers_before


def test_close_mem0_resources_prevents_repeated_close_and_preserves_primary_failure() -> None:
    class CountingConnection:
        def __init__(self) -> None:
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1

    class CountingDb:
        def __init__(self, conn: CountingConnection) -> None:
            self.connection = conn
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1
            if self.connection is not None:
                self.connection.close()
                self.connection = None

    class CountingClient:
        def __init__(self, raise_on_close: Exception | None = None) -> None:
            self.close_calls = 0
            self.raise_on_close = raise_on_close

        def close(self) -> None:
            self.close_calls += 1
            if self.raise_on_close is not None:
                raise self.raise_on_close

    class Mem0LikeMemory:
        def __init__(self) -> None:
            self.conn = CountingConnection()
            self.db = CountingDb(self.conn)
            shared_client = CountingClient()
            self.client = shared_client
            self.vector_store = types.SimpleNamespace(client=shared_client)
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1
            if self.db is not None:
                self.db.close()
                self.db = None

    mem = Mem0LikeMemory()
    db_ref = mem.db
    conn_ref = mem.conn
    client_ref = mem.vector_store.client
    errors = _close_mem0_resources(mem)
    assert errors == []
    assert mem.close_calls == 1
    assert db_ref.close_calls == 1
    assert conn_ref.close_calls == 1
    assert client_ref.close_calls == 1

    # Primary inference failure must never be overwritten by cleanup failure
    adapter = Mem0OperationalAdapter(
        config_options=Mem0ConfigOptions(llm_provider="openai", llm_model="gpt-4o-mini", llm_api_key="sk-secret-abc"),
        memory_factory=lambda cfg: FakeMemory(
            cfg,
            raise_on_infer=openai.APITimeoutError(request=httpx.Request("POST", "https://example.test")),
            raise_on_close=RuntimeError("close failed sk-secret-abc"),
        ),
    )
    res = adapter.run_case(_make_case("primary_plus_close"))
    assert res.status == "llm_api_failure"
    assert res.error_type == "APITimeoutError"
    assert res.cleanup_ok is False
    assert res.cleanup_errors
    assert "sk-secret-abc" not in " ".join(res.cleanup_errors)


def test_get_mem0_package_version_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    assert get_mem0_package_version() == "2.2.1"

    def raise_not_found(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", raise_not_found)
    assert get_mem0_package_version() == "unavailable"


def test_post_failure_retrieval_error_recorded_and_redacted() -> None:
    class InferAndGetAllFailMemory(FakeMemory):
        def get_all(self, user_id: str | None = None, filters: dict[str, Any] | None = None, limit: int | None = None, **kwargs: Any) -> dict[str, Any]:
            if getattr(self, "_infer_attempted", False):
                raise RuntimeError("qdrant fetch error sk-secret-999")
            return super().get_all(user_id=user_id, filters=filters, limit=limit, **kwargs)

        def add(self, messages: Any, user_id: str | None = None, infer: bool = True, **kwargs: Any) -> dict[str, Any]:
            if infer:
                self._infer_attempted = True
                raise openai.APITimeoutError(request=httpx.Request("POST", "https://example.test"))
            return super().add(messages, user_id=user_id, infer=False, **kwargs)

    opts = Mem0ConfigOptions(llm_provider="openai", llm_model="gpt-4o-mini", llm_api_key="sk-secret-999")
    adapter = Mem0OperationalAdapter(config_options=opts, memory_factory=lambda cfg: InferAndGetAllFailMemory(cfg))
    res = adapter.run_case(_make_case("post_fail", existing=["Fact one."]))
    assert res.status == "llm_api_failure"
    assert res.error_type == "APITimeoutError"
    assert res.post_failure_retrieval_error is not None
    assert "RuntimeError" in res.post_failure_retrieval_error
    assert "sk-secret-999" not in res.post_failure_retrieval_error
    assert res.final_state_unchanged is None


def test_execution_provenance_cannot_override_adapter_mode() -> None:
    adapter = Mem0OperationalAdapter(memory_factory=lambda cfg: FakeMemory(cfg, infer_mode="add"))
    cases = [_make_case("prov_1", existing=[], new_stmt="User likes hiking.", label="unrelated", target_idx=None)]
    result = evaluate_mem0_operational(
        adapter=adapter,
        cases=cases,
        dataset_name="prov_ds",
        execution_mode="live_mem0",
    )
    assert result["metadata"]["execution_mode"] == "custom_factory"
    assert result["metadata"]["execution_mode_override"] == "live_mem0"
    assert result["metadata"]["uses_custom_factory"] is True
    live_adapter = Mem0OperationalAdapter(
        config_options=Mem0ConfigOptions(
            llm_provider="openai",
            llm_model="gpt-4o-mini",
            llm_api_key="sk-unused-config-check",
        )
    )
    assert live_adapter.execution_mode_label == "live_mem0"
    assert live_adapter.uses_custom_factory is False


def test_close_mem0_resources_mem0_221_lifecycle_and_db_close_exception() -> None:
    """Model mem0ai==2.2.1 close lifecycle: Memory->DB->connection, vector_store without close()."""

    class LifecycleConnection:
        def __init__(self) -> None:
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1

    class LifecycleDB:
        def __init__(
            self,
            connection: LifecycleConnection,
            raise_on_close: Exception | None = None,
        ) -> None:
            self.connection: LifecycleConnection | None = connection
            self.close_calls = 0
            self.raise_on_close = raise_on_close

        def close(self) -> None:
            self.close_calls += 1
            if self.raise_on_close is not None:
                raise self.raise_on_close
            if self.connection is not None:
                self.connection.close()
                self.connection = None

    class LifecycleClient:
        def __init__(self) -> None:
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1

    class VectorStoreNoClose:
        def __init__(self, client: LifecycleClient) -> None:
            self.client = client

    class LifecycleMemory:
        def __init__(self, db_raise_on_close: Exception | None = None) -> None:
            self._conn = LifecycleConnection()
            self.db: LifecycleDB | None = LifecycleDB(
                self._conn,
                raise_on_close=db_raise_on_close,
            )
            self._client = LifecycleClient()
            self.vector_store = VectorStoreNoClose(self._client)
            self.close_calls = 0

        def add(self, messages: Any, user_id: str | None = None, infer: bool = True, **kwargs: Any) -> dict[str, Any]:
            if infer:
                raise openai.APITimeoutError(
                    request=httpx.Request("POST", "https://example.test")
                )
            return {"results": [{"id": "seed_0", "memory": str(messages), "event": "ADD"}]}

        def get_all(
            self,
            user_id: str | None = None,
            filters: dict[str, Any] | None = None,
            top_k: int | None = None,
            **kwargs: Any,
        ) -> dict[str, Any]:
            return {"results": []}

        def close(self) -> None:
            self.close_calls += 1
            if getattr(self, "db", None) is not None:
                assert self.db is not None
                self.db.close()
                self.db = None

    mem = LifecycleMemory()
    db_ref = mem.db
    conn_ref = mem._conn
    client_ref = mem.vector_store.client
    assert not hasattr(mem.vector_store, "close")

    errors = _close_mem0_resources(mem)
    assert errors == []
    assert mem.close_calls == 1
    assert db_ref is not None and db_ref.close_calls == 1
    assert conn_ref.close_calls == 1
    assert client_ref.close_calls == 1
    assert mem.db is None
    assert db_ref.connection is None

    # Now model a DB close exception during run_case() cleanup after an inference failure
    failing_memories: list[LifecycleMemory] = []

    def failing_db_factory(_cfg: dict[str, Any]) -> LifecycleMemory:
        m = LifecycleMemory(
            db_raise_on_close=sqlite3.OperationalError("database handle locked sk-db-secret")
        )
        failing_memories.append(m)
        return m

    adapter = Mem0OperationalAdapter(
        config_options=Mem0ConfigOptions(
            llm_provider="openai",
            llm_model="gpt-4o-mini",
            llm_api_key="sk-db-secret",
        ),
        memory_factory=failing_db_factory,
    )
    res = adapter.run_case(_make_case("db_close_err", existing=[], new_stmt="Any statement.", label="unrelated", target_idx=None))
    assert res.status == "llm_api_failure"
    assert res.error_type == "APITimeoutError"
    assert res.cleanup_ok is False
    assert res.cleanup_errors
    joined_errors = " | ".join(res.cleanup_errors)
    assert "OperationalError" in joined_errors
    assert "database handle locked" in joined_errors
    assert "sk-db-secret" not in joined_errors
    assert len(failing_memories) == 1
    failing_mem = failing_memories[0]
    assert failing_mem.close_calls == 1
    # Because Memory.close() raised before clearing self.db = None, _close_mem0_resources
    # cannot assume memory.close() reached self.db.close(); it intentionally runs a
    # fallback db.close() attempt (db.close_calls == 2) and then falls through to
    # db.connection.close() so the SQLite connection still closes once without leaking.
    assert failing_mem.db is not None
    assert failing_mem.db.close_calls == 2
    assert failing_mem._conn.close_calls == 1
    assert failing_mem.vector_store.client.close_calls == 1
    assert any("memory.close() failed" in err for err in res.cleanup_errors)
    assert any("db.close() failed" in err for err in res.cleanup_errors)

def test_write_json_no_overwrite_windows_rename_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import memval.eval.mem0_operational as op_mod

    target = tmp_path / "result.json"
    real_rename = op_mod.os.rename

    def fail_link(_src: Path, _dst: Path) -> None:
        raise OSError("hard links unsupported")

    def windows_rename(src: Path, dst: Path) -> None:
        # Reproduce Windows os.rename no-overwrite behavior on every OS.
        if Path(dst).exists():
            raise FileExistsError(str(dst))
        real_rename(src, dst)

    monkeypatch.setattr(op_mod.sys, "platform", "win32")
    monkeypatch.setattr(op_mod.os, "link", fail_link)
    monkeypatch.setattr(op_mod.os, "rename", windows_rename)

    op_mod._write_json_no_overwrite(target, {"status": "complete"})

    assert json.loads(target.read_text(encoding="utf-8")) == {
        "status": "complete"
    }
    assert list(tmp_path.glob(".result.*.tmp")) == []


def test_write_json_no_overwrite_windows_fallback_preserves_racing_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import memval.eval.mem0_operational as op_mod

    target = tmp_path / "result.json"
    original_bytes = b'{"original": true}'
    real_rename = op_mod.os.rename

    def link_creates_competing_destination_then_fails(
        _src: Path,
        dst: Path,
    ) -> None:
        Path(dst).write_bytes(original_bytes)
        raise OSError("hard link failed")

    def windows_rename(src: Path, dst: Path) -> None:
        if Path(dst).exists():
            raise FileExistsError(str(dst))
        real_rename(src, dst)

    monkeypatch.setattr(op_mod.sys, "platform", "win32")
    monkeypatch.setattr(
        op_mod.os,
        "link",
        link_creates_competing_destination_then_fails,
    )
    monkeypatch.setattr(op_mod.os, "rename", windows_rename)

    with pytest.raises(FileExistsError):
        op_mod._write_json_no_overwrite(target, {"status": "new"})

    assert target.read_bytes() == original_bytes
    assert list(tmp_path.glob(".result.*.tmp")) == []
