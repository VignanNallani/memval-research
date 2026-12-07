# MemVal Research

Explicit LLM-Based Validation for Conflict-Aware Long-Term Memory in Conversational Agents.

## Objective

Compare three memory-write strategies on a labeled conflict-aware memory dataset using the same base LLM:

- **System A**: Mem0 as-is (`mem0_adapter.py`, currently a documented stub)
- **System B**: Fixed similarity-based baseline (`sentence-transformers/all-MiniLM-L6-v2` + cosine threshold, no LLM)
- **System C**: Explicit LLM-based validator (`{label, target_memory_index, reasoning}` JSON output)

## Environment

- Python 3.11 (`.venv`)
- Dependencies in `requirements.txt` / `pyproject.toml`

## Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-deps
```

## Configuration

Copy `.env.example` to `.env` and configure your LLM provider:

```powershell
Copy-Item .env.example .env
```

Environment variables:

- `LLM_PROVIDER`: `mock` (default, no API key needed), `openai`, `openrouter`, or `gemini`
- `LLM_MODEL`: model identifier for the chosen provider (e.g., `gpt-4o-mini`, `gemini-2.0-flash`)
- `LLM_API_KEY`: API key for non-mock providers

Never commit `.env` or API keys.

## Running Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```

## Running the Evaluation Harness

```powershell
.\.venv\Scripts\python.exe -m memval.eval.harness --dataset data/gold_manual.jsonl --systems B C
```

## Research Integrity

LLM-generated seed cases (`verified=false`) are never treated as human-verified ground truth. Mock-mode runs are explicitly labeled as `mock` in output logs and reports.
