# MemVal Research

Explicit LLM-Based Validation for Conflict-Aware Long-Term Memory in Conversational Agents.

## Objective

Compare three memory-write strategies:

- System A: Mem0
- System B: Fixed similarity-based baseline
- System C: Explicit LLM-based validator

## Environment

Python 3.11

## Setup

    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt

## Configuration

Copy .env.example to .env and configure your LLM provider.

Never commit API keys.

## Research integrity

LLM-generated cases are not considered human-verified ground truth.
