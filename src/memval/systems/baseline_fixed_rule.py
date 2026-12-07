"""System B: Fixed similarity-rule baseline using sentence-transformers."""

from __future__ import annotations

import time
from typing import Protocol, Sequence

import numpy as np

from memval.schema import LABEL_TO_ACTION, Case, MemoryLabel, Prediction


class TextEmbedder(Protocol):
    """Protocol for text embedding providers."""

    def encode(self, sentences: Sequence[str]) -> np.ndarray:
        """Encode a sequence of strings into a 2D float array."""


class SentenceTransformerEmbedder:
    """Lazy-loaded sentence-transformers wrapper for all-MiniLM-L6-v2."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, sentences: Sequence[str]) -> np.ndarray:
        model = self._get_model()
        embeddings = model.encode(
            list(sentences),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)


def _cosine_similarities(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between a 1D query vector and 2D row vectors."""
    q_norm = np.linalg.norm(query_vec)
    if q_norm == 0.0:
        return np.zeros(matrix.shape[0], dtype=np.float32)
    m_norms = np.linalg.norm(matrix, axis=1)
    denom = np.where(m_norms == 0.0, 1.0, m_norms * q_norm)
    sims = (matrix @ query_vec) / denom
    return np.where(m_norms == 0.0, 0.0, sims)


class FixedRuleBaseline:
    """System B: cosine-similarity threshold baseline (no LLM)."""

    name = "system_b_fixed_rule"

    def __init__(
        self,
        threshold: float = 0.6,
        model_name: str = "all-MiniLM-L6-v2",
        embedder: TextEmbedder | None = None,
    ) -> None:
        self.threshold = threshold
        self.model_name = model_name
        self.embedder: TextEmbedder = embedder or SentenceTransformerEmbedder(model_name)

    def predict(self, case: Case) -> Prediction:
        """Predict REPLACE (update) if max cosine similarity >= threshold, else ADD (unrelated)."""
        start = time.perf_counter()

        if not case.existing_memories:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            label: MemoryLabel = "unrelated"
            return Prediction(
                case_id=case.id,
                system_name=self.name,
                label=label,
                action=LABEL_TO_ACTION[label],
                target_memory_index=None,
                reasoning="No existing memories; predicting unrelated (ADD).",
                latency_ms=latency_ms,
                input_tokens=0,
                output_tokens=0,
            )

        texts = [case.new_statement, *case.existing_memories]
        embeddings = np.asarray(self.embedder.encode(texts), dtype=np.float32)
        new_vec = embeddings[0]
        mem_matrix = embeddings[1:]

        sims = _cosine_similarities(new_vec, mem_matrix)
        best_idx = int(np.argmax(sims))
        max_sim = float(sims[best_idx])

        if max_sim >= self.threshold:
            label = "update"
            target_idx: int | None = best_idx
            reasoning = (
                f"Max cosine similarity {max_sim:.4f} >= threshold {self.threshold:.2f} "
                f"at memory[{best_idx}]; predicting update (REPLACE)."
            )
        else:
            label = "unrelated"
            target_idx = None
            reasoning = (
                f"Max cosine similarity {max_sim:.4f} < threshold {self.threshold:.2f}; "
                "predicting unrelated (ADD)."
            )

        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return Prediction(
            case_id=case.id,
            system_name=self.name,
            label=label,
            action=LABEL_TO_ACTION[label],
            target_memory_index=target_idx,
            reasoning=reasoning,
            latency_ms=latency_ms,
            input_tokens=0,
            output_tokens=0,
        )
