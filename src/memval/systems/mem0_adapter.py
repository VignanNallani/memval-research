"""System A: Mem0 adapter stub.

Documents the mapping between Mem0's native memory operations and MemVal labels.

Mem0 Operation -> MemVal Label / Action Mapping
---------------------------------------------
Mem0's `Memory.add(...)` internally extracts candidate facts and asks an LLM to emit
one of four events per memory item:
- `ADD`    -> `unrelated` / `ADD`
    - `UPDATE` -> `update` / `REPLACE` (Note: Mem0 does not natively distinguish a
                  temporally grounded update from a silent contradiction; both often
                  collapse into `UPDATE` or `DELETE`+`ADD`.)
- `DELETE` -> `contradiction` or `update` (ambiguous without conflict flagging;
                  for baseline mapping, map `DELETE` -> `update` / `REPLACE` unless
                  explicitly preserved, which highlights Mem0's conflict blind spot)
- `NONE`   -> `duplicate` / `SKIP`

TODO (Day 2+):
- Instantiate `mem0.Memory.from_config(...)` using the same base LLM configured in `.env`.
- Seed an isolated ephemeral user/session store with `case.existing_memories`.
- Call `memory.add(case.new_statement, user_id=...)` and inspect returned event metadata.
- Translate the Mem0 event (`ADD`, `UPDATE`, `DELETE`, `NONE`) into `Prediction`.
"""

from __future__ import annotations

from memval.schema import Case, MemoryAction, MemoryLabel, Prediction

MEM0_EVENT_TO_LABEL: dict[str, MemoryLabel] = {
    "ADD": "unrelated",
    "UPDATE": "update",
    "DELETE": "update",
    "NONE": "duplicate",
}

MEM0_EVENT_TO_ACTION: dict[str, MemoryAction] = {
    "ADD": "ADD",
    "UPDATE": "REPLACE",
    "DELETE": "REPLACE",
    "NONE": "SKIP",
}


class Mem0Adapter:
    """Stub adapter for System A (Mem0 as-is)."""

    name = "system_a_mem0"

    def predict(self, case: Case) -> Prediction:
        """Predict memory-write action via Mem0 (not yet implemented)."""
        raise NotImplementedError(
            "System A (Mem0Adapter) is a stub on Day 1. "
            "See module docstring for the ADD/UPDATE/DELETE/NONE mapping and TODO items."
        )
