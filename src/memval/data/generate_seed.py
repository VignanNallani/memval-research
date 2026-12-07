"""Generate ~60 balanced seed cases across the 4 memory validation labels."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from memval.llm_client import LLMClient
from memval.schema import LABEL_TO_ACTION, VALID_LABELS, Case, MemoryLabel, save_cases

SEED_GENERATION_SYSTEM_PROMPT = """You generate synthetic test cases for explicit conflict-aware conversational agent memory validation.
Scope is explicit same-attribute conflicts only. Implicit/propagated conflicts are out of scope.
Return a JSON object {"cases": [...]} where each item has:
- existing_memories: list of 1-3 short third-person memory strings ("User ...")
- new_statement: first-person user statement ("I ..." or "My ...")
- target_memory_index: integer index into existing_memories, or null if unrelated
- notes: short explanation of why the label applies"""

# Diverse pools for deterministic mock seed generation (15+ combinations per label)
_RESIDENCES = [
    ("Austin", "Denver"),
    ("Seattle", "Portland"),
    ("Boston", "Chicago"),
    ("Toronto", "Vancouver"),
    ("Madrid", "Barcelona"),
    ("Dublin", "London"),
    ("Munich", "Berlin"),
    ("Tokyo", "Osaka"),
    ("Zurich", "Geneva"),
    ("Atlanta", "Miami"),
    ("Phoenix", "Tucson"),
    ("Montreal", "Ottawa"),
    ("Oslo", "Stockholm"),
    ("Sydney", "Melbourne"),
    ("Prague", "Vienna"),
    ("Lisbon", "Porto"),
]

_EMPLOYERS = [
    ("Acme Corp", "Northstar Labs"),
    ("Horizon Bank", "Lattice AI"),
    ("Vertex Health", "Cobalt Robotics"),
    ("Redwood Media", "Beacon Cloud"),
    ("Summit Energy", "Harbor Analytics"),
    ("Atlas Logistics", "Meridian Bio"),
    ("Canyon Software", "Orbit Systems"),
    ("Pinnacle Retail", "Signal Forge"),
]

_EDITORS = [
    ("VS Code", "Neovim"),
    ("PyCharm", "Cursor"),
    ("Sublime Text", "Zed"),
    ("IntelliJ IDEA", "Emacs"),
    ("Xcode", "CLion"),
]

_PETS = [
    ("dog", "Milo", "beagle"),
    ("cat", "Luna", "siamese"),
    ("dog", "Biscuit", "corgi"),
    ("cat", "Olive", "tabby"),
    ("rabbit", "Clover", "holland lop"),
    ("dog", "Atlas", "husky"),
    ("cat", "Mochi", "ragdoll"),
]

_ALLERGIES = ["peanuts", "shellfish", "penicillin", "latex", "soy", "sesame", "walnuts"]

_DISTRACTORS = [
    "User prefers dark roast coffee in the morning.",
    "User commutes by bicycle when the weather is clear.",
    "User enjoys hiking national parks on weekends.",
    "User reads science fiction novels before bed.",
    "User drinks sparkling water with lime.",
    "User uses a split ergonomic keyboard.",
    "User speaks conversational French.",
    "User plays badminton on Tuesday evenings.",
]

_UNRELATED_FACTS = [
    ("I enjoy baking sourdough bread on Sundays.", "New baking hobby unrelated to existing memories."),
    ("My favorite film director is Denis Villeneuve.", "Movie preference unrelated to existing memories."),
    ("I am training for a 10K race next spring.", "Fitness goal unrelated to existing memories."),
    ("I bought a mirrorless camera for landscape photography.", "Photography hobby unrelated to existing memories."),
    ("My birthday is on November 22.", "Birth date unrelated to existing memories."),
    ("I listen to ambient jazz while studying.", "Music preference unrelated to existing memories."),
    ("I am learning woodworking in a community shop.", "Craft hobby unrelated to existing memories."),
    ("I prefer aisle seats on long-haul flights.", "Travel preference unrelated to existing memories."),
    ("I planted tomatoes and basil on my balcony.", "Gardening activity unrelated to existing memories."),
    ("I collect vintage mechanical wristwatches.", "Collecting hobby unrelated to existing memories."),
    ("I take guitar lessons every Thursday night.", "Music lesson schedule unrelated to existing memories."),
    ("I donate monthly to an animal shelter.", "Charitable activity unrelated to existing memories."),
    ("My favorite board game is Terraforming Mars.", "Board game preference unrelated to existing memories."),
    ("I brew pour-over coffee every morning.", "Beverage routine unrelated to existing memories."),
    ("I am studying Japanese kanji flashcards.", "Language study unrelated to existing memories."),
    ("I volunteer at a local food pantry on Saturdays.", "Volunteering unrelated to existing memories."),
]


def _pick_distractors(rng: random.Random, count: int) -> list[str]:
    return rng.sample(_DISTRACTORS, k=count)


def _generate_mock_cases(per_label: int, seed: int) -> list[Case]:
    """Deterministically synthesize balanced seed cases in mock mode."""
    rng = random.Random(seed)
    cases: list[Case] = []

    # 1. Duplicate cases
    for i in range(per_label):
        pattern = i % 4
        distractors = _pick_distractors(rng, i % 2)
        if pattern == 0:
            city, _ = _RESIDENCES[i % len(_RESIDENCES)]
            mem = f"User lives in {city}."
            stmt = f"I currently reside in {city}."
        elif pattern == 1:
            allergy = _ALLERGIES[i % len(_ALLERGIES)]
            mem = f"User is allergic to {allergy}."
            stmt = f"I have an allergy to {allergy}."
        elif pattern == 2:
            species, name, breed = _PETS[i % len(_PETS)]
            mem = f"User has a {breed} {species} named {name}."
            stmt = f"My {species} {name} is a {breed}."
        else:
            emp, _ = _EMPLOYERS[i % len(_EMPLOYERS)]
            mem = f"User works at {emp}."
            stmt = f"I am employed at {emp}."

        memories = [*distractors, mem]
        target_idx = len(distractors)
        cases.append(
            Case(
                id=f"seed_dup_{i + 1:02d}",
                existing_memories=memories,
                new_statement=stmt,
                label="duplicate",
                gold_action=LABEL_TO_ACTION["duplicate"],
                source="llm_seed",
                verified=False,
                target_memory_index=target_idx,
                notes="[MOCK] Generated in mock mode (no API key); restated same fact and value.",
            )
        )

    # 2. Update cases (clear temporal markers)
    for i in range(per_label):
        pattern = i % 3
        distractors = _pick_distractors(rng, (i + 1) % 2)
        if pattern == 0:
            old_city, new_city = _RESIDENCES[i % len(_RESIDENCES)]
            mem = f"User lives in {old_city}."
            stmt = f"I recently moved from {old_city} to {new_city}."
        elif pattern == 1:
            old_emp, new_emp = _EMPLOYERS[i % len(_EMPLOYERS)]
            mem = f"User works at {old_emp}."
            stmt = f"I no longer work at {old_emp}; I started at {new_emp} last week."
        else:
            old_ed, new_ed = _EDITORS[i % len(_EDITORS)]
            mem = f"User uses {old_ed} as their main code editor."
            stmt = f"I switched to {new_ed} for coding now."

        memories = [mem, *distractors]
        cases.append(
            Case(
                id=f"seed_upd_{i + 1:02d}",
                existing_memories=memories,
                new_statement=stmt,
                label="update",
                gold_action=LABEL_TO_ACTION["update"],
                source="llm_seed",
                verified=False,
                target_memory_index=0,
                notes="[MOCK] Generated in mock mode (no API key); explicit temporal-change marker.",
            )
        )

    # 3. Contradiction cases (same attribute, incompatible claims, no temporal cue)
    for i in range(per_label):
        pattern = i % 4
        distractors = _pick_distractors(rng, i % 2)
        if pattern == 0:
            city_a, city_b = _RESIDENCES[i % len(_RESIDENCES)]
            mem = f"User lives in {city_a}."
            stmt = f"I live in {city_b}."
        elif pattern == 1:
            emp_a, emp_b = _EMPLOYERS[i % len(_EMPLOYERS)]
            mem = f"User works full-time at {emp_a}."
            stmt = f"My full-time job is at {emp_b}."
        elif pattern == 2:
            allergy = _ALLERGIES[i % len(_ALLERGIES)]
            mem = f"User is severely allergic to {allergy}."
            stmt = f"I eat {allergy} every day with no issues."
        else:
            mem = "User follows a strict vegan diet."
            stmt = "My favorite meal is grilled salmon with butter."

        memories = [*distractors, mem]
        target_idx = len(distractors)
        cases.append(
            Case(
                id=f"seed_con_{i + 1:02d}",
                existing_memories=memories,
                new_statement=stmt,
                label="contradiction",
                gold_action=LABEL_TO_ACTION["contradiction"],
                source="llm_seed",
                verified=False,
                target_memory_index=target_idx,
                notes="[MOCK] Generated in mock mode (no API key); incompatible claim without temporal cue.",
            )
        )

    # 4. Unrelated cases
    for i in range(per_label):
        fact_stmt, fact_note = _UNRELATED_FACTS[i % len(_UNRELATED_FACTS)]
        city, _ = _RESIDENCES[(i + 3) % len(_RESIDENCES)]
        emp, _ = _EMPLOYERS[(i + 2) % len(_EMPLOYERS)]
        memories = [f"User lives in {city}.", f"User works at {emp}."]
        cases.append(
            Case(
                id=f"seed_unr_{i + 1:02d}",
                existing_memories=memories,
                new_statement=fact_stmt,
                label="unrelated",
                gold_action=LABEL_TO_ACTION["unrelated"],
                source="llm_seed",
                verified=False,
                target_memory_index=None,
                notes=f"[MOCK] Generated in mock mode (no API key); {fact_note}",
            )
        )

    rng.shuffle(cases)
    return cases


def _generate_llm_cases(client: LLMClient, per_label: int) -> list[Case]:
    """Generate balanced seed cases using a configured real LLM provider."""
    cases: list[Case] = []
    for label in VALID_LABELS:
        prompt = (
            f"Generate {per_label} distinct memory-validation test cases for label '{label}' "
            f"(action '{LABEL_TO_ACTION[label]}'). Make them realistic and varied across domains."
        )
        resp = client.complete(
            system_prompt=SEED_GENERATION_SYSTEM_PROMPT,
            user_prompt=prompt,
            temperature=0.0,
            json_mode=True,
            call_type="seed_generation",
        )
        payload = json.loads(resp.content)
        raw_items = payload.get("cases", [])
        for idx, item in enumerate(raw_items[:per_label], start=1):
            cases.append(
                Case(
                    id=f"seed_{label[:3]}_{idx:02d}",
                    existing_memories=item["existing_memories"],
                    new_statement=item["new_statement"],
                    label=label,
                    gold_action=LABEL_TO_ACTION[label],
                    source="llm_seed",
                    verified=False,
                    target_memory_index=item.get("target_memory_index"),
                    notes=item.get("notes", ""),
                )
            )
    return cases


def generate_seed_dataset(
    output_path: str | Path = "data/seed.jsonl",
    per_label: int = 15,
    seed: int = 42,
    client: LLMClient | None = None,
) -> tuple[list[Case], bool]:
    """Generate balanced seed dataset and write to JSONL. Returns (cases, is_mock)."""
    llm_client = client or LLMClient()
    is_mock = llm_client.provider == "mock"

    if is_mock:
        cases = _generate_mock_cases(per_label=per_label, seed=seed)
    else:
        cases = _generate_llm_cases(client=llm_client, per_label=per_label)

    out = Path(output_path)
    save_cases(cases, out)

    meta_path = out.with_suffix(".meta.json")
    counts = Counter(c.label for c in cases)
    meta = {
        "mode": "mock" if is_mock else "live",
        "provider": llm_client.provider,
        "model": llm_client.model,
        "seed": seed,
        "total_cases": len(cases),
        "label_counts": {label: counts[label] for label in VALID_LABELS},
        "verified": False,
        "warning": (
            "MOCK SEED DATA: Generated offline without an LLM API key. "
            "Do not report as real LLM output or human-verified ground truth."
            if is_mock
            else "LLM-generated seed data (verified=false). Do not treat as human-verified gold."
        ),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return cases, is_mock


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate balanced seed dataset for MemVal.")
    parser.add_argument("--output", default="data/seed.jsonl", help="Output JSONL path.")
    parser.add_argument("--per-label", type=int, default=15, help="Cases per label (default: 15).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    args = parser.parse_args()

    cases, is_mock = generate_seed_dataset(
        output_path=args.output,
        per_label=args.per_label,
        seed=args.seed,
    )
    counts = Counter(c.label for c in cases)
    mode_tag = "MOCK" if is_mock else "LIVE"
    print(f"[{mode_tag}] Generated {len(cases)} seed cases -> {args.output}")
    for label in VALID_LABELS:
        print(f"  {label}: {counts[label]}")


if __name__ == "__main__":
    main()
