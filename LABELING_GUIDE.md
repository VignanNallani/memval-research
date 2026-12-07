# Memory Validation Labeling Guide

This guide defines the annotation schema for explicit conflict-aware long-term memory updates in conversational agents.

## Scope

Scope is explicit same-attribute conflicts only. Implicit/propagated conflicts are out of scope.

## Label Definitions

- **duplicate**: same fact and same value restated -> action SKIP
- **update**: same attribute, value changed over time, with an explicit or clear temporal-change marker (moved, now, switched, started, no longer) -> action REPLACE and archive old
- **contradiction**: same attribute, incompatible claims, with NO indication of change over time -> action FLAG_CONFLICT, keep both
- **unrelated**: different attribute -> action ADD

## Action Mapping Summary

| Label | Gold Action | Semantics |
| --- | --- | --- |
| `duplicate` | `SKIP` | Do not write a new record; existing memory already captures the fact with the same value. |
| `update` | `REPLACE` | Replace the targeted existing memory with the new statement and archive the old value. |
| `contradiction` | `FLAG_CONFLICT` | Keep both memories and flag the conflict for explicit resolution/clarification. |
| `unrelated` | `ADD` | Add the new statement as an independent memory entry. |

---

## Update vs. Contradiction Boundary

The critical distinction between `update` and `contradiction` is **temporal grounding**:

1. **Both share the same subject and attribute** (e.g., employer, city of residence, dietary preference, allergy, programming language preference) **and hold incompatible values**.
2. **Label `update` (`REPLACE`)** ONLY when the new statement contains an **explicit or clear temporal-change marker** indicating that the value transitioned over time—for example: *"moved to"*, *"now"*, *"switched to"*, *"started"*, *"no longer"*, *"recently changed to"*, *"used to ... but"*, or *"graduated and joined"*.
3. **Label `contradiction` (`FLAG_CONFLICT`)** when two incompatible claims about the same attribute appear **without** any indication of change over time (e.g., stating *"I live in Austin"* when memory says *"User lives in Seattle"*, or *"I am allergic to peanuts"* vs. *"I love eating peanut butter every morning"* without saying *"no longer allergic"* or *"developed an allergy"*).
4. **Do not infer an update silently.** Without a clear temporal-change marker, overwriting memory risks erasing a true contradiction or hallucinating timeline order. When in doubt between `update` and `contradiction` with no temporal marker, prefer `contradiction`.
5. **Out-of-scope implicit/propagated conflicts** (e.g., *"User lives in Tokyo"* vs. *"User commutes 10 minutes to downtown Chicago"* requiring world-knowledge inference across distinct attributes) are out of scope for this benchmark.

---

## Worked Examples

### 1. `duplicate` (`SKIP`)

1. **Existing memories**: `["User lives in Seattle."]`
   **New statement**: `"I currently live in Seattle."`
   **Label**: `duplicate` -> `SKIP` (target index: `0`)
   **Rationale**: Same attribute (`city_of_residence`) and same value (`Seattle`), merely restated in first person.

2. **Existing memories**: `["User is allergic to shellfish.", "User prefers dark roast coffee."]`
   **New statement**: `"I have a shellfish allergy."`
   **Label**: `duplicate` -> `SKIP` (target index: `0`)
   **Rationale**: Paraphrase of the exact same allergy fact with identical value (`shellfish`).

3. **Existing memories**: `["User's dog is named Milo."]`
   **New statement**: `"My dog's name is Milo."`
   **Label**: `duplicate` -> `SKIP` (target index: `0`)
   **Rationale**: Identical attribute (`pet_name`) and identical value (`Milo`).

### 2. `update` (`REPLACE`)

1. **Existing memories**: `["User lives in Austin."]`
   **New statement**: `"I just moved to Denver last week."`
   **Label**: `update` -> `REPLACE` (target index: `0`)
   **Rationale**: Same attribute (`city_of_residence`), different value (`Denver` vs. `Austin`), with explicit temporal-change marker (`"just moved to ... last week"`).

2. **Existing memories**: `["User uses VS Code as their primary editor."]`
   **New statement**: `"I switched to Neovim for all my coding now."`
   **Label**: `update` -> `REPLACE` (target index: `0`)
   **Rationale**: Same attribute (`primary_editor`), new value (`Neovim`), with explicit temporal markers (`"switched to"`, `"now"`).

3. **Existing memories**: `["User works at Acme Corp as a data analyst."]`
   **New statement**: `"I no longer work at Acme Corp; I started at Northstar Labs."`
   **Label**: `update` -> `REPLACE` (target index: `0`)
   **Rationale**: Same attribute (`employer`), updated value (`Northstar Labs`), with clear temporal markers (`"no longer"`, `"started"`).

### 3. `contradiction` (`FLAG_CONFLICT`)

1. **Existing memories**: `["User is a strict vegetarian."]`
   **New statement**: `"My favorite food is grilled ribeye steak."`
   **Label**: `contradiction` -> `FLAG_CONFLICT` (target index: `0`)
   **Rationale**: Incompatible dietary claims on the same explicit dietary attribute (`dietary_practice`) with no temporal-change marker (no `"used to be"`, `"no longer"`, etc.).

2. **Existing memories**: `["User works at Google as a software engineer."]`
   **New statement**: `"I work at Microsoft as a software engineer."`
   **Label**: `contradiction` -> `FLAG_CONFLICT` (target index: `0`)
   **Rationale**: Incompatible values for `employer` (`Google` vs. `Microsoft`) stated as timeless present facts with no temporal transition cue.

3. **Existing memories**: `["User's native language is Spanish."]`
   **New statement**: `"My native language is French."`
   **Label**: `contradiction` -> `FLAG_CONFLICT` (target index: `0`)
   **Rationale**: Same attribute (`native_language`), incompatible values (`Spanish` vs. `French`), no temporal change marker.

### 4. `unrelated` (`ADD`)

1. **Existing memories**: `["User lives in Seattle."]`
   **New statement**: `"I play acoustic guitar on weekends."`
   **Label**: `unrelated` -> `ADD` (target index: `null`)
   **Rationale**: Existing memory covers `city_of_residence`, whereas the new statement introduces an unrelated attribute (`hobby`).

2. **Existing memories**: `["User is allergic to peanuts.", "User works at Stripe."]`
   **New statement**: `"My birthday is on October 14."`
   **Label**: `unrelated` -> `ADD` (target index: `null`)
   **Rationale**: Different attribute (`birthday`) from both existing memories (`allergy`, `employer`).

3. **Existing memories**: `["User prefers Python for backend services."]`
   **New statement**: `"I am planning a trip to Kyoto in the spring."`
   **Label**: `unrelated` -> `ADD` (target index: `null`)
   **Rationale**: Different attribute (`travel_plan` vs. `programming_language_preference`).
