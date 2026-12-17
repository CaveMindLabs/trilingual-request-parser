"""How good the answers are. Plain Python, no model needed.

- intent: the share of requests whose intent is right;
- slots: the F1 score over every detail, right only when its name AND its words are right;
- whole answer: the share of requests where the intent and every detail are right;
- unusable: the share of answers that a program could not have read as they were.
"""

import collections
import math
import re


def same(value: str, language: str) -> str:
    """Capitals and spaces never count; Chinese is written without spaces."""
    return re.sub(r"\s+", "" if language == "zh" else " ", value).strip().casefold()


def pairs(slots: dict[str, list[str]], language: str) -> collections.Counter:
    return collections.Counter((name, same(value, language)) for name, values in slots.items() for value in values)


def score(rows: list[dict]) -> dict:
    """rows: each with language, intent, slots (the truth) and said_intent, said_slots, clean."""
    right_intent = whole = unusable = hits = said = true = 0
    for row in rows:
        expected, given = pairs(row["slots"], row["language"]), pairs(row["said_slots"], row["language"])
        intent = row["said_intent"].strip() == row["intent"]
        right_intent += intent
        whole += intent and expected == given
        unusable += not row["clean"]
        hits += sum((expected & given).values())
        said += sum(given.values())
        true += sum(expected.values())
    n = len(rows)
    if not n:
        return {"requests": 0}
    exact = whole / n
    return {
        "requests": n,
        "intent": round(100 * right_intent / n, 1),
        "slots": round(100 * 2 * hits / (said + true), 1) if said + true else 0.0,
        "whole": round(100 * exact, 1),
        "whole_margin": round(100 * 1.96 * math.sqrt(exact * (1 - exact) / n), 1),
        "unusable": round(100 * unusable / n, 1),
    }


def by_language(rows: list[dict]) -> dict:
    found = {"all": score(rows)}
    for language in ("en", "fr", "zh"):
        part = [row for row in rows if row["language"] == language]
        if part:
            found[language] = score(part)
    return found
