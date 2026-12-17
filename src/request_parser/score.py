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


def mistakes(rows: list[dict], intents: list[str], slot_names: list[str]) -> dict:
    """What kind of mistake, in numbers of answers."""
    wrong_intent = [r for r in rows if r["said_intent"].strip() != r["intent"]]
    wrong_detail = [r for r in rows if r["said_intent"].strip() == r["intent"] and pairs(r["slots"], r["language"]) != pairs(r["said_slots"], r["language"])]
    copied = lambda r: all(same(v, "zh") in same(r["request"], "zh") for values in r["said_slots"].values() for v in values)
    return {
        "answers": len(rows),
        "wrong_intent": len(wrong_intent),
        "right_intent_wrong_details": len(wrong_detail),
        "intent_not_in_the_list": sum(r["said_intent"].strip() not in intents for r in rows),
        "slot_name_not_in_the_list": sum(any(name not in slot_names for name in r["said_slots"]) for r in rows),
        "value_not_in_the_request": sum(not copied(r) for r in rows),
    }


def by_language(rows: list[dict]) -> dict:
    found = {"all": score(rows)}
    for language in ("en", "fr", "zh"):
        part = [row for row in rows if row["language"] == language]
        if part:
            found[language] = score(part)
    return found
