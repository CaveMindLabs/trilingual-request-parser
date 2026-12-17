"""The answer: what the person wants (the intent) and the details (the slots), as JSON.

    {"intent": "play_music", "slots": {"music_genre": ["jazz"], "house_place": ["salon"]}}

A slot always holds a list, even for one value: about 3 requests in 100 name the same kind of
detail twice ("a meeting with John and Mary"), and a program should not have to ask each time
whether it was given one value or several.
"""

import json
import re

MARKED = re.compile(r"\[\s*([a-z_]+)\s*:\s*(.*?)\s*\]")


def slots_of(marked: str) -> dict[str, list[str]]:
    """The dataset marks the details inside the sentence: "wake me up [date : friday]"."""
    slots: dict[str, list[str]] = {}
    for name, value in MARKED.findall(marked):
        slots.setdefault(name, []).append(value)
    return slots


def to_json(intent: str, slots: dict[str, list[str]]) -> str:
    return json.dumps({"intent": intent, "slots": slots}, ensure_ascii=False)


def is_clean(answer: object) -> bool:
    """The agreed shape, exactly: an intent, and slots that are lists of texts."""
    return (
        isinstance(answer, dict)
        and set(answer) == {"intent", "slots"}
        and isinstance(answer["intent"], str)
        and isinstance(answer["slots"], dict)
        and all(isinstance(v, list) and all(isinstance(x, str) for x in v) for v in answer["slots"].values())
    )


def read(text: str) -> tuple[str, dict[str, list[str]], bool]:
    """(intent, slots, clean): what a model's text says.

    Generous on purpose, so that a model is never marked wrong for its wrapping: a code fence,
    a sentence around the JSON, one value instead of a list. `clean` says whether a program
    could have used the text as it was.
    """
    try:
        answer = json.loads(text.strip())
        clean = is_clean(answer)
    except ValueError:
        answer, clean = None, False
        start = text.find("{")
        if start >= 0:
            try:
                answer, _ = json.JSONDecoder().raw_decode(text[start:])
            except ValueError:
                pass
    if not isinstance(answer, dict):
        return "", {}, False
    slots: dict[str, list[str]] = {}
    given = answer.get("slots")
    for name, value in (given.items() if isinstance(given, dict) else ()):
        values = value if isinstance(value, list) else [value]
        kept = [str(x) for x in values if isinstance(x, (str, int, float)) and str(x).strip()]
        if kept:
            slots[str(name)] = kept
    return str(answer.get("intent") or ""), slots, clean
