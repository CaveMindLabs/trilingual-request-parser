"""Downloads the three languages and writes the examples: one request and its answer per line.

    docker compose run --rm lab python -m request_parser.prepare

Writes store/data/{train,dev,test}.jsonl, and in this folder schema.json (the exact shape of
an answer, with every name it can hold) and results/data.json (what was found in the data).
"""

import collections
import json
import pathlib
import random

from datasets import load_dataset
from huggingface_hub import snapshot_download

from .labels import slots_of, to_json
from .settings import DATA, LANGUAGES, RESULTS, ROOT, SETTINGS

PARTS = {"train": "train", "dev": "validation", "test": "test"}
COMPARE = 500  # requests of the test part, the same ones in each language, that every model answers
CHECK = 200    # requests of the dev part, the same ones in each language, read after each epoch


def rows_of(folder: pathlib.Path, part: str) -> list[dict]:
    rows = []
    for language, locale in LANGUAGES.items():
        files = sorted(str(f) for f in (folder / locale / PARTS[part]).glob("*.parquet"))
        table = load_dataset("parquet", data_files=files, split="train")
        names = table.features["intent"].names
        for row in table:
            slots = slots_of(row["annot_utt"])
            request = row["utt"].strip()
            wrong = [v for values in slots.values() for v in values if v not in request]
            if wrong:
                raise SystemExit(f"{locale} {row['id']}: a detail is not in the request: {wrong}")
            rows.append({"id": row["id"], "language": language, "request": request, "intent": names[row["intent"]], "slots": slots})
    return rows


def write(part: str, rows: list[dict]) -> None:
    (DATA / f"{part}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def read(part: str) -> list[dict]:
    return [json.loads(line) for line in (DATA / f"{part}.jsonl").read_text(encoding="utf-8").splitlines()]


def schema(intents: list[str], slot_names: list[str]) -> dict:
    values = {"type": "array", "items": {"type": "string"}, "minItems": 1}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "One request, as an instruction for software",
        "type": "object",
        "properties": {
            "intent": {"enum": intents},
            "slots": {"type": "object", "properties": {name: values for name in slot_names}, "additionalProperties": False},
        },
        "required": ["intent", "slots"],
        "additionalProperties": False,
    }


def main() -> None:
    wanted = [f"{locale}/*" for locale in LANGUAGES.values()]
    folder = pathlib.Path(snapshot_download(SETTINGS["data"]["name"], repo_type="dataset", revision=SETTINGS["data"]["revision"], allow_patterns=wanted))
    DATA.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    parts = {part: rows_of(folder, part) for part in PARTS}

    home = collections.defaultdict(set)  # a request and its translations must stay in one part
    for part, rows in parts.items():
        for row in rows:
            home[row["id"]].add(part)
    if any(len(found) > 1 for found in home.values()):
        raise SystemExit("a request is in two parts at once")

    seen = {(row["language"], row["request"]) for row in parts["train"]}
    pick = random.Random(SETTINGS["training"]["seed"])
    for part, mark, count in (("test", "compare", COMPARE), ("dev", "check", CHECK)):
        chosen = set(pick.sample(sorted({row["id"] for row in parts[part]}, key=int), count))
        for row in parts[part]:
            row["seen"] = (row["language"], row["request"]) in seen
            row[mark] = row["id"] in chosen
    for part, rows in parts.items():
        write(part, rows)

    everything = [row for rows in parts.values() for row in rows]
    intents = sorted({row["intent"] for row in everything})
    slot_names = sorted({name for row in everything for name in row["slots"]})
    (ROOT / "schema.json").write_text(json.dumps(schema(intents, slot_names), indent=2) + "\n", encoding="utf-8")

    facts = {"intents": len(intents), "slot_names": len(slot_names), "languages": {}}
    for language in LANGUAGES:
        mine = {part: [r for r in rows if r["language"] == language] for part, rows in parts.items()}
        every = [r for rows in mine.values() for r in rows]
        facts["languages"][language] = {
            **{part: len(rows) for part, rows in mine.items()},
            "without_slots_percent": round(100 * sum(not r["slots"] for r in every) / len(every), 1),
            "same_slot_twice_percent": round(100 * sum(any(len(v) > 1 for v in r["slots"].values()) for r in every) / len(every), 1),
            "test_seen_word_for_word_in_training_percent": round(100 * sum(r["seen"] for r in mine["test"]) / len(mine["test"]), 1),
        }
    (RESULTS / "data.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(facts, indent=2))
    for language in LANGUAGES:
        row = next(r for r in parts["train"] if r["language"] == language and len(r["slots"]) > 1)
        print(f"{row['request']}\n  {to_json(row['intent'], row['slots'])}")


if __name__ == "__main__":
    main()
