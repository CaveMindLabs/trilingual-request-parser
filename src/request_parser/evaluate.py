"""Asks a model the test requests, which training never saw, and scores its answers.

    docker compose run --rm lab python -m request_parser.evaluate base
    docker compose run --rm lab python -m request_parser.evaluate base-nearest
    docker compose run --rm lab python -m request_parser.evaluate ours --run first
    docker compose run --rm lab python -m request_parser.evaluate published

base          the base model, told every name and the rules, with two examples per language;
base-nearest  the same, with the 8 training requests closest to each one as its examples;
ours          the base model after training, told one short sentence;
published     the same, from the files brought by `sync pull`: the figures must be the same.

The two base models answer the same 500 requests in each language; ours answers these too, and
then the whole test part.
"""

import argparse
import datetime
import json
import random
import time

import torch

from .labels import read as read_answer
from .nearest import Nearest
from .prepare import read
from .prompt import for_the_base_model, ours
from .run_model import answers, device, load
from .score import by_language, mistakes
from .settings import LANGUAGES, RELEASE, RESULTS, ROOT, RUNS, SETTINGS, base


def best(run: str) -> dict:
    return json.loads((RUNS / run / "best.json").read_text(encoding="utf-8"))


def names() -> tuple[list[str], list[str]]:
    shape = json.loads((ROOT / "schema.json").read_text(encoding="utf-8"))["properties"]
    return shape["intent"]["enum"], list(shape["slots"]["properties"])


def prompts_for(who: str, rows: list[dict], tokenizer) -> list[str]:
    if who in ("ours", "published"):
        return [ours(row["request"]) for row in rows]
    intents, slot_names = names()
    train = read("train")
    chat = lambda messages: tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if who == "base":
        pick = random.Random(SETTINGS["training"]["seed"])
        shown = [row for language in LANGUAGES for row in pick.sample([r for r in train if r["language"] == language and r["slots"]], 2)]
        return [chat(for_the_base_model(row["request"], intents, slot_names, shown)) for row in rows]
    close = {language: Nearest([r for r in train if r["language"] == language]) for language in LANGUAGES}
    return [chat(for_the_base_model(row["request"], intents, slot_names, close[row["language"]].to(row["request"], 8))) for row in rows]


def scores(rows: list[dict], trained: bool) -> dict:
    found = {"compare": by_language([row for row in rows if row["compare"]])}
    if trained:
        found["whole_test"] = by_language(rows)
        found["whole_test_without_seen"] = by_language([row for row in rows if not row["seen"]])
        found["mistakes"] = mistakes(rows, *names())
    return found


def main() -> None:
    ask = argparse.ArgumentParser()
    ask.add_argument("who", choices=("base", "base-nearest", "ours", "published"))
    ask.add_argument("--run", default="first", help="the training run, for ours")
    ask.add_argument("--batch", type=int)
    ask.add_argument("--limit", type=int, help="only the first N requests of each language: to try the script")
    ask.add_argument("--again", action="store_true", help="score the saved answers again, without the model")
    given = ask.parse_args()

    trained = given.who in ("ours", "published")
    out = RUNS / "answers"
    out.mkdir(parents=True, exist_ok=True)
    label = given.who if given.who != "ours" else f"ours-{given.run}"
    where = RESULTS / f"{given.who}.json" if not given.limit else out / f"{label}-try.json"
    if given.again:
        rows = [json.loads(line) for line in (out / f"{label}.jsonl").read_text(encoding="utf-8").splitlines()]
        found = json.loads(where.read_text(encoding="utf-8")) | scores(rows, trained)
        where.write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(found, indent=2))
        return
    rows = read("test")
    if not trained:
        rows = [row for row in rows if row["compare"]]
    if given.limit:
        rows = [row for language in LANGUAGES for row in [r for r in rows if r["language"] == language][: given.limit]]
    chosen = best(given.run) if given.who == "ours" else None
    model, tokenizer = load(
        adapter=str(RUNS / given.run / f"epoch-{chosen['epoch']}") if chosen else None,
        folder=str(RELEASE / "model") if given.who == "published" else None,
    )
    prompts = prompts_for(given.who, rows, tokenizer)

    started, shown = time.time(), [0.0]

    def say(done: int, total: int) -> None:
        if time.time() - shown[0] > 30 or done == total:
            shown[0] = time.time()
            print(f"{done} of {total} answered, {time.time() - started:.0f} s", flush=True)

    texts = answers(model, tokenizer, prompts, batch=given.batch or (64 if trained else 8), say=say)
    spent = time.time() - started
    for row, text in zip(rows, texts):
        row["said"] = text
        row["said_intent"], row["said_slots"], row["clean"] = read_answer(text)

    (out / f"{label}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    found = {
        "who": given.who,
        "base": {k: str(v) for k, v in base().items()},
        "seconds_per_request": round(spent / len(rows), 3),
        "machine": torch.cuda.get_device_name(0) if device() == "cuda" else "processor",
        "date": datetime.date.today().isoformat(),
    }
    if chosen:
        found["run"], found["epoch"] = given.run, chosen["epoch"]
    found |= scores(rows, trained)
    where.write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(found, indent=2))


if __name__ == "__main__":
    main()
