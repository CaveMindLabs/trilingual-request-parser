"""Teaches the base model the task, by LoRA: the base stays as it is, small added weights learn.

    docker compose run --rm lab python -m request_parser.train --run first
    docker compose run --rm lab python -m request_parser.train --run trial --steps 60

Only the answer counts in the loss, never the request. After each epoch the model answers 200
requests per language of the dev part, and the best epoch is kept: the test part plays no role
in any choice. Writes store/runs/<run>/: epoch-1, epoch-2 ..., best.json and log.jsonl.
"""

import argparse
import json
import math
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .labels import read as read_answer, to_json
from .prepare import read
from .prompt import END, ours
from .run_model import answers, device
from .score import by_language
from .settings import RUNS, SETTINGS, base


def encode(tokenizer, row: dict) -> tuple[list[int], int]:
    """(the request then the answer, where the answer starts)"""
    question = tokenizer(ours(row["request"]), add_special_tokens=False)["input_ids"]
    answer = tokenizer(to_json(row["intent"], row["slots"]) + END, add_special_tokens=False)["input_ids"]
    return question + answer, len(question)


def batches(lengths: list[int], size: int, room: int, pick: random.Random) -> list[list[int]]:
    """Requests of a similar length together, so that little is spent on padding; in random order.
    A step never holds more than `room` pieces of words, padding included: one long request must
    not fill the card by itself."""
    order = list(range(len(lengths)))
    pick.shuffle(order)
    found = []
    for start in range(0, len(order), 50 * size):
        block = sorted(order[start : start + 50 * size], key=lambda i: lengths[i])
        while block:
            part = [block.pop()]
            while block and len(part) < size and (len(part) + 1) * lengths[part[0]] <= room:
                part.append(block.pop())
            found.append(part)
    pick.shuffle(found)
    return found


def loss_of(model, examples: list[tuple[list[int], int]], pad: int) -> torch.Tensor:
    width = max(len(tokens) for tokens, _ in examples)
    ids = torch.full((len(examples), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    counts = torch.zeros_like(ids, dtype=torch.bool)
    for line, (tokens, start) in enumerate(examples):
        ids[line, : len(tokens)] = torch.tensor(tokens)
        mask[line, : len(tokens)] = 1
        counts[line, start : len(tokens)] = True
    ids, mask, counts = ids.to(model.device), mask.to(model.device), counts.to(model.device)
    inside = model.get_base_model()
    with torch.autocast(model.device.type, dtype=torch.bfloat16):
        hidden = inside.model(input_ids=ids, attention_mask=mask).last_hidden_state
        # The vocabulary has 150,000 entries: only the answer's places are compared to it.
        guesses = inside.lm_head(hidden[:, :-1][counts[:, 1:]])
    return torch.nn.functional.cross_entropy(guesses.float(), ids[:, 1:][counts[:, 1:]])


def check(model, tokenizer, rows: list[dict]) -> dict:
    model.eval()
    model.config.use_cache = True
    texts = answers(model, tokenizer, [ours(row["request"]) for row in rows])
    model.config.use_cache = False
    model.train()
    read_rows = []
    for row, text in zip(rows, texts):
        intent, slots, clean = read_answer(text)
        read_rows.append({**row, "said_intent": intent, "said_slots": slots, "clean": clean})
    return by_language(read_rows)


def main() -> None:
    plan, lora = SETTINGS["training"], SETTINGS["lora"]
    ask = argparse.ArgumentParser()
    ask.add_argument("--run", required=True, help="a name for this run")
    ask.add_argument("--steps", type=int, help="stop after N steps: to measure the time and the memory")
    ask.add_argument("--rows", type=int, help="only N examples: to try the script")
    ask.add_argument("--change", action="append", default=[], metavar="NAME=VALUE", help="another value for one setting, for this run")
    given = ask.parse_args()
    for change in given.change:
        name, _, value = change.partition("=")
        group = plan if name in plan else lora
        group[name] = type(group[name])(json.loads(value))
    torch.manual_seed(plan["seed"])
    pick = random.Random(plan["seed"])
    home = RUNS / given.run
    home.mkdir(parents=True, exist_ok=True)
    log = (home / "log.jsonl").open("w", encoding="utf-8")

    def note(**facts) -> None:
        log.write(json.dumps(facts) + "\n")
        log.flush()
        print(" | ".join(f"{k} {v}" for k, v in facts.items()), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(**base())
    extra = {"dtype": torch.bfloat16 if device() == "cuda" else torch.float32}
    if plan["four_bit"]:
        from transformers import BitsAndBytesConfig

        extra["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        extra["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(**base(), **extra)
    if not plan["four_bit"]:
        model = model.to(device())
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=lora["rank"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"], target_modules=lora["modules"], task_type="CAUSAL_LM"))
    learned = [p for p in model.parameters() if p.requires_grad]
    model.train()

    rows = read("train")
    if given.rows:
        rows = pick.sample(rows, given.rows)
    examples = [encode(tokenizer, row) for row in rows]
    lengths = [len(tokens) for tokens, _ in examples]
    dev = [row for row in read("dev") if row["check"]]
    if given.rows:
        dev = dev[:: max(1, len(dev) // 6)][:6]
    epochs = [batches(lengths, plan["batch"], plan["room"], pick) for _ in range(plan["epochs"])]
    total = min(given.steps or 10**9, sum(len(e) for e in epochs))
    climb = max(1, round(total * plan["warmup"]))
    optimizer = torch.optim.AdamW(learned, lr=plan["learning_rate"], weight_decay=plan["weight_decay"])
    pace = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: (s + 1) / climb if s < climb else 0.5 * (1 + math.cos(math.pi * (s - climb) / max(1, total - climb))))
    note(settings=plan, lora=lora)
    note(examples=len(examples), pieces=sum(lengths), steps=total, learned_weights=sum(p.numel() for p in learned))

    step, started, window, best = 0, time.time(), [], None
    pieces = 0
    for number, epoch in enumerate(epochs, 1):
        for part in epoch:
            loss = loss_of(model, [examples[i] for i in part], tokenizer.pad_token_id)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(learned, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            pace.step()
            step += 1
            window.append(loss.detach())
            pieces += sum(lengths[i] for i in part)
            if step % 50 == 0 or step == total:
                spent = time.time() - started
                memory = round(torch.cuda.max_memory_allocated() / 2**30, 2) if device() == "cuda" else 0
                note(step=step, loss=round(torch.stack(window).mean().item(), 4), pieces_per_second=round(pieces / spent), minutes=round(spent / 60, 1), minutes_left=round(spent / step * (total - step) / 60, 1), memory_gb=memory)
                window = []
            if step == total:
                break
        if given.steps and step == total:
            note(trial="done")
            return
        model.save_pretrained(home / f"epoch-{number}")
        found = check(model, tokenizer, dev)
        note(epoch=number, dev=found)
        if best is None or found["all"]["whole"] > best["dev"]["all"]["whole"]:
            best = {"epoch": number, "dev": found}
            (home / "best.json").write_text(json.dumps(best, indent=2) + "\n", encoding="utf-8")
    note(done=True, best_epoch=best["epoch"], minutes=round((time.time() - started) / 60, 1))


if __name__ == "__main__":
    main()
