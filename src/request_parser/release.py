"""Puts the trained model together, ready to publish: one folder that any usual tool can load.

    docker compose run --rm lab python -m request_parser.release --run first

store/release/model gets the base model with the learned weights added in, the tokenizer with
this model's own chat template (a program sends the request alone), the shape of the answers,
and the card; store/release/data gets the examples and their card.
"""

import argparse
import shutil

from transformers import GenerationConfig

from .evaluate import best
from .prompt import CHAT_TEMPLATE, END
from .run_model import load
from .settings import DATA, RELEASE, ROOT, RUNS


def main() -> None:
    ask = argparse.ArgumentParser()
    ask.add_argument("--run", default="first")
    given = ask.parse_args()
    adapter = RUNS / given.run / f"epoch-{best(given.run)['epoch']}"
    model, tokenizer = load(adapter=str(adapter))
    out = RELEASE / "model"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    end = tokenizer.convert_tokens_to_ids(END)
    model.config.use_cache = True
    model.generation_config = GenerationConfig(do_sample=False, max_new_tokens=220, eos_token_id=end, pad_token_id=tokenizer.pad_token_id)
    model.save_pretrained(out, max_shard_size="400MB")  # several files: a slow connection can send them one by one
    tokenizer.chat_template = CHAT_TEMPLATE
    tokenizer.save_pretrained(out)
    shutil.copytree(adapter, out / "adapter", ignore=shutil.ignore_patterns("README.md"))
    shutil.copy(ROOT / "schema.json", out)
    shutil.copy(ROOT / "cards" / "MODEL_CARD.md", out / "README.md")
    data = RELEASE / "data"
    shutil.rmtree(data, ignore_errors=True)
    data.mkdir(parents=True)
    for part in ("train", "dev", "test"):
        shutil.copy(DATA / f"{part}.jsonl", data)
    shutil.copy(ROOT / "cards" / "DATA_CARD.md", data / "README.md")
    for file in sorted(RELEASE.rglob("*")):
        if file.is_file():
            print(f"{file.stat().st_size / 2**20:9.1f} MB  {file.relative_to(RELEASE)}")


if __name__ == "__main__":
    main()
