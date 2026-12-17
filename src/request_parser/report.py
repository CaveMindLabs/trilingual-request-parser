"""Writes the results' tables into README.md and the model's card, from the files in results/:
no figure is ever typed by hand.

    docker compose run --rm lab python -m request_parser.report
"""

import json
import re

from .settings import NAMES, RESULTS, ROOT

WHO = (
    ("base", "Before: the base model, told every name, the rules and 6 examples"),
    ("base-nearest", "Before, helped more: the 8 closest training requests as its examples"),
    ("ours", "**After the training**"),
)
MARKS = re.compile(r"(<!-- (compare|whole) -->\n).*?(\n<!-- end -->)", re.S)


def load(name: str) -> dict | None:
    file = RESULTS / f"{name}.json"
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else None


def compare() -> str:
    lines = [
        "| | " + " | ".join(NAMES.values()) + " | The three | Answers a program cannot read |",
        "|---|" + "---:|" * 5,
    ]
    for name, title in WHO:
        found = load(name)
        if found:
            parts = found["compare"]
            cells = [f"{parts[language]['whole']:.1f}%" for language in NAMES] + [f"{parts['all']['whole']:.1f}%", f"{parts['all']['unusable']:.1f}%"]
            lines.append(f"| {title} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def whole() -> str:
    found, paper = load("ours"), load("paper")
    if not found:
        return ""
    lines = ["| Language | Intent right | Details right (F1) | Whole answer right | The dataset's paper, whole answer |", "|---|" + "---:|" * 4]
    for language, title in NAMES.items():
        mine = found["whole_test"][language]
        lines.append(f"| {title} | {mine['intent']:.1f}% | {mine['slots']:.1f}% | **{mine['whole']:.1f}%** (± {mine['whole_margin']:.1f}) | {paper[language]['whole']:.1f}% (± {paper[language]['whole_margin']:.1f}) |")
    mine = found["whole_test"]["all"]
    lines.append(f"| The three | {mine['intent']:.1f}% | {mine['slots']:.1f}% | **{mine['whole']:.1f}%** (± {mine['whole_margin']:.1f}) | |")
    return "\n".join(lines)


def main() -> None:
    tables = {"compare": compare(), "whole": whole()}
    for file in (ROOT / "README.md", ROOT / "cards" / "MODEL_CARD.md"):
        if file.exists():
            text = file.read_text(encoding="utf-8")
            file.write_text(MARKS.sub(lambda m: f"{m.group(1)}\n{tables[m.group(2)]}\n{m.group(3)}", text), encoding="utf-8")
    print(tables["compare"], tables["whole"], sep="\n\n")


if __name__ == "__main__":
    main()
