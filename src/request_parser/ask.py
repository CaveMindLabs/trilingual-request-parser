"""One request, one instruction.

    docker compose run --rm lab python -m request_parser.ask "réveille-moi vendredi à neuf heures"
"""

import sys

from .prompt import ours
from .run_model import answers, load
from .settings import RELEASE


def main() -> None:
    requests = sys.argv[1:]
    if not requests:
        sys.exit(__doc__)
    model, tokenizer = load(folder=str(RELEASE / "model"))
    for request, answer in zip(requests, answers(model, tokenizer, [ours(r) for r in requests])):
        print(f"{request}\n{answer}\n")


if __name__ == "__main__":
    main()
