"""Brings the heavy files from Hugging Face, or sends them there.

    docker compose run --rm lab python -m request_parser.sync pull
    docker compose run --rm lab python -m request_parser.sync push    (the owner, HF_TOKEN in .env)

pull brings the trained model and the examples it learned from: enough to use it, and to run
the published test again. push creates the two repositories, private the first time.
"""

import shutil
import sys

from huggingface_hub import HfApi, snapshot_download

from .settings import DATA, RELEASE, ROOT, SETTINGS

OWNER = SETTINGS["publish"]["owner"]
PLACES = {"model": ("model", f"{OWNER}/{SETTINGS['publish']['model']}"), "data": ("dataset", f"{OWNER}/{SETTINGS['publish']['data']}")}


def pull() -> None:
    for folder, (kind, name) in PLACES.items():
        snapshot_download(name, repo_type=kind, local_dir=RELEASE / folder)
        print(f"{name} is in {RELEASE / folder}")
    DATA.mkdir(parents=True, exist_ok=True)
    for file in (RELEASE / "data").glob("*.jsonl"):
        shutil.copy(file, DATA)


def push() -> None:
    api = HfApi()
    print("signed in as", api.whoami()["name"])
    shutil.copy(ROOT / "cards" / "MODEL_CARD.md", RELEASE / "model" / "README.md")
    shutil.copy(ROOT / "cards" / "DATA_CARD.md", RELEASE / "data" / "README.md")
    for folder, (kind, name) in PLACES.items():
        api.create_repo(name, repo_type=kind, private=True, exist_ok=True)
        sent = api.upload_folder(repo_id=name, repo_type=kind, folder_path=RELEASE / folder, commit_message="The files of this version", ignore_patterns=[".cache/*"])
        print(name, sent.commit_url)


if __name__ == "__main__":
    if sys.argv[1:] not in (["pull"], ["push"]):
        sys.exit(__doc__)
    {"pull": pull, "push": push}[sys.argv[1]]()
