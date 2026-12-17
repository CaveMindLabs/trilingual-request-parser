"""Brings the heavy files from Hugging Face, or sends them there.

    docker compose run --rm lab python -m request_parser.sync pull
    docker compose run --rm lab python -m request_parser.sync push    (the owner, HF_TOKEN in .env)

pull brings the trained model and the examples it learned from: enough to use it, and to run
the published test again. push creates the two repositories, private the first time.
"""

import hashlib
import os
import shutil
import sys
import time

if sys.argv[1:] == ["push"]:
    # Read when huggingface_hub is imported, so set before. Its newer way sends blocks of 64 MB
    # in one go, and a slow connection drops before the end of each, for ever.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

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


def send(api: HfApi, kind: str, name: str, folder) -> None:
    """File by file, the small ones first, each tried again when the connection drops; a file
    that is already there, the same, is not sent again. So a stopped push goes on where it was."""
    there = {file.rfilename: file for file in api.repo_info(name, repo_type=kind, files_metadata=True).siblings}
    files = sorted((f for f in folder.rglob("*") if f.is_file() and ".cache" not in f.parts), key=lambda f: f.stat().st_size)
    for number, file in enumerate(files, 1):
        path, known = file.relative_to(folder).as_posix(), None
        if path in there and there[path].lfs:
            known = there[path].lfs.sha256 == hashlib.sha256(file.read_bytes()).hexdigest()
        for attempt in range(1, 13):
            if known:
                break
            try:
                api.upload_file(path_or_fileobj=file, path_in_repo=path, repo_id=name, repo_type=kind, commit_message=f"{path}")
                break
            except Exception as problem:  # the network: wait, then the same file again
                print(f"  {path}, attempt {attempt}: {type(problem).__name__}: {str(problem)[:160]}", flush=True)
                time.sleep(min(300, 15 * attempt))
        else:
            sys.exit(f"{path} could not be sent: run this again later, the files already sent stay")
        print(f"{name}: {number} of {len(files)}, {path}, {file.stat().st_size / 2**20:.1f} MB {'already there' if known else 'sent'}", flush=True)
    kept = {f.relative_to(folder).as_posix() for f in files} | {".gitattributes"}
    for path in set(there) - kept:
        api.delete_file(path, name, repo_type=kind)
    api.super_squash_history(name, repo_type=kind, commit_message="The files of this version")


def push() -> None:
    api = HfApi()
    print("signed in as", api.whoami()["name"])
    shutil.copy(ROOT / "cards" / "MODEL_CARD.md", RELEASE / "model" / "README.md")
    shutil.copy(ROOT / "cards" / "DATA_CARD.md", RELEASE / "data" / "README.md")
    for folder, (kind, name) in reversed(PLACES.items()):  # the small one first
        api.create_repo(name, repo_type=kind, private=True, exist_ok=True)
        send(api, kind, name, RELEASE / folder)


if __name__ == "__main__":
    if sys.argv[1:] not in (["pull"], ["push"]):
        sys.exit(__doc__)
    {"pull": pull, "push": push}[sys.argv[1]]()
