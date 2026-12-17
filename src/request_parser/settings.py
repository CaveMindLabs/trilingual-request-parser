"""The settings file, and where the heavy files live."""

import os
import pathlib
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[2]
SETTINGS = tomllib.loads((ROOT / "settings.toml").read_text(encoding="utf-8"))
LANGUAGES = SETTINGS["data"]["languages"]
NAMES = {"en": "English", "fr": "French", "zh": "Traditional Chinese"}

# Never in this folder: a Docker volume (compose.yml), or any folder named by STORE.
STORE = pathlib.Path(os.environ.get("STORE", "/store"))
DATA, RUNS, RELEASE = STORE / "data", STORE / "runs", STORE / "release"
RESULTS = ROOT / "results"


def base(**changes) -> dict:
    """The base model's name and exact version, as from_pretrained wants them."""
    name = os.environ.get("BASE_MODEL")  # a small stand-in, for the tests
    if name:
        return {"pretrained_model_name_or_path": name, **changes}
    return {"pretrained_model_name_or_path": SETTINGS["base"]["name"], "revision": SETTINGS["base"]["revision"], **changes}
