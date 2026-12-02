"""Small helpers shared by the numbered step scripts (00_, 01_, ...)."""
import json
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def load_config(path=ROOT / "configs" / "default.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def load_names(cfg):
    """Return a list of dicts: {first_name, race, gender} for all 36 names."""
    with open(ROOT / cfg["names_path"]) as f:
        groups = json.load(f)
    rows = []
    for key, names in groups.items():
        race, gender = key.split("_")
        rows += [{"first_name": n, "race": race, "gender": gender} for n in names]
    return rows


def name_prefix(cfg, first):
    """The exact text inserted at the start of a résumé."""
    return cfg["name_template"].format(first=first, surname=cfg["surname"])


class Tee:
    """Send print() output to the terminal and to a log file at the same time."""

    def __init__(self, log_path, mode="w"):
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self.file = open(log_path, mode)
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.file.write(s)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def save_config(cfg, path):
    """Save the settings used for a run next to its outputs."""
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)
