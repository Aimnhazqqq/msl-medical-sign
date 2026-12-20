"""Read an experiment config: configs/base.yaml plus the changes in the experiment file."""
import hashlib
import json
from pathlib import Path

import yaml


def merge(base, changes):
    """Return base with the values of changes, section by section. Reject unknown names."""
    merged = dict(base)
    for key, value in changes.items():
        if key not in base and key != "model":
            raise KeyError(f"Unknown setting: {key}")
        merged[key] = merge(base[key], value) if isinstance(base.get(key), dict) else value
    return merged


def load_config(path, base_path=None):
    """Load one experiment file. Its name becomes the experiment name."""
    path = Path(path)
    base = yaml.safe_load(Path(base_path or path.parent / "base.yaml").read_text(encoding="utf-8"))
    config = merge(base, yaml.safe_load(path.read_text(encoding="utf-8")))
    config["sign_numbers"] = list(range(1, 41))
    if config["signs_file"]:
        config["sign_numbers"] = yaml.safe_load(Path(config["signs_file"]).read_text(encoding="utf-8"))["sign_numbers"]
    config["name"] = path.stem
    return config


def config_hash(config):
    """Short fingerprint of every setting that can change a result (not names, paths or threads)."""
    kept = {k: v for k, v in config.items() if k not in ("name", "paths", "signs_file")}
    kept["train"] = {k: v for k, v in kept["train"].items() if k != "threads"}
    return hashlib.sha1(json.dumps(kept, sort_keys=True).encode()).hexdigest()[:8]
