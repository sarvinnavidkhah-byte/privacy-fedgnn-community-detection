"""Input/output helper functions."""
import json
import pickle
from pathlib import Path
from typing import Any


def ensure_dir(path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_pickle(obj: Any, path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("wb") as f:
        pickle.dump(obj, f)


def load_pickle(path) -> Any:
    path = Path(path)
    with path.open("rb") as f:
        return pickle.load(f)


def save_json(obj: Any, path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4)


def load_json(path) -> Any:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

# Run command:
# python -c "from src.utils.io import ensure_dir; ensure_dir('outputs/tmp'); print('io ok')"
