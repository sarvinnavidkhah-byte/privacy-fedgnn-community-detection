"""YAML config loader."""
from pathlib import Path
from typing import Any, Dict
import yaml


def load_config(path) -> Dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

# Run command:
# python -c "from src.utils.config import load_config; print(load_config('configs/karate.yaml'))"
