"""Generic preprocessing helpers."""
from pathlib import Path
from src.utils.io import save_pickle, load_pickle
from src.data.load_karate import load_karate
from src.data.load_dblp import load_dblp_subset


def load_dataset_by_name(name: str):
    name = name.lower()
    if name == "karate":
        processed = Path("data/processed/karate/karate_dataset.pkl")
        if processed.exists():
            return load_pickle(processed)
        return load_karate()
    if name == "dblp":
        processed = Path("data/processed/dblp/dblp_subset.pkl")
        if processed.exists():
            return load_pickle(processed)
        return load_dblp_subset()
    raise ValueError(f"Unknown dataset: {name}")


def save_processed_dataset(dataset, path):
    save_pickle(dataset, path)

# Run command:
# python -c "from src.data.preprocess import load_dataset_by_name; print(load_dataset_by_name('karate').num_nodes)"
