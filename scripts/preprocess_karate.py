"""Preprocess Karate Club dataset."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src.data.load_karate import load_karate
from src.utils.io import ensure_dir, save_pickle


def main():
    dataset = load_karate(add_identity_features=True)
    out = ensure_dir(ROOT / "data/processed/karate") / "karate_dataset.pkl"
    save_pickle(dataset, out)
    print("Karate processed successfully")
    print(f"Saved to: {out}")
    print(f"Nodes: {dataset.num_nodes} | Edges: {dataset.num_edges} | Features: {dataset.features.shape}")


if __name__ == "__main__":
    main()

# Run command:
# python scripts/preprocess_karate.py
