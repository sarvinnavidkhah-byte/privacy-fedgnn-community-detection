# scripts/preprocess_dblp.py

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.data.load_dblp import load_dblp_subset
from src.utils.io import save_pickle, ensure_dir


def main():
    dataset = load_dblp_subset(
        raw_dir=ROOT / "data" / "raw" / "dblp",
        num_communities=5,
        max_nodes_per_community=300,
        seed=42,
    )

    output_dir = ensure_dir(ROOT / "data" / "processed" / "dblp")
    output_path = output_dir / "dblp_subset_dataset.pkl"

    save_pickle(dataset, output_path)

    print("DBLP subset processed successfully.")
    print(f"Saved to: {output_path}")
    print(f"Nodes: {dataset.num_nodes}")
    print(f"Edges: {dataset.num_edges}")
    print(f"Feature shape: {dataset.features.shape}")
    print(f"Communities: {dataset.num_communities}")
    print(f"Label counts: {np.bincount(dataset.labels)}")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\preprocess_dblp.py