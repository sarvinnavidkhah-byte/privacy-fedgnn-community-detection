"""Run simple proposed-model ablation."""
import sys
from pathlib import Path
import argparse
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src.data.preprocess import load_dataset_by_name
from src.training.train_proposed import train_proposed
from src.evaluation.clustering import kmeans_cluster
from src.evaluation.evaluator import evaluate_method
from src.utils.io import ensure_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="karate", choices=["karate", "dblp"])
    args = parser.parse_args()
    dataset = load_dataset_by_name(args.dataset)
    settings = [
        ("Full Proposed", True, True, True, True),
        ("No VAE", True, False, True, True),
        ("No Alignment", False, True, True, True),
        ("No Attention", True, True, False, True),
        ("No DP", True, True, True, False),
    ]
    rows = []
    for name, align, vae, attention, dp in settings:
        emb, _ = train_proposed(dataset, num_clients=2, rounds=3, local_epochs=10, use_alignment=align, use_vae=vae, use_attention=attention, use_dp=dp)
        labels = kmeans_cluster(emb, dataset.num_communities)
        row = evaluate_method(name, dataset, labels)
        rows.append(row)
    df = pd.DataFrame(rows)
    out = ensure_dir(ROOT / "outputs/results/csv") / f"{dataset.name}_ablation_results.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"Saved to: {out}")


if __name__ == "__main__":
    main()

# Run command:
# python scripts/run_ablation.py --dataset karate
