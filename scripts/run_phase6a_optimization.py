# scripts/run_phase6a_optimization.py

import itertools
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from src.data.load_karate import load_karate
from src.data.load_dblp import load_dblp_subset
from src.federated.proposed_simulator import train_proposed_federated_model
from src.evaluation.metrics import clustering_metrics
from src.utils.io import ensure_dir
from src.visualization.plots import save_metric_line_plot

# Paths
ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ensure_dir(ROOT / "outputs" / "results" / "csv")
FIGURES_DIR = ensure_dir(ROOT / "outputs" / "figures")

# Hyperparameter grid
param_grid = {
    "rounds": [50, 100, 150],
    "local_epochs": [3, 5, 10],
    "hidden_dim": [32, 64],
    "embedding_dim": [16, 32],
    "beta_kl": [0.001, 0.005, 0.01],
    "alignment_weight": [0.05, 0.1, 0.2],
    "noise_multiplier": [0.0, 0.02, 0.05, 0.1]
}

# Repeats
REPEATS_KARATE = 20
REPEATS_DBLP = 5

# Datasets
DATASETS = [
    ("karate", lambda: load_karate(add_identity_features=True)),
    ("dblp", lambda: load_dblp_subset(
        raw_dir=ROOT / "data" / "raw" / "dblp",
        num_communities=5,
        max_nodes_per_community=300
    ))
]

# Metrics to store
METRICS = ["nmi", "ari", "macro_f1", "accuracy", "modularity"]

def run_experiments():
    all_rows = []

    for dataset_name, loader in DATASETS:
        print(f"\n=== Running Dataset: {dataset_name} ===")
        dataset = loader()
        repeats = REPEATS_KARATE if dataset_name == "karate" else REPEATS_DBLP

        keys = sorted(param_grid.keys())
        combinations = list(itertools.product(*(param_grid[k] for k in keys)))

        for combo in combinations:
            params = dict(zip(keys, combo))

            for repeat in range(repeats):
                seed = 42 + repeat
                print(f"Dataset={dataset_name}, Params={params}, Repeat={repeat+1}/{repeats}")

                result = train_proposed_federated_model(
                    dataset=dataset,
                    rounds=params["rounds"],
                    local_epochs=params["local_epochs"],
                    hidden_dim=params["hidden_dim"],
                    embedding_dim=params["embedding_dim"],
                    dropout=0.2,
                    use_vae=True,
                    use_alignment=True,
                    use_attention=True,
                    use_ldp=params["noise_multiplier"]>0.0,
                    clipping_norm=1.0,
                    noise_multiplier=params["noise_multiplier"],
                    beta_kl=params["beta_kl"],
                    alignment_weight=params["alignment_weight"],
                    seed=seed,
                    device="cpu"
                )

                metrics = clustering_metrics(
                    y_true=dataset.labels,
                    y_pred=result["pred_labels"],
                    graph=dataset.graph
                )

                row = {
                    "dataset": dataset_name,
                    "repeat": repeat,
                    **params,
                    **metrics
                }
                all_rows.append(row)

    # Save CSV
    df = pd.DataFrame(all_rows)
    output_csv = RESULTS_DIR / f"phase6a_proposed_optimization.csv"
    df.to_csv(output_csv, index=False)
    print(f"\nSaved optimization results to {output_csv}")

    # Optionally generate plots for NMI, ARI, Macro-F1
    for metric in METRICS:
        png_path = FIGURES_DIR / f"phase6a_{metric}_comparison.png"
        save_metric_line_plot(
            df=df,
            x_col="rounds",
            y_col=metric,
            group_col="noise_multiplier",
            output_path=png_path,
            title=f"{metric.upper()} vs rounds (color=noise_multiplier)"
        )
        print(f"Saved plot: {png_path}")

if __name__ == "__main__":
    run_experiments()