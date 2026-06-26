# scripts/run_phase6a_final_optimized.py

from pathlib import Path
import itertools
import pandas as pd
from src.data.load_karate import load_karate
from src.data.load_dblp import load_dblp_subset
from src.federated.proposed_simulator import train_proposed_federated_model
from src.evaluation.metrics import clustering_metrics
from src.utils.io import ensure_dir

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ensure_dir(ROOT / "outputs" / "results" / "csv")
FIGURES_DIR = ensure_dir(ROOT / "outputs" / "figures")

# Optimized hyperparameters based on previous staged runs
param_grid = {
    "rounds": [100, 150],
    "local_epochs": [5, 10],
    "hidden_dim": [32, 64],
    "embedding_dim": [16, 32],
    "beta_kl": [0.001, 0.005, 0.01],
    "alignment_weight": [0.1, 0.2],
    "noise_multiplier": [0.0, 0.02]  # low noise for upper-bound performance
}

# Repeats per dataset
REPEATS = {
    "karate": 10,
    "dblp": 5
}

DATASETS = [
    ("karate", lambda: load_karate(add_identity_features=True)),
    ("dblp", lambda: load_dblp_subset(
        raw_dir=ROOT / "data" / "raw" / "dblp",
        num_communities=5,
        max_nodes_per_community=150
    ))
]

METRICS = ["nmi", "ari", "macro_f1", "accuracy", "modularity"]

# Output CSV for progressive saving
output_csv = RESULTS_DIR / "phase6a_final_optimized_results.csv"
if output_csv.exists():
    df_saved = pd.read_csv(output_csv)
else:
    df_saved = pd.DataFrame()

all_rows = df_saved.to_dict('records')

# Iterate datasets
for dataset_name, loader in DATASETS:
    dataset = loader()
    repeats = REPEATS[dataset_name]
    keys = sorted(param_grid.keys())
    combinations = list(itertools.product(*(param_grid[k] for k in keys)))
    
    for combo in combinations:
        params = dict(zip(keys, combo))
        for repeat in range(repeats):
            seed = 42 + repeat
            # Skip if already run
            if any(row.get('dataset')==dataset_name and
                   row.get('noise_multiplier')==params["noise_multiplier"] and
                   row.get('rounds')==params["rounds"] and
                   row.get('local_epochs')==params["local_epochs"] and
                   row.get('hidden_dim')==params["hidden_dim"] and
                   row.get('embedding_dim')==params["embedding_dim"] and
                   row.get('beta_kl')==params["beta_kl"] and
                   row.get('alignment_weight')==params["alignment_weight"] and
                   row.get('repeat')==repeat+1 for row in all_rows):
                continue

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
                use_ldp=(params["noise_multiplier"]>0.0),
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
                "repeat": repeat+1,
                **params,
                **metrics
            }
            all_rows.append(row)

            # Save progressively
            pd.DataFrame(all_rows).to_csv(output_csv, index=False)
            print(f"Saved partial results to {output_csv}")