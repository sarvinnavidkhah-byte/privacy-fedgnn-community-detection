# scripts/run_phase6a_light_cpu.py

from pathlib import Path
import pandas as pd
from src.data.load_karate import load_karate
from src.data.load_dblp import load_dblp_subset
from src.federated.proposed_simulator import train_proposed_federated_model
from src.evaluation.metrics import clustering_metrics
from src.utils.io import ensure_dir

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ensure_dir(ROOT / "outputs" / "results" / "csv")

# Lightweight hyperparameter subset for fast CPU execution
param_grid = {
    "rounds": [50],               # only one round for speed
    "local_epochs": [3],
    "hidden_dim": [32],
    "embedding_dim": [16],
    "beta_kl": [0.01],
    "alignment_weight": [0.1],
    "noise_multiplier": [0.0, 0.05]  # minimal noise levels
}

# Single repeat for quick test
REPEATS = 1

# Datasets
DATASETS = [
    ("karate", lambda: load_karate(add_identity_features=True)),
    ("dblp", lambda: load_dblp_subset(
        raw_dir=ROOT / "data" / "raw" / "dblp",
        num_communities=5,
        max_nodes_per_community=100  # small subset
    ))
]

METRICS = ["nmi", "ari", "macro_f1", "accuracy", "modularity"]

all_rows = []

for dataset_name, loader in DATASETS:
    dataset = loader()
    for nm in param_grid["noise_multiplier"]:
        for repeat in range(REPEATS):
            seed = 42 + repeat
            print(f"Dataset={dataset_name}, noise={nm}, repeat={repeat+1}/{REPEATS}")
            
            result = train_proposed_federated_model(
                dataset=dataset,
                rounds=param_grid["rounds"][0],
                local_epochs=param_grid["local_epochs"][0],
                hidden_dim=param_grid["hidden_dim"][0],
                embedding_dim=param_grid["embedding_dim"][0],
                dropout=0.2,
                use_vae=True,
                use_alignment=True,
                use_attention=True,
                use_ldp=(nm > 0.0),
                clipping_norm=1.0,
                noise_multiplier=nm,
                beta_kl=param_grid["beta_kl"][0],
                alignment_weight=param_grid["alignment_weight"][0],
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
                "noise_multiplier": nm,
                "repeat": repeat + 1,
                **metrics
            }
            all_rows.append(row)

# Save CSV
df = pd.DataFrame(all_rows)
output_csv = RESULTS_DIR / "phase6a_light_cpu_results.csv"
df.to_csv(output_csv, index=False)
print(f"Saved lightweight CPU-optimized results to {output_csv}")