# scripts/run_phase6a_optimized_resume.py

from pathlib import Path
import pandas as pd
import torch
from src.data.load_karate import load_karate
from src.data.load_dblp import load_dblp_subset
from src.federated.proposed_simulator import train_proposed_federated_model
from src.evaluation.metrics import clustering_metrics
from src.utils.io import ensure_dir

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ensure_dir(ROOT / "outputs" / "results" / "csv")

# Representative lightweight hyperparameter grid
param_grid = {
    "rounds": [50, 100],
    "local_epochs": [3, 5],
    "hidden_dim": [32],
    "embedding_dim": [16],
    "beta_kl": [0.01],
    "alignment_weight": [0.1],
    "noise_multiplier": [0.0, 0.05]
}

REPEATS = 1  # For initial testing

DATASETS = [
    ("karate", lambda: load_karate(add_identity_features=True)),
    ("dblp", lambda: load_dblp_subset(
        raw_dir=ROOT / "data" / "raw" / "dblp",
        num_communities=5,
        max_nodes_per_community=100
    ))
]

METRICS = ["nmi", "ari", "macro_f1", "accuracy", "modularity"]

output_csv = RESULTS_DIR / "phase6a_optimized_resume_results.csv"
if output_csv.exists():
    df_saved = pd.read_csv(output_csv)
else:
    df_saved = pd.DataFrame()

all_rows = df_saved.to_dict('records')

for dataset_name, loader in DATASETS:
    dataset = loader()
    for nm in param_grid["noise_multiplier"]:
        for rounds in param_grid["rounds"]:
            for local_epochs in param_grid["local_epochs"]:
                for repeat in range(REPEATS):
                    seed = 42 + repeat
                    # Skip if already run
                    if any(row.get('dataset')==dataset_name and
                           row.get('noise_multiplier')==nm and
                           row.get('rounds')==rounds and
                           row.get('local_epochs')==local_epochs and
                           row.get('repeat')==repeat+1 for row in all_rows):
                        continue

                    print(f"Dataset={dataset_name}, noise={nm}, rounds={rounds}, epochs={local_epochs}, repeat={repeat+1}")
                    result = train_proposed_federated_model(
                        dataset=dataset,
                        rounds=rounds,
                        local_epochs=local_epochs,
                        hidden_dim=32,
                        embedding_dim=16,
                        dropout=0.2,
                        use_vae=True,
                        use_alignment=True,
                        use_attention=True,
                        use_ldp=(nm>0.0),
                        clipping_norm=1.0,
                        noise_multiplier=nm,
                        beta_kl=0.01,
                        alignment_weight=0.1,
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
                        "rounds": rounds,
                        "local_epochs": local_epochs,
                        "repeat": repeat+1,
                        **metrics
                    }
                    all_rows.append(row)
                    # Save progressively
                    pd.DataFrame(all_rows).to_csv(output_csv, index=False)