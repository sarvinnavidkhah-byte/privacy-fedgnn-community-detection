# scripts/run_phase6a_top_hyperparameters.py

from pathlib import Path
import pandas as pd
from src.data.load_karate import load_karate
from src.data.load_dblp import load_dblp_subset
from src.federated.proposed_simulator import train_proposed_federated_model
from src.evaluation.metrics import clustering_metrics
from src.utils.io import ensure_dir

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ensure_dir(ROOT / "outputs" / "results" / "csv")

# Top-performing hyperparameters from progressive results
TOP_PARAMS = [
    {
        "dataset": "karate",
        "noise_multiplier": 0.0,
        "rounds": 100,
        "local_epochs": 5,
        "hidden_dim": 32,
        "embedding_dim": 16,
        "beta_kl": 0.01,
        "alignment_weight": 0.1,
        "repeats": 10
    },
    {
        "dataset": "dblp",
        "noise_multiplier": 0.0,
        "rounds": 100,
        "local_epochs": 5,
        "hidden_dim": 32,
        "embedding_dim": 16,
        "beta_kl": 0.005,
        "alignment_weight": 0.1,
        "repeats": 5
    }
]

METRICS = ["nmi", "ari", "macro_f1", "accuracy", "modularity"]

all_rows = []

for param in TOP_PARAMS:
    dataset_name = param["dataset"]
    repeats = param["repeats"]
    print(f"\n=== Running top hyperparameters for {dataset_name} ===")

    if dataset_name == "karate":
        dataset = load_karate(add_identity_features=True)
    elif dataset_name == "dblp":
        dataset = load_dblp_subset(
            raw_dir=ROOT / "data" / "raw" / "dblp",
            num_communities=5,
            max_nodes_per_community=150
        )
    else:
        continue

    for repeat in range(repeats):
        seed = 42 + repeat
        print(f"{dataset_name} repeat {repeat+1}/{repeats}")

        result = train_proposed_federated_model(
            dataset=dataset,
            rounds=param["rounds"],
            local_epochs=param["local_epochs"],
            hidden_dim=param["hidden_dim"],
            embedding_dim=param["embedding_dim"],
            dropout=0.2,
            use_vae=True,
            use_alignment=True,
            use_attention=True,
            use_ldp=(param["noise_multiplier"] > 0.0),
            clipping_norm=1.0,
            noise_multiplier=param["noise_multiplier"],
            beta_kl=param["beta_kl"],
            alignment_weight=param["alignment_weight"],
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
            "repeat": repeat + 1,
            **param,
            **metrics
        }
        all_rows.append(row)

        # Save progressively
        output_csv = RESULTS_DIR / f"phase6a_top_hyperparameters_results.csv"
        pd.DataFrame(all_rows).to_csv(output_csv, index=False)
        print(f"Saved results to {output_csv}")
        