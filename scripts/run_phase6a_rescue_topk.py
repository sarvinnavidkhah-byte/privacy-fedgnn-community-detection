# scripts/run_phase6a_rescue_topk.py

from pathlib import Path
import json
import time
import gc
import os
import inspect

import pandas as pd
import torch

from src.data.load_karate import load_karate
from src.data.load_dblp import load_dblp_subset
from src.federated.proposed_simulator import train_proposed_federated_model
from src.evaluation.metrics import clustering_metrics
from src.utils.io import ensure_dir


# ============================================================
# CPU-safe settings
# ============================================================

CPU_THREADS = max(1, min(6, (os.cpu_count() or 4) // 2))

os.environ["OMP_NUM_THREADS"] = str(CPU_THREADS)
os.environ["MKL_NUM_THREADS"] = str(CPU_THREADS)

torch.set_num_threads(CPU_THREADS)

try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

COOLDOWN_EVERY = 20
COOLDOWN_SECONDS = 30


# ============================================================
# Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ensure_dir(ROOT / "outputs" / "results" / "csv")

STAGE1_CSV = RESULTS_DIR / "phase6a_rescue_stage1_search.csv"
STAGE2_CSV = RESULTS_DIR / "phase6a_rescue_stage2_topk_repeats.csv"
SUMMARY_CSV = RESULTS_DIR / "phase6a_rescue_topk_summary.csv"


# ============================================================
# Datasets
# ============================================================

DATASETS = [
    ("karate", lambda: load_karate(add_identity_features=True)),
    ("dblp_subset", lambda: load_dblp_subset(
        raw_dir=ROOT / "data" / "raw" / "dblp",
        num_communities=5,
        max_nodes_per_community=150
    ))
]


# ============================================================
# Safe rescue settings
# ============================================================

STAGE1_REPEATS = {
    "karate": 2,
    "dblp_subset": 2
}

STAGE2_TOTAL_REPEATS = {
    "karate": 10,
    "dblp_subset": 6
}

TOP_K_PER_DATASET = 3


# ============================================================
# Helpers
# ============================================================

def to_bool(value):
    """
    Fixes the common CSV problem:
    bool("False") == True
    """
    if isinstance(value, bool):
        return value

    if pd.isna(value):
        return False

    return str(value).strip().lower() in ["true", "1", "yes", "y"]


def to_int(value, default=0):
    if pd.isna(value):
        return default
    return int(float(value))


def to_float(value, default=0.0):
    if pd.isna(value):
        return default
    return float(value)


def make_run_id(dataset_name, config, repeat):
    payload = {
        "dataset": dataset_name,
        "repeat": repeat,
        **config
    }
    return json.dumps(payload, sort_keys=True)


def load_existing(csv_path):
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return pd.DataFrame()


def save_row(csv_path, row):
    df_old = load_existing(csv_path)
    df_new = pd.concat([df_old, pd.DataFrame([row])], ignore_index=True)
    df_new.to_csv(csv_path, index=False)


def score_for_selection(row):
    """
    Community detection focused score.
    NMI and ARI are weighted more heavily than Accuracy.
    """
    return (
        0.50 * row["nmi"] +
        0.30 * row["ari"] +
        0.10 * row["macro_f1"] +
        0.10 * row["accuracy"]
    )


# ============================================================
# Candidate configs
# ============================================================

def get_candidate_configs(dataset_name):
    """
    Rescue search:
    - Remove LDP noise first.
    - Reduce KL and alignment.
    - Test simpler non-VAE variants.
    - Reduce clients for Karate.
    """

    if dataset_name == "karate":
        base = {
            "noise_multiplier": 0.0,
            "use_ldp": False,
            "use_attention": True,
            "dropout": 0.0,
            "device": "cpu",
        }

        candidates = [
            # Very simple upper-bound tests
            dict(base, rounds=200, local_epochs=3, hidden_dim=64, embedding_dim=2,
                 beta_kl=0.0, alignment_weight=0.0,
                 use_vae=False, use_alignment=False,
                 num_clients=1, partition_mode="iid"),

            dict(base, rounds=300, local_epochs=3, hidden_dim=64, embedding_dim=2,
                 beta_kl=0.0, alignment_weight=0.0,
                 use_vae=False, use_alignment=False,
                 num_clients=1, partition_mode="iid"),

            dict(base, rounds=300, local_epochs=5, hidden_dim=64, embedding_dim=2,
                 beta_kl=0.0, alignment_weight=0.0,
                 use_vae=False, use_alignment=False,
                 num_clients=2, partition_mode="iid"),

            # Slightly larger embedding
            dict(base, rounds=300, local_epochs=3, hidden_dim=64, embedding_dim=4,
                 beta_kl=0.0, alignment_weight=0.0,
                 use_vae=False, use_alignment=False,
                 num_clients=2, partition_mode="iid"),

            dict(base, rounds=300, local_epochs=5, hidden_dim=128, embedding_dim=4,
                 beta_kl=0.0, alignment_weight=0.0,
                 use_vae=False, use_alignment=False,
                 num_clients=2, partition_mode="iid"),

            # Very small alignment
            dict(base, rounds=300, local_epochs=3, hidden_dim=64, embedding_dim=2,
                 beta_kl=0.0, alignment_weight=0.005,
                 use_vae=False, use_alignment=True,
                 num_clients=2, partition_mode="iid"),

            dict(base, rounds=300, local_epochs=5, hidden_dim=64, embedding_dim=4,
                 beta_kl=0.0, alignment_weight=0.01,
                 use_vae=False, use_alignment=True,
                 num_clients=2, partition_mode="iid"),

            # VAE with extremely small KL
            dict(base, rounds=300, local_epochs=3, hidden_dim=64, embedding_dim=2,
                 beta_kl=1e-5, alignment_weight=0.0,
                 use_vae=True, use_alignment=False,
                 num_clients=2, partition_mode="iid"),

            dict(base, rounds=300, local_epochs=5, hidden_dim=64, embedding_dim=4,
                 beta_kl=1e-4, alignment_weight=0.005,
                 use_vae=True, use_alignment=True,
                 num_clients=2, partition_mode="iid"),

            dict(base, rounds=300, local_epochs=5, hidden_dim=128, embedding_dim=4,
                 beta_kl=1e-5, alignment_weight=0.005,
                 use_vae=True, use_alignment=True,
                 dropout=0.1,
                 num_clients=2, partition_mode="iid"),
        ]

    else:
        base = {
            "noise_multiplier": 0.0,
            "use_ldp": False,
            "use_attention": True,
            "dropout": 0.0,
            "device": "cpu",
        }

        candidates = [
            # Previous best-like setting
            dict(base, rounds=100, local_epochs=10, hidden_dim=64, embedding_dim=16,
                 beta_kl=0.005, alignment_weight=0.2,
                 use_vae=True, use_alignment=True,
                 num_clients=5, partition_mode="iid"),

            dict(base, rounds=150, local_epochs=10, hidden_dim=64, embedding_dim=16,
                 beta_kl=0.005, alignment_weight=0.1,
                 use_vae=True, use_alignment=True,
                 num_clients=5, partition_mode="iid"),

            dict(base, rounds=200, local_epochs=5, hidden_dim=64, embedding_dim=16,
                 beta_kl=0.001, alignment_weight=0.1,
                 use_vae=True, use_alignment=True,
                 num_clients=5, partition_mode="iid"),

            # Smaller KL and alignment
            dict(base, rounds=200, local_epochs=5, hidden_dim=64, embedding_dim=16,
                 beta_kl=1e-4, alignment_weight=0.05,
                 use_vae=True, use_alignment=True,
                 num_clients=5, partition_mode="iid"),

            dict(base, rounds=200, local_epochs=10, hidden_dim=128, embedding_dim=16,
                 beta_kl=1e-4, alignment_weight=0.05,
                 use_vae=True, use_alignment=True,
                 num_clients=5, partition_mode="iid"),

            # Non-VAE variants
            dict(base, rounds=200, local_epochs=5, hidden_dim=64, embedding_dim=16,
                 beta_kl=0.0, alignment_weight=0.05,
                 use_vae=False, use_alignment=True,
                 num_clients=5, partition_mode="iid"),

            dict(base, rounds=200, local_epochs=5, hidden_dim=128, embedding_dim=16,
                 beta_kl=0.0, alignment_weight=0.05,
                 use_vae=False, use_alignment=True,
                 num_clients=5, partition_mode="iid"),

            # No alignment sanity check
            dict(base, rounds=200, local_epochs=5, hidden_dim=64, embedding_dim=16,
                 beta_kl=0.0, alignment_weight=0.0,
                 use_vae=False, use_alignment=False,
                 num_clients=5, partition_mode="iid"),

            # Larger embedding
            dict(base, rounds=200, local_epochs=5, hidden_dim=128, embedding_dim=32,
                 beta_kl=1e-4, alignment_weight=0.05,
                 use_vae=True, use_alignment=True,
                 num_clients=5, partition_mode="iid"),

            # Fewer clients to reduce client drift
            dict(base, rounds=200, local_epochs=5, hidden_dim=64, embedding_dim=16,
                 beta_kl=1e-4, alignment_weight=0.05,
                 use_vae=True, use_alignment=True,
                 num_clients=2, partition_mode="iid"),
        ]

    return candidates


# ============================================================
# Training wrapper
# ============================================================

def safe_train_call(dataset, config, seed):
    """
    If train_proposed_federated_model does not support some args
    such as num_clients or partition_mode, they are ignored safely.
    """

    kwargs = dict(
        dataset=dataset,
        rounds=config["rounds"],
        local_epochs=config["local_epochs"],
        hidden_dim=config["hidden_dim"],
        embedding_dim=config["embedding_dim"],
        dropout=config.get("dropout", 0.0),
        use_vae=config.get("use_vae", False),
        use_alignment=config.get("use_alignment", False),
        use_attention=config.get("use_attention", True),
        use_ldp=config.get("use_ldp", False),
        clipping_norm=1.0,
        noise_multiplier=config.get("noise_multiplier", 0.0),
        beta_kl=config.get("beta_kl", 0.0),
        alignment_weight=config.get("alignment_weight", 0.0),
        seed=seed,
        device=config.get("device", "cpu"),

        # optional args, ignored if simulator does not accept them
        num_clients=config.get("num_clients", None),
        partition_mode=config.get("partition_mode", None),
    )

    sig = inspect.signature(train_proposed_federated_model)
    accepted = {
        k: v for k, v in kwargs.items()
        if k in sig.parameters and v is not None
    }

    ignored = sorted(set(kwargs.keys()) - set(accepted.keys()))
    if ignored:
        print(f"Ignored unsupported args: {ignored}")

    return train_proposed_federated_model(**accepted)


def evaluate_run(dataset, result):
    return clustering_metrics(
        y_true=dataset.labels,
        y_pred=result["pred_labels"],
        graph=dataset.graph
    )


def run_single(dataset_name, dataset, config, repeat, output_csv):
    run_id = make_run_id(dataset_name, config, repeat)
    existing = load_existing(output_csv)

    if not existing.empty and "run_id" in existing.columns:
        if run_id in set(existing["run_id"].astype(str)):
            print(f"Skip existing: {dataset_name} repeat={repeat}")
            return None

    seed = 42 + repeat

    print("\n=================================================")
    print(f"Dataset: {dataset_name}")
    print(f"Repeat: {repeat}")
    print(f"Config: {config}")
    print("=================================================")

    result = safe_train_call(dataset, config, seed=seed)
    metrics = evaluate_run(dataset, result)

    row = {
        "run_id": run_id,
        "dataset": dataset_name,
        "repeat": repeat,
        **config,
        **metrics
    }

    row["selection_score"] = score_for_selection(row)

    save_row(output_csv, row)

    gc.collect()

    return row


# ============================================================
# Stage 1: low-repeat rescue search
# ============================================================

def run_stage1():
    completed_counter = 0

    for dataset_name, loader in DATASETS:
        print(f"\n========== STAGE 1 DATASET: {dataset_name} ==========")
        dataset = loader()
        candidates = get_candidate_configs(dataset_name)
        repeats = STAGE1_REPEATS[dataset_name]

        for config in candidates:
            for repeat in range(1, repeats + 1):
                run_single(dataset_name, dataset, config, repeat, STAGE1_CSV)
                completed_counter += 1

                if completed_counter % COOLDOWN_EVERY == 0:
                    print(f"\nCooling down CPU for {COOLDOWN_SECONDS} seconds...\n")
                    time.sleep(COOLDOWN_SECONDS)


# ============================================================
# Select top-k configs per dataset
# ============================================================

def select_topk_configs():
    if not STAGE1_CSV.exists():
        raise FileNotFoundError(f"Stage 1 results not found: {STAGE1_CSV}")

    df = pd.read_csv(STAGE1_CSV)

    config_cols = [
        "rounds",
        "local_epochs",
        "hidden_dim",
        "embedding_dim",
        "beta_kl",
        "alignment_weight",
        "noise_multiplier",
        "use_vae",
        "use_alignment",
        "use_attention",
        "use_ldp",
        "dropout",
        "num_clients",
        "partition_mode",
        "device"
    ]

    summaries = []

    for dataset_name in df["dataset"].unique():
        sub = df[df["dataset"] == dataset_name].copy()

        grouped = (
            sub.groupby(config_cols, dropna=False)
            .agg(
                nmi_mean=("nmi", "mean"),
                ari_mean=("ari", "mean"),
                macro_f1_mean=("macro_f1", "mean"),
                accuracy_mean=("accuracy", "mean"),
                modularity_mean=("modularity", "mean"),
                selection_score_mean=("selection_score", "mean"),
                repeats_done=("repeat", "count")
            )
            .reset_index()
            .sort_values("selection_score_mean", ascending=False)
        )

        topk = grouped.head(TOP_K_PER_DATASET).copy()
        topk["dataset"] = dataset_name
        summaries.append(topk)

    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(SUMMARY_CSV, index=False)

    print(f"\nSaved top-k summary to: {SUMMARY_CSV}")

    return summary


# ============================================================
# Stage 2: high-repeat validation for top-k only
# ============================================================

def run_stage2():
    summary = select_topk_configs()
    completed_counter = 0

    for dataset_name, loader in DATASETS:
        print(f"\n========== STAGE 2 DATASET: {dataset_name} ==========")
        dataset = loader()
        sub = summary[summary["dataset"] == dataset_name]
        total_repeats = STAGE2_TOTAL_REPEATS[dataset_name]

        for _, row in sub.iterrows():
            partition_mode = row["partition_mode"]
            if pd.isna(partition_mode):
                partition_mode = "iid"

            device = row["device"]
            if pd.isna(device):
                device = "cpu"

            config = {
                "rounds": to_int(row["rounds"]),
                "local_epochs": to_int(row["local_epochs"]),
                "hidden_dim": to_int(row["hidden_dim"]),
                "embedding_dim": to_int(row["embedding_dim"]),
                "beta_kl": to_float(row["beta_kl"]),
                "alignment_weight": to_float(row["alignment_weight"]),
                "noise_multiplier": to_float(row["noise_multiplier"]),
                "use_vae": to_bool(row["use_vae"]),
                "use_alignment": to_bool(row["use_alignment"]),
                "use_attention": to_bool(row["use_attention"]),
                "use_ldp": to_bool(row["use_ldp"]),
                "dropout": to_float(row["dropout"]),
                "num_clients": to_int(row["num_clients"], default=1),
                "partition_mode": str(partition_mode),
                "device": str(device),
            }

            for repeat in range(1, total_repeats + 1):
                run_single(dataset_name, dataset, config, repeat, STAGE2_CSV)
                completed_counter += 1

                if completed_counter % COOLDOWN_EVERY == 0:
                    print(f"\nCooling down CPU for {COOLDOWN_SECONDS} seconds...\n")
                    time.sleep(COOLDOWN_SECONDS)


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    print(f"Using CPU threads: {CPU_THREADS}")

    print("\n========== STAGE 1: LOW-REPEAT RESCUE SEARCH ==========")
    run_stage1()

    print("\n========== STAGE 2: TOP-K VALIDATION ==========")
    run_stage2()

    print("\nDone.")
    print(f"Stage 1 CSV: {STAGE1_CSV}")
    print(f"Stage 2 CSV: {STAGE2_CSV}")
    print(f"Top-k summary: {SUMMARY_CSV}")