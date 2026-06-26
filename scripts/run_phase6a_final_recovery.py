# scripts/run_phase6a_final_recovery.py

from pathlib import Path
import os
import gc
import json
import time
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


# ============================================================
# Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ensure_dir(ROOT / "outputs" / "results" / "csv")

OUTPUT_CSV = RESULTS_DIR / "phase6a_final_recovery_results.csv"
SUMMARY_CSV = RESULTS_DIR / "phase6a_final_recovery_summary.csv"


# ============================================================
# Repeats
# ============================================================

REPEATS = {
    "karate": 10,
    "dblp_subset": 5,
}

COOLDOWN_EVERY = 25
COOLDOWN_SECONDS = 20


# ============================================================
# Dataset loaders
# ============================================================

DATASETS = {
    "karate": lambda: load_karate(add_identity_features=True),

    "dblp_subset": lambda: load_dblp_subset(
        raw_dir=ROOT / "data" / "raw" / "dblp",
        num_communities=5,
        max_nodes_per_community=150
    )
}


# ============================================================
# Recovery configs
# ============================================================

def get_recovery_configs(dataset_name):
    """
    Recovery search based on observed results.

    Karate:
        The previous successful rescue config used:
        - no VAE
        - no alignment
        - attention ON
        - small embedding_dim
        - fewer clients

    DBLP:
        Best previous NMI was around:
        rounds=100, epochs=10, h=64, z=16,
        beta=0.005, alignment=0.2, noise=0.0
    """

    configs = []

    if dataset_name == "karate":
        for num_clients in [1, 2]:
            for rounds in [200, 300]:
                for local_epochs in [2, 3]:
                    for embedding_dim in [2, 3]:
                        configs.append({
                            "config_name": (
                                f"karate_recovery_c{num_clients}"
                                f"_r{rounds}_e{local_epochs}_z{embedding_dim}"
                            ),

                            "rounds": rounds,
                            "local_epochs": local_epochs,
                            "learning_rate": 0.005,

                            "hidden_dim": 64,
                            "embedding_dim": embedding_dim,
                            "dropout": 0.0,

                            "use_vae": False,
                            "use_alignment": False,
                            "use_attention": True,

                            "use_ldp": False,
                            "clipping_norm": 1.0,
                            "noise_multiplier": 0.0,

                            "beta_kl": 0.0,
                            "alignment_weight": 0.0,

                            "num_clients": num_clients,
                            "partition_mode": "iid",
                        })

    elif dataset_name == "dblp_subset":
        for rounds in [100, 150]:
            for beta_kl in [0.001, 0.005, 0.01]:
                for alignment_weight in [0.1, 0.2]:
                    configs.append({
                        "config_name": (
                            f"dblp_recovery_r{rounds}_e10"
                            f"_h64_z16_b{beta_kl}_a{alignment_weight}"
                        ),

                        "rounds": rounds,
                        "local_epochs": 10,
                        "learning_rate": 0.005,

                        "hidden_dim": 64,
                        "embedding_dim": 16,
                        "dropout": 0.2,

                        "use_vae": True,
                        "use_alignment": True,
                        "use_attention": True,

                        "use_ldp": False,
                        "clipping_norm": 1.0,
                        "noise_multiplier": 0.0,

                        "beta_kl": beta_kl,
                        "alignment_weight": alignment_weight,

                        "num_clients": 5,
                        "partition_mode": "iid",
                    })

        # Add exact previous best-like config explicitly
        configs.insert(0, {
            "config_name": "dblp_previous_best_exact_r100_e10_h64_z16_b005_a02",

            "rounds": 100,
            "local_epochs": 10,
            "learning_rate": 0.01,

            "hidden_dim": 64,
            "embedding_dim": 16,
            "dropout": 0.2,

            "use_vae": True,
            "use_alignment": True,
            "use_attention": True,

            "use_ldp": False,
            "clipping_norm": 1.0,
            "noise_multiplier": 0.0,

            "beta_kl": 0.005,
            "alignment_weight": 0.2,

            "num_clients": 5,
            "partition_mode": "iid",
        })

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # Remove duplicate configs by config_name
    unique = {}
    for cfg in configs:
        unique[cfg["config_name"]] = cfg

    return list(unique.values())


# ============================================================
# Utilities
# ============================================================

def make_run_id(dataset_name, config, repeat):
    payload = {
        "dataset": dataset_name,
        "repeat": repeat,
        **config,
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


def already_done(csv_path, run_id):
    df = load_existing(csv_path)

    if df.empty or "run_id" not in df.columns:
        return False

    return run_id in set(df["run_id"].astype(str))


def score_for_selection(row):
    """
    Community detection focused score.
    NMI and ARI are more important than raw accuracy.
    """
    return (
        0.50 * float(row["nmi"]) +
        0.30 * float(row["ari"]) +
        0.10 * float(row["macro_f1"]) +
        0.10 * float(row["modularity"])
    )


def safe_train_call(dataset, config, seed):
    """
    Calls train_proposed_federated_model safely.
    If some args are not supported by your simulator, they are ignored.
    """

    kwargs = dict(
        dataset=dataset,

        rounds=config["rounds"],
        local_epochs=config["local_epochs"],

        learning_rate=config["learning_rate"],

        hidden_dim=config["hidden_dim"],
        embedding_dim=config["embedding_dim"],
        dropout=config["dropout"],

        use_vae=config["use_vae"],
        use_alignment=config["use_alignment"],
        use_attention=config["use_attention"],

        use_ldp=config["use_ldp"],
        clipping_norm=config["clipping_norm"],
        noise_multiplier=config["noise_multiplier"],

        beta_kl=config["beta_kl"],
        alignment_weight=config["alignment_weight"],

        num_clients=config["num_clients"],
        partition_mode=config["partition_mode"],

        seed=seed,
        device="cpu",
    )

    sig = inspect.signature(train_proposed_federated_model)

    accepted = {
        k: v for k, v in kwargs.items()
        if k in sig.parameters and v is not None
    }

    ignored = sorted(set(kwargs.keys()) - set(accepted.keys()))

    if ignored:
        print(f"Warning: ignored unsupported args: {ignored}")

    return train_proposed_federated_model(**accepted)


def run_single(dataset_name, dataset, config, repeat):
    run_id = make_run_id(dataset_name, config, repeat)

    if already_done(OUTPUT_CSV, run_id):
        print(f"Skip existing: {dataset_name} | {config['config_name']} | repeat={repeat}")
        return None

    seed = 42 + repeat

    print("\n====================================================")
    print(f"Dataset: {dataset_name}")
    print(f"Config : {config['config_name']}")
    print(f"Repeat : {repeat}/{REPEATS[dataset_name]}")
    print("====================================================")

    result = safe_train_call(
        dataset=dataset,
        config=config,
        seed=seed,
    )

    metrics = clustering_metrics(
        y_true=dataset.labels,
        y_pred=result["pred_labels"],
        graph=dataset.graph,
    )

    row = {
        "run_id": run_id,
        "dataset": dataset_name,
        "repeat": repeat,
        **config,
        **metrics,
    }

    row["selection_score"] = score_for_selection(row)

    save_row(OUTPUT_CSV, row)

    print(
        f"Saved | NMI={row['nmi']:.4f} | "
        f"ARI={row['ari']:.4f} | "
        f"F1={row['macro_f1']:.4f} | "
        f"ACC={row['accuracy']:.4f} | "
        f"MOD={row['modularity']:.4f}"
    )

    gc.collect()

    return row


def build_summary():
    if not OUTPUT_CSV.exists():
        print("No result CSV found.")
        return

    df = pd.read_csv(OUTPUT_CSV)

    config_cols = [
        "dataset",
        "config_name",
        "rounds",
        "local_epochs",
        "learning_rate",
        "hidden_dim",
        "embedding_dim",
        "dropout",
        "use_vae",
        "use_alignment",
        "use_attention",
        "use_ldp",
        "clipping_norm",
        "noise_multiplier",
        "beta_kl",
        "alignment_weight",
        "num_clients",
        "partition_mode",
    ]

    summary = (
        df.groupby(config_cols, dropna=False)
        .agg(
            repeats_done=("repeat", "count"),

            nmi_mean=("nmi", "mean"),
            nmi_std=("nmi", "std"),

            ari_mean=("ari", "mean"),
            ari_std=("ari", "std"),

            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),

            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),

            modularity_mean=("modularity", "mean"),
            modularity_std=("modularity", "std"),

            selection_score_mean=("selection_score", "mean"),
            selection_score_std=("selection_score", "std"),
        )
        .reset_index()
        .sort_values(["dataset", "selection_score_mean"], ascending=[True, False])
    )

    summary.to_csv(SUMMARY_CSV, index=False)

    print("\n================ FINAL RECOVERY SUMMARY ================")
    print(
        summary[[
            "dataset",
            "config_name",
            "repeats_done",
            "nmi_mean",
            "ari_mean",
            "macro_f1_mean",
            "accuracy_mean",
            "modularity_mean",
            "selection_score_mean",
        ]].to_string(index=False)
    )

    print(f"\nSaved summary to: {SUMMARY_CSV}")


# ============================================================
# Main
# ============================================================

def main():
    print(f"Using CPU threads: {CPU_THREADS}")
    print(f"Raw results CSV: {OUTPUT_CSV}")
    print(f"Summary CSV    : {SUMMARY_CSV}")

    total_expected = 0
    for dataset_name in DATASETS:
        total_expected += len(get_recovery_configs(dataset_name)) * REPEATS[dataset_name]

    print(f"Expected total runs: {total_expected}")

    completed_counter = 0

    for dataset_name, loader in DATASETS.items():
        print(f"\n\n================ DATASET: {dataset_name} ================")

        dataset = loader()
        configs = get_recovery_configs(dataset_name)
        repeats = REPEATS[dataset_name]

        print(f"Configs: {len(configs)}")
        print(f"Repeats per config: {repeats}")

        for config in configs:
            for repeat in range(1, repeats + 1):
                run_single(
                    dataset_name=dataset_name,
                    dataset=dataset,
                    config=config,
                    repeat=repeat,
                )

                completed_counter += 1

                if completed_counter % COOLDOWN_EVERY == 0:
                    print(f"\nCooling down CPU for {COOLDOWN_SECONDS} seconds...\n")
                    time.sleep(COOLDOWN_SECONDS)

        build_summary()

    print("\nDone.")
    print(f"Raw results: {OUTPUT_CSV}")
    print(f"Summary    : {SUMMARY_CSV}")


if __name__ == "__main__":
    main()