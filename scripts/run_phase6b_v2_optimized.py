# scripts/run_phase6b_v2_optimized.py

from pathlib import Path
import os
import gc
import json
import time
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


ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = ensure_dir(ROOT / "outputs" / "results" / "csv")

RAW_CSV = CSV_DIR / "proposed_v2_raw_results.csv"
SUMMARY_CSV = CSV_DIR / "proposed_v2_optimized_results.csv"


REPEATS = {
    "karate": 10,
    "dblp_subset": 5,
}

COOLDOWN_EVERY = 25
COOLDOWN_SECONDS = 20


DATASETS = {
    "karate": lambda: load_karate(add_identity_features=True),
    "dblp_subset": lambda: load_dblp_subset(
        raw_dir=ROOT / "data" / "raw" / "dblp",
        num_communities=5,
        max_nodes_per_community=150,
    ),
}


def get_v2_configs(dataset_name: str) -> list[dict]:
    configs = []

    if dataset_name == "karate":
        base = {
            "method": "Proposed V2 Optimized",
            "method_family": "Proposed",
            "num_clients": 1,
            "partition_mode": "iid",
            "learning_rate": 0.005,
            "weight_decay": 0.0,
            "dropout": 0.0,
            "use_vae": False,
            "use_alignment": False,
            "use_attention": True,
            "use_ldp": False,
            "clipping_norm": 1.0,
            "noise_multiplier": 0.0,
            "beta_kl": 0.0,
            "alignment_weight": 0.0,
            "lambda_structure": 1.0,
            "contrastive_temperature": 0.5,
            "modularity_temperature": 0.5,
            "contrastive_feature_dropout": 0.1,
            "adaptive_ldp": False,
            "kmeans_restarts": 60,
            "select_by_modularity": True,
        }

        variants = [
            ("karate_v2_r200_e3_h64_z3_con05_mod03", 200, 3, 64, 3, 0.5, 0.3),
            ("karate_v2_r200_e3_h64_z2_con05_mod03", 200, 3, 64, 2, 0.5, 0.3),
            ("karate_v2_r300_e2_h64_z3_con05_mod03", 300, 2, 64, 3, 0.5, 0.3),
            ("karate_v2_r300_e3_h64_z3_con05_mod05", 300, 3, 64, 3, 0.5, 0.5),
            ("karate_v2_r200_e3_h128_z3_con05_mod03", 200, 3, 128, 3, 0.5, 0.3),
            ("karate_v2_r200_e3_h64_z3_con10_mod03", 200, 3, 64, 3, 1.0, 0.3),
            ("karate_v2_r200_e2_h64_z3_con05_mod05", 200, 2, 64, 3, 0.5, 0.5),
            ("karate_v2_r300_e2_h128_z3_con05_mod03", 300, 2, 128, 3, 0.5, 0.3),
        ]

        for name, rounds, epochs, h, z, l_con, l_mod in variants:
            cfg = dict(base)
            cfg.update({
                "config_name": name,
                "rounds": rounds,
                "local_epochs": epochs,
                "hidden_dim": h,
                "embedding_dim": z,
                "lambda_contrastive": l_con,
                "lambda_modularity": l_mod,
            })
            configs.append(cfg)

    elif dataset_name == "dblp_subset":
        base = {
            "method": "Proposed V2 Optimized",
            "method_family": "Proposed",
            "num_clients": 5,
            "partition_mode": "iid",
            "use_alignment": True,
            "use_attention": True,
            "use_ldp": False,
            "clipping_norm": 1.0,
            "noise_multiplier": 0.0,
            "lambda_structure": 1.0,
            "contrastive_temperature": 0.5,
            "modularity_temperature": 0.5,
            "contrastive_feature_dropout": 0.1,
            "adaptive_ldp": False,
            "kmeans_restarts": 40,
            "select_by_modularity": True,
        }

        variants = [
            # around previous best + V2 losses
            ("dblp_v2_r100_e10_h64_z16_b001_a01_con05_mod01", 100, 10, 64, 16, True, 0.005, 0.2, 0.001, 0.1, 0.5, 0.1),
            ("dblp_v2_r100_e10_h64_z16_b0001_a005_con05_mod03", 100, 10, 64, 16, True, 0.005, 0.1, 0.0001, 0.05, 0.5, 0.3),
            ("dblp_v2_r150_e10_h64_z16_b001_a01_con05_mod03", 150, 10, 64, 16, True, 0.005, 0.1, 0.001, 0.1, 0.5, 0.3),
            ("dblp_v2_r200_e5_h128_z32_b0001_a005_con05_mod03", 200, 5, 128, 32, True, 0.003, 0.1, 0.0001, 0.05, 0.5, 0.3),
            ("dblp_v2_r200_e5_h128_z32_novae_a005_con10_mod03", 200, 5, 128, 32, False, 0.003, 0.1, 0.0, 0.05, 1.0, 0.3),
            ("dblp_v2_r150_e10_h128_z16_novae_a01_con10_mod05", 150, 10, 128, 16, False, 0.003, 0.1, 0.0, 0.1, 1.0, 0.5),
        ]

        for (
            name,
            rounds,
            epochs,
            h,
            z,
            use_vae,
            lr,
            dropout,
            beta,
            align,
            l_con,
            l_mod,
        ) in variants:
            cfg = dict(base)
            cfg.update({
                "config_name": name,
                "rounds": rounds,
                "local_epochs": epochs,
                "hidden_dim": h,
                "embedding_dim": z,
                "use_vae": use_vae,
                "learning_rate": lr,
                "weight_decay": 1e-4,
                "dropout": dropout,
                "beta_kl": beta,
                "alignment_weight": align,
                "lambda_contrastive": l_con,
                "lambda_modularity": l_mod,
            })
            configs.append(cfg)

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    return configs


def load_existing(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def make_run_id(dataset_name: str, config: dict, repeat: int) -> str:
    payload = {
        "dataset": dataset_name,
        "repeat": repeat,
        **config,
    }
    return json.dumps(payload, sort_keys=True)


def already_done(run_id: str) -> bool:
    df = load_existing(RAW_CSV)
    if df.empty or "run_id" not in df.columns:
        return False
    return run_id in set(df["run_id"].astype(str))


def save_row(path: Path, row: dict) -> None:
    old = load_existing(path)
    new = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
    new.to_csv(path, index=False)


def selection_score(row: dict) -> float:
    return (
        0.50 * float(row["nmi"])
        + 0.30 * float(row["ari"])
        + 0.10 * float(row["macro_f1"])
        + 0.10 * float(row["modularity"])
    )


def run_single(dataset_name: str, dataset, config: dict, repeat: int):
    run_id = make_run_id(dataset_name, config, repeat)

    if already_done(run_id):
        print(f"Skip existing: {dataset_name} | {config['config_name']} | repeat={repeat}")
        return

    seed = 42 + repeat

    print("\n" + "=" * 80)
    print(f"Dataset: {dataset_name}")
    print(f"Config : {config['config_name']}")
    print(f"Repeat : {repeat}/{REPEATS[dataset_name]}")
    print("=" * 80)

    result = train_proposed_federated_model(
        dataset=dataset,
        num_clients=config["num_clients"],
        partition_mode=config["partition_mode"],
        rounds=config["rounds"],
        local_epochs=config["local_epochs"],
        learning_rate=config["learning_rate"],
        weight_decay=config["weight_decay"],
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
        lambda_structure=config["lambda_structure"],
        lambda_contrastive=config["lambda_contrastive"],
        lambda_modularity=config["lambda_modularity"],
        contrastive_temperature=config["contrastive_temperature"],
        modularity_temperature=config["modularity_temperature"],
        contrastive_feature_dropout=config["contrastive_feature_dropout"],
        adaptive_ldp=config["adaptive_ldp"],
        kmeans_restarts=config["kmeans_restarts"],
        select_by_modularity=config["select_by_modularity"],
        seed=seed,
        device="cpu",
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

    row["selection_score"] = selection_score(row)

    save_row(RAW_CSV, row)

    print(
        f"Saved | NMI={row['nmi']:.4f} | "
        f"ARI={row['ari']:.4f} | "
        f"F1={row['macro_f1']:.4f} | "
        f"ACC={row['accuracy']:.4f} | "
        f"MOD={row['modularity']:.4f}"
    )

    gc.collect()


def build_summary():
    df = load_existing(RAW_CSV)

    if df.empty:
        print("No raw V2 results found.")
        return

    config_cols = [
        "dataset",
        "method",
        "method_family",
        "config_name",
        "rounds",
        "local_epochs",
        "learning_rate",
        "weight_decay",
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
        "lambda_structure",
        "lambda_contrastive",
        "lambda_modularity",
        "contrastive_temperature",
        "modularity_temperature",
        "contrastive_feature_dropout",
        "adaptive_ldp",
        "num_clients",
        "partition_mode",
    ]

    metrics = ["nmi", "ari", "macro_f1", "accuracy", "modularity"]

    summary = (
        df.groupby(config_cols, dropna=False)
        .agg(
            repeats=("repeat", "count"),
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
    )

    summary["selected_setting"] = summary.apply(
        lambda r: (
            f"V2, rounds={int(r['rounds'])}, "
            f"epochs={int(r['local_epochs'])}, "
            f"h={int(r['hidden_dim'])}, "
            f"z={int(r['embedding_dim'])}, "
            f"beta={r['beta_kl']}, "
            f"align={r['alignment_weight']}, "
            f"con={r['lambda_contrastive']}, "
            f"mod={r['lambda_modularity']}, "
            f"clients={int(r['num_clients'])}, "
            f"partition={r['partition_mode']}"
        ),
        axis=1,
    )

    summary = summary.sort_values(
        by=["dataset", "nmi_mean", "ari_mean"],
        ascending=[True, False, False],
    )

    summary.to_csv(SUMMARY_CSV, index=False)

    print("\n" + "=" * 80)
    print("V2 SUMMARY")
    print("=" * 80)

    print(
        summary[
            [
                "dataset",
                "config_name",
                "repeats",
                "nmi_mean",
                "ari_mean",
                "macro_f1_mean",
                "accuracy_mean",
                "modularity_mean",
                "selection_score_mean",
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved V2 summary: {SUMMARY_CSV}")


def main():
    print(f"Using CPU threads: {CPU_THREADS}")
    print(f"Raw CSV    : {RAW_CSV}")
    print(f"Summary CSV: {SUMMARY_CSV}")

    total_runs = 0
    for dataset_name in DATASETS:
        total_runs += len(get_v2_configs(dataset_name)) * REPEATS[dataset_name]

    print(f"Expected total runs: {total_runs}")

    counter = 0

    for dataset_name, loader in DATASETS.items():
        print("\n" + "#" * 80)
        print(f"DATASET: {dataset_name}")
        print("#" * 80)

        dataset = loader()
        configs = get_v2_configs(dataset_name)

        print(f"Configs: {len(configs)}")
        print(f"Repeats: {REPEATS[dataset_name]}")

        for config in configs:
            for repeat in range(1, REPEATS[dataset_name] + 1):
                run_single(
                    dataset_name=dataset_name,
                    dataset=dataset,
                    config=config,
                    repeat=repeat,
                )

                counter += 1

                if counter % COOLDOWN_EVERY == 0:
                    print(f"\nCooling down CPU for {COOLDOWN_SECONDS} seconds...\n")
                    time.sleep(COOLDOWN_SECONDS)

        build_summary()

    print("\nDone.")
    print(f"Raw results : {RAW_CSV}")
    print(f"Summary    : {SUMMARY_CSV}")


if __name__ == "__main__":
    main()