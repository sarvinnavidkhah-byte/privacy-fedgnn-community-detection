# scripts/run_phase6c_v3_spectral.py

import argparse
from pathlib import Path
import os
import gc
import json
import time
import pandas as pd
import torch

from src.data.load_karate import load_karate
from src.data.load_dblp import load_dblp_subset
from src.federated.proposed_v3_spectral_simulator import (
    train_proposed_v3_spectral_federated_model,
)
from src.evaluation.metrics import clustering_metrics
from src.utils.io import ensure_dir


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
DEBUG_DIR = ensure_dir(CSV_DIR / "debug")


DATASETS = {
    "karate": lambda: load_karate(add_identity_features=True),
    "dblp_subset": lambda: load_dblp_subset(
        raw_dir=ROOT / "data" / "raw" / "dblp",
        num_communities=5,
        max_nodes_per_community=150,
    ),
}


def get_output_paths(quick: bool):
    if quick:
        raw_csv = DEBUG_DIR / "proposed_v3_spectral_quick_raw_results.csv"
        summary_csv = DEBUG_DIR / "proposed_v3_spectral_quick_summary.csv"
    else:
        raw_csv = CSV_DIR / "proposed_v3_spectral_raw_results.csv"
        summary_csv = CSV_DIR / "proposed_v3_optimized_results.csv"

    return raw_csv, summary_csv


def get_repeats(quick: bool):
    if quick:
        return {
            "karate": 2,
            "dblp_subset": 2,
        }

    return {
        "karate": 10,
        "dblp_subset": 5,
    }


def get_v3_configs(dataset_name: str, quick: bool = False) -> list[dict]:
    configs = []

    if dataset_name == "karate":
        base = {
            "method": "Proposed V3 Spectral-Guided",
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
            "adaptive_ldp": False,
            "beta_kl": 0.0,
            "alignment_weight": 0.0,
            "lambda_structure": 1.0,
            "contrastive_temperature": 0.5,
            "modularity_temperature": 0.5,
            "pseudo_temperature": 0.5,
            "contrastive_feature_dropout": 0.1,
            "teacher_mode": "ppdsc",
            "teacher_epsilon": 5.0,
            "teacher_seed": 123,
            "kmeans_restarts": 100,
            "select_by_modularity": True,
        }

        variants = [
            # name, rounds, epochs, h, z, con, mod, spec, pseudo
            ("karate_v3_r200_e3_h64_z2_con01_mod005_spec20_pseudo20", 200, 3, 64, 2, 0.1, 0.05, 2.0, 2.0),
            ("karate_v3_r200_e3_h64_z3_con01_mod005_spec20_pseudo20", 200, 3, 64, 3, 0.1, 0.05, 2.0, 2.0),
            ("karate_v3_r300_e2_h64_z2_con01_mod005_spec20_pseudo20", 300, 2, 64, 2, 0.1, 0.05, 2.0, 2.0),
            ("karate_v3_r300_e3_h64_z3_con02_mod01_spec10_pseudo20", 300, 3, 64, 3, 0.2, 0.1, 1.0, 2.0),
            ("karate_v3_r200_e3_h128_z3_con01_mod005_spec20_pseudo20", 200, 3, 128, 3, 0.1, 0.05, 2.0, 2.0),
            ("karate_v3_r300_e2_h128_z2_con02_mod01_spec20_pseudo10", 300, 2, 128, 2, 0.2, 0.1, 2.0, 1.0),
        ]

        for name, rounds, epochs, h, z, l_con, l_mod, l_spec, l_pseudo in variants:
            cfg = dict(base)
            cfg.update({
                "config_name": name,
                "rounds": rounds,
                "local_epochs": epochs,
                "hidden_dim": h,
                "embedding_dim": z,
                "lambda_contrastive": l_con,
                "lambda_modularity": l_mod,
                "lambda_spectral": l_spec,
                "lambda_pseudo": l_pseudo,
            })
            configs.append(cfg)

    elif dataset_name == "dblp_subset":
        base = {
            "method": "Proposed V3 Spectral-Guided",
            "method_family": "Proposed",
            "num_clients": 5,
            "partition_mode": "iid",
            "use_alignment": True,
            "use_attention": True,
            "use_ldp": False,
            "clipping_norm": 1.0,
            "noise_multiplier": 0.0,
            "adaptive_ldp": False,
            "lambda_structure": 1.0,
            "contrastive_temperature": 0.5,
            "modularity_temperature": 0.5,
            "pseudo_temperature": 0.5,
            "contrastive_feature_dropout": 0.1,
            "teacher_mode": "ppdsc",
            "teacher_epsilon": 10.0,
            "teacher_seed": 123,
            "kmeans_restarts": 60,
            "select_by_modularity": True,
        }

        variants = [
            # name, rounds, epochs, h, z, use_vae, lr, dropout, beta, align, con, mod, spec, pseudo
            ("dblp_v3_r100_e10_h64_z16_b0001_a005_con01_mod005_spec20_pseudo20", 100, 10, 64, 16, True, 0.005, 0.1, 0.0001, 0.05, 0.1, 0.05, 2.0, 2.0),
            ("dblp_v3_r150_e10_h64_z16_b0001_a005_con01_mod005_spec20_pseudo20", 150, 10, 64, 16, True, 0.005, 0.1, 0.0001, 0.05, 0.1, 0.05, 2.0, 2.0),
            ("dblp_v3_r200_e5_h64_z16_b0001_a005_con01_mod005_spec20_pseudo20", 200, 5, 64, 16, True, 0.005, 0.1, 0.0001, 0.05, 0.1, 0.05, 2.0, 2.0),
            ("dblp_v3_r200_e5_h128_z32_b0001_a005_con01_mod005_spec20_pseudo20", 200, 5, 128, 32, True, 0.003, 0.1, 0.0001, 0.05, 0.1, 0.05, 2.0, 2.0),
            ("dblp_v3_r150_e10_h128_z32_b0001_a005_con02_mod005_spec10_pseudo20", 150, 10, 128, 32, True, 0.003, 0.1, 0.0001, 0.05, 0.2, 0.05, 1.0, 2.0),
            ("dblp_v3_r200_e5_h128_z32_novae_a005_con02_mod005_spec20_pseudo20", 200, 5, 128, 32, False, 0.003, 0.1, 0.0, 0.05, 0.2, 0.05, 2.0, 2.0),
            ("dblp_v3_r100_e10_h64_z16_b001_a01_con01_mod005_spec20_pseudo10", 100, 10, 64, 16, True, 0.005, 0.1, 0.001, 0.1, 0.1, 0.05, 2.0, 1.0),
            ("dblp_v3_r150_e10_h64_z16_b0001_a01_con01_mod01_spec10_pseudo20", 150, 10, 64, 16, True, 0.005, 0.1, 0.0001, 0.1, 0.1, 0.1, 1.0, 2.0),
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
            l_spec,
            l_pseudo,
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
                "lambda_spectral": l_spec,
                "lambda_pseudo": l_pseudo,
            })
            configs.append(cfg)

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    if quick:
        return configs[:2]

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


def already_done(raw_csv: Path, run_id: str) -> bool:
    df = load_existing(raw_csv)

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


def run_single(
    raw_csv: Path,
    dataset_name: str,
    dataset,
    config: dict,
    repeat: int,
    repeats: dict,
):
    run_id = make_run_id(
        dataset_name=dataset_name,
        config=config,
        repeat=repeat,
    )

    if already_done(raw_csv, run_id):
        print(f"Skip existing: {dataset_name} | {config['config_name']} | repeat={repeat}")
        return

    seed = 42 + repeat

    print("\n" + "=" * 80)
    print(f"Dataset: {dataset_name}")
    print(f"Config : {config['config_name']}")
    print(f"Repeat : {repeat}/{repeats[dataset_name]}")
    print("=" * 80)

    result = train_proposed_v3_spectral_federated_model(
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
        adaptive_ldp=config["adaptive_ldp"],
        beta_kl=config["beta_kl"],
        alignment_weight=config["alignment_weight"],
        lambda_structure=config["lambda_structure"],
        lambda_contrastive=config["lambda_contrastive"],
        lambda_modularity=config["lambda_modularity"],
        lambda_spectral=config["lambda_spectral"],
        lambda_pseudo=config["lambda_pseudo"],
        contrastive_temperature=config["contrastive_temperature"],
        modularity_temperature=config["modularity_temperature"],
        pseudo_temperature=config["pseudo_temperature"],
        contrastive_feature_dropout=config["contrastive_feature_dropout"],
        teacher_mode=config["teacher_mode"],
        teacher_epsilon=config["teacher_epsilon"],
        teacher_seed=config["teacher_seed"],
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

    save_row(raw_csv, row)

    print(
        f"Saved | NMI={row['nmi']:.4f} | "
        f"ARI={row['ari']:.4f} | "
        f"F1={row['macro_f1']:.4f} | "
        f"ACC={row['accuracy']:.4f} | "
        f"MOD={row['modularity']:.4f}"
    )

    gc.collect()


def build_summary(raw_csv: Path, summary_csv: Path):
    df = load_existing(raw_csv)

    if df.empty:
        print("No raw V3 results found.")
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
        "adaptive_ldp",
        "beta_kl",
        "alignment_weight",
        "lambda_structure",
        "lambda_contrastive",
        "lambda_modularity",
        "lambda_spectral",
        "lambda_pseudo",
        "teacher_mode",
        "teacher_epsilon",
        "teacher_seed",
        "num_clients",
        "partition_mode",
    ]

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
            f"V3 spectral-guided, teacher={r['teacher_mode']}, "
            f"eps={r['teacher_epsilon']}, "
            f"rounds={int(r['rounds'])}, "
            f"epochs={int(r['local_epochs'])}, "
            f"h={int(r['hidden_dim'])}, "
            f"z={int(r['embedding_dim'])}, "
            f"beta={r['beta_kl']}, "
            f"align={r['alignment_weight']}, "
            f"con={r['lambda_contrastive']}, "
            f"mod={r['lambda_modularity']}, "
            f"spec={r['lambda_spectral']}, "
            f"pseudo={r['lambda_pseudo']}, "
            f"clients={int(r['num_clients'])}, "
            f"partition={r['partition_mode']}"
        ),
        axis=1,
    )

    summary = summary.sort_values(
        by=["dataset", "nmi_mean", "ari_mean"],
        ascending=[True, False, False],
    )

    summary.to_csv(summary_csv, index=False)

    print("\n" + "=" * 80)
    print("V3 SUMMARY")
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

    print(f"\nSaved V3 summary: {summary_csv}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        choices=["all", "karate", "dblp_subset"],
    )
    args = parser.parse_args()

    raw_csv, summary_csv = get_output_paths(
        quick=args.quick,
    )

    repeats = get_repeats(
        quick=args.quick,
    )

    print(f"Using CPU threads: {CPU_THREADS}")
    print(f"Quick mode: {args.quick}")
    print(f"Raw CSV    : {raw_csv}")
    print(f"Summary CSV: {summary_csv}")

    selected_datasets = list(DATASETS.keys())

    if args.dataset != "all":
        selected_datasets = [args.dataset]

    total_runs = 0

    for dataset_name in selected_datasets:
        total_runs += len(get_v3_configs(dataset_name, quick=args.quick)) * repeats[dataset_name]

    print(f"Expected total runs: {total_runs}")

    counter = 0

    for dataset_name in selected_datasets:
        print("\n" + "#" * 80)
        print(f"DATASET: {dataset_name}")
        print("#" * 80)

        dataset = DATASETS[dataset_name]()
        configs = get_v3_configs(dataset_name, quick=args.quick)

        print(f"Configs: {len(configs)}")
        print(f"Repeats: {repeats[dataset_name]}")

        for config in configs:
            for repeat in range(1, repeats[dataset_name] + 1):
                run_single(
                    raw_csv=raw_csv,
                    dataset_name=dataset_name,
                    dataset=dataset,
                    config=config,
                    repeat=repeat,
                    repeats=repeats,
                )

                counter += 1

                if counter % 25 == 0:
                    print("\nCooling down CPU for 20 seconds...\n")
                    time.sleep(20)

        build_summary(
            raw_csv=raw_csv,
            summary_csv=summary_csv,
        )

    print("\nDone.")
    print(f"Raw results : {raw_csv}")
    print(f"Summary    : {summary_csv}")


if __name__ == "__main__":
    main()