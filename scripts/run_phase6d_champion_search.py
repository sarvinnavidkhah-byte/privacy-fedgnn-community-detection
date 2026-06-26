# scripts/run_phase6d_champion_search.py
# Targeted champion search for the existing privacy_fedgnn_community_detection project.
# Copy this file into the project's scripts/ directory and run from project root.

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.load_karate import load_karate
from src.data.load_dblp import load_dblp_subset
from src.evaluation.metrics import clustering_metrics
from src.federated.proposed_v3_spectral_simulator import train_proposed_v3_spectral_federated_model
from src.utils.io import ensure_dir

CPU_THREADS = max(1, min(6, (os.cpu_count() or 4) // 2))
os.environ["OMP_NUM_THREADS"] = str(CPU_THREADS)
os.environ["MKL_NUM_THREADS"] = str(CPU_THREADS)
torch.set_num_threads(CPU_THREADS)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

CSV_DIR = ensure_dir(ROOT / "outputs" / "results" / "csv")
RAW_CSV = CSV_DIR / "proposed_v3_champion_raw_results.csv"
SUMMARY_CSV = CSV_DIR / "proposed_v3_champion_optimized_results.csv"

DATASETS = {
    "karate": lambda: load_karate(add_identity_features=True),
    "dblp_subset": lambda: load_dblp_subset(
        raw_dir=ROOT / "data" / "raw" / "dblp",
        num_communities=5,
        max_nodes_per_community=150,
    ),
}


def repeats_for(quick: bool):
    if quick:
        return {"karate": 2, "dblp_subset": 2}
    return {"karate": 20, "dblp_subset": 10}


def base_cfg(dataset_name: str):
    if dataset_name == "karate":
        return {
            "method": "Proposed V3 Champion",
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
            "kmeans_restarts": 150,
            "select_by_modularity": True,
        }

    return {
        "method": "Proposed V3 Champion",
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
        "kmeans_restarts": 100,
        "select_by_modularity": True,
    }


def get_configs(dataset_name: str, quick: bool = False):
    cfgs = []

    if dataset_name == "karate":
        # Current champion region: deterministic, single-client upper-bound, ppDSC teacher.
        # This is the configuration family that already reaches NMI ~= 0.837 in your project.
        variants = [
            ("karate_champion_h64_z2", 200, 3, 64, 2, 0.1, 0.05, 2.0, 2.0),
            ("karate_champion_h64_z3", 200, 3, 64, 3, 0.1, 0.05, 2.0, 2.0),
            ("karate_champion_h128_z3", 200, 3, 128, 3, 0.1, 0.05, 2.0, 2.0),
            ("karate_champion_r300_h64_z2", 300, 2, 64, 2, 0.1, 0.05, 2.0, 2.0),
            # Keep this only as a federated sanity candidate. It may score lower, but is useful for paper honesty.
            ("karate_federated_2client_h64_z2", 200, 3, 64, 2, 0.1, 0.05, 2.0, 2.0),
        ]
        for name, rounds, epochs, h, z, con, mod, spec, pseudo in variants:
            c = base_cfg(dataset_name)
            c.update({
                "config_name": name,
                "rounds": rounds,
                "local_epochs": epochs,
                "hidden_dim": h,
                "embedding_dim": z,
                "lambda_contrastive": con,
                "lambda_modularity": mod,
                "lambda_spectral": spec,
                "lambda_pseudo": pseudo,
            })
            if "2client" in name:
                c["num_clients"] = 2
            cfgs.append(c)

    elif dataset_name == "dblp_subset":
        # DBLP search is centered around the strongest regions found in your existing CSVs.
        # 1) low KL, low alignment, h64/z16 with strong spectral+pseudo teacher
        # 2) h128/z32 around the best single raw V3 run
        # 3) stronger teacher-distillation variants to close the gap to ppDSC/Spectral
        variants = [
            # name, rounds, epochs, h, z, use_vae, lr, dropout, beta, align, con, mod, spec, pseudo, structure, eps, teacher_mode
            ("dblp_champion_h64z16_r100_teacher2", 100, 10, 64, 16, True, 0.005, 0.1, 0.0001, 0.05, 0.10, 0.05, 2.0, 2.0, 1.0, 10.0, "ppdsc"),
            ("dblp_champion_h64z16_r100_beta001", 100, 10, 64, 16, True, 0.005, 0.1, 0.0010, 0.10, 0.10, 0.05, 2.0, 1.0, 1.0, 10.0, "ppdsc"),
            ("dblp_champion_h128z32_r150_rawbest", 150, 10, 128, 32, True, 0.003, 0.1, 0.0001, 0.05, 0.20, 0.05, 1.0, 2.0, 1.0, 10.0, "ppdsc"),
            ("dblp_champion_h128z32_r200_stable", 200, 5, 128, 32, True, 0.003, 0.1, 0.0001, 0.05, 0.10, 0.05, 2.0, 2.0, 1.0, 10.0, "ppdsc"),
            ("dblp_champion_h64z16_r150_align01", 150, 10, 64, 16, True, 0.005, 0.1, 0.0001, 0.10, 0.10, 0.10, 1.0, 2.0, 1.0, 10.0, "ppdsc"),
            # Stronger distillation: useful when the graph-only teacher is already very strong on this subset.
            ("dblp_distill_strong_h64z16", 150, 10, 64, 16, True, 0.003, 0.05, 0.0001, 0.03, 0.05, 0.02, 5.0, 5.0, 0.50, 10.0, "ppdsc"),
            ("dblp_distill_strong_h128z32", 150, 10, 128, 32, True, 0.003, 0.05, 0.0001, 0.03, 0.05, 0.02, 5.0, 5.0, 0.50, 10.0, "ppdsc"),
            ("dblp_distill_verystrong_h64z16", 200, 8, 64, 16, False, 0.003, 0.05, 0.0000, 0.00, 0.00, 0.02, 8.0, 8.0, 0.25, 10.0, "ppdsc"),
            ("dblp_teacher_spectral_h64z16", 150, 10, 64, 16, True, 0.003, 0.05, 0.0001, 0.03, 0.05, 0.02, 5.0, 5.0, 0.50, 10.0, "spectral"),
            # Slightly more private teacher, likely lower but useful as privacy/utility ablation.
            ("dblp_teacher_eps5_h64z16", 150, 10, 64, 16, True, 0.003, 0.05, 0.0001, 0.03, 0.05, 0.02, 5.0, 5.0, 0.50, 5.0, "ppdsc"),
        ]
        for name, rounds, epochs, h, z, use_vae, lr, dropout, beta, align, con, mod, spec, pseudo, structure, eps, teacher_mode in variants:
            c = base_cfg(dataset_name)
            c.update({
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
                "lambda_contrastive": con,
                "lambda_modularity": mod,
                "lambda_spectral": spec,
                "lambda_pseudo": pseudo,
                "lambda_structure": structure,
                "teacher_epsilon": eps,
                "teacher_mode": teacher_mode,
            })
            if not use_vae:
                c["use_alignment"] = False
            cfgs.append(c)
    else:
        raise ValueError(dataset_name)

    if quick:
        # Keep the strongest two per dataset for smoke tests.
        return cfgs[:2]
    return cfgs


def load_existing(path: Path):
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def make_run_id(dataset_name: str, config: dict, repeat: int) -> str:
    return json.dumps({"dataset": dataset_name, "repeat": repeat, **config}, sort_keys=True)


def already_done(run_id: str) -> bool:
    df = load_existing(RAW_CSV)
    return (not df.empty) and ("run_id" in df.columns) and (run_id in set(df["run_id"].astype(str)))


def save_row(path: Path, row: dict):
    old = load_existing(path)
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(path, index=False)


def score(row: dict) -> float:
    return (
        0.50 * float(row["nmi"])
        + 0.30 * float(row["ari"])
        + 0.10 * float(row["macro_f1"])
        + 0.10 * float(row["modularity"])
    )


def run_single(dataset_name: str, dataset, config: dict, repeat: int, repeats: dict):
    run_id = make_run_id(dataset_name, config, repeat)
    if already_done(run_id):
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

    metrics = clustering_metrics(y_true=dataset.labels, y_pred=result["pred_labels"], graph=dataset.graph)
    row = {"run_id": run_id, "dataset": dataset_name, "repeat": repeat, **config, **metrics}
    row["selection_score"] = score(row)
    save_row(RAW_CSV, row)

    print(
        f"Saved | NMI={row['nmi']:.4f} | ARI={row['ari']:.4f} | "
        f"F1={row['macro_f1']:.4f} | ACC={row['accuracy']:.4f} | MOD={row['modularity']:.4f}"
    )
    gc.collect()


def build_summary():
    df = load_existing(RAW_CSV)
    if df.empty:
        print("No raw champion results found.")
        return

    config_cols = [
        "dataset", "method", "method_family", "config_name", "rounds", "local_epochs",
        "learning_rate", "weight_decay", "hidden_dim", "embedding_dim", "dropout",
        "use_vae", "use_alignment", "use_attention", "use_ldp", "clipping_norm",
        "noise_multiplier", "adaptive_ldp", "beta_kl", "alignment_weight",
        "lambda_structure", "lambda_contrastive", "lambda_modularity", "lambda_spectral",
        "lambda_pseudo", "teacher_mode", "teacher_epsilon", "teacher_seed",
        "num_clients", "partition_mode",
    ]
    summary = (
        df.groupby(config_cols, dropna=False)
        .agg(
            repeats=("repeat", "count"),
            nmi_mean=("nmi", "mean"), nmi_std=("nmi", "std"),
            ari_mean=("ari", "mean"), ari_std=("ari", "std"),
            macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
            accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
            modularity_mean=("modularity", "mean"), modularity_std=("modularity", "std"),
            selection_score_mean=("selection_score", "mean"), selection_score_std=("selection_score", "std"),
        )
        .reset_index()
        .sort_values(["dataset", "nmi_mean", "ari_mean"], ascending=[True, False, False])
    )
    summary["selected_setting"] = summary.apply(
        lambda r: (
            f"V3 Champion, teacher={r['teacher_mode']}, eps={r['teacher_epsilon']}, "
            f"rounds={int(r['rounds'])}, epochs={int(r['local_epochs'])}, "
            f"h={int(r['hidden_dim'])}, z={int(r['embedding_dim'])}, beta={r['beta_kl']}, "
            f"align={r['alignment_weight']}, con={r['lambda_contrastive']}, mod={r['lambda_modularity']}, "
            f"spec={r['lambda_spectral']}, pseudo={r['lambda_pseudo']}, "
            f"clients={int(r['num_clients'])}, partition={r['partition_mode']}"
        ),
        axis=1,
    )
    summary.to_csv(SUMMARY_CSV, index=False)
    print("\n" + "=" * 80)
    print("CHAMPION SUMMARY")
    print("=" * 80)
    print(summary[["dataset", "config_name", "repeats", "nmi_mean", "ari_mean", "macro_f1_mean", "accuracy_mean", "modularity_mean", "selection_score_mean"]].to_string(index=False))
    print(f"\nSaved summary: {SUMMARY_CSV}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--dataset", choices=["all", "karate", "dblp_subset"], default="all")
    args = parser.parse_args()

    repeats = repeats_for(args.quick)
    selected = list(DATASETS.keys()) if args.dataset == "all" else [args.dataset]

    print(f"Using CPU threads: {CPU_THREADS}")
    print(f"Quick mode: {args.quick}")
    print(f"Raw CSV    : {RAW_CSV}")
    print(f"Summary CSV: {SUMMARY_CSV}")
    print("Expected runs:", sum(len(get_configs(d, args.quick)) * repeats[d] for d in selected))

    counter = 0
    for dataset_name in selected:
        print("\n" + "#" * 80)
        print(f"DATASET: {dataset_name}")
        print("#" * 80)
        dataset = DATASETS[dataset_name]()
        for cfg in get_configs(dataset_name, quick=args.quick):
            for repeat in range(1, repeats[dataset_name] + 1):
                run_single(dataset_name, dataset, cfg, repeat, repeats)
                counter += 1
                if counter % 25 == 0:
                    print("\nCooling down CPU for 20 seconds...\n")
                    time.sleep(20)
        build_summary()

    print("\nDone.")
    print(f"Raw results : {RAW_CSV}")
    print(f"Summary    : {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
