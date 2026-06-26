# scripts/prepare_phase6a_for_phase5.py

from pathlib import Path
import shutil
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = ROOT / "outputs" / "results" / "csv"

# ============================================================
# UPDATED: include ALL possible Phase6A outputs (including recovery)
# ============================================================

SOURCE_FILES = [
    CSV_DIR / "phase6a_final_recovery_results.csv",
    CSV_DIR / "phase6a_final_recovery_summary.csv",

    CSV_DIR / "phase6a_rescue_stage2_topk_repeats.csv",
    CSV_DIR / "phase6a_rescue_stage1_search.csv",
    CSV_DIR / "phase6a_rescue_topk_summary.csv",

    CSV_DIR / "phase6a_final_configs_results.csv",
    CSV_DIR / "phase6a_final_configs_summary.csv",

    CSV_DIR / "phase6a_final_optimized_results.csv",
    CSV_DIR / "phase6a_top_hyperparameters_results.csv",
    CSV_DIR / "phase6a_progressive_results.csv",
    CSV_DIR / "phase6a_staged_optimized_results.csv",
]

OUTPUT_FILE = CSV_DIR / "proposed_optimized_results.csv"
ARCHIVE_DIR = CSV_DIR / "archive_phase6a_raw"

METRICS = ["nmi", "ari", "macro_f1", "accuracy", "modularity"]

PARAM_COLS = [
    "dataset",
    "rounds",
    "local_epochs",
    "hidden_dim",
    "embedding_dim",
    "beta_kl",
    "alignment_weight",
]


# ============================================================
# Load & merge all available sources
# ============================================================

def load_all_sources():
    dfs = []

    for path in SOURCE_FILES:
        if path.exists():
            print(f"Loading: {path.name}")
            df = pd.read_csv(path)
            dfs.append(df)

    if not dfs:
        raise FileNotFoundError("No Phase6A CSV files found.")

    df_all = pd.concat(dfs, ignore_index=True)

    # normalize dataset names
    df_all["dataset"] = df_all["dataset"].replace({
        "dblp": "dblp_subset",
        "DBLP": "dblp_subset",
        "DBLP_subset": "dblp_subset",
        "karate_club": "karate",
    })

    return df_all


# ============================================================
# Build clean summary
# ============================================================

def build_summary(df: pd.DataFrame) -> pd.DataFrame:

    missing_metrics = [m for m in METRICS if m not in df.columns]
    if missing_metrics:
        raise ValueError(f"Missing metrics: {missing_metrics}")

    for col in PARAM_COLS:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    grouped = df.groupby(PARAM_COLS, dropna=False)

    rows = []

    for keys, group in grouped:
        row = dict(zip(PARAM_COLS, keys))

        row["method"] = "Proposed Optimized"
        row["method_family"] = "Proposed"

        row["num_clients"] = 1 if row["dataset"] == "karate" else 5
        row["partition_mode"] = "iid"

        row["repeats"] = len(group)

        for m in METRICS:
            row[f"{m}_mean"] = group[m].mean()
            row[f"{m}_std"] = group[m].std(ddof=0)

        # selection string (paper-friendly)
        row["selected_setting"] = (
            f"rounds={row['rounds']}, "
            f"epochs={row['local_epochs']}, "
            f"h={row['hidden_dim']}, "
            f"z={row['embedding_dim']}, "
            f"beta={row['beta_kl']}, "
            f"align={row['alignment_weight']}"
        )

        rows.append(row)

    summary = pd.DataFrame(rows)

    # IMPORTANT: proper ranking for community detection
    summary = summary.sort_values(
        by=["dataset", "nmi_mean", "ari_mean"],
        ascending=[True, False, False]
    )

    return summary


# ============================================================
# Archive old files safely
# ============================================================

def archive_files():
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    for file in CSV_DIR.glob("phase6a*.csv"):
        target = ARCHIVE_DIR / file.name

        if target.exists():
            target.unlink()

        shutil.move(str(file), str(target))
        print(f"Archived: {file.name}")


# ============================================================
# Main
# ============================================================

def main():

    df = load_all_sources()

    print("\nTotal rows loaded:", len(df))
    print("Datasets:", df["dataset"].unique())

    summary = build_summary(df)

    summary.to_csv(OUTPUT_FILE, index=False)

    print("\n================ FINAL RESULTS =================")

    for dataset, group in summary.groupby("dataset"):
        best = group.iloc[0]

        print("\nDataset:", dataset)
        print(best[[
            "method",
            "selected_setting",
            "nmi_mean",
            "ari_mean",
            "accuracy_mean",
            "macro_f1_mean",
            "modularity_mean",
            "repeats"
        ]].to_string())

    archive_files()

    print("\nSaved:", OUTPUT_FILE)
    print("Next step:")
    print("python scripts\\run_phase5_all.py")


if __name__ == "__main__":
    main()