from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


METRICS = ["nmi", "ari", "macro_f1", "accuracy", "modularity"]


def infer_dataset_from_filename(path: str | Path) -> str:
    """
    Infer dataset name from CSV filename.
    """
    name = Path(path).name.lower()

    if "karate" in name:
        return "karate"

    if "dblp" in name:
        return "dblp_subset"

    return "unknown"


def infer_family_from_filename(path: str | Path) -> str:
    """
    Infer method family from CSV filename.
    """
    name = Path(path).name.lower()

    if "centralized" in name:
        return "Centralized"

    if "ppdsc" in name:
        return "ppDSC"

    if "fedgnn_ldp" in name:
        return "FedGNN + LDP"

    if "proposed_ablation" in name or "ablation" in name:
        return "Ablation"

    if "proposed" in name or "phase6a" in name or "optimized" in name:
        return "Proposed"

    return "Unknown"


def is_raw_result_file(path: str | Path) -> bool:
    """
    Ignore raw repeat-level files when building final comparison tables.
    """
    name = Path(path).name.lower()
    return "_raw_" in name or name.endswith("_raw_results.csv")


def normalize_result_table(
    csv_path: str | Path,
) -> pd.DataFrame:
    """
    Convert different result CSV formats into one unified format.

    Supported inputs:
    - Centralized result files with nmi, ari, macro_f1, accuracy, modularity
    - Summary result files with nmi_mean, ari_mean, ...
    - Ablation result files
    """
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)

    if df.empty:
        return pd.DataFrame()

    dataset = infer_dataset_from_filename(csv_path)
    family = infer_family_from_filename(csv_path)

    if "dataset" not in df.columns:
        df["dataset"] = dataset

    df["dataset"] = df["dataset"].replace({
    "dblp": "dblp_subset",
    "DBLP": "dblp_subset",
    "DBLP_subset": "dblp_subset",
    "karate_club": "karate",
})

    df["method_family"] = family
    df["source_file"] = csv_path.name

    if "method" not in df.columns:
        df["method"] = family

    for metric in METRICS:
        mean_col = f"{metric}_mean"
        std_col = f"{metric}_std"

        if mean_col not in df.columns:
            if metric in df.columns:
                df[mean_col] = df[metric]
            else:
                df[mean_col] = np.nan

        if std_col not in df.columns:
            df[std_col] = 0.0

    if "epsilon" not in df.columns:
        df["epsilon"] = np.nan

    if "noise_multiplier" not in df.columns:
        df["noise_multiplier"] = np.nan

    if "num_clients" not in df.columns:
        df["num_clients"] = np.nan

    if "partition_mode" not in df.columns:
        df["partition_mode"] = "-"

    df["selected_setting"] = df.apply(build_setting_string, axis=1)

    keep_cols = [
        "dataset",
        "method_family",
        "method",
        "selected_setting",
        "epsilon",
        "noise_multiplier",
        "num_clients",
        "partition_mode",
        "source_file",
    ]

    for metric in METRICS:
        keep_cols.append(f"{metric}_mean")
        keep_cols.append(f"{metric}_std")

    existing_cols = [col for col in keep_cols if col in df.columns]

    return df[existing_cols].copy()


def build_setting_string(row: pd.Series) -> str:
    """
    Build compact hyperparameter description.
    """
    parts = []

    if "epsilon" in row and pd.notna(row["epsilon"]):
        parts.append(f"epsilon={row['epsilon']}")

    if "noise_multiplier" in row and pd.notna(row["noise_multiplier"]):
        parts.append(f"noise={row['noise_multiplier']}")

    if "rounds" in row and pd.notna(row["rounds"]):
        try:
            parts.append(f"rounds={int(row['rounds'])}")
        except Exception:
            parts.append(f"rounds={row['rounds']}")

    if "local_epochs" in row and pd.notna(row["local_epochs"]):
        try:
            parts.append(f"epochs={int(row['local_epochs'])}")
        except Exception:
            parts.append(f"epochs={row['local_epochs']}")

    if "hidden_dim" in row and pd.notna(row["hidden_dim"]):
        try:
            parts.append(f"h={int(row['hidden_dim'])}")
        except Exception:
            parts.append(f"h={row['hidden_dim']}")

    if "embedding_dim" in row and pd.notna(row["embedding_dim"]):
        try:
            parts.append(f"z={int(row['embedding_dim'])}")
        except Exception:
            parts.append(f"z={row['embedding_dim']}")

    if "beta_kl" in row and pd.notna(row["beta_kl"]):
        parts.append(f"beta={row['beta_kl']}")

    if "alignment_weight" in row and pd.notna(row["alignment_weight"]):
        parts.append(f"align={row['alignment_weight']}")

    if "num_clients" in row and pd.notna(row["num_clients"]):
        try:
            parts.append(f"clients={int(row['num_clients'])}")
        except Exception:
            parts.append(f"clients={row['num_clients']}")

    if (
        "partition_mode" in row
        and pd.notna(row["partition_mode"])
        and str(row["partition_mode"]) != "-"
    ):
        parts.append(f"partition={row['partition_mode']}")

    if not parts:
        return "-"

    return ", ".join(parts)


def aggregate_result_files(
    results_dir: str | Path = "outputs/results/csv",
    include_raw: bool = False,
) -> pd.DataFrame:
    """
    Load and normalize all result CSV files.
    """
    results_dir = Path(results_dir)

    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory does not exist: {results_dir}")

    frames = []

    for csv_path in sorted(results_dir.glob("*.csv")):
        if not include_raw and is_raw_result_file(csv_path):
            continue

        try:
            normalized = normalize_result_table(csv_path)

            if not normalized.empty:
                frames.append(normalized)

        except Exception as exc:
            print(f"Warning: could not parse {csv_path.name}: {exc}")

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)

    for metric in METRICS:
        combined[f"{metric}_mean"] = pd.to_numeric(combined[f"{metric}_mean"], errors="coerce")
        combined[f"{metric}_std"] = pd.to_numeric(combined[f"{metric}_std"], errors="coerce")

    return combined


def select_best_results(
    combined_df: pd.DataFrame,
    target_metric: str = "nmi",
    exclude_ablation: bool = True,
) -> pd.DataFrame:
    """
    Select the best row for each dataset/method based on target metric.
    """
    if combined_df.empty:
        return combined_df

    metric_col = f"{target_metric}_mean"

    if metric_col not in combined_df.columns:
        raise ValueError(f"Missing metric column: {metric_col}")

    df = combined_df.copy()

    if exclude_ablation:
        df = df[df["method_family"] != "Ablation"].copy()

    df = df.dropna(subset=[metric_col])

    if df.empty:
        return df

    group_cols = ["dataset", "method_family", "method"]

    selected_rows = []

    for _, group in df.groupby(group_cols):
        best_idx = group[metric_col].idxmax()
        selected_rows.append(df.loc[best_idx])

    best_df = pd.DataFrame(selected_rows)

    best_df = best_df.sort_values(
        by=["dataset", metric_col],
        ascending=[True, False],
    )

    return best_df.reset_index(drop=True)


def make_display_table(
    df: pd.DataFrame,
    decimals: int = 4,
) -> pd.DataFrame:
    """
    Create a clean paper-facing display table.
    """
    if df.empty:
        return df

    out = df.copy()

    rename_map = {
        "dataset": "Dataset",
        "method_family": "Family",
        "method": "Method",
        "selected_setting": "Selected Setting",
        "nmi_mean": "NMI",
        "ari_mean": "ARI",
        "macro_f1_mean": "Macro-F1",
        "accuracy_mean": "Accuracy",
        "modularity_mean": "Modularity",
    }

    columns = [
        "dataset",
        "method_family",
        "method",
        "selected_setting",
        "nmi_mean",
        "ari_mean",
        "macro_f1_mean",
        "accuracy_mean",
        "modularity_mean",
    ]

    existing = [col for col in columns if col in out.columns]
    out = out[existing].rename(columns=rename_map)

    metric_cols = ["NMI", "ARI", "Macro-F1", "Accuracy", "Modularity"]

    for col in metric_cols:
        if col in out.columns:
            out[col] = out[col].astype(float).round(decimals)

    return out


def save_markdown_table(
    df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """
    Save Markdown table.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    text = df.to_markdown(index=False)
    output_path.write_text(text, encoding="utf-8")

    return output_path


def save_latex_table(
    df: pd.DataFrame,
    output_path: str | Path,
    caption: str = "Final comparison of community detection methods.",
    label: str = "tab:final_comparison",
) -> Path:
    """
    Save LaTeX table.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    latex = df.to_latex(
        index=False,
        escape=True,
        caption=caption,
        label=label,
        float_format="%.4f",
    )

    output_path.write_text(latex, encoding="utf-8")

    return output_path


def save_final_tables(
    combined_df: pd.DataFrame,
    output_dir: str | Path = "outputs/tables",
    target_metric: str = "nmi",
) -> dict:
    """
    Save complete and best-comparison tables.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_df = select_best_results(
        combined_df=combined_df,
        target_metric=target_metric,
        exclude_ablation=True,
    )

    display_df = make_display_table(best_df)

    paths = {}

    combined_path = output_dir / "all_normalized_results.csv"
    best_path = output_dir / f"final_comparison_best_by_{target_metric}.csv"
    md_path = output_dir / f"final_comparison_best_by_{target_metric}.md"
    tex_path = output_dir / f"final_comparison_best_by_{target_metric}.tex"

    combined_df.to_csv(combined_path, index=False)
    best_df.to_csv(best_path, index=False)

    save_markdown_table(display_df, md_path)
    save_latex_table(display_df, tex_path)

    paths["combined_csv"] = combined_path
    paths["best_csv"] = best_path
    paths["markdown"] = md_path
    paths["latex"] = tex_path

    return paths


# Run command:
# python scripts\run_phase5_final_tables.py
