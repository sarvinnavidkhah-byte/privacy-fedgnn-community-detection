# scripts/bootstrap_phase5.py

from pathlib import Path
import textwrap

PROJECT_FILES = {
    "src/evaluation/result_aggregator.py": r'''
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

    if "proposed" in name:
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

    if "num_clients" in row and pd.notna(row["num_clients"]):
        try:
            parts.append(f"clients={int(row['num_clients'])}")
        except Exception:
            parts.append(f"clients={row['num_clients']}")

    if "partition_mode" in row and pd.notna(row["partition_mode"]) and str(row["partition_mode"]) != "-":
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
''',

    "src/visualization/final_plots.py": r'''
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def save_final_metric_bar_plot(
    best_df: pd.DataFrame,
    dataset: str,
    metric: str,
    output_path: str | Path,
) -> Path:
    """
    Save bar plot for one dataset and one metric.
    """
    metric_col = f"{metric}_mean"

    if metric_col not in best_df.columns:
        raise ValueError(f"Missing metric column: {metric_col}")

    subset = best_df[best_df["dataset"] == dataset].copy()

    if subset.empty:
        raise ValueError(f"No rows found for dataset: {dataset}")

    subset = subset.sort_values(metric_col, ascending=False)

    labels = subset["method_family"].astype(str)

    # Add method name when useful.
    labels = [
        f"{family}\n{method}" if family != method else str(method)
        for family, method in zip(subset["method_family"], subset["method"])
    ]

    values = subset[metric_col].astype(float).to_numpy()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(11, 6))
    plt.bar(labels, values)
    plt.title(f"{dataset} Final Method Comparison: {metric.upper()}")
    plt.xlabel("Method")
    plt.ylabel(metric.upper())
    plt.ylim(0, 1.05)
    plt.xticks(rotation=20, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    return output_path


def save_all_final_metric_plots(
    best_df: pd.DataFrame,
    output_dir: str | Path = "outputs/figures",
    metrics: list[str] | None = None,
) -> list[Path]:
    """
    Save final comparison figures for all datasets and metrics.
    """
    if metrics is None:
        metrics = ["nmi", "ari", "macro_f1", "accuracy", "modularity"]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = []

    for dataset in sorted(best_df["dataset"].dropna().unique()):
        for metric in metrics:
            output_path = output_dir / f"final_comparison_{dataset}_{metric}.png"

            try:
                saved = save_final_metric_bar_plot(
                    best_df=best_df,
                    dataset=dataset,
                    metric=metric,
                    output_path=output_path,
                )
                saved_paths.append(saved)

            except Exception as exc:
                print(f"Warning: could not create figure for {dataset}/{metric}: {exc}")

    return saved_paths


def save_ablation_bar_plot(
    ablation_csv: str | Path,
    output_path: str | Path,
    metric: str = "nmi",
) -> Path:
    """
    Save ablation bar plot from ablation CSV.
    """
    df = pd.read_csv(ablation_csv)

    metric_col = metric
    if metric_col not in df.columns:
        metric_col = f"{metric}_mean"

    if metric_col not in df.columns:
        raise ValueError(f"Missing metric: {metric}")

    df = df.sort_values(metric_col, ascending=False)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))
    plt.bar(df["method"].astype(str), df[metric_col].astype(float))
    plt.title(f"Proposed Model Ablation: {metric.upper()}")
    plt.xlabel("Variant")
    plt.ylabel(metric.upper())
    plt.ylim(0, 1.05)
    plt.xticks(rotation=20, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    return output_path


# Run command:
# python scripts\run_phase5_comparison_figures.py
''',

    "scripts/run_phase5_final_tables.py": r'''
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.evaluation.result_aggregator import (
    aggregate_result_files,
    make_display_table,
    save_final_tables,
    select_best_results,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metric", type=str, default="nmi")
    args = parser.parse_args()

    results_dir = ROOT / "outputs" / "results" / "csv"
    output_dir = ROOT / "outputs" / "tables"

    combined_df = aggregate_result_files(
        results_dir=results_dir,
        include_raw=False,
    )

    if combined_df.empty:
        raise RuntimeError(
            "No result CSV files found. Run Phases 1-4 first."
        )

    paths = save_final_tables(
        combined_df=combined_df,
        output_dir=output_dir,
        target_metric=args.metric,
    )

    best_df = select_best_results(
        combined_df=combined_df,
        target_metric=args.metric,
        exclude_ablation=True,
    )

    display_df = make_display_table(best_df)

    print("\nFinal comparison table:")
    print(display_df.to_string(index=False))

    print("\nSaved files:")
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_phase5_final_tables.py
''',

    "scripts/run_phase5_comparison_figures.py": r'''
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.evaluation.result_aggregator import (
    aggregate_result_files,
    select_best_results,
)
from src.visualization.final_plots import (
    save_all_final_metric_plots,
    save_ablation_bar_plot,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metric", type=str, default="nmi")
    args = parser.parse_args()

    results_dir = ROOT / "outputs" / "results" / "csv"
    figures_dir = ROOT / "outputs" / "figures"

    combined_df = aggregate_result_files(
        results_dir=results_dir,
        include_raw=False,
    )

    if combined_df.empty:
        raise RuntimeError(
            "No result CSV files found. Run Phases 1-4 first."
        )

    best_df = select_best_results(
        combined_df=combined_df,
        target_metric=args.metric,
        exclude_ablation=True,
    )

    saved = save_all_final_metric_plots(
        best_df=best_df,
        output_dir=figures_dir,
    )

    ablation_csv = results_dir / "karate_proposed_ablation_results.csv"

    if ablation_csv.exists():
        save_ablation_bar_plot(
            ablation_csv=ablation_csv,
            output_path=figures_dir / "final_ablation_karate_nmi.png",
            metric="nmi",
        )

    print("\nSaved final comparison figures:")
    for path in saved:
        print(path)

    print(f"\nFigures directory: {figures_dir}")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_phase5_comparison_figures.py
''',

    "scripts/run_phase5_all.py": r'''
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_command(command: list[str]) -> None:
    print("\n" + "=" * 80)
    print("Running:", " ".join(command))
    print("=" * 80)
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    run_command([
        sys.executable,
        "scripts/run_phase5_final_tables.py",
        "--metric",
        "nmi",
    ])

    run_command([
        sys.executable,
        "scripts/run_phase5_comparison_figures.py",
        "--metric",
        "nmi",
    ])

    run_command([
        sys.executable,
        "-m",
        "pytest",
        "tests/test_result_aggregator.py",
        "-v",
    ])

    print("\nPhase 5 completed successfully.")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_phase5_all.py
''',

    "tests/test_result_aggregator.py": r'''
import pandas as pd

from src.evaluation.result_aggregator import (
    aggregate_result_files,
    normalize_result_table,
    select_best_results,
)


def test_normalize_centralized_result(tmp_path):
    csv_path = tmp_path / "karate_centralized_results.csv"

    df = pd.DataFrame([
        {
            "method": "Spectral Clustering",
            "nmi": 0.8,
            "ari": 0.7,
            "macro_f1": 0.75,
            "accuracy": 0.76,
            "modularity": 0.4,
        }
    ])

    df.to_csv(csv_path, index=False)

    normalized = normalize_result_table(csv_path)

    assert "nmi_mean" in normalized.columns
    assert normalized.loc[0, "nmi_mean"] == 0.8
    assert normalized.loc[0, "dataset"] == "karate"
    assert normalized.loc[0, "method_family"] == "Centralized"


def test_aggregate_and_select_best(tmp_path):
    csv1 = tmp_path / "karate_centralized_results.csv"
    csv2 = tmp_path / "karate_ppdsc_results.csv"

    pd.DataFrame([
        {
            "method": "Spectral Clustering",
            "nmi": 0.7,
            "ari": 0.6,
            "macro_f1": 0.65,
            "accuracy": 0.66,
            "modularity": 0.3,
        }
    ]).to_csv(csv1, index=False)

    pd.DataFrame([
        {
            "dataset": "karate",
            "method": "ppDSC-style RR + debias",
            "epsilon": 1.0,
            "nmi_mean": 0.5,
            "ari_mean": 0.4,
            "macro_f1_mean": 0.45,
            "accuracy_mean": 0.46,
            "modularity_mean": 0.2,
        },
        {
            "dataset": "karate",
            "method": "ppDSC-style RR + debias",
            "epsilon": 5.0,
            "nmi_mean": 0.8,
            "ari_mean": 0.7,
            "macro_f1_mean": 0.75,
            "accuracy_mean": 0.76,
            "modularity_mean": 0.35,
        },
    ]).to_csv(csv2, index=False)

    combined = aggregate_result_files(tmp_path)
    best = select_best_results(combined, target_metric="nmi")

    assert not combined.empty
    assert not best.empty
    assert best["nmi_mean"].max() == 0.8


# Run command:
# python -m pytest tests\test_result_aggregator.py -v
''',
}


def write_file(path: str, content: str) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = textwrap.dedent(content).strip() + "\n"
    file_path.write_text(cleaned, encoding="utf-8")


def main():
    for path, content in PROJECT_FILES.items():
        write_file(path, content)
        print(f"Written: {path}")

    print("\nPhase 5 files created successfully.")
    print("\nNext commands:")
    print("python scripts\\run_phase5_final_tables.py")
    print("python scripts\\run_phase5_comparison_figures.py")
    print("python scripts\\run_phase5_all.py")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\bootstrap_phase5.py