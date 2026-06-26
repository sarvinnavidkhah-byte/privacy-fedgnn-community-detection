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
