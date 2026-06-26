from pathlib import Path
from typing import Iterable, Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def ensure_parent_dir(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_metrics_bar_plot(
    df: pd.DataFrame,
    output_path: str | Path,
    title: str = "Community Detection Results",
    method_col: str = "method",
    metric_cols: Optional[Iterable[str]] = None,
) -> Path:
    """
    Save a grouped bar chart of evaluation metrics.
    """
    output_path = ensure_parent_dir(output_path)

    if metric_cols is None:
        metric_cols = ["nmi", "ari", "macro_f1", "accuracy", "modularity"]

    metric_cols = [col for col in metric_cols if col in df.columns]

    if not metric_cols:
        raise ValueError("No valid metric columns found for plotting.")

    plot_df = df[[method_col] + metric_cols].copy()
    plot_df = plot_df.set_index(method_col)

    ax = plot_df.plot(kind="bar", figsize=(10, 6), rot=0)

    ax.set_title(title)
    ax.set_xlabel("Method")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(title="Metric", loc="best")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    return output_path


def save_metric_line_plot(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    group_col: str,
    output_path: str | Path,
    title: str,
) -> Path:
    """
    Save a generic line plot.
    """
    output_path = ensure_parent_dir(output_path)

    plt.figure(figsize=(9, 6))

    for group_value, group_df in df.groupby(group_col):
        group_df = group_df.sort_values(x_col)

        plt.plot(
            group_df[x_col],
            group_df[y_col],
            marker="o",
            label=str(group_value),
        )

    plt.title(title)
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(title=group_col)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    return output_path


def save_privacy_curve_plot(
    summary_df: pd.DataFrame,
    metric: str,
    output_path: str | Path,
    title: str,
    x_col: str = "epsilon",
    method_col: str = "method",
) -> Path:
    """
    Save epsilon-vs-metric plot from summary dataframe.

    Required columns:
        epsilon
        method
        {metric}_mean
        {metric}_std
    """
    output_path = ensure_parent_dir(output_path)

    mean_col = f"{metric}_mean"
    std_col = f"{metric}_std"

    if mean_col not in summary_df.columns:
        raise ValueError(f"Missing column: {mean_col}")

    plt.figure(figsize=(9, 6))

    if method_col in summary_df.columns:
        groups = summary_df.groupby(method_col)
    else:
        groups = [("method", summary_df)]

    for group_value, group_df in groups:
        group_df = group_df.sort_values(x_col)

        x = group_df[x_col].to_numpy()
        y = group_df[mean_col].to_numpy()

        if std_col in group_df.columns:
            y_std = group_df[std_col].fillna(0.0).to_numpy()
        else:
            y_std = 0.0

        plt.plot(x, y, marker="o", label=str(group_value))

        if not isinstance(y_std, float):
            plt.fill_between(x, y - y_std, y + y_std, alpha=0.15)

    plt.title(title)
    plt.xlabel("Privacy budget epsilon")
    plt.ylabel(metric)
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    return output_path


# Run command:
# python scripts\run_centralized.py
