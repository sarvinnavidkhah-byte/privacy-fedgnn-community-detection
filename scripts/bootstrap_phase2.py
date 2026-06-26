# scripts/bootstrap_phase2.py

from pathlib import Path
import textwrap

PROJECT_FILES = {
    "src/privacy/randomized_response.py": r'''
import numpy as np


def epsilon_to_q(epsilon: float) -> float:
    """
    Convert privacy budget epsilon to symmetric randomized-response probability.

    q = q_prime = exp(epsilon) / (1 + exp(epsilon))
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be positive.")

    if epsilon > 50:
        return 1.0

    exp_eps = np.exp(epsilon)
    return float(exp_eps / (1.0 + exp_eps))


def validate_privacy_parameters(q: float, q_prime: float) -> None:
    """
    Validate randomized-response probabilities.
    """
    if not (0.0 <= q <= 1.0):
        raise ValueError("q must be between 0 and 1.")

    if not (0.0 <= q_prime <= 1.0):
        raise ValueError("q_prime must be between 0 and 1.")

    if q + q_prime <= 1.0:
        raise ValueError("q + q_prime must be greater than 1 for debiasing.")


def randomized_response_adjacency(
    adjacency: np.ndarray,
    epsilon: float | None = None,
    q: float | None = None,
    q_prime: float | None = None,
    seed: int | None = None,
) -> tuple[np.ndarray, float, float]:
    """
    Apply randomized response to an undirected binary adjacency matrix.

    If A_ij = 1:
        A_tilde_ij remains 1 with probability q.

    If A_ij = 0:
        A_tilde_ij remains 0 with probability q_prime,
        so it flips to 1 with probability 1 - q_prime.

    Returns:
        perturbed adjacency, q, q_prime
    """
    if epsilon is not None:
        q = epsilon_to_q(epsilon)
        q_prime = q

    if q is None or q_prime is None:
        raise ValueError("Provide either epsilon or both q and q_prime.")

    validate_privacy_parameters(q, q_prime)

    rng = np.random.default_rng(seed)

    A = np.asarray(adjacency, dtype=np.float32)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("adjacency must be a square matrix.")

    A = (A > 0).astype(np.int8)
    np.fill_diagonal(A, 0)

    n = A.shape[0]
    upper_i, upper_j = np.triu_indices(n, k=1)
    original_values = A[upper_i, upper_j]

    prob_one = np.where(original_values == 1, q, 1.0 - q_prime)
    sampled_edges = (rng.random(len(prob_one)) < prob_one).astype(np.float32)

    A_tilde = np.zeros((n, n), dtype=np.float32)
    A_tilde[upper_i, upper_j] = sampled_edges
    A_tilde[upper_j, upper_i] = sampled_edges
    np.fill_diagonal(A_tilde, 0.0)

    return A_tilde, float(q), float(q_prime)


def bias_correct_adjacency(
    rr_adjacency: np.ndarray,
    q: float,
    q_prime: float,
) -> np.ndarray:
    """
    Debias randomized-response adjacency matrix.

    E[A_tilde_ij] = P_ij * (q + q_prime - 1) + (1 - q_prime)

    Therefore:
    P_hat_ij = (A_tilde_ij - (1 - q_prime)) / (q + q_prime - 1)
    """
    validate_privacy_parameters(q, q_prime)

    A_tilde = np.asarray(rr_adjacency, dtype=np.float32)
    denominator = q + q_prime - 1.0

    A_debiased = (A_tilde - (1.0 - q_prime)) / denominator
    np.fill_diagonal(A_debiased, 0.0)

    A_debiased = 0.5 * (A_debiased + A_debiased.T)

    return A_debiased.astype(np.float32)


def build_ppdsc_matrix(
    debiased_adjacency: np.ndarray,
    rr_adjacency: np.ndarray,
    q: float,
    q_prime: float,
    diagonal_bias_correction: bool = True,
) -> np.ndarray:
    """
    Build ppDSC-style squared matrix.

    For the single-layer adaptation:
        M = A_debiased^2 / n

    Optional diagonal correction follows the ppDSC idea:
        subtract q_prime^2 * degree_tilde_i / (n * (q + q_prime - 1)^2)
        from the diagonal.
    """
    A_debiased = np.asarray(debiased_adjacency, dtype=np.float32)
    A_tilde = np.asarray(rr_adjacency, dtype=np.float32)

    n = A_debiased.shape[0]
    denominator = q + q_prime - 1.0

    M = (A_debiased @ A_debiased) / max(n, 1)

    if diagonal_bias_correction:
        rr_degrees = A_tilde.sum(axis=1)
        correction = (q_prime ** 2) * rr_degrees / (max(n, 1) * (denominator ** 2))
        diag_idx = np.diag_indices(n)
        M[diag_idx] = M[diag_idx] - correction

    M = 0.5 * (M + M.T)

    return M.astype(np.float32)


def perturb_debias_and_square(
    adjacency: np.ndarray,
    epsilon: float,
    seed: int | None = None,
    diagonal_bias_correction: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """
    Complete privacy pipeline:
        adjacency
        -> randomized response
        -> debiased adjacency
        -> ppDSC squared matrix
    """
    A_tilde, q, q_prime = randomized_response_adjacency(
        adjacency=adjacency,
        epsilon=epsilon,
        seed=seed,
    )

    A_debiased = bias_correct_adjacency(
        rr_adjacency=A_tilde,
        q=q,
        q_prime=q_prime,
    )

    M = build_ppdsc_matrix(
        debiased_adjacency=A_debiased,
        rr_adjacency=A_tilde,
        q=q,
        q_prime=q_prime,
        diagonal_bias_correction=diagonal_bias_correction,
    )

    return A_tilde, A_debiased, M, q, q_prime


# Run command:
# python -m pytest tests\test_privacy.py
''',

    "src/baselines/ppdsc.py": r'''
from typing import Dict, Tuple

import numpy as np
from sklearn.cluster import KMeans

from src.privacy.randomized_response import perturb_debias_and_square


def top_k_eigen_embedding(matrix: np.ndarray, num_clusters: int) -> np.ndarray:
    """
    Extract top-k eigenvector embedding from a symmetric matrix.
    """
    M = np.asarray(matrix, dtype=np.float32)

    eigvals, eigvecs = np.linalg.eigh(M)

    top_indices = np.argsort(eigvals)[-num_clusters:]
    embeddings = eigvecs[:, top_indices]

    row_norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12
    embeddings = embeddings / row_norms

    return embeddings.astype(np.float32)


def ppdsc_clustering(
    adjacency: np.ndarray,
    num_clusters: int,
    epsilon: float,
    seed: int = 42,
    diagonal_bias_correction: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Single-layer ppDSC-style baseline.

    This is an adapted version for Karate and DBLP subset because the original ppDSC
    paper is designed for locally distributed multi-layer networks.

    Steps:
        1. Apply randomized response to edges.
        2. Debias the perturbed adjacency matrix.
        3. Build squared ppDSC-style matrix.
        4. Extract top-k eigenvectors.
        5. Run KMeans.
    """
    A_tilde, A_debiased, M, q, q_prime = perturb_debias_and_square(
        adjacency=adjacency,
        epsilon=epsilon,
        seed=seed,
        diagonal_bias_correction=diagonal_bias_correction,
    )

    embeddings = top_k_eigen_embedding(
        matrix=M,
        num_clusters=num_clusters,
    )

    labels = KMeans(
        n_clusters=num_clusters,
        random_state=seed,
        n_init=20,
    ).fit_predict(embeddings)

    info = {
        "epsilon": float(epsilon),
        "q": float(q),
        "q_prime": float(q_prime),
        "num_perturbed_edges": float(A_tilde.sum() / 2.0),
        "debiased_min": float(np.min(A_debiased)),
        "debiased_max": float(np.max(A_debiased)),
    }

    return labels, embeddings, info


# Run command:
# python scripts\run_ppdsc_karate.py
''',

    "src/visualization/plots.py": r'''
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
''',

    "scripts/run_ppdsc_karate.py": r'''
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.data.load_karate import load_karate
from src.baselines.ppdsc import ppdsc_clustering
from src.evaluation.metrics import clustering_metrics
from src.utils.io import ensure_dir
from src.visualization.plots import save_privacy_curve_plot


def parse_epsilons(value: str) -> list[float]:
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["nmi", "ari", "macro_f1", "accuracy", "modularity"]

    grouped = df.groupby(["dataset", "method", "epsilon", "q", "q_prime"], as_index=False)

    records = []

    for keys, group in grouped:
        dataset, method, epsilon, q, q_prime = keys

        row = {
            "dataset": dataset,
            "method": method,
            "epsilon": epsilon,
            "q": q,
            "q_prime": q_prime,
            "repeats": len(group),
        }

        for metric in metrics:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=0))

        records.append(row)

    return pd.DataFrame(records).sort_values("epsilon")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epsilons", type=str, default="0.5,1.0,2.0,5.0,10.0")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset = load_karate(add_identity_features=True)
    epsilons = parse_epsilons(args.epsilons)

    rows = []

    print("\nRunning ppDSC-style privacy baseline on Karate Club")
    print(f"Nodes: {dataset.num_nodes}")
    print(f"Edges: {dataset.num_edges}")
    print(f"Communities: {dataset.num_communities}")
    print(f"Epsilons: {epsilons}")
    print(f"Repeats: {args.repeats}")

    for epsilon in epsilons:
        for repeat in range(args.repeats):
            seed = args.seed + repeat

            pred_labels, _, info = ppdsc_clustering(
                adjacency=dataset.adjacency,
                num_clusters=dataset.num_communities,
                epsilon=epsilon,
                seed=seed,
                diagonal_bias_correction=True,
            )

            metrics = clustering_metrics(
                y_true=dataset.labels,
                y_pred=pred_labels,
                graph=dataset.graph,
            )

            row = {
                "dataset": "karate",
                "method": "ppDSC-style RR + debias",
                "epsilon": epsilon,
                "repeat": repeat,
                "seed": seed,
                "q": info["q"],
                "q_prime": info["q_prime"],
                "num_perturbed_edges": info["num_perturbed_edges"],
            }
            row.update(metrics)
            rows.append(row)

            print(
                f"epsilon={epsilon:<5} repeat={repeat + 1:<3} "
                f"NMI={metrics['nmi']:.4f} ARI={metrics['ari']:.4f} "
                f"F1={metrics['macro_f1']:.4f}"
            )

    raw_df = pd.DataFrame(rows)
    summary_df = build_summary(raw_df)

    csv_dir = ensure_dir(ROOT / "outputs" / "results" / "csv")
    fig_dir = ensure_dir(ROOT / "outputs" / "figures")

    raw_path = csv_dir / "karate_ppdsc_raw_results.csv"
    summary_path = csv_dir / "karate_ppdsc_results.csv"

    raw_df.to_csv(raw_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    for metric in ["nmi", "ari", "macro_f1", "accuracy", "modularity"]:
        png_path = fig_dir / f"karate_ppdsc_privacy_{metric}.png"
        pdf_path = fig_dir / f"karate_ppdsc_privacy_{metric}.pdf"

        save_privacy_curve_plot(
            summary_df=summary_df,
            metric=metric,
            output_path=png_path,
            title=f"Karate ppDSC Privacy-Utility Curve: {metric}",
        )

        save_privacy_curve_plot(
            summary_df=summary_df,
            metric=metric,
            output_path=pdf_path,
            title=f"Karate ppDSC Privacy-Utility Curve: {metric}",
        )

    print("\nKarate ppDSC summary:")
    print(summary_df.to_string(index=False))

    print("\nSaved files:")
    print(f"Raw CSV: {raw_path}")
    print(f"Summary CSV: {summary_path}")
    print(f"Figures: {fig_dir}")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_ppdsc_karate.py
''',

    "scripts/run_ppdsc_dblp.py": r'''
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.data.load_dblp import load_dblp_subset
from src.baselines.ppdsc import ppdsc_clustering
from src.evaluation.metrics import clustering_metrics
from src.utils.io import ensure_dir
from src.visualization.plots import save_privacy_curve_plot


def parse_epsilons(value: str) -> list[float]:
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["nmi", "ari", "macro_f1", "accuracy", "modularity"]

    grouped = df.groupby(["dataset", "method", "epsilon", "q", "q_prime"], as_index=False)

    records = []

    for keys, group in grouped:
        dataset, method, epsilon, q, q_prime = keys

        row = {
            "dataset": dataset,
            "method": method,
            "epsilon": epsilon,
            "q": q,
            "q_prime": q_prime,
            "repeats": len(group),
        }

        for metric in metrics:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=0))

        records.append(row)

    return pd.DataFrame(records).sort_values("epsilon")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epsilons", type=str, default="0.5,1.0,2.0,5.0,10.0")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-communities", type=int, default=5)
    parser.add_argument("--max-nodes-per-community", type=int, default=200)
    args = parser.parse_args()

    dataset = load_dblp_subset(
        raw_dir=ROOT / "data" / "raw" / "dblp",
        num_communities=args.num_communities,
        max_nodes_per_community=args.max_nodes_per_community,
        seed=args.seed,
    )

    epsilons = parse_epsilons(args.epsilons)

    rows = []

    print("\nRunning ppDSC-style privacy baseline on DBLP subset")
    print(f"Nodes: {dataset.num_nodes}")
    print(f"Edges: {dataset.num_edges}")
    print(f"Communities: {dataset.num_communities}")
    print(f"Epsilons: {epsilons}")
    print(f"Repeats: {args.repeats}")

    for epsilon in epsilons:
        for repeat in range(args.repeats):
            seed = args.seed + repeat

            pred_labels, _, info = ppdsc_clustering(
                adjacency=dataset.adjacency,
                num_clusters=dataset.num_communities,
                epsilon=epsilon,
                seed=seed,
                diagonal_bias_correction=True,
            )

            metrics = clustering_metrics(
                y_true=dataset.labels,
                y_pred=pred_labels,
                graph=dataset.graph,
            )

            row = {
                "dataset": "dblp_subset",
                "method": "ppDSC-style RR + debias",
                "epsilon": epsilon,
                "repeat": repeat,
                "seed": seed,
                "q": info["q"],
                "q_prime": info["q_prime"],
                "num_perturbed_edges": info["num_perturbed_edges"],
                "num_nodes": dataset.num_nodes,
                "num_edges": dataset.num_edges,
                "num_communities": dataset.num_communities,
            }
            row.update(metrics)
            rows.append(row)

            print(
                f"epsilon={epsilon:<5} repeat={repeat + 1:<3} "
                f"NMI={metrics['nmi']:.4f} ARI={metrics['ari']:.4f} "
                f"F1={metrics['macro_f1']:.4f}"
            )

    raw_df = pd.DataFrame(rows)
    summary_df = build_summary(raw_df)

    csv_dir = ensure_dir(ROOT / "outputs" / "results" / "csv")
    fig_dir = ensure_dir(ROOT / "outputs" / "figures")

    raw_path = csv_dir / "dblp_ppdsc_raw_results.csv"
    summary_path = csv_dir / "dblp_ppdsc_results.csv"

    raw_df.to_csv(raw_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    for metric in ["nmi", "ari", "macro_f1", "accuracy", "modularity"]:
        png_path = fig_dir / f"dblp_ppdsc_privacy_{metric}.png"
        pdf_path = fig_dir / f"dblp_ppdsc_privacy_{metric}.pdf"

        save_privacy_curve_plot(
            summary_df=summary_df,
            metric=metric,
            output_path=png_path,
            title=f"DBLP ppDSC Privacy-Utility Curve: {metric}",
        )

        save_privacy_curve_plot(
            summary_df=summary_df,
            metric=metric,
            output_path=pdf_path,
            title=f"DBLP ppDSC Privacy-Utility Curve: {metric}",
        )

    print("\nDBLP ppDSC summary:")
    print(summary_df.to_string(index=False))

    print("\nSaved files:")
    print(f"Raw CSV: {raw_path}")
    print(f"Summary CSV: {summary_path}")
    print(f"Figures: {fig_dir}")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_ppdsc_dblp.py
''',

    "scripts/run_phase2_ppdsc.py": r'''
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
        "scripts/run_ppdsc_karate.py",
    ])

    run_command([
        sys.executable,
        "scripts/run_ppdsc_dblp.py",
        "--repeats",
        "3",
        "--num-communities",
        "5",
        "--max-nodes-per-community",
        "200",
    ])

    run_command([
        sys.executable,
        "-m",
        "pytest",
        "tests/test_privacy.py",
    ])

    print("\nPhase 2 completed successfully.")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_phase2_ppdsc.py
''',

    "scripts/run_ppdsc.py": r'''
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str]) -> None:
    print("\nRunning:", " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["karate", "dblp", "all"],
        default="all",
    )
    args = parser.parse_args()

    if args.dataset in ["karate", "all"]:
        run([sys.executable, "scripts/run_ppdsc_karate.py"])

    if args.dataset in ["dblp", "all"]:
        run([sys.executable, "scripts/run_ppdsc_dblp.py"])


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_ppdsc.py --dataset all
''',

    "tests/test_privacy.py": r'''
import numpy as np

from src.privacy.randomized_response import (
    epsilon_to_q,
    randomized_response_adjacency,
    bias_correct_adjacency,
    build_ppdsc_matrix,
)


def test_epsilon_to_q():
    q = epsilon_to_q(1.0)
    assert 0.5 < q < 1.0


def test_randomized_response_shape_symmetry():
    adjacency = np.array([
        [0, 1, 0],
        [1, 0, 1],
        [0, 1, 0],
    ], dtype=np.float32)

    rr_adjacency, q, q_prime = randomized_response_adjacency(
        adjacency=adjacency,
        epsilon=1.0,
        seed=42,
    )

    assert rr_adjacency.shape == adjacency.shape
    assert np.allclose(rr_adjacency, rr_adjacency.T)
    assert np.allclose(np.diag(rr_adjacency), 0.0)
    assert 0.5 < q < 1.0
    assert q == q_prime


def test_bias_correct_adjacency():
    adjacency = np.array([
        [0, 1, 0],
        [1, 0, 1],
        [0, 1, 0],
    ], dtype=np.float32)

    rr_adjacency, q, q_prime = randomized_response_adjacency(
        adjacency=adjacency,
        epsilon=2.0,
        seed=42,
    )

    debiased = bias_correct_adjacency(
        rr_adjacency=rr_adjacency,
        q=q,
        q_prime=q_prime,
    )

    assert debiased.shape == adjacency.shape
    assert np.allclose(debiased, debiased.T)
    assert np.allclose(np.diag(debiased), 0.0)


def test_build_ppdsc_matrix():
    adjacency = np.array([
        [0, 1, 0, 1],
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [1, 0, 1, 0],
    ], dtype=np.float32)

    rr_adjacency, q, q_prime = randomized_response_adjacency(
        adjacency=adjacency,
        epsilon=2.0,
        seed=42,
    )

    debiased = bias_correct_adjacency(
        rr_adjacency=rr_adjacency,
        q=q,
        q_prime=q_prime,
    )

    matrix = build_ppdsc_matrix(
        debiased_adjacency=debiased,
        rr_adjacency=rr_adjacency,
        q=q,
        q_prime=q_prime,
    )

    assert matrix.shape == adjacency.shape
    assert np.allclose(matrix, matrix.T)


# Run command:
# pytest tests\test_privacy.py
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

    print("\nPhase 2 files created successfully.")
    print("\nNext commands:")
    print("python scripts\\run_ppdsc_karate.py")
    print("python scripts\\run_ppdsc_dblp.py")
    print("python scripts\\run_phase2_ppdsc.py")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\bootstrap_phase2.py