# scripts/run_centralized.py

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.data.load_karate import load_karate
from src.baselines.spectral import spectral_clustering
from src.baselines.louvain import greedy_modularity_baseline
from src.evaluation.metrics import clustering_metrics
from src.utils.io import ensure_dir
from src.visualization.plots import save_metrics_bar_plot


def main():
    dataset = load_karate(add_identity_features=True)

    rows = []

    spectral_labels, _ = spectral_clustering(
        adjacency=dataset.adjacency,
        num_clusters=dataset.num_communities,
        seed=42,
    )

    spectral_metrics = clustering_metrics(
        y_true=dataset.labels,
        y_pred=spectral_labels,
        graph=dataset.graph,
    )
    spectral_metrics["method"] = "Spectral Clustering"
    rows.append(spectral_metrics)

    greedy_labels = greedy_modularity_baseline(dataset.graph)

    greedy_metrics = clustering_metrics(
        y_true=dataset.labels,
        y_pred=greedy_labels,
        graph=dataset.graph,
    )
    greedy_metrics["method"] = "Greedy Modularity"
    rows.append(greedy_metrics)

    df = pd.DataFrame(rows)

    wanted_cols = [
        "method",
        "nmi",
        "ari",
        "macro_f1",
        "accuracy",
        "modularity",
    ]

    df = df[wanted_cols]

    csv_dir = ensure_dir(ROOT / "outputs" / "results" / "csv")
    fig_dir = ensure_dir(ROOT / "outputs" / "figures")

    csv_path = csv_dir / "karate_centralized_results.csv"
    png_path = fig_dir / "karate_centralized_metrics.png"
    pdf_path = fig_dir / "karate_centralized_metrics.pdf"

    df.to_csv(csv_path, index=False)

    save_metrics_bar_plot(
        df=df,
        output_path=png_path,
        title="Karate Club Centralized Baseline Results",
    )

    save_metrics_bar_plot(
        df=df,
        output_path=pdf_path,
        title="Karate Club Centralized Baseline Results",
    )

    print("\nCentralized baseline results on Karate Club:")
    print(df.to_string(index=False))

    print("\nSaved files:")
    print(f"CSV: {csv_path}")
    print(f"PNG: {png_path}")
    print(f"PDF: {pdf_path}")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_centralized.py