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
