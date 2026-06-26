import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.data.load_dblp import load_dblp_subset
from src.evaluation.metrics import clustering_metrics
from src.federated.proposed_simulator import train_proposed_federated_model
from src.utils.io import ensure_dir, save_json
from src.visualization.plots import save_metric_line_plot


def parse_values(value: str) -> list[float]:
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["nmi", "ari", "macro_f1", "accuracy", "modularity"]

    grouped = df.groupby(
        ["dataset", "method", "noise_multiplier", "num_clients", "partition_mode"],
        as_index=False,
    )

    records = []

    for keys, group in grouped:
        dataset, method, noise_multiplier, num_clients, partition_mode = keys

        row = {
            "dataset": dataset,
            "method": method,
            "noise_multiplier": noise_multiplier,
            "num_clients": num_clients,
            "partition_mode": partition_mode,
            "repeats": len(group),
        }

        for metric in metrics:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=0))

        row["final_loss_mean"] = float(group["final_loss"].mean())
        row["final_loss_std"] = float(group["final_loss"].std(ddof=0))

        records.append(row)

    return pd.DataFrame(records).sort_values("noise_multiplier")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise-multipliers", type=str, default="0.0,0.05,0.1")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--num-clients", type=int, default=5)
    parser.add_argument("--partition-mode", type=str, default="iid", choices=["iid", "non_iid"])
    parser.add_argument("--clipping-norm", type=float, default=1.0)
    parser.add_argument("--num-communities", type=int, default=5)
    parser.add_argument("--max-nodes-per-community", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset = load_dblp_subset(
        raw_dir=ROOT / "data" / "raw" / "dblp",
        num_communities=args.num_communities,
        max_nodes_per_community=args.max_nodes_per_community,
        seed=args.seed,
    )

    noise_values = parse_values(args.noise_multipliers)

    print("\nRunning Proposed Model on DBLP subset")
    print(f"Nodes: {dataset.num_nodes}")
    print(f"Edges: {dataset.num_edges}")
    print(f"Communities: {dataset.num_communities}")
    print(f"Clients: {args.num_clients}")
    print(f"Noise multipliers: {noise_values}")

    rows = []
    last_history = None

    for noise in noise_values:
        for repeat in range(args.repeats):
            seed = args.seed + repeat

            result = train_proposed_federated_model(
                dataset=dataset,
                num_clients=args.num_clients,
                partition_mode=args.partition_mode,
                rounds=args.rounds,
                local_epochs=args.local_epochs,
                learning_rate=0.01,
                hidden_dim=32,
                embedding_dim=16,
                dropout=0.2,
                use_vae=True,
                use_alignment=True,
                use_attention=True,
                use_ldp=noise > 0.0,
                clipping_norm=args.clipping_norm,
                noise_multiplier=noise,
                beta_kl=0.01,
                alignment_weight=0.1,
                seed=seed,
                device="cpu",
            )

            metrics = clustering_metrics(
                y_true=dataset.labels,
                y_pred=result["pred_labels"],
                graph=dataset.graph,
            )

            final_loss = result["history"][-1]["avg_total_loss"]
            last_history = result["history"]

            row = {
                "dataset": "dblp_subset",
                "method": "Proposed",
                "noise_multiplier": noise,
                "repeat": repeat,
                "seed": seed,
                "num_clients": args.num_clients,
                "partition_mode": args.partition_mode,
                "final_loss": final_loss,
                "num_nodes": dataset.num_nodes,
                "num_edges": dataset.num_edges,
                "num_communities": dataset.num_communities,
            }
            row.update(metrics)
            rows.append(row)

            print(
                f"noise={noise:<5} repeat={repeat + 1:<3} "
                f"NMI={metrics['nmi']:.4f} ARI={metrics['ari']:.4f} "
                f"F1={metrics['macro_f1']:.4f}"
            )

    raw_df = pd.DataFrame(rows)
    summary_df = build_summary(raw_df)

    csv_dir = ensure_dir(ROOT / "outputs" / "results" / "csv")
    json_dir = ensure_dir(ROOT / "outputs" / "results" / "json")
    fig_dir = ensure_dir(ROOT / "outputs" / "figures")

    raw_path = csv_dir / "dblp_proposed_raw_results.csv"
    summary_path = csv_dir / "dblp_proposed_results.csv"
    history_path = json_dir / "dblp_proposed_last_history.json"

    raw_df.to_csv(raw_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    save_json(last_history, history_path)

    for metric in ["nmi", "ari", "macro_f1", "accuracy", "modularity"]:
        png_path = fig_dir / f"dblp_proposed_noise_{metric}.png"

        save_metric_line_plot(
            df=summary_df,
            x_col="noise_multiplier",
            y_col=f"{metric}_mean",
            group_col="method",
            output_path=png_path,
            title=f"DBLP Proposed Model Noise Curve: {metric}",
        )

    print("\nDBLP Proposed summary:")
    print(summary_df.to_string(index=False))

    print("\nSaved files:")
    print(f"Raw CSV: {raw_path}")
    print(f"Summary CSV: {summary_path}")
    print(f"History JSON: {history_path}")
    print(f"Figures: {fig_dir}")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_proposed_dblp.py
