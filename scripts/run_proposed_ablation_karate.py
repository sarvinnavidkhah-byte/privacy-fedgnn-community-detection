import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.data.load_karate import load_karate
from src.evaluation.metrics import clustering_metrics
from src.federated.proposed_simulator import train_proposed_federated_model
from src.utils.io import ensure_dir
from src.visualization.plots import save_metrics_bar_plot


def main():
    dataset = load_karate(add_identity_features=True)

    experiments = [
        {
            "name": "Full Proposed",
            "use_vae": True,
            "use_alignment": True,
            "use_attention": True,
            "use_ldp": True,
            "noise_multiplier": 0.05,
        },
        {
            "name": "No VAE",
            "use_vae": False,
            "use_alignment": True,
            "use_attention": True,
            "use_ldp": True,
            "noise_multiplier": 0.05,
        },
        {
            "name": "No Alignment",
            "use_vae": True,
            "use_alignment": False,
            "use_attention": True,
            "use_ldp": True,
            "noise_multiplier": 0.05,
        },
        {
            "name": "No Attention",
            "use_vae": True,
            "use_alignment": True,
            "use_attention": False,
            "use_ldp": True,
            "noise_multiplier": 0.05,
        },
        {
            "name": "No LDP",
            "use_vae": True,
            "use_alignment": True,
            "use_attention": True,
            "use_ldp": False,
            "noise_multiplier": 0.0,
        },
    ]

    rows = []

    print("\nRunning Proposed Model Ablation on Karate Club")

    for exp in experiments:
        print(f"\nExperiment: {exp['name']}")

        result = train_proposed_federated_model(
            dataset=dataset,
            num_clients=4,
            partition_mode="iid",
            rounds=40,
            local_epochs=5,
            learning_rate=0.01,
            hidden_dim=32,
            embedding_dim=16,
            dropout=0.2,
            use_vae=exp["use_vae"],
            use_alignment=exp["use_alignment"],
            use_attention=exp["use_attention"],
            use_ldp=exp["use_ldp"],
            clipping_norm=1.0,
            noise_multiplier=exp["noise_multiplier"],
            beta_kl=0.01,
            alignment_weight=0.1,
            seed=42,
            device="cpu",
        )

        metrics = clustering_metrics(
            y_true=dataset.labels,
            y_pred=result["pred_labels"],
            graph=dataset.graph,
        )

        row = {
            "dataset": "karate",
            "method": exp["name"],
            "final_loss": result["history"][-1]["avg_total_loss"],
        }
        row.update(metrics)

        rows.append(row)

        print(
            f"NMI={metrics['nmi']:.4f} | "
            f"ARI={metrics['ari']:.4f} | "
            f"F1={metrics['macro_f1']:.4f}"
        )

    df = pd.DataFrame(rows)

    csv_dir = ensure_dir(ROOT / "outputs" / "results" / "csv")
    fig_dir = ensure_dir(ROOT / "outputs" / "figures")

    csv_path = csv_dir / "karate_proposed_ablation_results.csv"
    png_path = fig_dir / "karate_proposed_ablation_metrics.png"
    pdf_path = fig_dir / "karate_proposed_ablation_metrics.pdf"

    df.to_csv(csv_path, index=False)

    save_metrics_bar_plot(
        df=df,
        output_path=png_path,
        title="Karate Proposed Model Ablation",
    )

    save_metrics_bar_plot(
        df=df,
        output_path=pdf_path,
        title="Karate Proposed Model Ablation",
    )

    print("\nAblation summary:")
    print(df.to_string(index=False))

    print("\nSaved files:")
    print(f"CSV: {csv_path}")
    print(f"PNG: {png_path}")
    print(f"PDF: {pdf_path}")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_proposed_ablation_karate.py
