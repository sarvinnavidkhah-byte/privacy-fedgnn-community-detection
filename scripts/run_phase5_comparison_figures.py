# scripts/run_phase5_comparison_figures.py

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

    parser.add_argument(
        "--skip-ablation",
        action="store_true",
        help="Skip ablation plot generation (recommended for V4 runs)."
    )

    args = parser.parse_args()

    results_dir = ROOT / "outputs" / "results" / "csv"
    figures_dir = ROOT / "outputs" / "figures"

    # --------------------------------------------------
    # Check V2 existence (safe logging only)
    # --------------------------------------------------
    v2_file = results_dir / "proposed_v2_optimized_results.csv"

    if v2_file.exists():
        print(f"\n✔ Found V2 results: {v2_file.name}")
    else:
        print(
            "\n⚠ Warning: Proposed V2 results not found."
            "\nFigures will still be generated without it."
        )

    # --------------------------------------------------
    # Load results
    # --------------------------------------------------
    combined_df = aggregate_result_files(
        results_dir=results_dir,
        include_raw=False,
    )

    if combined_df.empty:
        raise RuntimeError(
            "No result CSV files found. Run previous phases first."
        )

    print("\n✔ Loaded results successfully")
    print(f"Rows: {len(combined_df)}")
    print("Datasets:", sorted(combined_df["dataset"].dropna().unique()))
    print("Methods:", sorted(combined_df["method"].dropna().astype(str).unique()))

    # --------------------------------------------------
    # Select best model per dataset
    # --------------------------------------------------
    best_df = select_best_results(
        combined_df=combined_df,
        target_metric=args.metric,
        exclude_ablation=True,
    )

    # --------------------------------------------------
    # Save plots
    # --------------------------------------------------
    saved_paths = save_all_final_metric_plots(
        best_df=best_df,
        output_dir=figures_dir,
    )

    # --------------------------------------------------
    # Ablation plot (optional)
    # --------------------------------------------------
    ablation_csv = results_dir / "karate_proposed_ablation_results.csv"

    if args.skip_ablation:
        print("\n⏭ Ablation plot skipped by user flag.")
    else:
        if ablation_csv.exists():
            try:
                path = save_ablation_bar_plot(
                    ablation_csv=ablation_csv,
                    output_path=figures_dir / "final_ablation_karate_nmi.png",
                    metric="nmi",
                )
                print(f"\n✔ Saved ablation plot: {path}")
            except Exception as e:
                print(f"\n⚠ Ablation plot failed safely: {e}")
        else:
            print("\n⚠ No ablation CSV found (skipped).")

    # --------------------------------------------------
    # Final report
    # --------------------------------------------------
    print("\n================ FINAL OUTPUT ================")

    for p in saved_paths:
        print("✔", p)

    print("\nFigures directory:")
    print(figures_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()