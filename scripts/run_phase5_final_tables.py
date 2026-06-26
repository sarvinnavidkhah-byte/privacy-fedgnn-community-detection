# scripts/run_phase5_final_tables.py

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

    v2_file = results_dir / "proposed_v2_optimized_results.csv"

    if not v2_file.exists():
        print(
            "\nWarning: proposed_v2_optimized_results.csv was not found."
            "\nPhase 5 will run, but Proposed V2 Optimized will NOT appear in final tables."
            "\nRun first:"
            "\npython -m scripts.run_phase6b_v2_optimized\n"
        )
    else:
        print(f"\nFound V2 results: {v2_file}")

    combined_df = aggregate_result_files(
        results_dir=results_dir,
        include_raw=False,
    )

    if combined_df.empty:
        raise RuntimeError(
            "No result CSV files found. Run previous phases first."
        )

    print("\nLoaded normalized results:")
    print("Rows:", len(combined_df))
    print("Datasets:", sorted(combined_df["dataset"].dropna().unique()))
    print("Methods:", sorted(combined_df["method"].dropna().astype(str).unique()))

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

    print("\nDone.")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_phase5_final_tables.py --metric nmi