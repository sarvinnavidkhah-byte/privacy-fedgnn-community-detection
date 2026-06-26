# scripts/run_phase5_all.py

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
    # 1) Tables
    run_command([
        sys.executable,
        "scripts/run_phase5_final_tables.py",
        "--metric",
        "nmi",
    ])

    # 2) Figures (V4-compatible + skip ablation safe)
    run_command([
        sys.executable,
        "scripts/run_phase5_comparison_figures.py",
        "--metric",
        "nmi",
    ])

    # 3) Tests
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