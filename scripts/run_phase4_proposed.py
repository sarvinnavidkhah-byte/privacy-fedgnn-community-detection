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
        "scripts/run_proposed_karate.py",
    ])

    run_command([
        sys.executable,
        "scripts/run_proposed_dblp.py",
        "--repeats",
        "1",
        "--rounds",
        "20",
        "--local-epochs",
        "2",
        "--max-nodes-per-community",
        "80",
    ])

    run_command([
        sys.executable,
        "scripts/run_proposed_ablation_karate.py",
    ])

    run_command([
        sys.executable,
        "-m",
        "pytest",
        "tests/test_proposed_model.py",
        "tests/test_attention.py",
    ])

    print("\nPhase 4 completed successfully.")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_phase4_proposed.py
