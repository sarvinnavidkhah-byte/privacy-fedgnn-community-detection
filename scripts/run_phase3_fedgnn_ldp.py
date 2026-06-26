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
        "scripts/run_fedgnn_ldp_karate.py",
    ])

    run_command([
        sys.executable,
        "scripts/run_fedgnn_ldp_dblp.py",
        "--repeats",
        "1",
        "--rounds",
        "20",
        "--local-epochs",
        "2",
        "--max-nodes-per-community",
        "100",
    ])

    run_command([
        sys.executable,
        "-m",
        "pytest",
        "tests/test_partition.py",
        "tests/test_ldp.py",
    ])

    print("\nPhase 3 completed successfully.")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_phase3_fedgnn_ldp.py
