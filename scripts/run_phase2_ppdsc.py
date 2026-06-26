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
