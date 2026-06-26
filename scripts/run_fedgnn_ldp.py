import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str]) -> None:
    print("\nRunning:", " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["karate", "dblp", "all"],
        default="all",
    )
    args = parser.parse_args()

    if args.dataset in ["karate", "all"]:
        run([sys.executable, "scripts/run_fedgnn_ldp_karate.py"])

    if args.dataset in ["dblp", "all"]:
        run([sys.executable, "scripts/run_fedgnn_ldp_dblp.py"])


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_fedgnn_ldp.py --dataset all
