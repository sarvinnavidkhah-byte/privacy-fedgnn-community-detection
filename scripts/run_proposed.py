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
    parser.add_argument(
        "--ablation",
        action="store_true",
    )

    args = parser.parse_args()

    if args.dataset in ["karate", "all"]:
        run([sys.executable, "scripts/run_proposed_karate.py"])

    if args.dataset in ["dblp", "all"]:
        run([sys.executable, "scripts/run_proposed_dblp.py"])

    if args.ablation:
        run([sys.executable, "scripts/run_proposed_ablation_karate.py"])


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_proposed.py --dataset all --ablation
