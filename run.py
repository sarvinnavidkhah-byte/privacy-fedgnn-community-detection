"""Convenience launcher for the project."""
import argparse
import subprocess
import sys

COMMANDS = {
    "phase1": [sys.executable, "scripts/run_phase1_all.py"],
    "centralized": [sys.executable, "scripts/run_centralized.py"],
    "ppdsc": [sys.executable, "scripts/run_ppdsc.py"],
    "fedgnn": [sys.executable, "scripts/run_fedgnn_ldp.py"],
    "proposed": [sys.executable, "scripts/run_proposed.py"],
    "ablation": [sys.executable, "scripts/run_ablation.py"],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=COMMANDS.keys())
    args, extra = parser.parse_known_args()
    subprocess.run(COMMANDS[args.command] + extra, check=True)


if __name__ == "__main__":
    main()

# Run command:
# python run.py phase1
