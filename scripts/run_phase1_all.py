"""Run Phase 1 steps."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from scripts.preprocess_karate import main as preprocess_karate
from scripts.run_centralized import main as run_centralized


def main():
    preprocess_karate()
    # run_centralized parses argparse, so call it through subprocess to avoid inherited args.
    import subprocess
    subprocess.run([sys.executable, str(ROOT / "scripts/run_centralized.py"), "--dataset", "karate"], check=True)


if __name__ == "__main__":
    main()

# Run command:
# python scripts/run_phase1_all.py
