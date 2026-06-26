"""Create required runtime directories."""
from pathlib import Path


def main():
    dirs = [
        "data/raw/karate", "data/raw/dblp", "data/processed/karate", "data/processed/dblp",
        "data/splits/karate", "data/splits/dblp", "data/cache", "outputs/checkpoints",
        "outputs/logs", "outputs/results/csv", "outputs/results/json", "outputs/figures", "outputs/tables"
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
        print(f"Created: {d}")


if __name__ == "__main__":
    main()

# Run command:
# python scripts/setup_project.py
