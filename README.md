# Privacy-Preserving Federated GNN for Community Detection

This project implements a Python research pipeline for **privacy-preserving community detection** on graph datasets using centralized baselines, privacy baselines, federated GNN training, and a proposed FedGNN/VGAE-style model.

The project is designed for two datasets:

1. **Karate Club**: small benchmark graph with 34 nodes, 78 edges, and 2 communities.
2. **DBLP**: large collaboration graph from SNAP-style files. The code builds a manageable subgraph from selected DBLP communities.

The implementation uses plain **PyTorch + NumPy + SciPy + NetworkX + scikit-learn**. PyTorch Geometric is intentionally not required.

---

## 1. Project Structure

```text
privacy_fedgnn_community_detection/
├── README.md
├── requirements.txt
├── .gitignore
├── run.py
├── configs/
├── data/
│   ├── raw/
│   │   ├── karate/
│   │   └── dblp/
│   ├── processed/
│   ├── splits/
│   └── cache/
├── outputs/
│   ├── checkpoints/
│   ├── logs/
│   ├── results/
│   ├── figures/
│   └── tables/
├── scripts/
├── src/
│   ├── data/
│   ├── baselines/
│   ├── models/
│   ├── federated/
│   ├── privacy/
│   ├── training/
│   ├── evaluation/
│   ├── visualization/
│   └── utils/
└── tests/
```

---

## 2. Create and Activate `.venv`

Open **Windows CMD** inside the project folder and run:

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Test the installation:

```bat
python -c "import torch, networkx, sklearn, scipy; print('OK'); print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

Every time you reopen CMD:

```bat
cd privacy_fedgnn_community_detection
.venv\Scripts\activate
```

---

## 3. Dataset Placement

### Karate

The project can load Karate directly from NetworkX, so raw files are optional.

If you want to use your uploaded raw ZIP, place it here:

```text
data/raw/karate/Karate Club.zip
```

The loader also supports the inner `78.csv.zip` version.

### DBLP

Extract or copy the DBLP files into:

```text
data/raw/dblp/
```

Expected files:

```text
data/raw/dblp/com-dblp.ungraph.txt.gz
data/raw/dblp/com-dblp.top5000.cmty.txt.gz
```

The code does **not** load the full DBLP graph into memory first. It reads the top community file, selects a subset of communities, and streams the edge file to build the induced subgraph.

---

## 4. First Run: Karate Smoke Test

Run everything for the first phase:

```bat
python scripts\run_phase1_all.py
```

Or step by step:

```bat
python scripts\preprocess_karate.py
python scripts\run_centralized.py
pytest
```

Expected output: a result table for Spectral Clustering and Greedy Modularity on Karate Club.

---

## 5. Run Main Experiments

### Centralized baselines

```bat
python scripts\run_centralized.py --dataset karate
```

### ppDSC privacy-preserving spectral baseline

```bat
python scripts\run_ppdsc.py --dataset karate --epsilons 0.5 1 2 5
```

### FedGNN + LDP baseline

```bat
python scripts\run_fedgnn_ldp.py --dataset karate --clients 2 --rounds 5 --epochs 20
```

### Proposed model

```bat
python scripts\run_proposed.py --dataset karate --clients 2 --rounds 5 --epochs 20
```

### Ablation study

```bat
python scripts\run_ablation.py --dataset karate
```

---

## 6. DBLP Subset Run

First make sure DBLP files are in `data/raw/dblp/`, then run:

```bat
python scripts\preprocess_dblp.py --num-communities 5 --max-nodes 1500
```

Then run baselines:

```bat
python scripts\run_centralized.py --dataset dblp
python scripts\run_ppdsc.py --dataset dblp --epsilons 1 2 5
python scripts\run_fedgnn_ldp.py --dataset dblp --clients 5 --rounds 5 --epochs 10
python scripts\run_proposed.py --dataset dblp --clients 5 --rounds 5 --epochs 10
```

---

## 7. Outputs

Results are saved to:

```text
outputs/results/csv/
outputs/results/json/
```

Figures are saved to:

```text
outputs/figures/
```

Processed datasets are saved to:

```text
data/processed/
```

---

## 8. Suggested Development Order

1. Run Karate preprocessing.
2. Run centralized baselines.
3. Run ppDSC baseline.
4. Run FedGNN + LDP baseline.
5. Run proposed model.
6. Run DBLP preprocessing.
7. Repeat experiments on DBLP subset.
8. Use generated CSV files for article tables and plots.

---

## 9. Notes for the Article

- ppDSC is originally designed for multi-layer distributed networks. In this project it is used as an **adapted privacy-preserving spectral baseline** for single-layer Karate and DBLP-subgraph settings.
- DBLP communities are overlapping in the original files. The preprocessing script creates a non-overlapping subset for NMI/ARI/F1 evaluation.
- Secure aggregation is simulated, not implemented as real cryptography.
- Labels are used only for evaluation, not for unsupervised community detection training.
