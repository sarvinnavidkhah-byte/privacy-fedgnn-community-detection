import pandas as pd

from src.evaluation.result_aggregator import (
    aggregate_result_files,
    normalize_result_table,
    select_best_results,
)


def test_normalize_centralized_result(tmp_path):
    csv_path = tmp_path / "karate_centralized_results.csv"

    df = pd.DataFrame([
        {
            "method": "Spectral Clustering",
            "nmi": 0.8,
            "ari": 0.7,
            "macro_f1": 0.75,
            "accuracy": 0.76,
            "modularity": 0.4,
        }
    ])

    df.to_csv(csv_path, index=False)

    normalized = normalize_result_table(csv_path)

    assert "nmi_mean" in normalized.columns
    assert normalized.loc[0, "nmi_mean"] == 0.8
    assert normalized.loc[0, "dataset"] == "karate"
    assert normalized.loc[0, "method_family"] == "Centralized"


def test_aggregate_and_select_best(tmp_path):
    csv1 = tmp_path / "karate_centralized_results.csv"
    csv2 = tmp_path / "karate_ppdsc_results.csv"

    pd.DataFrame([
        {
            "method": "Spectral Clustering",
            "nmi": 0.7,
            "ari": 0.6,
            "macro_f1": 0.65,
            "accuracy": 0.66,
            "modularity": 0.3,
        }
    ]).to_csv(csv1, index=False)

    pd.DataFrame([
        {
            "dataset": "karate",
            "method": "ppDSC-style RR + debias",
            "epsilon": 1.0,
            "nmi_mean": 0.5,
            "ari_mean": 0.4,
            "macro_f1_mean": 0.45,
            "accuracy_mean": 0.46,
            "modularity_mean": 0.2,
        },
        {
            "dataset": "karate",
            "method": "ppDSC-style RR + debias",
            "epsilon": 5.0,
            "nmi_mean": 0.8,
            "ari_mean": 0.7,
            "macro_f1_mean": 0.75,
            "accuracy_mean": 0.76,
            "modularity_mean": 0.35,
        },
    ]).to_csv(csv2, index=False)

    combined = aggregate_result_files(tmp_path)
    best = select_best_results(combined, target_metric="nmi")

    assert not combined.empty
    assert not best.empty
    assert best["nmi_mean"].max() == 0.8


# Run command:
# python -m pytest tests\test_result_aggregator.py -v
