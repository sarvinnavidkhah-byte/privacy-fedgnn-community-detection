import numpy as np
from src.evaluation.metrics import clustering_metrics
from src.evaluation.matching import hungarian_match_labels


def test_hungarian_matching_perfect_swapped_labels():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([1, 1, 0, 0])
    assert np.array_equal(hungarian_match_labels(y_true, y_pred), y_true)


def test_clustering_metrics_perfect_swapped_labels():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([1, 1, 0, 0])
    results = clustering_metrics(y_true, y_pred)
    assert results["accuracy"] == 1.0
    assert results["macro_f1"] == 1.0
    assert results["nmi"] == 1.0
    assert results["ari"] == 1.0
