"""Evaluation metrics for community detection."""
from typing import Dict, Optional
import numpy as np
import networkx as nx
from sklearn.metrics import accuracy_score, adjusted_rand_score, f1_score, normalized_mutual_info_score
from src.evaluation.matching import hungarian_match_labels


def clustering_metrics(y_true: Optional[np.ndarray], y_pred: np.ndarray, graph: Optional[nx.Graph] = None) -> Dict[str, float]:
    results: Dict[str, float] = {}
    y_pred = np.asarray(y_pred, dtype=int)
    if y_true is not None:
        y_true = np.asarray(y_true, dtype=int)
        matched = hungarian_match_labels(y_true, y_pred)
        results["nmi"] = float(normalized_mutual_info_score(y_true, y_pred))
        results["ari"] = float(adjusted_rand_score(y_true, y_pred))
        results["macro_f1"] = float(f1_score(y_true, matched, average="macro", zero_division=0))
        results["accuracy"] = float(accuracy_score(y_true, matched))
    if graph is not None:
        communities = [set(np.where(y_pred == cid)[0].tolist()) for cid in np.unique(y_pred)]
        try:
            results["modularity"] = float(nx.algorithms.community.quality.modularity(graph, communities))
        except Exception:
            results["modularity"] = 0.0
    return results

# Run command:
# python -c "import numpy as np; from src.evaluation.metrics import clustering_metrics; print(clustering_metrics(np.array([0,0,1,1]), np.array([1,1,0,0])))"
