"""Label matching utilities for clustering evaluation."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def hungarian_match_labels(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    true_classes = np.unique(y_true)
    pred_classes = np.unique(y_pred)
    cost = np.zeros((len(true_classes), len(pred_classes)), dtype=int)
    for i, t in enumerate(true_classes):
        for j, p in enumerate(pred_classes):
            cost[i, j] = np.sum((y_true == t) & (y_pred == p))
    row_ind, col_ind = linear_sum_assignment(-cost)
    mapping = {pred_classes[c]: true_classes[r] for r, c in zip(row_ind, col_ind)}
    return np.array([mapping.get(p, p) for p in y_pred], dtype=int)

# Run command:
# python -c "import numpy as np; from src.evaluation.matching import hungarian_match_labels; print(hungarian_match_labels(np.array([0,0,1,1]), np.array([1,1,0,0])))"
