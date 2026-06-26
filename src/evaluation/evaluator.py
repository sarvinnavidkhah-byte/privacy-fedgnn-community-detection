"""Evaluation wrapper."""
import pandas as pd
from src.evaluation.metrics import clustering_metrics


def evaluate_method(method_name: str, dataset, labels_pred):
    row = clustering_metrics(dataset.labels, labels_pred, dataset.graph)
    row["method"] = method_name
    row["dataset"] = dataset.name
    return row


def rows_to_dataframe(rows):
    return pd.DataFrame(rows)

# Run command:
# No direct run command needed.
