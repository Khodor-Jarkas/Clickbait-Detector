"""Evaluation helpers: metrics + confusion matrix."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

LABELS = ["legitimate", "clickbait"]


def report_metrics(model, X, y_true) -> dict:
    y_pred = model.predict(X)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }
    cm = confusion_matrix(y_true, y_pred)

    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1       : {metrics['f1']:.4f}")
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, target_names=LABELS, digits=4))
    print("Confusion matrix (rows=true, cols=pred):")
    print(f"             {LABELS[0]:>11}  {LABELS[1]:>11}")
    for i, row in enumerate(cm):
        print(f"{LABELS[i]:>11}  {row[0]:>11}  {row[1]:>11}")

    return {"metrics": metrics, "confusion_matrix": cm.tolist()}
