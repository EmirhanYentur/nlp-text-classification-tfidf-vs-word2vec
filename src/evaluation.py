"""Cross-validation and metric reporting helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold


SCORERS = {
    "accuracy": accuracy_score,
    "precision_macro": lambda y, p: precision_score(y, p, average="macro", zero_division=0),
    "recall_macro": lambda y, p: recall_score(y, p, average="macro", zero_division=0),
    "f1_macro": lambda y, p: f1_score(y, p, average="macro", zero_division=0),
}


def cross_validate_model(
    model,
    X,
    y,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_scores = {name: [] for name in SCORERS}

    for train_idx, val_idx in skf.split(X, y):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]
        model.fit(X_tr, y_tr)
        preds = model.predict(X_val)
        for name, fn in SCORERS.items():
            fold_scores[name].append(fn(y_val, preds))

    return {
        name: {
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
            "folds": [float(s) for s in scores],
        }
        for name, scores in fold_scores.items()
    }


def summarize_results(results: dict) -> pd.DataFrame:
    """Convert nested cv results dict into a flat dataframe.

    Expected shape:
        {representation: {classifier: {metric: {mean,std,folds}}}}
    """
    rows = []
    for repr_name, by_clf in results.items():
        for clf_name, by_metric in by_clf.items():
            row = {"representation": repr_name, "classifier": clf_name}
            for metric, stats in by_metric.items():
                row[f"{metric}_mean"] = stats["mean"]
                row[f"{metric}_std"] = stats["std"]
            rows.append(row)
    return pd.DataFrame(rows)


def confusion_matrix_for(model, X_train, y_train, X_test, y_test, labels=None):
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    cm = confusion_matrix(y_test, preds, labels=labels)
    report = classification_report(y_test, preds, output_dict=True, zero_division=0)
    return cm, report
