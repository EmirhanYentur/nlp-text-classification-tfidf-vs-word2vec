"""Classifier definitions used in the comparison study."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


RANDOM_STATE = 42


def get_classifiers(include_nb: bool = True) -> dict:
    """Return the classifier zoo. Naive Bayes is excluded for dense (W2V) features."""
    clfs = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "LinearSVC": LinearSVC(
            random_state=RANDOM_STATE,
            dual="auto",
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }
    if include_nb:
        clfs["MultinomialNB"] = MultinomialNB()
    return clfs
