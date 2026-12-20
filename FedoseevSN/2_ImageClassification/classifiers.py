from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import LinearSVC, SVC


def _hellinger(x: np.ndarray) -> np.ndarray:
    return np.sqrt(np.clip(x, 0.0, None))


def create_classifier(name: str, seed: int = 42):
    if name == "linear_svm":
        estimator = LinearSVC(C=0.01, class_weight="balanced", dual="auto", max_iter=20000, random_state=seed)
    elif name == "logreg":
        estimator = LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000, solver="lbfgs")
    elif name == "svm":
        estimator = SVC(C=10, kernel="rbf", gamma="scale", class_weight="balanced")
    elif name == "rf":
        estimator = RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
        return estimator
    elif name == "knn":
        estimator = KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1)
    else:
        raise ValueError(f"Неизвестный классификатор: {name}")
    return Pipeline([
        ("hellinger", FunctionTransformer(_hellinger, validate=False)),
        ("scaler", StandardScaler()),
        ("classifier", estimator),
    ])
