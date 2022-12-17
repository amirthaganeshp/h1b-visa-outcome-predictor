"""Leak-free Stratified K-Fold CV pipelines and benchmark evaluation for H-1B filings."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from h1b_predictor.data import FEATURE_LABELS


@dataclass(frozen=True)
class BenchmarkResult:
    """Out-of-fold cross-validation metrics for one classifier."""

    model: str
    roc_auc: float
    pr_auc: float
    f1: float
    accuracy: float
    precision: float
    recall: float
    confusion_matrix: list[list[int]]
    roc_curve: list[dict[str, float]]


def build_pipelines(random_state: int = 42, fast: bool = False) -> dict[str, Pipeline]:
    """Build fold-safe preprocessing + classifier pipelines.

    Mode imputation and standardization live strictly inside each ``Pipeline`` so
    cross-validation folds never leak target or feature statistics.
    """
    n_estimators = 60 if fast else 200
    max_iter = 80 if fast else 200

    specs: list[tuple[str, Any, bool]] = [
        (
            "LogisticRegression",
            LogisticRegression(max_iter=1000, random_state=random_state),
            True,
        ),
        (
            "KNeighborsClassifier",
            KNeighborsClassifier(n_neighbors=15),
            True,
        ),
        (
            "RandomForestClassifier",
            RandomForestClassifier(
                n_estimators=n_estimators,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=1 if fast else -1,
            ),
            False,
        ),
        (
            "HistGradientBoostingClassifier",
            HistGradientBoostingClassifier(
                max_iter=max_iter,
                learning_rate=0.08,
                random_state=random_state,
            ),
            False,
        ),
    ]

    pipelines: dict[str, Pipeline] = {}
    for name, estimator, needs_scaling in specs:
        steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
        if needs_scaling:
            steps.append(("scaler", StandardScaler()))
        steps.append(("clf", estimator))
        pipelines[name] = Pipeline(steps)
    return pipelines


def _downsample_roc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    max_points: int = 40,
) -> list[dict[str, float]]:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    if len(fpr) > max_points:
        idx = np.linspace(0, len(fpr) - 1, max_points, dtype=int)
        fpr, tpr = fpr[idx], tpr[idx]
    return [
        {"fpr": round(float(x), 4), "tpr": round(float(y), 4)}
        for x, y in zip(fpr, tpr, strict=True)
    ]


def evaluate_models(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
    fast: bool = False,
) -> list[BenchmarkResult]:
    """Run Stratified K-Fold out-of-fold evaluation across all candidate models."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    y_arr = y.to_numpy(dtype=int)
    results: list[BenchmarkResult] = []

    for name, pipe in build_pipelines(random_state=random_state, fast=fast).items():
        oof_probs = cross_val_predict(pipe, X, y_arr, cv=cv, method="predict_proba")[:, 1]
        oof_preds = (oof_probs >= 0.5).astype(int)
        cm = confusion_matrix(y_arr, oof_preds, labels=[0, 1]).tolist()

        results.append(
            BenchmarkResult(
                model=name,
                roc_auc=round(float(roc_auc_score(y_arr, oof_probs)), 4),
                pr_auc=round(float(average_precision_score(y_arr, oof_probs)), 4),
                f1=round(float(f1_score(y_arr, oof_preds)), 4),
                accuracy=round(float(accuracy_score(y_arr, oof_preds)), 4),
                precision=round(float(precision_score(y_arr, oof_preds)), 4),
                recall=round(float(recall_score(y_arr, oof_preds)), 4),
                confusion_matrix=[[int(v) for v in row] for row in cm],
                roc_curve=_downsample_roc(y_arr, oof_probs),
            )
        )

    results.sort(key=lambda r: r.roc_auc, reverse=True)
    return results


def compute_feature_importances(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int = 42,
    fast: bool = False,
) -> list[dict[str, Any]]:
    """Fit the RandomForest pipeline on the dataset to extract normalized feature importances."""
    rf_pipe = build_pipelines(random_state=random_state, fast=fast)["RandomForestClassifier"]
    rf_pipe.fit(X, y.to_numpy(dtype=int))
    importances = rf_pipe.named_steps["clf"].feature_importances_
    rows = [
        {
            "feature": col,
            "label": FEATURE_LABELS.get(col, col),
            "importance": round(float(score), 4),
        }
        for col, score in zip(X.columns, importances, strict=True)
    ]
    rows.sort(key=lambda item: item["importance"], reverse=True)
    return rows


def compute_logistic_weights(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit the LogisticRegression pipeline to export interactive browser scoring weights."""
    pipe = build_pipelines(random_state=random_state)["LogisticRegression"]
    pipe.fit(X, y.to_numpy(dtype=int))
    imputer: SimpleImputer = pipe.named_steps["imputer"]
    scaler: StandardScaler = pipe.named_steps["scaler"]
    clf: LogisticRegression = pipe.named_steps["clf"]

    return {
        "features": list(X.columns),
        "medians_or_modes": [float(v) for v in imputer.statistics_],
        "means": [round(float(v), 6) for v in scaler.mean_],
        "scales": [round(float(v), 6) for v in scaler.scale_],
        "coefficients": [round(float(v), 6) for v in clf.coef_[0]],
        "intercept": round(float(clf.intercept_[0]), 6),
    }


def results_to_dicts(results: list[BenchmarkResult]) -> list[dict[str, Any]]:
    """Convert benchmark dataclasses into JSON-serializable dicts."""
    return [asdict(r) for r in results]
