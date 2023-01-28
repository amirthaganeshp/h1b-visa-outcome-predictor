"""Tests for H-1B dataset loading, leak-free CV pipelines, and CLI commands."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from h1b_predictor.cli import main
from h1b_predictor.data import FEATURE_COLUMNS, load_dataset, summarize_segments
from h1b_predictor.modeling import (
    compute_feature_importances,
    compute_logistic_weights,
    evaluate_models,
)

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "2019H1BNumericNew1.csv"


def _synthetic_sample(n_rows: int = 120) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(7)
    wage = rng.integers(0, 3, size=n_rows)
    nan_count = rng.integers(3, 15, size=n_rows)
    violator = rng.binomial(1, 0.08, size=n_rows).astype(float)
    violator[0] = np.nan
    agent = rng.binomial(1, 0.7, size=n_rows).astype(float)
    agent[1] = np.nan

    df = pd.DataFrame(
        {
            "CASE_SUBMITTED": rng.integers(0, 4, size=n_rows),
            "SOC_CODE": rng.choice([11.0, 13.0, 15.0, 17.0], size=n_rows),
            "FULL_TIME_POSITION": rng.binomial(1, 0.9, size=n_rows),
            "TOTAL_WORKER_POSITIONS": rng.integers(0, 4, size=n_rows),
            "AGENT_REPRESENTING_EMPLOYER": agent,
            "H-1B_DEPENDENT": rng.binomial(1, 0.3, size=n_rows).astype(float),
            "WILLFUL_VIOLATOR": violator,
            "NumOfNaN": nan_count.astype(float),
            "PERIOD_OF_EMPLOYMENT_LENGTH": rng.integers(1, 4, size=n_rows),
            "Annual_Wage": wage,
            "Fortune": rng.binomial(1, 0.15, size=n_rows),
            "EMPLOYER_REGION": rng.integers(1, 5, size=n_rows).astype(float),
        }
    )
    logit = 0.9 * (wage == 2) - 0.15 * nan_count - 1.5 * np.nan_to_num(violator) + 1.0
    probs = 1.0 / (1.0 + np.exp(-logit))
    y = pd.Series((rng.random(n_rows) < probs).astype(int), name="CASE_STATUS")
    return df[FEATURE_COLUMNS], y


def test_load_dataset_schema_and_counts() -> None:
    if not DATA_PATH.exists():
        pytest.skip("FY2019 H-1B CSV not present")
    X, y = load_dataset(DATA_PATH)
    assert list(X.columns) == FEATURE_COLUMNS
    assert len(X) == 20652
    assert set(y.unique()) == {0, 1}
    assert int(y.sum()) == 15489


def test_missing_dataset_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.csv")


def test_evaluate_models_handles_missing_values_without_leakage() -> None:
    X, y = _synthetic_sample(160)
    results = evaluate_models(X, y, n_splits=3, fast=True)
    assert len(results) == 4
    names = {r.model for r in results}
    assert names == {
        "LogisticRegression",
        "KNeighborsClassifier",
        "RandomForestClassifier",
        "HistGradientBoostingClassifier",
    }
    for res in results:
        assert 0.0 <= res.roc_auc <= 1.0
        assert 0.0 <= res.pr_auc <= 1.0
        assert sum(sum(row) for row in res.confusion_matrix) == len(X)
        assert len(res.roc_curve) >= 2


def test_feature_importances_and_logistic_weights() -> None:
    X, y = _synthetic_sample(120)
    imps = compute_feature_importances(X, y, fast=True)
    assert len(imps) == len(FEATURE_COLUMNS)
    assert sum(item["importance"] for item in imps) == pytest.approx(1.0, abs=1e-2)

    weights = compute_logistic_weights(X, y)
    assert weights["features"] == FEATURE_COLUMNS
    assert len(weights["coefficients"]) == len(FEATURE_COLUMNS)


def test_cli_summary_and_export(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    X, y = _synthetic_sample(90)
    csv_path = tmp_path / "sample.csv"
    out_json = tmp_path / "dashboard.json"
    frame = X.copy()
    frame["CASE_STATUS"] = y
    frame.to_csv(csv_path, index=False)

    assert main(["summary", "--data", str(csv_path)]) == 0
    summary_out = json.loads(capsys.readouterr().out)
    assert summary_out["total_filings"] == 90
    assert summarize_segments(X, y)["total_filings"] == 90

    rc = main(
        ["export-dashboard", "--data", str(csv_path), "--out", str(out_json), "--splits", "3"]
    )
    assert rc == 0
    exported = json.loads(out_json.read_text(encoding="utf-8"))
    assert exported["cv_splits"] == 3
    assert len(exported["benchmarks"]) == 4
