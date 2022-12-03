"""Dataset loading, schema validation, and segment summary helpers for H-1B filings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

TARGET_COLUMN = "CASE_STATUS"

FEATURE_COLUMNS: list[str] = [
    "CASE_SUBMITTED",
    "SOC_CODE",
    "FULL_TIME_POSITION",
    "TOTAL_WORKER_POSITIONS",
    "AGENT_REPRESENTING_EMPLOYER",
    "H-1B_DEPENDENT",
    "WILLFUL_VIOLATOR",
    "NumOfNaN",
    "PERIOD_OF_EMPLOYMENT_LENGTH",
    "Annual_Wage",
    "Fortune",
    "EMPLOYER_REGION",
]

FEATURE_LABELS: dict[str, str] = {
    "CASE_SUBMITTED": "Submission Quarter",
    "SOC_CODE": "Occupation Group (SOC)",
    "FULL_TIME_POSITION": "Full-Time Position",
    "TOTAL_WORKER_POSITIONS": "Worker Positions Tier",
    "AGENT_REPRESENTING_EMPLOYER": "Attorney / Agent Represented",
    "H-1B_DEPENDENT": "H-1B Dependent Employer",
    "WILLFUL_VIOLATOR": "Willful Violator Flag",
    "NumOfNaN": "Missing Filing Fields",
    "PERIOD_OF_EMPLOYMENT_LENGTH": "Employment Duration (Years)",
    "Annual_Wage": "Annual Wage Tier",
    "Fortune": "Fortune 500 Employer",
    "EMPLOYER_REGION": "US Employer Region",
}

WAGE_TIER_LABELS: dict[int, str] = {
    0: "<= $75k",
    1: "$75k - $85k",
    2: "> $85k",
}

QUARTER_LABELS: dict[int, str] = {
    0: "Q1 (Fall)",
    1: "Q2 (Winter)",
    2: "Q3 (Spring Peak)",
    3: "Q4 (Summer)",
}

REGION_LABELS: dict[int, str] = {
    1: "Northeast",
    2: "Midwest",
    3: "South",
    4: "West",
    5: "Territories / Other",
}

SOC_GROUP_LABELS: dict[int, str] = {
    11: "Management (11)",
    13: "Business & Financial (13)",
    15: "Computer & Math (15)",
    17: "Architecture & Eng (17)",
    19: "Life & Social Sci (19)",
    21: "Community & Social (21)",
    23: "Legal (23)",
    25: "Education & Library (25)",
    27: "Arts, Design & Media (27)",
    29: "Healthcare Practitioners (29)",
}


def load_dataset(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load the cleaned FY2019 H-1B CSV and return ``(X, y)``."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required = {TARGET_COLUMN, *FEATURE_COLUMNS}
    missing_cols = sorted(required - set(df.columns))
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    return X, y


def _group_rates(
    df: pd.DataFrame,
    column: str,
    label_map: dict[int, str],
    top_n: int | None = None,
) -> list[dict[str, Any]]:
    grouped = (
        df.dropna(subset=[column])
        .assign(group_key=lambda d: d[column].astype(int))
        .groupby("group_key", as_index=False)
        .agg(
            total=(TARGET_COLUMN, "count"),
            certified=(TARGET_COLUMN, "sum"),
            certification_rate=(TARGET_COLUMN, "mean"),
        )
        .sort_values("total", ascending=False)
    )
    if top_n is not None:
        grouped = grouped.head(top_n)

    rows: list[dict[str, Any]] = []
    for row in grouped.itertuples(index=False):
        key = int(row.group_key)
        rows.append(
            {
                "code": key,
                "label": label_map.get(key, f"Code {key}"),
                "total": int(row.total),
                "certified": int(row.certified),
                "denied": int(row.total - row.certified),
                "certification_rate": round(float(row.certification_rate), 4),
            }
        )
    return rows


def summarize_segments(X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    """Compute overall counts and certification rates across key H-1B segments."""
    df = X.copy()
    df[TARGET_COLUMN] = y.values

    total = int(len(df))
    certified = int(df[TARGET_COLUMN].sum())
    denied = total - certified

    return {
        "total_filings": total,
        "certified_count": certified,
        "denied_count": denied,
        "certification_rate": round(certified / total, 4) if total else 0.0,
        "missing_cells": int(X.isna().sum().sum()),
        "by_wage_tier": _group_rates(df, "Annual_Wage", WAGE_TIER_LABELS),
        "by_region": _group_rates(df, "EMPLOYER_REGION", REGION_LABELS),
        "by_quarter": _group_rates(df, "CASE_SUBMITTED", QUARTER_LABELS),
        "by_soc": _group_rates(df, "SOC_CODE", SOC_GROUP_LABELS, top_n=8),
        "by_fortune": _group_rates(df, "Fortune", {0: "Non-Fortune 500", 1: "Fortune 500"}),
        "by_h1b_dependent": _group_rates(
            df, "H-1B_DEPENDENT", {0: "Non-Dependent", 1: "H-1B Dependent"}
        ),
        "by_agent": _group_rates(
            df, "AGENT_REPRESENTING_EMPLOYER", {0: "No Agent", 1: "Agent Represented"}
        ),
    }
