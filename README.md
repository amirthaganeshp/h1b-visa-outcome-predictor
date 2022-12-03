# H-1B Visa Outcome Predictor

Refactored and productionized from Georgia Tech **ISYE 7406 (Data Mining & Statistical Learning)** coursework on 20,652 US Department of Labor FY2019 H-1B disclosure filings (`75%` Certified / `25%` Denied).

**Live Interactive Dashboard:** https://amirthaganeshp.github.io/h1b-visa-outcome-predictor/

## Key Improvements Over Original Notebooks
- **Leak-Free Stratified K-Fold Pipeline (`modeling.py`):** Mode imputation and feature scaling run strictly inside `sklearn.pipeline.Pipeline` per fold instead of preprocessing the full dataset before splitting.
- **Multi-Model Benchmarking:** Compares `LogisticRegression`, `KNeighborsClassifier`, `RandomForestClassifier`, and `HistGradientBoostingClassifier` on out-of-fold ROC-AUC, PR-AUC, F1, Accuracy, and confusion matrices.
- **Interactive Web Explorer (`docs/`):** Visualizes per-model SVG ROC curves, 2×2 confusion matrices, feature importances, and an interactive case-outcome explorer across wage/occupation/compliance segments.

## Quickstart

```bash
uv sync
uv run ruff check .
uv run pytest -v
uv run python -m h1b_predictor.cli evaluate --data data/2019H1BNumericNew1.csv --splits 5
```
