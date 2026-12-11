"""Per-number explanations for the final ensemble.

We report *occlusion SHAP* values: for each feature, the feature is replaced by
its training median and the change in the calibrated ensemble probability is
attributed to it.  This is the single-feature Shapley value (a standard,
model-agnostic SHAP approximation) and is fast enough to explain all 100
numbers on every run.  The method is labelled explicitly in the JSON so the
approximation is never mistaken for exact TreeSHAP.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .features import feature_label
from .models import BaseModel


def ensemble_probability(
    models: Sequence[BaseModel],
    ensemble: Any,
    calibrator: Any,
    X: np.ndarray,
    *,
    model_names: Sequence[str] | None = None,
    extra_probabilities: dict[str, Any] | None = None,
) -> np.ndarray:
    """Predict with the full ensemble, including fixed sequence-model columns."""
    X = np.asarray(X, dtype=np.float32)
    columns = {model.name: model.predict_proba(X) for model in models}
    names = list(model_names) if model_names is not None else [model.name for model in models]
    if extra_probabilities:
        for name, value in extra_probabilities.items():
            array = np.asarray(value, dtype=np.float64)
            if array.ndim == 0:
                columns[name] = np.full(X.shape[0], float(array), dtype=np.float64)
            else:
                if array.size != X.shape[0]:
                    raise ValueError(
                        f"fixed probability column {name!r} has {array.size} rows, expected {X.shape[0]}"
                    )
                columns[name] = array
    probability_matrix = np.column_stack([columns[name] for name in names])
    return calibrator.predict(ensemble.predict(probability_matrix))


def explain_rows(
    models: Sequence[BaseModel],
    ensemble: Any,
    calibrator: Any,
    X_rows: np.ndarray,
    feature_names: Sequence[str],
    medians: np.ndarray,
    *,
    model_names: Sequence[str] | None = None,
    extra_probabilities: dict[str, Any] | None = None,
    top_k: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return per-row explanation dicts and a global explanation summary."""
    X = np.asarray(X_rows, dtype=np.float32)
    n_rows, n_features = X.shape
    if medians.shape[0] != n_features:
        raise ValueError("median vector does not match feature count")
    baseline_row = np.asarray(medians, dtype=np.float32).reshape(1, -1)

    def predict(rows: np.ndarray) -> np.ndarray:
        extra = extra_probabilities
        if extra and rows.shape[0] != n_rows:
            # The artificial "all medians" baseline has a single row; sequence
            # columns are fixed per-number probabilities, so summarise them.
            extra = {
                name: (
                    float(np.mean(np.asarray(value)))
                    if np.asarray(value).ndim > 0
                    and np.asarray(value).size != rows.shape[0]
                    else value
                )
                for name, value in extra.items()
            }
        return ensemble_probability(
            models,
            ensemble,
            calibrator,
            rows,
            model_names=model_names,
            extra_probabilities=extra,
        )

    baseline_probability = float(predict(baseline_row)[0])
    original = predict(X)

    impacts = np.zeros((n_rows, n_features), dtype=np.float64)
    for feature in range(n_features):
        if np.allclose(X[:, feature], baseline_row[0, feature]):
            continue
        perturbed = X.copy()
        perturbed[:, feature] = baseline_row[0, feature]
        probability = predict(perturbed)
        impacts[:, feature] = original - probability
    impacts = np.nan_to_num(impacts, nan=0.0, posinf=0.0, neginf=0.0)

    explanations: list[dict[str, Any]] = []
    for row in range(n_rows):
        order = np.argsort(-np.abs(impacts[row]))[: max(1, top_k)]
        top: list[dict[str, Any]] = []
        for feature in order:
            name = feature_names[int(feature)]
            top.append(
                {
                    "feature": name,
                    "label": feature_label(name),
                    "value": round(float(X[row, feature]), 6),
                    "impact": round(float(impacts[row, feature]), 6),
                    "direction": "up" if impacts[row, feature] >= 0 else "down",
                }
            )
        best = order[0]
        explanations.append(
            {
                "top_shap_feature": feature_names[int(best)],
                "top_shap_feature_label": feature_label(feature_names[int(best)]),
                "shap_impact": round(float(impacts[row, best]), 6),
                "explanations": top,
            }
        )

    global_importance = np.mean(np.abs(impacts), axis=0)
    ranking = np.argsort(-global_importance)[: min(12, n_features)]
    summary = {
        "method": "occlusion_single_feature_shap",
        "baseline_probability": round(baseline_probability, 6),
        "mean_abs_impact": {
            feature_names[int(index)]: round(float(global_importance[index]), 6)
            for index in ranking
        },
    }
    return explanations, summary
