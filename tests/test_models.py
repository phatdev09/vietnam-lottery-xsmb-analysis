"""Model and ensemble unit tests (NumPy backends)."""

from __future__ import annotations

import numpy as np
import pytest

from backend_engine.calibration import choose_calibrator
from backend_engine.models import (
    BlendEnsemble,
    LogisticModel,
    NumpyGradientBoosting,
    NumpyRandomForest,
    StackingEnsemble,
    create_base_models,
    evaluate_probabilities,
)


def _toy_data(n_rows: int = 4000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_rows, 4)).astype(np.float32)
    logit = -1.2 + 1.6 * X[:, 0] - 0.8 * X[:, 1]
    probability = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.random(n_rows) < probability).astype(np.float64)
    return X, y


def test_logistic_learns_signal() -> None:
    X, y = _toy_data()
    model = LogisticModel(l2=0.1, epochs=25, seed=1)
    model.fit(X[:3000], y[:3000])
    probability = model.predict_proba(X[3000:])
    assert np.all(np.isfinite(probability))
    assert np.all((probability > 0) & (probability < 1))
    baseline = np.full(y[3000:].size, y[:3000].mean())
    metrics = evaluate_probabilities(y[3000:], probability)
    baseline_metrics = evaluate_probabilities(y[3000:], baseline)
    assert metrics["logloss"] < baseline_metrics["logloss"] - 0.01
    importance = model.feature_importance()
    assert importance is not None
    assert int(np.argmax(importance)) == 0


def test_numpy_random_forest_and_boosting() -> None:
    X, y = _toy_data(seed=3)
    for model in (
        NumpyRandomForest(n_estimators=8, max_depth=4, min_samples_leaf=30, max_samples=3000, seed=2),
        NumpyGradientBoosting(n_estimators=15, max_depth=3, min_samples_leaf=30, max_samples=3000, seed=2),
    ):
        model.fit(X[:3000], y[:3000])
        probability = model.predict_proba(X[3000:])
        assert np.all(np.isfinite(probability))
        assert np.all((probability > 0) & (probability < 1))
        assert evaluate_probabilities(y[3000:], probability)["logloss"] < 0.70


def test_create_base_models_contract() -> None:
    from backend_engine.config import ModelConfig

    models = create_base_models(ModelConfig(), numpy_only=True)
    assert len(models) == 3
    assert {model.name for model in models} == {"logistic", "random_forest", "boosting"}
    assert all(model.backend == "numpy" for model in models)


def test_blend_ensemble_weights() -> None:
    rng = np.random.default_rng(4)
    y = (rng.random(3000) < 0.2377).astype(np.float64)
    p1 = np.clip(0.2377 + rng.normal(0, 0.02, size=3000), 0.01, 0.99)
    p2 = np.clip(0.2377 + rng.normal(0, 0.03, size=3000), 0.01, 0.99)
    probabilities = np.column_stack([p1, p2])
    ensemble = BlendEnsemble(iterations=200).fit(probabilities, y, ["a", "b"])
    assert ensemble.weights_ is not None
    assert ensemble.weights_.sum() == pytest.approx(1.0)
    predicted = ensemble.predict(probabilities)
    assert np.all((predicted > 0) & (predicted < 1))
    described = ensemble.describe()
    assert set(described["weights"]) == {"a", "b"}


def test_stacking_ensemble() -> None:
    rng = np.random.default_rng(5)
    y = (rng.random(3000) < 0.3).astype(np.float64)
    probabilities = np.column_stack(
        [
            np.clip(0.25 + 0.1 * y + rng.normal(0, 0.02, size=3000), 0.01, 0.99),
            np.clip(0.3 + rng.normal(0, 0.05, size=3000), 0.01, 0.99),
        ]
    )
    ensemble = StackingEnsemble().fit(probabilities, y, ["a", "b"])
    predicted = ensemble.predict(probabilities)
    assert np.all((predicted > 0) & (predicted < 1))
    assert ensemble.describe()["strategy"] == "stack"


def test_calibration_on_ensemble_output() -> None:
    rng = np.random.default_rng(6)
    y = (rng.random(4000) < 0.2377).astype(np.float64)
    raw = np.clip(0.20 + rng.normal(0, 0.03, size=4000), 0.01, 0.99)
    calibrated, report = choose_calibrator(raw, y)
    probability = calibrated.predict(raw)
    assert np.all((probability > 0) & (probability < 1))
    assert report["selected"] in {"none", "platt", "isotonic"}
