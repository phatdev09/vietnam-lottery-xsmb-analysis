"""Metric, hazard, HMM and calibration unit tests."""

from __future__ import annotations

import math

import numpy as np
import pytest

from backend_engine.calibration import PlattCalibrator, choose_calibrator
from backend_engine.stats import (
    brier_score,
    default_hmm_params,
    expected_calibration_error,
    fit_hmm,
    fit_isotonic,
    fit_weibull_shape,
    forward_filter_hmm,
    geometric_hazard,
    logit,
    logloss,
    precision_at_k,
    sigmoid,
    weibull_hazard,
)


def test_sigmoid_logit_roundtrip() -> None:
    probability = np.array([0.01, 0.2, 0.5, 0.9, 0.99])
    assert np.allclose(sigmoid(logit(probability)), probability)
    assert sigmoid(0.0) == pytest.approx(0.5)


def test_metrics_known_values() -> None:
    y = np.array([1.0, 0.0])
    p = np.array([0.8, 0.3])
    assert logloss(y, p) == pytest.approx(-(math.log(0.8) + math.log(0.7)) / 2)
    assert brier_score(y, p) == pytest.approx(((0.8 - 1) ** 2 + (0.3 - 0) ** 2) / 2)
    assert expected_calibration_error(y, p) >= 0


def test_precision_at_k() -> None:
    probabilities = np.array([[0.9, 0.8, 0.1], [0.2, 0.3, 0.4]])
    hits = np.array([[1, 1, 0], [0, 0, 1]])
    # Draw 1: top-2 are hits (2). Draw 2: top-2 are 3 and 2, neither hit (0).
    assert precision_at_k(probabilities, hits, k=2) == pytest.approx(1.5)


def test_weibull_shape_on_exponential_gaps() -> None:
    rng = np.random.default_rng(0)
    exponential = rng.exponential(scale=4.0, size=3000) + 0.01
    shape, scale = fit_weibull_shape(exponential)
    assert 0.7 < shape < 1.4
    assert scale > 1.0
    shape_positive, _ = fit_weibull_shape(np.full(50, 2.0))
    assert shape_positive >= 0.2


def test_hazards_are_valid_probabilities() -> None:
    gaps = np.array([0, 1, 5, 20], dtype=np.float64)
    hazards = weibull_hazard(gaps, 1.5, np.full(4, 4.0))
    assert np.all((hazards > 0) & (hazards < 1))
    geo = geometric_hazard(gaps)
    assert geo[0] == pytest.approx(0.95)  # clipped maximum at zero gap
    assert np.all(geo <= 0.95)


def test_hmm_fit_and_filter_are_causal_and_normalized() -> None:
    rng = np.random.default_rng(1)
    sequence = (rng.random((220, 8)) < 0.25).astype(np.float64)
    params = fit_hmm(sequence, iterations=6, smoothing=1.0)
    assert params.transition.shape == (8, 2, 2)
    assert np.allclose(params.transition.sum(axis=2), 1.0)
    assert np.all((params.emission > 0) & (params.emission < 1))
    hot, next_hit = forward_filter_hmm(sequence, params)
    assert hot.shape == (220, 8)
    assert next_hit.shape == (220, 8)
    assert np.all((hot >= 0) & (hot <= 1))
    assert np.all((next_hit > 0) & (next_hit < 1))
    # Filtered state is based on data up to t: appending future rows must not change it.
    hot_long, _ = forward_filter_hmm(
        np.concatenate([sequence, np.zeros((30, 8))]), params
    )
    assert np.allclose(hot, hot_long[:220])


def test_default_hmm_params() -> None:
    params = default_hmm_params(100, 0.2377)
    hot, next_hit = forward_filter_hmm(np.zeros((4, 100)), params)
    assert hot.shape == (4, 100)
    assert np.all((next_hit > 0) & (next_hit < 0.2377))
    # No hits observed in the short cold sequence -> filtered hot mass is low.
    assert float(hot[-1].mean()) < 0.25


def test_isotonic_is_monotone() -> None:
    rng = np.random.default_rng(2)
    p = rng.uniform(0.05, 0.6, size=500)
    y = (rng.random(500) < p).astype(np.float64)
    model = fit_isotonic(p, y)
    grid = np.linspace(0.0, 1.0, 101)
    predicted = model.predict(grid)
    assert np.all(np.diff(predicted) >= -1e-12)
    assert np.all((predicted >= 0) & (predicted <= 1))


def test_platt_keeps_monotone() -> None:
    rng = np.random.default_rng(3)
    p = rng.uniform(0.05, 0.6, size=2000)
    y = (rng.random(2000) < p).astype(np.float64)
    calibrator = PlattCalibrator().fit(p, y)
    grid = np.linspace(0.01, 0.9, 50)
    predicted = calibrator.predict(grid)
    assert np.all(np.diff(predicted) >= -1e-12)
    assert calibrator.slope > 0


def test_choose_calibrator_reports_selection() -> None:
    rng = np.random.default_rng(4)
    p = rng.uniform(0.1, 0.5, size=3000)
    y = (rng.random(3000) < 0.2377).astype(np.float64)
    calibrator, report = choose_calibrator(p, y)
    assert report["selected"] in {"none", "platt", "isotonic"}
    assert "candidates" in report
    calibrated = calibrator.predict(np.array([0.1, 0.3, 0.7]))
    assert np.all((calibrated > 0) & (calibrated < 1))
