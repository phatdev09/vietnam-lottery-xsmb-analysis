"""Causality and contract tests for the feature panel."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from backend_engine.config import FeatureConfig
from backend_engine.features import FEATURE_NAMES, build_features
from backend_engine.synthetic import make_synthetic_dataset

N_NUMBERS = 100


def _cfg() -> FeatureConfig:
    return FeatureConfig(
        min_history_draws=40,
        hmm_refit_every=80,
        hmm_train_window=160,
        weibull_refit_every=40,
    )


def test_panel_shape_and_labels() -> None:
    dataset = make_synthetic_dataset(160, seed=3, start_date=date(2025, 1, 1))
    features = build_features(
        dataset.dates,
        dataset.counts,
        _cfg(),
        future_date=dataset.dates[-1] + timedelta(days=1),
    )
    assert features.n_draws == 160
    assert features.n_rows == 160 * N_NUMBERS
    assert features.X.shape == (160 * N_NUMBERS, len(FEATURE_NAMES))
    assert features.y.shape == (160 * N_NUMBERS,)
    assert np.isfinite(features.X).all()
    assert np.isnan(features.y[-N_NUMBERS:]).all()
    assert features.training_mask()[-N_NUMBERS:].sum() == 0
    # target_next_hit is exactly the next draw's presence.
    for draw in (0, 70, 158):
        for number in (0, 7, 50, 99):
            row = draw * N_NUMBERS + number
            expected = dataset.counts[draw + 1, number] > 0
            assert bool(features.y[row]) is bool(expected)


def test_gap_and_frequency_features_are_consistent() -> None:
    dataset = make_synthetic_dataset(120, seed=4, start_date=date(2025, 1, 1))
    features = build_features(
        dataset.dates,
        dataset.counts,
        _cfg(),
        future_date=dataset.dates[-1] + timedelta(days=1),
    )
    gap_index = features.index("gap")
    freq_index = features.index("freq_20")
    draw = 99
    start = draw * N_NUMBERS
    for number in (0, 21, 55):
        expected_gap = 0
        cursor = draw
        while cursor >= 0 and dataset.counts[cursor, number] == 0:
            expected_gap += 1
            cursor -= 1
        assert int(features.X[start + number, gap_index]) == expected_gap
        window = dataset.counts[draw - 19 : draw + 1, number] > 0
        assert abs(
            float(features.X[start + number, freq_index]) - float(window.mean())
        ) < 1e-6


def test_future_draws_do_not_change_past_rows() -> None:
    full = make_synthetic_dataset(300, seed=5, start_date=date(2025, 1, 1))
    truncated = make_synthetic_dataset(300, seed=5, start_date=date(2025, 1, 1))
    cutoff = 220
    full_features = build_features(
        full.dates,
        full.counts,
        _cfg(),
        future_date=full.dates[-1] + timedelta(days=1),
    )
    truncated_features = build_features(
        truncated.dates[:cutoff],
        truncated.counts[:cutoff],
        _cfg(),
        future_date=truncated.dates[cutoff - 1] + timedelta(days=1),
    )
    assert np.array_equal(
        full_features.X[: cutoff * N_NUMBERS], truncated_features.X
    )
    past_labels = full_features.y[: (cutoff - 1) * N_NUMBERS]
    assert np.array_equal(past_labels, truncated_features.y[: (cutoff - 1) * N_NUMBERS], equal_nan=True)


def test_appended_future_data_does_not_change_past_rows() -> None:
    """Extra future draws must not even change HMM/Weibull features in the past."""
    dataset = make_synthetic_dataset(260, seed=6, start_date=date(2025, 1, 1))
    extra = make_synthetic_dataset(300, seed=6, start_date=date(2025, 1, 1))
    short = build_features(
        dataset.dates,
        dataset.counts,
        _cfg(),
        future_date=dataset.dates[-1] + timedelta(days=1),
    )
    long = build_features(
        extra.dates,
        extra.counts,
        _cfg(),
        future_date=extra.dates[-1] + timedelta(days=1),
    )
    assert np.array_equal(short.X, long.X[: short.n_rows])
