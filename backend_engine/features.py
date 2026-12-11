"""Causal panel feature builder for the 100 two-digit endings.

Panel layout
------------
Rows are ``(draw_index, num)`` in row-major order, i.e. row ``t * 100 + n``
belongs to draw ``t`` and number ``n``.  ``y`` is ``target_next_hit``: whether
number ``n`` appears at least once in draw ``t + 1``.  The final draw has no
label (NaN), which is exactly the row used for the next-draw prediction.

Leakage contract
----------------
Every feature for draw ``t`` is computed from draws ``<= t`` only.  HMM and
Weibull hyper-parameters are fitted on a fixed absolute schedule using strictly
earlier data; calendar features use the known schedule of the *next* draw.
``tests/test_features.py`` verifies this by rebuilding features after appending
future draws and asserting that all earlier rows are byte-identical.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from .config import BASELINE_HIT_PROBABILITY, FeatureConfig
from .stats import (
    default_hmm_params,
    fit_hmm,
    fit_weibull_shape,
    forward_filter_hmm,
    geometric_hazard,
    weibull_hazard,
)

LOGGER = logging.getLogger(__name__)

N_NUMBERS = 100
NUM_VALUES = np.arange(N_NUMBERS, dtype=np.int16)
BASE_RATE = float(BASELINE_HIT_PROBABILITY)

FEATURE_NAMES: tuple[str, ...] = (
    "count_t",
    "hit_t",
    "gap",
    "freq_5",
    "freq_10",
    "freq_20",
    "freq_50",
    "freq_100",
    "ewma_5",
    "ewma_20",
    "ewma_100",
    "ewma_count_20",
    "bayes_100",
    "hazard_geo",
    "hazard_weibull",
    "mean_gap",
    "completed_gaps",
    "markov_next_hit",
    "hmm_hot",
    "hmm_next_hit",
    "hits_last_100",
    "target_weekday",
    "target_month",
    "target_dom",
    "target_dow_sin",
    "target_dow_cos",
    "days_since_prev",
    "target_is_weekend",
    "unit_freq_20",
    "tens_freq_20",
)
FEATURE_INDEX = {name: index for index, name in enumerate(FEATURE_NAMES)}

FEATURE_LABELS_VI: dict[str, str] = {
    "count_t": "Số lần xuất hiện trong kỳ",
    "hit_t": "Có về trong kỳ hiện tại",
    "gap": "Độ gan hiện tại (kỳ chưa về)",
    "freq_5": "Tần suất 5 kỳ",
    "freq_10": "Tần suất 10 kỳ",
    "freq_20": "Tần suất 20 kỳ",
    "freq_50": "Tần suất 50 kỳ",
    "freq_100": "Tần suất 100 kỳ",
    "ewma_5": "EWMA 5 kỳ",
    "ewma_20": "EWMA 20 kỳ",
    "ewma_100": "EWMA 100 kỳ",
    "ewma_count_20": "EWMA số lần về (20 kỳ)",
    "bayes_100": "Bayes làm mượt (100 kỳ)",
    "hazard_geo": "Hazard hình học",
    "hazard_weibull": "Hazard Weibull",
    "mean_gap": "Độ gan trung bình",
    "completed_gaps": "Số chu kỳ gan đã hoàn tất",
    "markov_next_hit": "Chuỗi Markov (kỳ kế)",
    "hmm_hot": "HMM: xác suất trạng thái nóng",
    "hmm_next_hit": "HMM: xác suất về kỳ kế",
    "hits_last_100": "Số lần về trong 100 kỳ",
    "target_weekday": "Thứ của kỳ mục tiêu",
    "target_month": "Tháng của kỳ mục tiêu",
    "target_dom": "Ngày trong tháng mục tiêu",
    "target_dow_sin": "Chu kỳ thứ (sin)",
    "target_dow_cos": "Chu kỳ thứ (cos)",
    "days_since_prev": "Số ngày từ kỳ trước",
    "target_is_weekend": "Kỳ mục tiêu là cuối tuần",
    "unit_freq_20": "Tần suất nhóm đuôi (20 kỳ)",
    "tens_freq_20": "Tần suất nhóm đầu (20 kỳ)",
}


def feature_label(name: str) -> str:
    return FEATURE_LABELS_VI.get(name, name)


@dataclass
class FeatureSet:
    dates: list[date]
    X: np.ndarray  # (T*100, F) float32
    y: np.ndarray  # (T*100,) float32, NaN for the last draw
    draw_index: np.ndarray  # (T*100,) int32
    nums: np.ndarray  # (T*100,) int16
    features: tuple[str, ...]
    future_date: date
    cfg: FeatureConfig
    hmm_info: dict[str, object]
    weibull_shape_final: float

    @property
    def n_draws(self) -> int:
        return len(self.dates)

    @property
    def n_rows(self) -> int:
        return self.X.shape[0]

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    def index(self, name: str) -> int:
        return FEATURE_INDEX[name]

    def draw_rows(self, draw: int) -> slice:
        start = draw * N_NUMBERS
        return slice(start, start + N_NUMBERS)

    def draw_matrix(self, draw: int) -> np.ndarray:
        return self.X[self.draw_rows(draw)].reshape(N_NUMBERS, self.n_features)

    def column(self, name: str) -> np.ndarray:
        return self.X[:, FEATURE_INDEX[name]]

    def training_mask(self, min_history: int | None = None) -> np.ndarray:
        threshold = self.cfg.min_history_draws if min_history is None else min_history
        return (
            (self.draw_index >= threshold)
            & (self.draw_index <= self.n_draws - 2)
            & np.isfinite(self.y)
        )

    def latest_draw_features(self) -> np.ndarray:
        return self.draw_matrix(self.n_draws - 1)

    def rows_between_draws(self, start: int, end: int) -> np.ndarray:
        start_row = max(0, start) * N_NUMBERS
        end_row = min(self.n_draws, end) * N_NUMBERS
        return np.arange(start_row, end_row, dtype=np.int64)

    def target_hits_matrix(self) -> np.ndarray:
        """(T-1, 100) hit matrix aligned to labels of draws 0..T-2."""
        labelled = self.n_draws - 1
        return self.y[: labelled * N_NUMBERS].reshape(labelled, N_NUMBERS).astype(np.float32)

    def actual_hits_matrix(self) -> np.ndarray:
        """(T, 100) observed hit matrix (for metrics)."""
        observed = np.isfinite(self.y).reshape(self.n_draws, N_NUMBERS).sum(axis=1) > 0
        matrix = np.zeros((self.n_draws, N_NUMBERS), dtype=np.float32)
        labelled = int(np.count_nonzero(observed))
        if labelled:
            matrix[:labelled] = self.y[: labelled * N_NUMBERS].reshape(labelled, N_NUMBERS)
        return matrix


def _hmm_features(
    hits: np.ndarray,
    cfg: FeatureConfig,
    *,
    base_rate: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Causal HMM posterior features fitted on an absolute schedule."""
    n_draws, n_numbers = hits.shape
    hot = np.full((n_draws, n_numbers), 0.5, dtype=np.float32)
    next_hit = np.full((n_draws, n_numbers), base_rate, dtype=np.float32)
    info: dict[str, object] = {
        "refits": 0,
        "degenerate_refits": 0,
        "last_log_likelihood": None,
        "enabled": False,
    }
    if n_draws < 40:
        return hot, next_hit, info

    params = default_hmm_params(n_numbers, base_rate)
    first_refit = min(max(120, cfg.hmm_train_window // 4), n_draws - 2)
    first_refit = max(1, first_refit)
    burn_in = min(200, first_refit)

    # Segment before the first fitted HMM: fixed prior, still causal.
    if first_refit > 0:
        segment_hot, segment_next = forward_filter_hmm(hits[:first_refit], params)
        hot[:first_refit] = segment_hot.astype(np.float32)
        next_hit[:first_refit] = segment_next.astype(np.float32)

    refit_count = 0
    degenerate = 0
    last_ll: float | None = None
    cursor = first_refit
    while cursor < n_draws:
        window_start = max(0, cursor - cfg.hmm_train_window)
        training = hits[window_start:cursor]
        if training.shape[0] >= 40:
            try:
                candidate = fit_hmm(
                    training,
                    iterations=cfg.hmm_iterations,
                    smoothing=cfg.hmm_smoothing,
                    max_samples=cfg.hmm_train_window,
                )
                params = candidate
                refit_count += 1
                last_ll = float(candidate.log_likelihood)
                if candidate.degenerate:
                    degenerate += 1
            except Exception as exc:  # pragma: no cover - defensive
                LOGGER.warning("HMM refit failed at draw %d: %s", cursor, exc)

        end = min(n_draws, cursor + cfg.hmm_refit_every)
        start_filter = max(0, cursor - burn_in)
        segment_hot, segment_next = forward_filter_hmm(hits[start_filter:end], params)
        offset = cursor - start_filter
        hot[cursor:end] = segment_hot[offset:].astype(np.float32)
        next_hit[cursor:end] = segment_next[offset:].astype(np.float32)
        cursor = end

    info.update(
        {
            "refits": refit_count,
            "degenerate_refits": degenerate,
            "last_log_likelihood": last_ll,
            "enabled": True,
        }
    )
    return hot, next_hit, info


def build_features(
    dates: list[date],
    counts: np.ndarray,
    cfg: FeatureConfig | None = None,
    *,
    future_date: date | None = None,
) -> FeatureSet:
    """Build the full causal panel.

    ``counts`` is an integer matrix shaped (draws, 100); entry ``[t, n]`` is the
    number of prize slots ending in ``n`` at draw ``t``.
    """
    cfg = cfg or FeatureConfig()
    n_draws = len(dates)
    count_matrix = np.asarray(counts)
    if count_matrix.shape != (n_draws, N_NUMBERS):
        raise ValueError(
            f"counts must have shape ({n_draws}, {N_NUMBERS}), got {count_matrix.shape}"
        )
    if n_draws == 0:
        raise ValueError("At least one draw is required")
    if any(dates[i] >= dates[i + 1] for i in range(n_draws - 1)):
        raise ValueError("dates must be strictly increasing")

    future_date = future_date or (dates[-1] + timedelta(days=1))
    if future_date <= dates[-1]:
        raise ValueError("future_date must be after the last observed draw")

    hit_matrix = (count_matrix > 0).astype(np.float32)
    cum_hits = np.zeros((n_draws + 1, N_NUMBERS), dtype=np.float64)
    cum_hits[1:] = np.cumsum(hit_matrix, axis=0, dtype=np.float64)
    cum_counts = np.zeros((n_draws + 1, N_NUMBERS), dtype=np.float64)
    cum_counts[1:] = np.cumsum(count_matrix, axis=0, dtype=np.float64)

    hmm_hot, hmm_next, hmm_info = _hmm_features(hit_matrix, cfg, base_rate=BASE_RATE)

    n_features = len(FEATURE_NAMES)
    X = np.empty((n_draws * N_NUMBERS, n_features), dtype=np.float32)
    y = np.full(n_draws * N_NUMBERS, np.nan, dtype=np.float32)
    if n_draws > 1:
        y[: (n_draws - 1) * N_NUMBERS] = hit_matrix[1:].reshape(-1)

    gap = np.zeros(N_NUMBERS, dtype=np.int32)
    prev_state = np.full(N_NUMBERS, -1, dtype=np.int8)
    state = np.zeros(N_NUMBERS, dtype=np.int8)
    transition_counts = np.zeros((N_NUMBERS, 4, 2), dtype=np.float64)
    gap_sum = np.zeros(N_NUMBERS, dtype=np.float64)
    gap_count = np.zeros(N_NUMBERS, dtype=np.float64)
    total_gap_sum = 0.0
    total_gap_count = 0.0
    gap_samples: list[float] = []
    weibull_shape = 1.0
    weibull_refit_count = 0

    alphas = {window: 2.0 / (window + 1.0) for window in cfg.ewma_windows}
    ewma = {window: np.full(N_NUMBERS, BASE_RATE, dtype=np.float64) for window in cfg.ewma_windows}
    ewma_count_20 = np.full(N_NUMBERS, 27.0 / N_NUMBERS, dtype=np.float64)
    prior_strength = float(cfg.bayes_prior_strength)
    prior_alpha = BASE_RATE * prior_strength
    prior_beta = (1.0 - BASE_RATE) * prior_strength

    for t in range(n_draws):
        hits_t = hit_matrix[t]
        counts_t = count_matrix[t].astype(np.float64)
        target = dates[t + 1] if t + 1 < n_draws else future_date
        days_since_prev = max(1, (target - dates[t]).days)

        # --- update rolling / exponential statistics with observation t ----
        for window in cfg.ewma_windows:
            alpha = alphas[window]
            ewma[window] = (1.0 - alpha) * ewma[window] + alpha * hits_t
        ewma_count_20 = 0.9 * ewma_count_20 + 0.1 * counts_t

        previous_gap = gap.copy()
        hit_bool = hits_t > 0
        gap = np.where(hit_bool, 0, gap + 1)
        completed = previous_gap[hit_bool] + 1  # inter-hit duration
        if completed.size:
            gap_sum[hit_bool] += previous_gap[hit_bool].astype(np.float64)
            gap_count[hit_bool] += 1.0
            total_gap_sum += float(np.sum(previous_gap[hit_bool]))
            total_gap_count += float(completed.size)
            if len(gap_samples) < 200000:
                gap_samples.extend(completed.tolist())
            else:
                gap_samples = gap_samples[-100000:] + completed.tolist()

        # --- Markov transitions: state at t-1 -> hit at t ---------------
        if t > 0:
            mask = prev_state >= 0
            transition_counts[
                np.arange(N_NUMBERS)[mask], prev_state[mask], hit_bool[mask].astype(np.int64)
            ] += 1.0
        state = np.where(hit_bool, 0, np.where(gap <= 2, gap, 3)).astype(np.int8)
        prev_state = state

        # --- causal hazard estimates ------------------------------------
        global_mean_gap = (
            total_gap_sum / total_gap_count if total_gap_count > 0 else (1.0 - BASE_RATE) / BASE_RATE
        )
        smoothed_mean_gap = (gap_sum + 5.0 * global_mean_gap) / (gap_count + 5.0)
        hazard_geo = geometric_hazard(smoothed_mean_gap)

        if t % max(1, cfg.weibull_refit_every) == 0 and len(gap_samples) >= cfg.weibull_min_gaps:
            weibull_shape, _ = fit_weibull_shape(np.asarray(gap_samples, dtype=np.float64))
            weibull_refit_count += 1
        mean_duration = smoothed_mean_gap + 1.0
        gamma_factor = math.gamma(1.0 + 1.0 / max(weibull_shape, 1e-3))
        weibull_scale = np.maximum(mean_duration / gamma_factor, 1.01)
        hazard_weibull = weibull_hazard(gap, weibull_shape, weibull_scale)

        # --- rolling counts ---------------------------------------------
        window_sums: dict[int, tuple[np.ndarray, int]] = {}
        for window in cfg.windows:
            start = max(0, t + 1 - window)
            actual = t + 1 - start
            window_sums[window] = (cum_hits[t + 1] - cum_hits[start], actual)

        empirical_base = (
            float(np.sum(cum_hits[t + 1])) + 50.0 * BASE_RATE
        ) / (float((t + 1) * N_NUMBERS) + 50.0)
        state_transitions = transition_counts[np.arange(N_NUMBERS), state]
        markov_next = (state_transitions[:, 1] + cfg.markov_smoothing * empirical_base) / (
            np.sum(state_transitions, axis=1) + cfg.markov_smoothing
        )

        hits_100, actual_100 = window_sums.get(100, (np.zeros(N_NUMBERS), 1))
        bayes_100 = (hits_100 + prior_alpha) / (actual_100 + prior_strength)

        # --- recent digit-group frequency -------------------------------
        start_20 = max(0, t + 1 - 20)
        actual_20 = t + 1 - start_20
        rolling_counts_20 = cum_counts[t + 1] - cum_counts[start_20]
        unit_totals = np.bincount(NUM_VALUES % 10, weights=rolling_counts_20, minlength=10)
        tens_totals = np.bincount(NUM_VALUES // 10, weights=rolling_counts_20, minlength=10)
        denominator = max(1, actual_20) * 27.0
        unit_freq = unit_totals[NUM_VALUES % 10] / denominator
        tens_freq = tens_totals[NUM_VALUES // 10] / denominator

        # --- write row ---------------------------------------------------
        row = X[t * N_NUMBERS : (t + 1) * N_NUMBERS]
        row[:, FEATURE_INDEX["count_t"]] = counts_t
        row[:, FEATURE_INDEX["hit_t"]] = hits_t
        row[:, FEATURE_INDEX["gap"]] = gap
        for window in cfg.windows:
            sums, actual = window_sums[window]
            row[:, FEATURE_INDEX[f"freq_{window}"]] = sums / max(1, actual)
        for window in cfg.ewma_windows:
            row[:, FEATURE_INDEX[f"ewma_{window}"]] = ewma[window]
        row[:, FEATURE_INDEX["ewma_count_20"]] = ewma_count_20
        row[:, FEATURE_INDEX["bayes_100"]] = bayes_100
        row[:, FEATURE_INDEX["hazard_geo"]] = hazard_geo
        row[:, FEATURE_INDEX["hazard_weibull"]] = hazard_weibull
        row[:, FEATURE_INDEX["mean_gap"]] = smoothed_mean_gap
        row[:, FEATURE_INDEX["completed_gaps"]] = np.log1p(gap_count)
        row[:, FEATURE_INDEX["markov_next_hit"]] = markov_next
        row[:, FEATURE_INDEX["hmm_hot"]] = hmm_hot[t]
        row[:, FEATURE_INDEX["hmm_next_hit"]] = hmm_next[t]
        row[:, FEATURE_INDEX["hits_last_100"]] = hits_100
        row[:, FEATURE_INDEX["target_weekday"]] = target.weekday() / 6.0
        row[:, FEATURE_INDEX["target_month"]] = (target.month - 1) / 11.0
        row[:, FEATURE_INDEX["target_dom"]] = (target.day - 1) / 30.0
        angle = 2.0 * math.pi * target.weekday() / 7.0
        row[:, FEATURE_INDEX["target_dow_sin"]] = math.sin(angle)
        row[:, FEATURE_INDEX["target_dow_cos"]] = math.cos(angle)
        row[:, FEATURE_INDEX["days_since_prev"]] = min(days_since_prev, 14)
        row[:, FEATURE_INDEX["target_is_weekend"]] = float(target.weekday() >= 5)
        row[:, FEATURE_INDEX["unit_freq_20"]] = unit_freq
        row[:, FEATURE_INDEX["tens_freq_20"]] = tens_freq

    draw_index = np.repeat(np.arange(n_draws, dtype=np.int32), N_NUMBERS)
    nums = np.tile(NUM_VALUES, n_draws)
    LOGGER.info(
        "Built causal features: %d draws x 100 numbers, %d features, HMM refits=%s",
        n_draws,
        n_features,
        hmm_info.get("refits"),
    )
    return FeatureSet(
        dates=dates,
        X=X,
        y=y,
        draw_index=draw_index,
        nums=nums,
        features=FEATURE_NAMES,
        future_date=future_date,
        cfg=cfg,
        hmm_info=hmm_info,
        weibull_shape_final=float(weibull_shape),
    )
