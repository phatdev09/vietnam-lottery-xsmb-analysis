"""Numerically stable statistical primitives used by the five tiers.

Only NumPy and the standard library are required.  The implementations are
deliberately small and auditable: discrete Weibull hazard, a two-state HMM,
isotonic regression (PAVA), probability metrics and histogram binning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

EPS = 1e-12


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    values = np.asarray(x, dtype=np.float64)
    clipped = np.clip(values, -60.0, 60.0)
    result = 1.0 / (1.0 + np.exp(-clipped))
    if np.isscalar(x):
        return float(result)
    return result


def logit(probability: np.ndarray | float, eps: float = 1e-6) -> np.ndarray | float:
    values = np.clip(np.asarray(probability, dtype=np.float64), eps, 1.0 - eps)
    result = np.log(values / (1.0 - values))
    if np.isscalar(probability):
        return float(result)
    return result


def logloss(y_true: np.ndarray, probability: np.ndarray, eps: float = 1e-12) -> float:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.clip(np.asarray(probability, dtype=np.float64).ravel(), eps, 1.0 - eps)
    if y.size == 0:
        return float("nan")
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def brier_score(y_true: np.ndarray, probability: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(probability, dtype=np.float64).ravel()
    if y.size == 0:
        return float("nan")
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(
    y_true: np.ndarray, probability: np.ndarray, n_bins: int = 10
) -> float:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(probability, dtype=np.float64).ravel()
    if y.size == 0:
        return float("nan")
    edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(edges)
    total = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        if upper == edges[-1]:
            mask = (p >= lower) & (p <= upper)
        else:
            mask = (p >= lower) & (p < upper)
        if not np.any(mask):
            continue
        total += float(np.sum(mask) / y.size) * abs(float(np.mean(y[mask]) - np.mean(p[mask])))
    return float(total)


def precision_at_k(probabilities: np.ndarray, hits: np.ndarray, k: int = 10) -> float:
    """Average number of real hits among the k highest-probability numbers.

    ``probabilities`` and ``hits`` are shaped (draws, 100).
    """
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(hits, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] == 0:
        return float("nan")
    k = max(1, min(k, p.shape[1]))
    top = np.argpartition(-p, kth=k - 1, axis=1)[:, :k]
    picked = np.take_along_axis(y, top, axis=1)
    return float(np.mean(np.sum(picked, axis=1)))


# ---------------------------------------------------------------------------
# Weibull renewal hazard
# ---------------------------------------------------------------------------


def fit_weibull_shape(
    durations: np.ndarray,
    *,
    min_samples: int = 50,
    sample_limit: int = 20000,
    max_shape: float = 5.0,
) -> tuple[float, float]:
    """Profile-likelihood estimate of a Weibull shape/scale.

    ``durations`` are positive inter-hit intervals (gap + 1).  A coarse
    log-spaced grid followed by golden-section refinement keeps this fast enough
    to refit causally every 100 draws.
    """
    values = np.asarray(durations, dtype=np.float64).ravel()
    values = values[np.isfinite(values) & (values > 0)]
    if values.size < min_samples:
        return 1.0, 1.0
    if values.size > sample_limit:
        # Deterministic thinning, not random, so results are reproducible.
        step = int(math.ceil(values.size / sample_limit))
        values = values[::step]
    log_values = np.log(values)
    mean_log = float(np.mean(log_values))

    def profile(shape: float) -> tuple[float, float]:
        powers = np.power(values, shape)
        scale = float(np.power(np.mean(powers), 1.0 / shape))
        # Log-likelihood up to a constant.
        ll = (
            values.size * math.log(shape)
            - values.size * shape * math.log(scale)
            + (shape - 1.0) * values.size * mean_log
            - float(np.sum(powers)) / (scale**shape)
        )
        return ll, scale

    best_shape = 1.0
    best_ll = -math.inf
    best_scale = 1.0
    for shape in np.exp(np.linspace(math.log(0.25), math.log(max_shape), 40)):
        ll, scale = profile(float(shape))
        if ll > best_ll:
            best_ll, best_shape, best_scale = ll, float(shape), scale

    # Golden-section search in log-space around the coarse winner.
    left = max(0.2, best_shape / 1.6)
    right = min(max_shape, best_shape * 1.6)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(30):
        mid_left = right - phi * (right - left)
        mid_right = left + phi * (right - left)
        if profile(mid_left)[0] > profile(mid_right)[0]:
            right = mid_right
        else:
            left = mid_left
    shape = (left + right) / 2.0
    ll, scale = profile(shape)
    if ll < best_ll:
        shape, scale = best_shape, best_scale
    return float(np.clip(shape, 0.2, max_shape)), float(max(scale, 1e-6))


def weibull_hazard(
    gap: np.ndarray,
    shape: float,
    scale: np.ndarray,
) -> np.ndarray:
    """Discrete hazard for the next draw given the current miss streak ``gap``.

    Inter-hit duration is ``D = gap + 1``; ``h(g) = 1 - S(g+1)/S(g)``.
    """
    g = np.maximum(np.asarray(gap, dtype=np.float64), 0.0)
    lam = np.maximum(np.asarray(scale, dtype=np.float64), 1.01)
    k = max(float(shape), 1e-3)
    survival_now = np.exp(-np.power(g / lam, k))
    survival_next = np.exp(-np.power((g + 1.0) / lam, k))
    hazard = 1.0 - survival_next / np.maximum(survival_now, EPS)
    return np.clip(hazard, 1e-5, 0.999)


def geometric_hazard(mean_gap: np.ndarray) -> np.ndarray:
    """Memoryless hazard 1 / (mean gap + 1), with a floor for stability."""
    mean = np.maximum(np.asarray(mean_gap, dtype=np.float64), 0.0)
    return np.clip(1.0 / (mean + 1.0), 1e-4, 0.95)


# ---------------------------------------------------------------------------
# Two-state HMM (cold / hot regime) with categorical emissions
# ---------------------------------------------------------------------------


@dataclass
class HMMParams:
    transition: np.ndarray  # (N, 2, 2): P(state_t+1 | state_t)
    emission: np.ndarray  # (N, 2): P(hit | state)
    initial: np.ndarray  # (N, 2)
    log_likelihood: float = 0.0
    converged: bool = False
    degenerate: bool = False


def default_hmm_params(n_numbers: int, base_rate: float) -> HMMParams:
    """Fixed cold/hot prior used before the first causal HMM fit."""
    return _initial_hmm(n_numbers, base_rate)


def _initial_hmm(n_numbers: int, base_rate: float) -> HMMParams:
    transition = np.zeros((n_numbers, 2, 2), dtype=np.float64)
    transition[:, 0, 0] = 0.92
    transition[:, 0, 1] = 0.08
    transition[:, 1, 0] = 0.35
    transition[:, 1, 1] = 0.65
    cold = float(np.clip(base_rate * 0.45, 0.01, 0.5))
    hot = float(np.clip(base_rate * 2.6, cold + 0.02, 0.95))
    emission = np.column_stack(
        [np.full(n_numbers, cold), np.full(n_numbers, hot)]
    ).astype(np.float64)
    initial = np.tile(np.array([0.85, 0.15]), (n_numbers, 1)).astype(np.float64)
    return HMMParams(transition, emission, initial)


def _forward_backward(
    sequence: np.ndarray, params: HMMParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Scaled forward-backward for many independent sequences at once.

    ``sequence`` is (T, N) binary observations.  Returns gamma (T,N,2),
    xi_sum (N,2,2) and the average log-likelihood per observation.
    """
    length, n_numbers = sequence.shape
    transition = params.transition
    emission = np.clip(params.emission, 1e-5, 1.0 - 1e-5)
    alpha = np.empty((length, n_numbers, 2), dtype=np.float64)
    scales = np.ones(length, dtype=np.float64)

    probs = np.where(
        sequence[:, :, None] > 0.5,
        emission[None, :, :],
        1.0 - emission[None, :, :],
    )
    first = params.initial * probs[0]
    scale = np.sum(first, axis=1)
    scales[0] = float(np.mean(scale))
    alpha[0] = first / np.maximum(scale[:, None], EPS)

    for t in range(1, length):
        predicted = np.einsum("ni,nij->nj", alpha[t - 1], transition)
        alpha[t] = predicted * probs[t]
        scale = np.sum(alpha[t], axis=1)
        scales[t] = float(np.mean(scale))
        alpha[t] /= np.maximum(scale[:, None], EPS)

    beta = np.ones((length, n_numbers, 2), dtype=np.float64)
    for t in range(length - 2, -1, -1):
        beta[t] = np.einsum(
            "nij,nj,nj->ni", transition, probs[t + 1], beta[t + 1]
        ) / np.maximum(scales[t + 1], EPS)
        beta[t] /= np.maximum(np.sum(beta[t], axis=1, keepdims=True), EPS)

    gamma = alpha * beta
    gamma /= np.maximum(np.sum(gamma, axis=2, keepdims=True), EPS)

    xi_sum = np.zeros((n_numbers, 2, 2), dtype=np.float64)
    for t in range(length - 1):
        xi = (
            alpha[t][:, :, None]
            * transition
            * (probs[t + 1] * beta[t + 1])[:, None, :]
        )
        normalizer = np.maximum(np.sum(xi, axis=(1, 2), keepdims=True), EPS)
        xi_sum += np.sum(xi / normalizer, axis=0)
    avg_ll = float(np.mean(np.log(np.maximum(scales, 1e-300))))
    return gamma, xi_sum, beta, avg_ll


def fit_hmm(
    sequence: np.ndarray,
    *,
    iterations: int = 18,
    smoothing: float = 1.0,
    max_samples: int = 1500,
) -> HMMParams:
    """Baum-Welch for a two-state categorical HMM, vectorized over numbers."""
    seq = np.asarray(sequence, dtype=np.float64)
    if seq.ndim != 2 or seq.shape[0] < 10:
        raise ValueError("HMM needs a (T, N) sequence with at least 10 draws")
    if seq.shape[0] > max_samples:
        seq = seq[-max_samples:]
    n_numbers = seq.shape[1]
    base_rate = float(np.clip(np.mean(seq), 1e-4, 0.9))
    params = _initial_hmm(n_numbers, base_rate)

    converged = False
    previous_ll = -math.inf
    for _ in range(max(1, iterations)):
        gamma, xi_sum, _, avg_ll = _forward_backward(seq, params)
        # Transition update with a weak sticky prior.
        prior = np.array([[0.9, 0.1], [0.3, 0.7]], dtype=np.float64) * smoothing
        transition = xi_sum + prior[None, :, :]
        transition /= np.maximum(np.sum(transition, axis=2, keepdims=True), EPS)

        state_mass = np.sum(gamma, axis=0)  # (N,2)
        hit_mass = np.einsum("tni,tn->ni", gamma, seq)  # (N,2)
        # Beta prior: 1 pseudo-hit and 1 pseudo-miss per state.
        emission = (hit_mass + 0.5 * smoothing) / (state_mass + smoothing)
        initial = gamma[0] + 1e-3
        initial /= np.maximum(np.sum(initial, axis=1, keepdims=True), EPS)
        params = HMMParams(
            transition=transition,
            emission=emission,
            initial=initial,
            log_likelihood=avg_ll,
            converged=abs(avg_ll - previous_ll) < 1e-6,
            degenerate=False,
        )
        if params.converged:
            converged = True
            break
        previous_ll = avg_ll

    # Order states by emission probability (cold first, hot second).
    order = np.argsort(params.emission, axis=1)
    emission = np.take_along_axis(params.emission, order, axis=1)
    transition = np.take_along_axis(
        np.take_along_axis(params.transition, order[:, :, None], axis=1),
        order[:, None, :],
        axis=2,
    )
    initial = np.take_along_axis(params.initial, order, axis=1)
    spread = emission[:, 1] - emission[:, 0]
    degenerate = bool(np.mean(spread) < 0.01)
    return HMMParams(
        transition=transition,
        emission=emission,
        initial=initial,
        log_likelihood=params.log_likelihood,
        converged=converged,
        degenerate=degenerate,
    )


def forward_filter_hmm(
    sequence: np.ndarray,
    params: HMMParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal filtered posteriors and P(hit next draw).

    Returns ``(posterior_hot, next_hit)`` with shapes (T, N).  Posterior at t
    uses observations up to and including t only.
    """
    seq = np.asarray(sequence, dtype=np.float64)
    length, n_numbers = seq.shape
    transition = params.transition
    emission = np.clip(params.emission, 1e-6, 1.0 - 1e-6)
    probs = np.where(
        seq[:, :, None] > 0.5,
        emission[None, :, :],
        1.0 - emission[None, :, :],
    )

    alpha = np.empty((length, n_numbers, 2), dtype=np.float64)
    first = params.initial * probs[0]
    alpha[0] = first / np.maximum(np.sum(first, axis=1, keepdims=True), EPS)
    for t in range(1, length):
        predicted = np.einsum("ni,nij->nj", alpha[t - 1], transition)
        alpha[t] = predicted * probs[t]
        alpha[t] /= np.maximum(np.sum(alpha[t], axis=1, keepdims=True), EPS)

    posterior_hot = alpha[:, :, 1]
    predicted_state = np.einsum("tni,nij->tnj", alpha, transition)
    # P(hit at t+1) = sum_state P(state_{t+1}=state) * P(hit | state).
    next_hit = np.einsum("tnj,nj->tn", predicted_state, emission)
    return posterior_hot, np.clip(next_hit, 1e-6, 1.0 - 1e-6)


# ---------------------------------------------------------------------------
# Isotonic regression (weighted PAVA)
# ---------------------------------------------------------------------------


@dataclass
class IsotonicModel:
    x: np.ndarray
    y: np.ndarray

    def predict(self, values: np.ndarray) -> np.ndarray:
        x = np.asarray(values, dtype=np.float64).ravel()
        if self.x.size == 0:
            return np.full_like(x, float(np.mean(self.y)) if self.y.size else 0.5)
        return np.clip(np.interp(x, self.x, self.y), 0.0, 1.0)


def fit_isotonic(
    x: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> IsotonicModel:
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.size == 0:
        return IsotonicModel(np.array([]), np.array([]))
    w_arr = (
        np.ones_like(x_arr)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64).ravel()
    )
    order = np.argsort(x_arr, kind="mergesort")
    x_sorted = x_arr[order]
    y_sorted = y_arr[order]
    w_sorted = np.maximum(w_arr[order], 1e-12)

    # Group equal x values (weighted mean) before PAVA.
    unique_x: list[float] = []
    means: list[float] = []
    weights: list[float] = []
    start = 0
    while start < x_sorted.size:
        end = start + 1
        while end < x_sorted.size and x_sorted[end] == x_sorted[start]:
            end += 1
        weight = float(np.sum(w_sorted[start:end]))
        unique_x.append(float(x_sorted[start]))
        means.append(float(np.sum(y_sorted[start:end] * w_sorted[start:end]) / max(weight, EPS)))
        weights.append(weight)
        start = end

    # Pool adjacent violators.
    block_y: list[float] = []
    block_w: list[float] = []
    block_x: list[float] = []
    for value, mean, weight in zip(unique_x, means, weights):
        block_x.append(value)
        block_y.append(mean)
        block_w.append(weight)
        while len(block_y) >= 2 and block_y[-2] > block_y[-1]:
            merged_weight = block_w[-2] + block_w[-1]
            merged_value = (
                block_y[-2] * block_w[-2] + block_y[-1] * block_w[-1]
            ) / max(merged_weight, EPS)
            block_y[-2:] = [merged_value]
            block_w[-2:] = [merged_weight]
            block_x[-2:] = [block_x[-2]]  # keep the left edge for interpolation

    return IsotonicModel(
        x=np.asarray(block_x, dtype=np.float64),
        y=np.clip(np.asarray(block_y, dtype=np.float64), 0.0, 1.0),
    )


# ---------------------------------------------------------------------------
# Feature binning for tree models
# ---------------------------------------------------------------------------


@dataclass
class QuantileBinner:
    edges: list[np.ndarray]
    n_bins: int

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        *,
        max_bins: int = 24,
        max_samples: int = 50000,
        random_state: int = 42,
    ) -> "QuantileBinner":
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 2:
            raise ValueError("features must be 2-D")
        n_rows, n_features = x.shape
        if n_rows > max_samples:
            rng = np.random.default_rng(random_state)
            sample = x[rng.choice(n_rows, size=max_samples, replace=False)]
        else:
            sample = x
        quantiles = np.linspace(0.0, 1.0, max_bins + 1)[1:-1]
        edges: list[np.ndarray] = []
        for column in range(n_features):
            values = sample[:, column]
            values = values[np.isfinite(values)]
            if values.size == 0:
                edges.append(np.array([], dtype=np.float32))
                continue
            cuts = np.unique(np.quantile(values, quantiles).astype(np.float32))
            edges.append(cuts)
        return cls(edges=edges, n_bins=max_bins)

    def transform(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=np.float32)
        result = np.empty(x.shape, dtype=np.int16)
        for column, cuts in enumerate(self.edges):
            if cuts.size == 0:
                result[:, column] = 0
            else:
                result[:, column] = np.searchsorted(cuts, x[:, column], side="right")
        np.clip(result, 0, self.n_bins - 1, out=result)
        return result


def safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return numerator / np.maximum(denominator, EPS)
