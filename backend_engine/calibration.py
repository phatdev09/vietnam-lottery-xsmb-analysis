"""Tier-5 probability calibration (Platt scaling and isotonic regression)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from .stats import IsotonicModel, brier_score, fit_isotonic, logit, logloss, sigmoid

LOGGER = logging.getLogger(__name__)


class PlattCalibrator:
    method = "platt"

    def __init__(self, slope: float = 1.0, intercept: float = 0.0):
        self.slope = float(slope)
        self.intercept = float(intercept)

    def fit(self, probability: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        p = np.clip(np.asarray(probability, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        target = np.asarray(y, dtype=np.float64).ravel()
        z = np.asarray(logit(p), dtype=np.float64)
        if z.size == 0:
            return self
        # Newton-Raphson with a tiny ridge term for numerical stability.
        slope, intercept = 1.0, 0.0
        ridge = 1e-6
        for _ in range(60):
            linear = slope * z + intercept
            predicted = sigmoid(linear)
            error = predicted - target
            weight = np.maximum(predicted * (1.0 - predicted), 1e-9)
            grad = np.array(
                [float(np.sum(error * z)) + ridge * slope, float(np.sum(error))]
            )
            h00 = float(np.sum(weight * z * z)) + ridge
            h01 = float(np.sum(weight * z))
            h11 = float(np.sum(weight)) + ridge
            det = h00 * h11 - h01 * h01
            if det <= 1e-12:
                break
            delta_slope = (h11 * grad[0] - h01 * grad[1]) / det
            delta_intercept = (h00 * grad[1] - h01 * grad[0]) / det
            slope -= delta_slope
            intercept -= delta_intercept
            if abs(delta_slope) < 1e-7 and abs(delta_intercept) < 1e-7:
                break
        # Keep the mapping monotone increasing.
        self.slope = float(max(slope, 1e-3))
        self.intercept = float(intercept)
        return self

    def predict(self, probability: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(probability, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        return np.clip(sigmoid(self.slope * np.asarray(logit(p)) + self.intercept), 1e-6, 1.0 - 1e-6)

    def describe(self) -> dict[str, float | str]:
        return {"method": self.method, "slope": self.slope, "intercept": self.intercept}


class IsotonicCalibrator:
    method = "isotonic"

    def __init__(self, model: IsotonicModel | None = None):
        self.model = model or IsotonicModel(np.array([]), np.array([]))

    def fit(self, probability: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        self.model = fit_isotonic(np.asarray(probability).ravel(), np.asarray(y).ravel())
        return self

    def predict(self, probability: np.ndarray) -> np.ndarray:
        return np.clip(self.model.predict(np.asarray(probability)), 1e-6, 1.0 - 1e-6)

    def describe(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "knots": int(self.model.x.size),
            "x_range": [float(self.model.x[0]), float(self.model.x[-1])]
            if self.model.x.size
            else None,
        }


class IdentityCalibrator:
    method = "none"

    def fit(self, probability: np.ndarray, y: np.ndarray) -> "IdentityCalibrator":
        return self

    def predict(self, probability: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(probability, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    def describe(self) -> dict[str, str]:
        return {"method": self.method}


@dataclass
class CalibratedEnsemble:
    ensemble: Any
    calibrator: Any
    diagnostics: dict[str, Any]

    def predict(self, probabilities: np.ndarray) -> np.ndarray:
        raw = self.ensemble.predict(probabilities)
        return self.calibrator.predict(raw)

    def describe(self) -> dict[str, Any]:
        return {
            "blend": self.ensemble.describe(),
            "calibration": self.calibrator.describe(),
            "diagnostics": self.diagnostics,
        }


def _make_calibrator(kind: str):
    if kind == "platt":
        return PlattCalibrator()
    if kind == "isotonic":
        return IsotonicCalibrator()
    return IdentityCalibrator()


def choose_calibrator(
    probabilities: np.ndarray,
    y: np.ndarray,
    *,
    requested: str = "auto",
    calibration_fraction: float = 0.35,
    min_samples: int = 1500,
    seed: int = 42,
) -> tuple[Any, dict[str, Any]]:
    """Pick Platt / isotonic / none on a chronological internal split.

    The calibrator is fitted on the older part and scored on the newer part,
    then refitted on the whole selection window.  The free holdout is never
    touched here.
    """
    p = np.clip(np.asarray(probabilities, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
    target = np.asarray(y, dtype=np.float64).ravel()
    report: dict[str, Any] = {"requested": requested, "candidates": {}}
    requested = (requested or "auto").lower()
    if requested == "none" or p.size == 0:
        report["selected"] = "none"
        return IdentityCalibrator(), report

    split = int(p.size * (1.0 - max(0.2, min(0.5, calibration_fraction))))
    split = max(50, min(p.size - 50, split)) if p.size >= 200 else p.size
    if split >= p.size or p.size < max(500, min_samples // 2):
        LOGGER.info("Too few rows for calibration selection; using Platt")
        calibrator = PlattCalibrator().fit(p, target)
        report["selected"] = "platt"
        report["reason"] = "insufficient_rows"
        return calibrator, report

    fit_p, fit_y = p[:split], target[:split]
    eval_p, eval_y = p[split:], target[split:]
    candidates: list[str] = ["none", "platt"]
    if requested in {"auto", "isotonic"} and fit_p.size >= min_samples:
        candidates.append("isotonic")
    best_kind = "none"
    best_loss = logloss(eval_y, eval_p)
    report["candidates"]["none"] = {
        "logloss": float(best_loss),
        "brier": float(brier_score(eval_y, eval_p)),
    }
    fitted: dict[str, Any] = {}
    for kind in candidates:
        if kind == "none":
            fitted[kind] = IdentityCalibrator()
            continue
        calibrator = _make_calibrator(kind)
        calibrator.fit(fit_p, fit_y)
        eval_probability = calibrator.predict(eval_p)
        loss = logloss(eval_y, eval_probability)
        report["candidates"][kind] = {
            "logloss": float(loss),
            "brier": float(brier_score(eval_y, eval_probability)),
        }
        fitted[kind] = calibrator
        # Prefer the simpler Platt model on a near-tie, and never accept a
        # calibration that makes validation noticeably worse.
        if loss < best_loss - 1e-5:
            best_loss = loss
            best_kind = kind

    if requested in {"platt", "isotonic"}:
        best_kind = requested
    selected = _make_calibrator(best_kind)
    selected.fit(p, target)
    report["selected"] = best_kind
    report["selection_logloss"] = float(best_loss)
    report["fit_rows"] = int(p.size)
    return selected, report


def evaluate_calibrated(
    calibrated: CalibratedEnsemble,
    probabilities: np.ndarray,
    y: np.ndarray,
) -> dict[str, float]:
    p = calibrated.predict(probabilities)
    return {
        "logloss": float(logloss(y, p)),
        "brier": float(brier_score(y, p)),
    }
