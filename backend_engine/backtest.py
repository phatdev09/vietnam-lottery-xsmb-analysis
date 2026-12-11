"""Walk-forward backtesting, ensemble fitting and honest holdout metrics.

Protocol
--------
1. Features are causal by construction (see ``features.py``).
2. Starting from an expanding-window training prefix, all base models are
   refitted every ``retrain_every`` draws and predict the next untouched block.
   This yields out-of-fold predictions for every evaluated draw.
3. Ensemble weights + calibration are fitted on the older 60% of those OOF
   predictions.  The newest 40% is never used for fitting and is reported as the
   holdout, next to the theoretical random baseline 1 - (99/100)^27.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .calibration import CalibratedEnsemble, choose_calibrator
from .config import BacktestConfig, EnsembleConfig, ModelConfig
from .deep import create_sequence_model
from .features import FeatureSet
from .models import (
    BaseModel,
    clip_probability,
    create_base_models,
    create_ensemble,
    evaluate_probabilities,
)
from .stats import (
    brier_score,
    expected_calibration_error,
    logloss,
    precision_at_k,
)

LOGGER = logging.getLogger(__name__)
N_NUMBERS = 100
BASELINE_PROBABILITY = 1.0 - (99.0 / 100.0) ** 27


@dataclass
class BacktestResult:
    metrics: dict[str, Any]
    model_names: list[str]
    ensemble: Any
    calibrator: Any
    eval_draw_dates: list[str]
    oof_probabilities: np.ndarray  # (eval_rows, models)
    oof_y: np.ndarray
    selection_mask: np.ndarray
    holdout_mask: np.ndarray
    folds: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    backend_summary: list[dict[str, str]] = field(default_factory=list)

    @property
    def calibrated(self) -> CalibratedEnsemble:
        return CalibratedEnsemble(self.ensemble, self.calibrator, {})

    def save_rows(self) -> list[tuple[str, int, float, str]]:
        """Rows for the SQLite ``backtest_predictions`` table."""
        probabilities = self.calibrated.predict(self.oof_probabilities)
        rows: list[tuple[str, int, float, str]] = []
        for draw_position, draw_date in enumerate(self.eval_draw_dates):
            for num in range(N_NUMBERS):
                row = draw_position * N_NUMBERS + num
                split = "selection" if self.selection_mask[row] else "holdout"
                rows.append((draw_date, num, float(probabilities[row]), split))
        return rows


def _choose_window(feature_set: FeatureSet, cfg: BacktestConfig, n_draws: int) -> tuple[int, int]:
    min_train = min(cfg.min_train_draws, max(100, int(n_draws * 0.5)))
    eval_start = max(min_train, n_draws - cfg.eval_draws)
    min_eval = min(cfg.min_eval_draws, max(20, n_draws // 4))
    if n_draws - eval_start < min_eval:
        eval_start = max(50, n_draws - max(min_eval, cfg.eval_draws))
    if n_draws - eval_start < 20:
        raise RuntimeError(
            f"Not enough draws for a walk-forward backtest (T={n_draws}). "
            "Provide more history or lower BacktestConfig.min_eval_draws."
        )
    if eval_start < 50:
        raise RuntimeError("Backtest requires at least 50 training draws before evaluation")
    return eval_start, n_draws - 1  # exclude the unlabelled last draw


def _fit_predict_block(
    models: Sequence[BaseModel],
    feature_set: FeatureSet,
    train_mask: np.ndarray,
    block_rows: np.ndarray,
    *,
    prior: float,
) -> tuple[dict[str, np.ndarray], list[str]]:
    train_indices = np.flatnonzero(train_mask)
    probabilities: dict[str, np.ndarray] = {}
    errors: list[str] = []
    if train_indices.size < 100:
        for model in models:
            probabilities[model.name] = np.full(block_rows.size, prior)
        return probabilities, ["insufficient training rows"]
    X_train = feature_set.X[train_indices]
    y_train = feature_set.y[train_indices].astype(np.float64)
    X_block = feature_set.X[block_rows]
    for model in models:
        try:
            model.fit(X_train, y_train)
            probabilities[model.name] = clip_probability(model.predict_proba(X_block))
        except Exception as exc:  # pragma: no cover - defensive
            LOGGER.exception("Model %s failed to fit", model.name)
            errors.append(f"{model.name}: {exc}")
            probabilities[model.name] = np.full(block_rows.size, prior)
    return probabilities, errors


def _describe_models(models: Sequence[BaseModel], deep_model: Any) -> list[dict[str, str]]:
    summary = [model.describe() for model in models]
    if deep_model is not None:
        summary.append(deep_model.describe())
    return summary


def run_backtest(
    feature_set: FeatureSet,
    counts: np.ndarray,
    model_cfg: ModelConfig,
    backtest_cfg: BacktestConfig,
    ensemble_cfg: EnsembleConfig,
    *,
    include_deep: bool = True,
) -> BacktestResult:
    n_draws = feature_set.n_draws
    eval_start, eval_end = _choose_window(feature_set, backtest_cfg, n_draws)
    eval_draws = list(range(eval_start, eval_end))
    eval_dates = [feature_set.dates[index].isoformat() for index in eval_draws]
    n_eval_rows = len(eval_draws) * N_NUMBERS
    LOGGER.info(
        "Walk-forward: %d evaluation draws (%s .. %s), retrain every %d, train start %d",
        len(eval_draws),
        eval_dates[0],
        eval_dates[-1],
        backtest_cfg.retrain_every,
        eval_start,
    )

    model_prototypes = create_base_models(model_cfg)
    base_names = [model.name for model in model_prototypes]
    deep_model: Any = None
    deep_available = False
    if include_deep:
        try:
            deep_model = create_sequence_model(
                model_cfg, length=feature_set.cfg.sequence_length
            )
            deep_available = deep_model is not None
        except Exception as exc:
            LOGGER.warning("Deep sequence model disabled: %s", exc)
            deep_available = False
    model_names = base_names + (["deep_sequence"] if deep_available else [])

    oof = np.full((n_eval_rows, len(model_names)), np.nan, dtype=np.float64)
    y_oof = feature_set.y[
        np.concatenate(
            [
                np.arange(draw * N_NUMBERS, (draw + 1) * N_NUMBERS, dtype=np.int64)
                for draw in eval_draws
            ]
        )
    ].astype(np.float64)
    prior = float(np.clip(np.mean(y_oof), 1e-4, 1.0 - 1e-4))
    folds: list[dict[str, Any]] = []
    warnings: list[str] = []
    deep_successes = 0

    block_number = 0
    for block_start in range(eval_start, eval_end, max(1, backtest_cfg.retrain_every)):
        block_end = min(block_start + max(1, backtest_cfg.retrain_every), eval_end)
        block_number += 1
        train_mask = feature_set.training_mask() & (feature_set.draw_index < block_start)
        rows_for_blocks = np.concatenate(
            [
                np.arange(draw * N_NUMBERS, (draw + 1) * N_NUMBERS, dtype=np.int64)
                for draw in range(block_start, block_end)
            ]
        )
        models = create_base_models(model_cfg)
        block_probabilities, errors = _fit_predict_block(
            models, feature_set, train_mask, rows_for_blocks, prior=prior
        )
        for error in errors:
            if error not in warnings:
                warnings.append(error)

        if deep_available:
            try:
                deep_model.fit(counts[:block_start], block_start)
                deep_probability = deep_model.predict_draws(counts, block_start, block_end)
                block_probabilities["deep_sequence"] = clip_probability(
                    np.asarray(deep_probability, dtype=np.float64).reshape(-1)
                )
                deep_successes += 1
            except Exception as exc:
                LOGGER.warning("Deep sequence block %d failed: %s", block_number, exc)
                if f"deep_sequence: {exc}" not in warnings:
                    warnings.append(f"deep_sequence: {exc}")
                block_probabilities["deep_sequence"] = np.full(rows_for_blocks.size, prior)

        position_start = (block_start - eval_start) * N_NUMBERS
        position_end = (block_end - eval_start) * N_NUMBERS
        for model_index, name in enumerate(model_names):
            values = block_probabilities.get(name)
            if values is None or values.size != rows_for_blocks.size:
                values = np.full(rows_for_blocks.size, prior)
            oof[position_start:position_end, model_index] = values

        folds.append(
            {
                "block": block_number,
                "train_draws": int(block_start),
                "test_draws": [feature_set.dates[block_start].isoformat(), feature_set.dates[block_end - 1].isoformat()],
                "train_rows": int(np.count_nonzero(train_mask)),
                "test_rows": int(rows_for_blocks.size),
                "errors": errors,
            }
        )
        LOGGER.info(
            "Fold %d: trained on %d draws, predicted %s .. %s",
            block_number,
            block_start,
            feature_set.dates[block_start],
            feature_set.dates[block_end - 1],
        )

    if deep_available and deep_successes == 0:
        warnings.append("Deep sequence model never trained successfully; column dropped")
        deep_available = False
        keep = [name for name in model_names if name != "deep_sequence"]
        keep_indices = [model_names.index(name) for name in keep]
        oof = oof[:, keep_indices]
        model_names = keep
    elif deep_available and deep_successes < 0.5 * block_number:
        warnings.append("Deep sequence model failed in more than half of the folds")

    if np.any(~np.isfinite(oof)):
        oof = np.nan_to_num(oof, nan=prior)

    # Chronological selection / holdout by draw, never by random row split.
    n_eval_draws = len(eval_draws)
    split_draw = int(round(n_eval_draws * min(0.9, max(0.1, backtest_cfg.selection_fraction))))
    split_draw = min(n_eval_draws - 5, max(5, split_draw))
    selection_mask = (np.arange(n_eval_rows) // N_NUMBERS) < split_draw
    holdout_mask = ~selection_mask
    selection_probabilities = oof[selection_mask]
    selection_y = y_oof[selection_mask]
    holdout_probabilities = oof[holdout_mask]
    holdout_y = y_oof[holdout_mask]

    ensemble = create_ensemble(
        ensemble_cfg.strategy, seed=model_cfg.random_seed, l2=ensemble_cfg.weight_l2
    )
    ensemble.fit(selection_probabilities, selection_y, model_names)
    calibrator, calibration_report = choose_calibrator(
        ensemble.predict(selection_probabilities),
        selection_y,
        requested=ensemble_cfg.calibration,
        calibration_fraction=ensemble_cfg.calibration_fraction,
        min_samples=ensemble_cfg.min_calibration_samples,
        seed=model_cfg.random_seed,
    )
    calibrated = CalibratedEnsemble(ensemble, calibrator, calibration_report)

    raw_selection = ensemble.predict(selection_probabilities)
    raw_holdout = ensemble.predict(holdout_probabilities)
    calibrated_holdout = calibrator.predict(raw_holdout)
    calibrated_selection = calibrator.predict(raw_selection)

    baseline_probability = np.full(holdout_y.size, BASELINE_PROBABILITY)
    holdout_draw_count = int(np.count_nonzero(holdout_mask) // N_NUMBERS)
    baseline_precision = (
        float(np.mean(holdout_y)) * 10.0 if holdout_y.size else float("nan")
    )
    holdout_probability_matrix = calibrated_holdout.reshape(holdout_draw_count, N_NUMBERS)
    holdout_hits_matrix = holdout_y.reshape(holdout_draw_count, N_NUMBERS)
    ensemble_precision = precision_at_k(holdout_probability_matrix, holdout_hits_matrix, k=10)

    per_model_holdout: dict[str, dict[str, float]] = {}
    for model_index, name in enumerate(model_names):
        model_probability = clip_probability(holdout_probabilities[:, model_index])
        per_model_holdout[name] = {
            "logloss": float(logloss(holdout_y, model_probability)),
            "brier": float(brier_score(holdout_y, model_probability)),
            "precision_at_10": float(
                precision_at_k(
                    model_probability.reshape(holdout_draw_count, N_NUMBERS),
                    holdout_hits_matrix,
                    k=10,
                )
            ),
        }

    metrics: dict[str, Any] = {
        "method": "expanding_window_walk_forward",
        "baseline_probability": BASELINE_PROBABILITY,
        "baseline_formula": "1 - (99/100)^27",
        "train_draws_initial": eval_start,
        "eval_draws": len(eval_draws),
        "eval_rows": n_eval_rows,
        "retrain_every": backtest_cfg.retrain_every,
        "folds": len(folds),
        "selection": {
            "draws": split_draw,
            "rows": int(selection_y.size),
            "calibrated_logloss": float(logloss(selection_y, calibrated_selection)),
            "calibrated_brier": float(brier_score(selection_y, calibrated_selection)),
        },
        "holdout": {
            "draws": holdout_draw_count,
            "rows": int(holdout_y.size),
            "period": [
                eval_dates[split_draw],
                eval_dates[-1],
            ]
            if eval_dates
            else None,
        },
        "baseline_holdout": {
            "logloss": float(logloss(holdout_y, baseline_probability)),
            "brier": float(brier_score(holdout_y, baseline_probability)),
            "precision_at_10": baseline_precision,
        },
        "ensembles": {
            "raw_holdout": {
                "logloss": float(logloss(holdout_y, raw_holdout)),
                "brier": float(brier_score(holdout_y, raw_holdout)),
            },
            "calibrated_holdout": {
                "logloss": float(logloss(holdout_y, calibrated_holdout)),
                "brier": float(brier_score(holdout_y, calibrated_holdout)),
                "ece": float(expected_calibration_error(holdout_y, calibrated_holdout)),
                "precision_at_10": float(ensemble_precision),
            },
            "calibrated_selection": {
                "logloss": float(logloss(selection_y, calibrated_selection)),
                "brier": float(brier_score(selection_y, calibrated_selection)),
            },
        },
        "per_model_holdout": per_model_holdout,
        "calibration": calibration_report,
        "ensemble": ensemble.describe(),
        "holdout_rows": int(holdout_y.size),
        "holdout_draws": holdout_draw_count,
        "warnings": warnings,
        "folds_detail": folds,
    }

    LOGGER.info(
        "Holdout logloss: ensemble=%.5f baseline=%.5f | Brier: ensemble=%.5f baseline=%.5f",
        metrics["ensembles"]["calibrated_holdout"]["logloss"],
        metrics["baseline_holdout"]["logloss"],
        metrics["ensembles"]["calibrated_holdout"]["brier"],
        metrics["baseline_holdout"]["brier"],
    )

    return BacktestResult(
        metrics=metrics,
        model_names=model_names,
        ensemble=ensemble,
        calibrator=calibrator,
        eval_draw_dates=eval_dates,
        oof_probabilities=oof,
        oof_y=y_oof,
        selection_mask=selection_mask,
        holdout_mask=holdout_mask,
        folds=folds,
        warnings=warnings,
        backend_summary=_describe_models(model_prototypes, deep_model if deep_available else None),
    )
