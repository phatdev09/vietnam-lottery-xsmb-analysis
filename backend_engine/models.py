"""Prediction models for tiers 1-3 and the tier-5 ensemble.

Dependency strategy
-------------------
* The logistic model is always implemented in NumPy (fast, deterministic).
* Random forest and gradient boosting use scikit-learn / XGBoost / LightGBM
  when they are installed.
* A fully working histogram-tree implementation is the fallback so the engine
  also runs on Android/Termux where those wheels do not exist.
* Tier 4 lives in :mod:`backend_engine.deep` and is composed by the pipeline.
"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

from .config import ModelConfig
from .stats import (
    QuantileBinner,
    brier_score,
    logit,
    logloss,
    sigmoid,
)
from .trees import (
    TreeArrays,
    TreeModel,
    build_classification_tree,
    build_regression_tree,
    predict_tree,
)

LOGGER = logging.getLogger(__name__)
EPS = 1e-9


def clip_probability(probability: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(probability, dtype=np.float64), 1e-6, 1.0 - 1e-6)


class BaseModel(ABC):
    name: str = "base"
    backend: str = "numpy"

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseModel":
        raise NotImplementedError

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def feature_importance(self) -> np.ndarray | None:
        return None

    def describe(self) -> dict[str, str]:
        return {"name": self.name, "backend": self.backend}


class ConstantModel(BaseModel):
    name = "baseline"
    backend = "constant"

    def __init__(self, probability: float = 0.2377):
        self.probability = float(probability)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ConstantModel":
        if y.size:
            self.probability = float(np.clip(np.mean(y), 1e-5, 1.0 - 1e-5))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.full(np.asarray(X).shape[0], self.probability, dtype=np.float64)


# ---------------------------------------------------------------------------
# Logistic regression
# ---------------------------------------------------------------------------


class LogisticModel(BaseModel):
    name = "logistic"
    backend = "numpy"

    def __init__(
        self,
        *,
        l2: float = 0.3,
        learning_rate: float = 0.03,
        epochs: int = 14,
        batch_size: int = 4096,
        seed: int = 42,
    ):
        self.l2 = float(l2)
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.loss_history_: list[float] = []

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.scale_ is not None
        return (np.asarray(X, dtype=np.float32) - self.mean_) / self.scale_

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticModel":
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float64).ravel()
        if X.shape[0] != y.size:
            raise ValueError("X and y have different lengths")
        if X.shape[0] == 0:
            raise ValueError("Cannot fit logistic regression on zero rows")
        self.mean_ = np.mean(X, axis=0).astype(np.float32)
        scale = np.std(X, axis=0).astype(np.float32)
        scale[~np.isfinite(scale)] = 1.0
        scale[scale < 1e-6] = 1.0
        self.scale_ = scale
        Z = self._standardize(X)
        Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)

        n_rows, n_features = Z.shape
        params = np.zeros(n_features + 1, dtype=np.float64)  # last is bias
        first_moment = np.zeros_like(params)
        second_moment = np.zeros_like(params)
        beta1, beta2 = 0.9, 0.999
        rng = np.random.default_rng(self.seed)
        base_rate = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
        params[-1] = math.log(base_rate / (1.0 - base_rate))

        batch_size = min(max(256, self.batch_size), max(256, n_rows))
        steps_per_epoch = max(1, math.ceil(n_rows / batch_size))
        total_steps = max(1, self.epochs * steps_per_epoch)
        step = 0
        for epoch in range(self.epochs):
            order = rng.permutation(n_rows)
            for start in range(0, n_rows, batch_size):
                index = order[start : start + batch_size]
                batch = Z[index]
                target = y[index]
                linear = batch @ params[:-1] + params[-1]
                probability = sigmoid(linear)
                error = probability - target
                grad_weight = batch.T @ error / max(1, index.size)
                grad_weight += self.l2 * params[:-1]
                grad_bias = float(np.mean(error))
                gradient = np.concatenate([grad_weight, [grad_bias]])
                step += 1
                first_moment = beta1 * first_moment + (1.0 - beta1) * gradient
                second_moment = beta2 * second_moment + (1.0 - beta2) * gradient**2
                m_hat = first_moment / (1.0 - beta1**step)
                v_hat = second_moment / (1.0 - beta2**step)
                params -= self.learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)
            full_probability = sigmoid(Z @ params[:-1] + params[-1])
            epoch_loss = logloss(y, full_probability) + 0.5 * self.l2 * float(
                np.sum(params[:-1] ** 2)
            )
            self.loss_history_.append(epoch_loss)

        self.coef_ = params[:-1].copy()
        self.intercept_ = float(params[-1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("Model is not fitted")
        Z = self._standardize(np.asarray(X, dtype=np.float32))
        Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
        return clip_probability(sigmoid(Z @ self.coef_ + self.intercept_))

    def feature_importance(self) -> np.ndarray | None:
        if self.coef_ is None:
            return None
        importance = np.abs(self.coef_)
        total = float(np.sum(importance))
        return importance / total if total > 0 else importance


# ---------------------------------------------------------------------------
# Dependency-free random forest
# ---------------------------------------------------------------------------


class NumpyRandomForest(BaseModel):
    name = "random_forest"
    backend = "numpy"

    def __init__(
        self,
        *,
        n_estimators: int = 48,
        max_depth: int = 6,
        min_samples_leaf: int = 80,
        max_features: str | float = "sqrt",
        max_samples: int = 25000,
        n_bins: int = 24,
        prior_strength: float = 10.0,
        seed: int = 42,
    ):
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.max_samples = int(max_samples)
        self.n_bins = int(n_bins)
        self.prior_strength = float(prior_strength)
        self.seed = int(seed)
        self.binner_: QuantileBinner | None = None
        self.trees_: list[TreeArrays] = []
        self.prior_: float = 0.2377
        self.importance_: np.ndarray | None = None
        self.n_features_: int = 0

    def _feature_subset_size(self, n_features: int) -> int:
        if isinstance(self.max_features, str):
            if self.max_features == "sqrt":
                return max(2, int(math.sqrt(n_features)))
            if self.max_features == "log2":
                return max(1, int(math.log2(max(2, n_features))))
            return n_features
        return max(1, int(self.max_features * n_features))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumpyRandomForest":
        X = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        y = np.asarray(y, dtype=np.float64).ravel()
        if X.shape[0] != y.size:
            raise ValueError("X and y have different lengths")
        n_rows, n_features = X.shape
        self.n_features_ = n_features
        self.prior_ = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
        self.binner_ = QuantileBinner.fit(
            X, max_bins=self.n_bins, max_samples=min(50000, n_rows), random_state=self.seed
        )
        binned = self.binner_.transform(X)
        rng = np.random.default_rng(self.seed)
        sample_size = int(min(max(1000, self.max_samples), n_rows))
        subset_size = self._feature_subset_size(n_features)
        self.trees_ = []
        importance = np.zeros(n_features, dtype=np.float64)
        for _ in range(self.n_estimators):
            rows = rng.choice(n_rows, size=sample_size, replace=True)
            features = rng.choice(n_features, size=subset_size, replace=False)
            tree = build_classification_tree(
                binned,
                y,
                rows,
                features,
                n_bins=self.n_bins,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                prior=self.prior_,
                prior_strength=self.prior_strength,
            )
            self.trees_.append(tree)
            for node, feature in enumerate(tree.feature):
                if feature >= 0:
                    importance[int(feature)] += max(0.0, float(tree.gains[node]))
        total = float(np.sum(importance))
        self.importance_ = importance / total if total > 0 else importance
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.binner_ is None or not self.trees_:
            raise RuntimeError("Model is not fitted")
        X = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        binned = self.binner_.transform(X)
        total = np.zeros(binned.shape[0], dtype=np.float64)
        for tree in self.trees_:
            total += predict_tree(tree, binned)
        return clip_probability(total / len(self.trees_))

    def feature_importance(self) -> np.ndarray | None:
        return self.importance_


class NumpyGradientBoosting(BaseModel):
    name = "boosting"
    backend = "numpy"

    def __init__(
        self,
        *,
        n_estimators: int = 90,
        learning_rate: float = 0.05,
        max_depth: int = 4,
        min_samples_leaf: int = 80,
        min_child_weight: float = 5.0,
        subsample: float = 0.8,
        colsample: float = 0.8,
        reg_lambda: float = 1.0,
        max_samples: int = 35000,
        n_bins: int = 24,
        seed: int = 42,
    ):
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.min_child_weight = float(min_child_weight)
        self.subsample = float(subsample)
        self.colsample = float(colsample)
        self.reg_lambda = float(reg_lambda)
        self.max_samples = int(max_samples)
        self.n_bins = int(n_bins)
        self.seed = int(seed)
        self.binner_: QuantileBinner | None = None
        self.trees_: list[TreeArrays] = []
        self.init_score_: float = 0.0
        self.importance_: np.ndarray | None = None
        self.n_features_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumpyGradientBoosting":
        X = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        y = np.asarray(y, dtype=np.float64).ravel()
        if X.shape[0] != y.size:
            raise ValueError("X and y have different lengths")
        n_rows, n_features = X.shape
        self.n_features_ = n_features
        base_rate = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
        self.init_score_ = math.log(base_rate / (1.0 - base_rate))
        self.binner_ = QuantileBinner.fit(
            X, max_bins=self.n_bins, max_samples=min(50000, n_rows), random_state=self.seed
        )
        binned = self.binner_.transform(X)
        scores = np.full(n_rows, self.init_score_, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        sample_size = int(min(max(2000, self.max_samples), n_rows))
        n_features_tree = max(2, int(self.colsample * n_features))
        self.trees_ = []
        importance = np.zeros(n_features, dtype=np.float64)

        for _ in range(self.n_estimators):
            probability = sigmoid(scores)
            gradient = probability - y
            hessian = np.maximum(probability * (1.0 - probability), 1e-6)
            rows = rng.choice(n_rows, size=sample_size, replace=self.subsample < 0.999)
            features = rng.choice(n_features, size=n_features_tree, replace=False)
            tree = build_regression_tree(
                binned,
                gradient,
                hessian,
                rows,
                features,
                n_bins=self.n_bins,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                min_child_weight=self.min_child_weight,
                l2=self.reg_lambda,
                learning_rate=self.learning_rate,
            )
            update = predict_tree(tree, binned)
            scores += update
            self.trees_.append(tree)
            for node, feature in enumerate(tree.feature):
                if feature >= 0:
                    importance[int(feature)] += max(0.0, float(tree.gains[node]))

        total = float(np.sum(importance))
        self.importance_ = importance / total if total > 0 else importance
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.binner_ is None:
            raise RuntimeError("Model is not fitted")
        X = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        binned = self.binner_.transform(X)
        scores = np.full(binned.shape[0], self.init_score_, dtype=np.float64)
        for tree in self.trees_:
            scores += predict_tree(tree, binned)
        return clip_probability(sigmoid(scores))

    def feature_importance(self) -> np.ndarray | None:
        return self.importance_


# ---------------------------------------------------------------------------
# Optional scikit-learn / XGBoost / LightGBM wrappers
# ---------------------------------------------------------------------------


def sklearn_available() -> bool:
    try:
        import sklearn  # noqa: F401

        return True
    except Exception:
        return False


class SklearnRandomForest(BaseModel):
    name = "random_forest"
    backend = "sklearn"

    def __init__(self, cfg: ModelConfig):
        from sklearn.ensemble import RandomForestClassifier

        self.model = RandomForestClassifier(
            n_estimators=cfg.rf_estimators,
            max_depth=cfg.rf_max_depth,
            min_samples_leaf=cfg.rf_min_samples_leaf,
            max_features=cfg.rf_max_features,
            n_jobs=cfg.n_jobs,
            random_state=cfg.random_seed,
            class_weight=None,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SklearnRandomForest":
        self.model.fit(np.asarray(X, dtype=np.float32), np.asarray(y).astype(np.int8))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return clip_probability(self.model.predict_proba(np.asarray(X, dtype=np.float32))[:, 1])

    def feature_importance(self) -> np.ndarray | None:
        importance = np.asarray(self.model.feature_importances_, dtype=np.float64)
        total = float(np.sum(importance))
        return importance / total if total > 0 else importance


class SklearnBoosting(BaseModel):
    name = "boosting"

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.model = None
        self.backend = "sklearn"
        self._build()

    def _build(self) -> None:
        cfg = self.cfg
        requested = (cfg.boosting_backend or "auto").lower()
        if requested in {"auto", "xgboost"}:
            try:
                from xgboost import XGBClassifier  # type: ignore

                self.model = XGBClassifier(
                    n_estimators=cfg.boosting_estimators,
                    max_depth=cfg.boosting_max_depth,
                    learning_rate=cfg.boosting_learning_rate,
                    subsample=cfg.boosting_subsample,
                    colsample_bytree=cfg.boosting_colsample,
                    min_child_weight=cfg.boosting_min_child_weight,
                    reg_lambda=cfg.boosting_reg_lambda,
                    n_jobs=cfg.n_jobs,
                    random_state=cfg.random_seed,
                    eval_metric="logloss",
                    tree_method="hist",
                )
                self.backend = "xgboost"
                return
            except Exception:
                if requested == "xgboost":
                    LOGGER.warning("XGBoost requested but unavailable; falling back")
        if requested in {"auto", "lightgbm"}:
            try:
                from lightgbm import LGBMClassifier  # type: ignore

                self.model = LGBMClassifier(
                    n_estimators=cfg.boosting_estimators,
                    max_depth=cfg.boosting_max_depth,
                    learning_rate=cfg.boosting_learning_rate,
                    subsample=cfg.boosting_subsample,
                    colsample_bytree=cfg.boosting_colsample,
                    min_child_weight=cfg.boosting_min_child_weight,
                    reg_lambda=cfg.boosting_reg_lambda,
                    n_jobs=cfg.n_jobs,
                    random_state=cfg.random_seed,
                    verbose=-1,
                )
                self.backend = "lightgbm"
                return
            except Exception:
                if requested == "lightgbm":
                    LOGGER.warning("LightGBM requested but unavailable; falling back")
        try:
            from sklearn.ensemble import HistGradientBoostingClassifier

            self.model = HistGradientBoostingClassifier(
                max_iter=cfg.boosting_estimators,
                max_depth=cfg.boosting_max_depth,
                learning_rate=cfg.boosting_learning_rate,
                l2_regularization=cfg.boosting_reg_lambda,
                min_samples_leaf=max(20, cfg.rf_min_samples_leaf // 2),
                early_stopping=False,
                random_state=cfg.random_seed,
            )
            self.backend = "sklearn_hist"
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("No boosting backend available") from exc

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SklearnBoosting":
        self.model.fit(np.asarray(X, dtype=np.float32), np.asarray(y).astype(np.int8))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return clip_probability(self.model.predict_proba(np.asarray(X, dtype=np.float32))[:, 1])

    def feature_importance(self) -> np.ndarray | None:
        importance = getattr(self.model, "feature_importances_", None)
        if importance is None:
            return None
        importance = np.asarray(importance, dtype=np.float64)
        total = float(np.sum(importance))
        return importance / total if total > 0 else importance


def create_base_models(cfg: ModelConfig, *, numpy_only: bool = False) -> list[BaseModel]:
    """Instantiate tier-1/2/3 predictors, preferring faster installed backends."""
    models: list[BaseModel] = [
        LogisticModel(l2=cfg.logistic_c, seed=cfg.random_seed)
    ]
    use_sklearn = sklearn_available() and not numpy_only
    if use_sklearn:
        try:
            models.append(SklearnRandomForest(cfg))
        except Exception as exc:
            LOGGER.warning("scikit-learn random forest unavailable (%s); using NumPy", exc)
            models.append(
                NumpyRandomForest(
                    n_estimators=min(64, cfg.rf_estimators),
                    max_depth=cfg.rf_max_depth or 6,
                    min_samples_leaf=cfg.rf_min_samples_leaf,
                    max_features=cfg.rf_max_features,
                    seed=cfg.random_seed,
                )
            )
        try:
            models.append(SklearnBoosting(cfg))
        except Exception as exc:
            LOGGER.warning("Boosting backend unavailable (%s); using NumPy", exc)
            models.append(
                NumpyGradientBoosting(
                    n_estimators=min(90, cfg.boosting_estimators),
                    learning_rate=cfg.boosting_learning_rate,
                    max_depth=min(4, cfg.boosting_max_depth),
                    min_samples_leaf=cfg.rf_min_samples_leaf,
                    min_child_weight=cfg.boosting_min_child_weight,
                    subsample=cfg.boosting_subsample,
                    colsample=cfg.boosting_colsample,
                    reg_lambda=cfg.boosting_reg_lambda,
                    seed=cfg.random_seed,
                )
            )
    else:
        models.append(
            NumpyRandomForest(
                n_estimators=min(64, cfg.rf_estimators),
                max_depth=cfg.rf_max_depth or 6,
                min_samples_leaf=cfg.rf_min_samples_leaf,
                max_features=cfg.rf_max_features,
                seed=cfg.random_seed,
            )
        )
        models.append(
            NumpyGradientBoosting(
                n_estimators=min(90, cfg.boosting_estimators),
                learning_rate=cfg.boosting_learning_rate,
                max_depth=min(4, cfg.boosting_max_depth),
                min_samples_leaf=cfg.rf_min_samples_leaf,
                min_child_weight=cfg.boosting_min_child_weight,
                subsample=cfg.boosting_subsample,
                colsample=cfg.boosting_colsample,
                reg_lambda=cfg.boosting_reg_lambda,
                seed=cfg.random_seed,
            )
        )
    return models


# ---------------------------------------------------------------------------
# Tier 5: blending / stacking
# ---------------------------------------------------------------------------


class BlendEnsemble:
    strategy = "blend"

    def __init__(
        self,
        *,
        l2: float = 0.05,
        iterations: int = 500,
        learning_rate: float = 0.05,
        seed: int = 42,
    ):
        self.l2 = float(l2)
        self.iterations = int(iterations)
        self.learning_rate = float(learning_rate)
        self.seed = int(seed)
        self.weights_: np.ndarray | None = None
        self.model_names_: list[str] = []
        self.loss_history_: list[float] = []

    def fit(self, probabilities: np.ndarray, y: np.ndarray, model_names: Sequence[str]) -> "BlendEnsemble":
        P = clip_probability(probabilities)
        y = np.asarray(y, dtype=np.float64).ravel()
        n_rows, n_models = P.shape
        self.model_names_ = list(model_names)
        if n_models == 1:
            self.weights_ = np.ones(1, dtype=np.float64)
            return self
        Z = np.asarray(logit(P), dtype=np.float64)
        uniform = np.full(n_models, 1.0 / n_models)
        v = np.zeros(n_models, dtype=np.float64)
        first = np.zeros_like(v)
        second = np.zeros_like(v)
        beta1, beta2 = 0.9, 0.999
        best_loss = math.inf
        best_v = v.copy()
        for step in range(1, self.iterations + 1):
            shifted = v - np.max(v)
            weights = np.exp(shifted)
            weights /= np.sum(weights)
            linear = Z @ weights
            probability = sigmoid(linear)
            loss = logloss(y, probability) + self.l2 * float(np.mean((weights - uniform) ** 2))
            if loss < best_loss - 1e-7:
                best_loss = loss
                best_v = v.copy()
            grad_linear = (probability - y) / max(1, n_rows)
            grad_weights = Z.T @ grad_linear + 2.0 * self.l2 * (weights - uniform) / n_models
            grad_v = weights * (grad_weights - float(np.dot(weights, grad_weights)))
            first = beta1 * first + (1.0 - beta1) * grad_v
            second = beta2 * second + (1.0 - beta2) * grad_v**2
            m_hat = first / (1.0 - beta1**step)
            v_hat = second / (1.0 - beta2**step)
            v -= self.learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)
            self.loss_history_.append(loss)
        shifted = best_v - np.max(best_v)
        weights = np.exp(shifted)
        weights /= np.sum(weights)
        self.weights_ = weights
        return self

    def fit_uniform(self, model_names: Sequence[str]) -> "BlendEnsemble":
        """Fallback used when no backtest is available: equal weights."""
        self.model_names_ = list(model_names)
        count = max(1, len(self.model_names_))
        self.weights_ = np.full(count, 1.0 / count, dtype=np.float64)
        return self

    def predict(self, probabilities: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("Ensemble is not fitted")
        P = clip_probability(probabilities)
        Z = np.asarray(logit(P), dtype=np.float64)
        return clip_probability(sigmoid(Z @ self.weights_))

    def describe(self) -> dict[str, object]:
        weights = [] if self.weights_ is None else self.weights_
        return {
            "strategy": self.strategy,
            "weights": {
                name: round(float(weight), 6)
                for name, weight in zip(self.model_names_, weights)
            },
        }


class StackingEnsemble:
    strategy = "stack"

    def __init__(self, *, seed: int = 42):
        self.seed = int(seed)
        self.meta_: LogisticModel | None = None
        self.model_names_: list[str] = []
        self.weights_: np.ndarray | None = None

    def fit(self, probabilities: np.ndarray, y: np.ndarray, model_names: Sequence[str]) -> "StackingEnsemble":
        P = clip_probability(probabilities)
        self.model_names_ = list(model_names)
        self.meta_ = LogisticModel(l2=1.0, learning_rate=0.05, epochs=60, seed=self.seed)
        self.meta_.fit(np.asarray(logit(P), dtype=np.float32), np.asarray(y, dtype=np.float64))
        # Expose pseudo-weights for a comparable report (not used for prediction).
        coef = np.abs(self.meta_.coef_) if self.meta_.coef_ is not None else np.zeros(P.shape[1])
        total = float(np.sum(coef))
        self.weights_ = coef / total if total > 0 else np.full(P.shape[1], 1.0 / P.shape[1])
        return self

    def predict(self, probabilities: np.ndarray) -> np.ndarray:
        if self.meta_ is None:
            raise RuntimeError("Ensemble is not fitted")
        P = clip_probability(probabilities)
        return self.meta_.predict_proba(np.asarray(logit(P), dtype=np.float32))

    def describe(self) -> dict[str, object]:
        weights = [] if self.weights_ is None else self.weights_
        return {
            "strategy": self.strategy,
            "weights": {
                name: round(float(weight), 6)
                for name, weight in zip(self.model_names_, weights)
            },
        }


def create_ensemble(strategy: str, *, seed: int = 42, l2: float = 0.05):
    if str(strategy).lower() == "stack":
        return StackingEnsemble(seed=seed)
    return BlendEnsemble(l2=l2, seed=seed)


def evaluate_probabilities(
    y: np.ndarray, probability: np.ndarray
) -> dict[str, float]:
    return {
        "logloss": float(logloss(y, probability)),
        "brier": float(brier_score(y, probability)),
    }
