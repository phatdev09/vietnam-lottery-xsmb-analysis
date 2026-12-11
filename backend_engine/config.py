"""Central configuration for the XSMB prediction engine.

Every externally controlled value lives here (or in the environment).  Edit the
``DEFAULT_*`` constants below if you fork this project, and keep
``android_app/gradle.properties`` in sync with ``PUBLIC_PREDICTIONS_URL``.

Environment overrides
---------------------
XSMB_DATA_URL              raw source file (parquet / csv / json)
XSMB_DATA_PATH             use a local raw file instead of downloading
XSMB_CACHE_PATH            downloaded raw file cache
XSMB_DB_PATH               SQLite database path
XSMB_OUTPUT_PATH           generated predictions_next.json
XSMB_PUBLISH_DIR           extra directory that receives a copy (e.g. docs/)
XSMB_MAX_HISTORY_DRAWS     0 = keep all draws, default 6000
XSMB_TARGET_DATE           override the estimated target date (YYYY-MM-DD)
XSMB_DRAW_CUTOFF_HOUR      local hour after which yesterday's data is stale (default 18)
XSMB_QUICK                 1 = small/fast model settings (for local testing)
XSMB_DEEP_BACKEND          auto | torch | numpy | off
XSMB_BOOSTING_BACKEND      auto | xgboost | lightgbm | sklearn
XSMB_RANDOM_SEED           integer seed
XSMB_UPLOAD_URL            optional static-host upload endpoint
XSMB_UPLOAD_TOKEN          bearer token for the upload endpoint (never logged)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent

# ---------------------------------------------------------------------------
# Edit these two constants after forking the data repository / creating Pages.
# ---------------------------------------------------------------------------
DEFAULT_DATA_URL = (
    "https://raw.githubusercontent.com/khiemdoan/"
    "vietnam-lottery-xsmb-analysis/main/data/xsmb.csv"
)
# The Android app reads the same JSON from its own gradle.properties.
PUBLIC_PREDICTIONS_URL = (
    "https://raw.githubusercontent.com/phatdev09/vietnam-lottery-xsmb-analysis/main/docs/predictions_next.json"
)

DISCLAIMER_VI = (
    "Kết quả xổ số là các sự kiện ngẫu nhiên độc lập. Các xác suất trong ứng dụng "
    "chỉ mang tính tham chiếu thống kê từ dữ liệu lịch sử, không đảm bảo trúng thưởng "
    "và không phải lời khuyên đầu tư. Hãy chơi có trách nhiệm."
)
DISCLAIMER_EN = (
    "Lottery draws are independent random events. Probabilities shown here are "
    "statistical references derived from historical data. They do not guarantee any "
    "outcome and are not financial advice. Play responsibly."
)

NUMBER_LABELS = {
    "hit_t": "Trúng kỳ hiện tại",
    "count_t": "Số lần xuất hiện trong kỳ",
    "gap": "Độ gan (số kỳ chưa về)",
    "freq_w": "Tần suất trượt",
    "ewma": "Tần suất EWMA",
    "bayes": "Xác suất Bayes",
    "hazard_geo": "Hazard hình học",
    "hazard_weibull": "Hazard Weibull",
    "markov": "Chuỗi Markov",
    "hmm": "Trạng thái ẩn HMM",
    "calendar": "Yếu tố lịch",
    "digit": "Đặc trưng chữ số",
    "unit_freq": "Tần suất nhóm đuôi",
    "tens_freq": "Tần suất nhóm đầu",
    "num": "Giá trị số",
    "trend": "Xu hướng thời gian",
    "neighbor": "Tương quan lân cận",
}

DEFAULT_SEQUENCE_LENGTH = 50


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name)
    if raw is None:
        return default
    return raw.lower() in {"1", "true", "yes", "y", "on"}


def _env_path(name: str, default: Path) -> Path:
    raw = _env(name)
    return Path(raw).expanduser() if raw else default


@dataclass(frozen=True)
class FeatureConfig:
    """Parameters of the causal feature builder (tier 1 + tier 2 inputs)."""

    # Rolling windows (in draws) for frequency/EWMA features.
    windows: tuple[int, ...] = (5, 10, 20, 50, 100)
    ewma_windows: tuple[int, ...] = (5, 20, 100)
    # Dirichlet prior strength (pseudo-draws) for the Bayes feature.
    bayes_prior_strength: float = 20.0
    # Gap buckets used by the Markov feature; last value means "n or more".
    gap_buckets: tuple[int, ...] = (0, 1, 2, 3)
    markov_smoothing: float = 2.0
    # Weibull shape is re-estimated only from the past, on a fixed schedule.
    weibull_refit_every: int = 100
    weibull_min_gaps: int = 50
    # 2-state HMM (cold/hot regime), refit causally on a fixed schedule.
    hmm_refit_every: int = 500
    hmm_train_window: int = 1200
    hmm_iterations: int = 18
    hmm_smoothing: float = 1.0
    # Sequence length used by the deep-sequence tier.
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH
    # Rows with fewer observed draws than this are not used for training.
    min_history_draws: int = 60


@dataclass(frozen=True)
class ModelConfig:
    random_seed: int = 42
    n_jobs: int = -1

    logistic_c: float = 0.3
    logistic_max_iter: int = 400

    rf_estimators: int = 160
    rf_max_depth: int | None = 8
    rf_min_samples_leaf: int = 80
    rf_max_features: str | float = "sqrt"

    boosting_backend: str = "auto"  # auto | xgboost | lightgbm | sklearn
    boosting_estimators: int = 180
    boosting_learning_rate: float = 0.05
    boosting_max_depth: int = 5
    boosting_min_child_weight: float = 5.0
    boosting_subsample: float = 0.8
    boosting_colsample: float = 0.8
    boosting_reg_lambda: float = 1.0

    deep_backend: str = "auto"  # auto | torch | numpy | off
    deep_sequence_length: int = DEFAULT_SEQUENCE_LENGTH
    deep_epochs: int = 6
    deep_batch_size: int = 64
    deep_hidden: int = 32
    deep_layers: int = 1
    deep_learning_rate: float = 1e-3
    deep_weight_decay: float = 1e-4
    deep_val_fraction: float = 0.15
    deep_max_train_samples: int = 4000
    deep_torch_threads: int = 2
    deep_transformer_heads: int = 4


@dataclass(frozen=True)
class EnsembleConfig:
    strategy: str = "blend"  # blend | stack
    weight_l2: float = 0.05
    calibration: str = "auto"  # auto | platt | isotonic | none
    calibration_fraction: float = 0.35
    max_calibration_samples: int = 60000
    min_calibration_samples: int = 3000
    include_prior_weights: bool = True


@dataclass(frozen=True)
class BacktestConfig:
    min_train_draws: int = 1000
    eval_draws: int = 500
    retrain_every: int = 50
    min_eval_draws: int = 120
    # Fraction of the walk-forward output used to fit ensemble + calibration;
    # the remainder is the untouched holdout used for the reported metrics.
    selection_fraction: float = 0.6
    quick_mode: bool = False


@dataclass(frozen=True)
class Settings:
    data_url: str = DEFAULT_DATA_URL
    data_path: Path | None = None
    cache_path: Path = PACKAGE_DIR / "data" / "cache" / "xsmb_source"
    db_path: Path = PACKAGE_DIR / "data" / "lottery_core.db"
    output_path: Path = PACKAGE_DIR / "artifacts" / "predictions_next.json"
    publish_dir: Path | None = PROJECT_ROOT / "docs"
    max_history_draws: int = 6000
    target_date_override: str | None = None
    timezone: str = "Asia/Ho_Chi_Minh"
    draw_cutoff_hour: int = 18
    upload_url: str | None = None
    upload_token: str | None = field(default=None, repr=False)
    data_token: str | None = field(default=None, repr=False)
    data_timeout_seconds: int = 60
    cache_max_age_hours: int = 12
    features: FeatureConfig = field(default_factory=FeatureConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)

    def ensure_directories(self) -> None:
        for path in (self.cache_path, self.db_path, self.output_path):
            path.parent.mkdir(parents=True, exist_ok=True)
        if self.publish_dir is not None:
            self.publish_dir.mkdir(parents=True, exist_ok=True)

    def as_public_dict(self) -> dict[str, Any]:
        """Configuration snapshot safe to embed in JSON (no secrets)."""
        return {
            "data_url": self.data_url,
            "max_history_draws": self.max_history_draws,
            "timezone": self.timezone,
            "draw_cutoff_hour": self.draw_cutoff_hour,
            "features": _dataclass_to_dict(self.features),
            "models": _dataclass_to_dict(self.models),
            "ensemble": _dataclass_to_dict(self.ensemble),
            "backtest": _dataclass_to_dict(self.backtest),
        }


def _dataclass_to_dict(value: Any) -> Any:
    if is_dataclass(value):
        return {f.name: _dataclass_to_dict(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, tuple):
        return list(value)
    return value


def load_settings() -> Settings:
    """Build settings from environment variables (or defaults)."""
    quick = _env_bool("XSMB_QUICK", False)

    features = FeatureConfig(
        sequence_length=_env_int("XSMB_SEQ_LEN", DEFAULT_SEQUENCE_LENGTH),
    )
    models = ModelConfig(
        random_seed=_env_int("XSMB_RANDOM_SEED", 42),
        boosting_backend=(_env("XSMB_BOOSTING_BACKEND", "auto") or "auto").lower(),
        deep_backend=(_env("XSMB_DEEP_BACKEND", "auto") or "auto").lower(),
    )
    if quick:
        models = ModelConfig(
            random_seed=models.random_seed,
            n_jobs=2,
            rf_estimators=40,
            rf_max_depth=6,
            rf_min_samples_leaf=100,
            boosting_estimators=50,
            deep_epochs=2,
            deep_max_train_samples=800,
            deep_sequence_length=20,
            boosting_backend=models.boosting_backend,
            deep_backend=models.deep_backend,
        )
        features = FeatureConfig(
            sequence_length=20,
            hmm_iterations=8,
            hmm_refit_every=250,
        )

    backtest = BacktestConfig(
        min_train_draws=_env_int("XSMB_MIN_TRAIN_DRAWS", 1000 if not quick else 300),
        eval_draws=_env_int("XSMB_EVAL_DRAWS", 500 if not quick else 120),
        retrain_every=_env_int("XSMB_RETRAIN_EVERY", 50 if not quick else 40),
        min_eval_draws=_env_int("XSMB_MIN_EVAL_DRAWS", 120 if not quick else 60),
        selection_fraction=_env_float("XSMB_SELECTION_FRACTION", 0.6),
        quick_mode=quick,
    )

    default_cache = PACKAGE_DIR / "data" / "cache" / "xsmb_source"
    cache_path = _env_path("XSMB_CACHE_PATH", default_cache)
    data_path_raw = _env("XSMB_DATA_PATH")
    publish_raw = _env("XSMB_PUBLISH_DIR")

    return Settings(
        data_url=_env("XSMB_DATA_URL", DEFAULT_DATA_URL) or DEFAULT_DATA_URL,
        data_path=Path(data_path_raw).expanduser() if data_path_raw else None,
        cache_path=cache_path,
        db_path=_env_path("XSMB_DB_PATH", PACKAGE_DIR / "data" / "lottery_core.db"),
        output_path=_env_path(
            "XSMB_OUTPUT_PATH", PACKAGE_DIR / "artifacts" / "predictions_next.json"
        ),
        publish_dir=Path(publish_raw).expanduser() if publish_raw else None,
        max_history_draws=_env_int("XSMB_MAX_HISTORY_DRAWS", 6000),
        target_date_override=_env("XSMB_TARGET_DATE"),
        timezone=_env("XSMB_TIMEZONE", "Asia/Ho_Chi_Minh") or "Asia/Ho_Chi_Minh",
        draw_cutoff_hour=_env_int("XSMB_DRAW_CUTOFF_HOUR", 18),
        upload_url=_env("XSMB_UPLOAD_URL"),
        upload_token=_env("XSMB_UPLOAD_TOKEN"),
        data_token=_env("XSMB_DATA_TOKEN"),
        cache_max_age_hours=_env_int("XSMB_CACHE_MAX_AGE_HOURS", 12),
        features=features,
        models=models,
        ensemble=EnsembleConfig(
            strategy=(_env("XSMB_ENSEMBLE_STRATEGY", "blend") or "blend").lower(),
            calibration=(_env("XSMB_CALIBRATION", "auto") or "auto").lower(),
        ),
        backtest=backtest,
    )


# Number of prize slots in a XSMB draw.  Each slot yields one two-digit ending.
TOTAL_PRIZE_SLOTS = 27

# Số nổi bật hiển thị ở "Top gợi ý tham khảo" (engine, app, docs dùng cùng giá trị).
TOP_K = 5
BASELINE_HIT_PROBABILITY = 1.0 - (99.0 / 100.0) ** TOTAL_PRIZE_SLOTS
