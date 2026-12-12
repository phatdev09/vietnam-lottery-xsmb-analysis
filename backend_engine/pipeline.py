"""End-to-end XSMB pipeline.

Usage
-----
    python -m backend_engine.pipeline --quick --demo 600
    python -m backend_engine.pipeline --data /path/to/xsmb.csv
    python -m backend_engine.pipeline --output docs/predictions_next.json

The output is the stable contract consumed by the Android app.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import platform
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from . import __version__
from .backtest import BASELINE_PROBABILITY, BacktestResult, run_backtest
from .calibration import CalibratedEnsemble, IdentityCalibrator
from .config import (
    TOP_K,
    DISCLAIMER_EN,
    DISCLAIMER_VI,
    PACKAGE_DIR,
    Settings,
    load_settings,
)
from .data_loader import LotteryDataset, load_dataset, parse_draw_date
from .database import Database
from .deep import create_sequence_model
from .explain import explain_rows
from .features import FEATURE_LABELS_VI, FEATURE_NAMES, FeatureSet, build_features
from .freshness import StaleDataError, validate_data_freshness
from .models import (
    BaseModel,
    BlendEnsemble,
    clip_probability,
    create_base_models,
    create_ensemble,
)
from .stats import logit
from .synthetic import make_synthetic_dataset

LOGGER = logging.getLogger("xsmb.pipeline")
MODEL_VERSION = f"xsmb-engine-{__version__}"
RANKING_MODE = os.environ.get("XSMB_RANKING", "baseline").lower()  # baseline | ensemble


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


def _local_now(settings: Settings) -> datetime:
    try:
        zone: Any = ZoneInfo(settings.timezone)
    except Exception:
        # Android/Termux images may not ship the IANA tz database.
        fixed_offsets = {
            "Asia/Ho_Chi_Minh": 7,
            "Asia/Saigon": 7,
            "Asia/Bangkok": 7,
        }
        hours = fixed_offsets.get(settings.timezone, 0)
        zone = timezone(timedelta(hours=hours), name=settings.timezone)
    return datetime.now(zone)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False, encoding="utf-8"
    ) as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        temp_path = Path(handle.name)
    os.replace(temp_path, path)


def _publish(payload: dict[str, Any], settings: Settings, output_path: Path) -> Path | None:
    if settings.publish_dir is None:
        return None
    target = settings.publish_dir / "predictions_next.json"
    if target.resolve() == output_path.resolve():
        return target
    _write_json_atomic(target, payload)
    return target


def _upload(path: Path, settings: Settings) -> None:
    if not settings.upload_url:
        return
    try:
        data = path.read_bytes()
        request = urllib.request.Request(
            settings.upload_url,
            data=data,
            method="PUT",
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "User-Agent": "xsmb-engine/1.0",
            },
        )
        if settings.upload_token:
            request.add_header("Authorization", f"Bearer {settings.upload_token}")
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
            LOGGER.info("Uploaded predictions to %s (HTTP %s)", settings.upload_url, response.status)
    except Exception as exc:
        LOGGER.warning("Prediction upload failed (non-fatal): %s", exc)


def _target_date(settings: Settings, based_on: date) -> tuple[date, bool]:
    estimated = True
    if settings.target_date_override:
        parsed = parse_draw_date(settings.target_date_override)
        if parsed is None:
            raise ValueError(f"Invalid XSMB_TARGET_DATE: {settings.target_date_override!r}")
        target = parsed
        estimated = False
    else:
        target = based_on + timedelta(days=1)
    if target <= based_on:
        raise ValueError(
            f"Target draw date {target} must be after the latest data date {based_on}"
        )
    return target, estimated


def _build_ensemble_from_backtest(
    result: BacktestResult,
) -> tuple[Any, Any, list[str]]:
    return result.ensemble, result.calibrator, result.model_names


def _uniform_ensemble(model_names: list[str]) -> tuple[Any, Any]:
    ensemble = BlendEnsemble()
    ensemble.fit_uniform(model_names)
    return ensemble, IdentityCalibrator()


def _fit_final_models(
    feature_set: FeatureSet,
    counts: np.ndarray,
    settings: Settings,
    model_names: list[str],
) -> tuple[list[BaseModel], np.ndarray, dict[str, Any]]:
    """Refit base + sequence models on all labelled history and predict draw T-1."""
    train_mask = feature_set.training_mask()
    train_indices = np.flatnonzero(train_mask)
    if train_indices.size < 100:
        raise RuntimeError("Not enough labelled rows to fit final models")
    X_train = feature_set.X[train_indices]
    y_train = feature_set.y[train_indices].astype(np.float64)
    prior = float(np.clip(np.mean(y_train), 1e-4, 1.0 - 1e-4))
    latest_rows = feature_set.draw_rows(feature_set.n_draws - 1)
    X_latest = feature_set.X[latest_rows]

    models = create_base_models(settings.models)
    fitted_models: list[BaseModel] = []
    probabilities: dict[str, np.ndarray] = {}
    for model in models:
        try:
            model.fit(X_train, y_train)
            fitted_models.append(model)
            probabilities[model.name] = model.predict_proba(X_latest)
        except Exception as exc:
            LOGGER.exception("Final model %s failed", model.name)
            from .models import ConstantModel

            fallback = ConstantModel(prior)
            fallback.name = model.name
            fitted_models.append(fallback)
            probabilities[model.name] = np.full(X_latest.shape[0], prior)

    extra: dict[str, Any] = {"deep_backend": None, "deep_probability": None}
    if "deep_sequence" in model_names:
        try:
            sequence_model = create_sequence_model(
                settings.models, length=feature_set.cfg.sequence_length
            )
            if sequence_model is not None:
                sequence_model.fit(counts, feature_set.n_draws)
                deep_probability = sequence_model.predict_draws(
                    counts, feature_set.n_draws - 1, feature_set.n_draws
                )[0]
                probabilities["deep_sequence"] = np.asarray(deep_probability, dtype=np.float64)
                extra["deep_backend"] = sequence_model.backend
                extra["deep_probability"] = np.asarray(deep_probability, dtype=np.float64)
        except Exception as exc:
            LOGGER.warning("Final deep sequence model failed: %s", exc)
            probabilities["deep_sequence"] = np.full(X_latest.shape[0], prior)

    columns = []
    for name in model_names:
        values = probabilities.get(name)
        if values is None:
            LOGGER.warning("Model %s missing at prediction time; using prior", name)
            values = np.full(X_latest.shape[0], prior)
        columns.append(np.asarray(values, dtype=np.float64))
    matrix = np.column_stack(columns)
    return fitted_models, matrix, {
        **extra,
        "prior": prior,
        "train_rows": int(train_indices.size),
        "medians": np.median(X_train, axis=0),
        "backends": [model.describe() for model in fitted_models],
    }


def _score_from_probability(probability: float) -> float:
    delta = float(logit(probability)) - float(logit(BASELINE_PROBABILITY))
    return round(50.0 + 50.0 * math.tanh(delta), 2)


def rank_order(probabilities: np.ndarray) -> list[int]:
    """Numbers sorted by probability, highest first; ties go to the lower number."""
    return sorted(range(100), key=lambda num: (-float(probabilities[num]), num))


def _prediction_rows(
    probabilities: np.ndarray,
    explanations: list[dict[str, Any]],
    feature_set: FeatureSet,
) -> list[dict[str, Any]]:
    latest = feature_set.n_draws - 1
    base = latest * 100
    order = rank_order(probabilities)
    rows: list[dict[str, Any]] = []
    for rank, num in enumerate(order, start=1):
        explanation = explanations[num]
        p = float(probabilities[num])
        rows.append(
            {
                "num": f"{num:02d}",
                "rank": rank,
                "probability": round(p, 6),
                "percent": round(p * 100.0, 3),
                "score": _score_from_probability(p),
                "gap": int(feature_set.X[base + num, feature_set.index("gap")]),
                "count_last_draw": int(
                    feature_set.X[base + num, feature_set.index("count_t")]
                ),
                "ewma_20": round(float(feature_set.X[base + num, feature_set.index("ewma_20")]), 6),
                "freq_100": round(float(feature_set.X[base + num, feature_set.index("freq_100")]), 6),
                "bayes_100": round(float(feature_set.X[base + num, feature_set.index("bayes_100")]), 6),
                "hazard_geo": round(
                    float(feature_set.X[base + num, feature_set.index("hazard_geo")]), 6
                ),
                "hazard_weibull": round(
                    float(feature_set.X[base + num, feature_set.index("hazard_weibull")]), 6
                ),
                "markov_next_hit": round(
                    float(feature_set.X[base + num, feature_set.index("markov_next_hit")]), 6
                ),
                "hmm_hot": round(float(feature_set.X[base + num, feature_set.index("hmm_hot")]), 6),
                "hmm_next_hit": round(
                    float(feature_set.X[base + num, feature_set.index("hmm_next_hit")]),
                    6,
                ),
                "mean_gap": round(float(feature_set.X[base + num, feature_set.index("mean_gap")]), 3),
                "top_shap_feature": explanation["top_shap_feature"],
                "top_shap_feature_label": explanation["top_shap_feature_label"],
                "shap_impact": explanation["shap_impact"],
                "explanations": explanation["explanations"],
                "is_top10": rank <= TOP_K,
            }
        )
    return rows


def build_payload(
    *,
    dataset: LotteryDataset,
    feature_set: FeatureSet,
    target: date,
    target_estimated: bool,
    probabilities: np.ndarray,
    explanations: list[dict[str, Any]],
    explanation_summary: dict[str, Any],
    backtest: BacktestResult | None,
    models: list[BaseModel],
    model_names: list[str],
    settings: Settings,
    extra: dict[str, Any],
    warnings: list[str],
) -> dict[str, Any]:
    based_on = feature_set.dates[-1]
    rows = _prediction_rows(probabilities, explanations, feature_set)
    top10 = [
        {"num": row["num"], "probability": row["probability"], "percent": row["percent"]}
        for row in rows[:TOP_K]
    ]
    if backtest is not None:
        metrics: dict[str, Any] = backtest.metrics
    else:
        metrics = {
            "method": "not_run",
            "baseline_probability": BASELINE_PROBABILITY,
            "baseline_formula": "1 - (99/100)^27",
            "note": (
                "Backtest was skipped. Ensemble weights are uniform and probabilities are "
                "not calibrated; metrics are unavailable."
            ),
        }
    payload = {
        "schema_version": "1.0",
        "model_version": MODEL_VERSION,
        "generated_at": _local_now(settings).isoformat(timespec="seconds"),
        "based_on_draw_date": based_on.isoformat(),
        "target_draw_date": target.isoformat(),
        "target_date_estimated": target_estimated,
        "baseline": {
            "probability": round(BASELINE_PROBABILITY, 6),
            "percent": round(BASELINE_PROBABILITY * 100.0, 3),
            "formula": "1 - (99/100)^27",
            "prize_slots": 27,
            "description_vi": (
                "Xác suất lý thuyết để một số bất kỳ xuất hiện ít nhất một lần "
                "trong 27 giải, nếu mọi kết quả độc lập và đồng khả năng."
            ),
        },
        "summary": {
            "top10": top10,
            "mean_probability": round(float(np.mean(probabilities)), 6),
            "max_probability": round(float(np.max(probabilities)), 6),
            "min_probability": round(float(np.min(probabilities)), 6),
            "expected_hits": round(float(np.sum(probabilities)), 3),
        },
        "metrics": metrics,
        "data": {
            "draws_used": feature_set.n_draws,
            "first_draw_date": feature_set.dates[0].isoformat(),
            "last_draw_date": based_on.isoformat(),
            "source": dataset.source_description,
            "normalization": dataset.report.to_dict(),
            "hmm": feature_set.hmm_info,
            "weibull_shape": round(float(feature_set.weibull_shape_final), 4),
        },
        "models": {
            "available": model_names,
            "sequence_model_backend": extra.get("deep_backend"),
            "feature_count": len(FEATURE_NAMES),
            "feature_names": list(FEATURE_NAMES),
            "feature_labels_vi": {name: FEATURE_LABELS_VI.get(name, name) for name in FEATURE_NAMES},
            "base_backends": extra.get("backends", [model.describe() for model in models]),
            "ensemble": backtest.ensemble.describe()
            if backtest is not None
            else {"strategy": "uniform", "weights": {name: round(1 / max(1, len(model_names)), 6) for name in model_names}},
            "calibration": backtest.calibrator.describe()
            if backtest is not None
            else {"method": "none"},
        },
        "explanations": explanation_summary,
        "warnings": list(dict.fromkeys(warnings + dataset.report.warnings)),
        "disclaimer": {
            "statistical_only": True,
            "vi": DISCLAIMER_VI,
            "en": DISCLAIMER_EN,
            "reminder_vi": "Chỉ tham khảo thống kê – không có mô hình nào đảm bảo kết quả xổ số.",
        },
        "predictions": rows,
    }
    return payload


def _print_summary(payload: dict[str, Any], output_path: Path) -> None:
    print("")
    print(f"  Kỳ dữ liệu gốc : {payload['based_on_draw_date']}")
    print(f"  Kỳ dự đoán     : {payload['target_draw_date']} (ước tính={payload['target_date_estimated']})")
    top = ", ".join(
        f"{item['num']} ({item['percent']:.1f}%)" for item in payload["summary"]["top10"]
    )
    print(f"  Top 5          : {top}")
    metrics = payload["metrics"]
    if metrics.get("method") != "not_run":
        ensemble_metrics = metrics.get("ensembles", {}).get("calibrated_holdout", {})
        baseline = metrics.get("baseline_holdout", {})
        print(
            f"  Holdout LogLoss: {ensemble_metrics.get('logloss', float('nan')):.5f} "
            f"(baseline {baseline.get('logloss', float('nan')):.5f})"
        )
        print(
            f"  Holdout Brier  : {ensemble_metrics.get('brier', float('nan')):.5f} "
            f"(baseline {baseline.get('brier', float('nan')):.5f})"
        )
        print(
            f"  Top-10 hits    : {ensemble_metrics.get('precision_at_10', float('nan')):.2f} "
            f"/ 10 (random {baseline.get('precision_at_10', float('nan')):.2f})"
        )
    else:
        print("  Backtest       : không chạy")
    print(f"  JSON           : {output_path}")
    print("  Lưu ý          : kết quả xổ số là ngẫu nhiên; xác suất chỉ mang tính tham khảo.")
    print("")


def run_pipeline(args: argparse.Namespace) -> int:
    if args.quick:
        os.environ["XSMB_QUICK"] = "1"
    if args.seed is not None:
        os.environ["XSMB_RANDOM_SEED"] = str(args.seed)
    settings = load_settings()

    overrides: dict[str, Any] = {}
    if args.data:
        overrides["data_path"] = Path(args.data).expanduser()
    if args.url:
        overrides["data_url"] = args.url
    if args.output:
        overrides["output_path"] = Path(args.output).expanduser()
    if args.db:
        overrides["db_path"] = Path(args.db).expanduser()
    if args.publish_dir is not None:
        overrides["publish_dir"] = Path(args.publish_dir).expanduser()
    if args.max_history is not None:
        overrides["max_history_draws"] = int(args.max_history)
    if args.no_upload:
        overrides["upload_url"] = None
    demo_mode = args.demo is not None
    if demo_mode:
        if not args.db:
            overrides["db_path"] = PACKAGE_DIR / "data" / "demo_lottery_core.db"
        if not args.output:
            overrides["output_path"] = PACKAGE_DIR / "artifacts" / "demo_predictions_next.json"
        overrides["publish_dir"] = None
    settings = replace(settings, **overrides)
    settings.ensure_directories()

    warnings: list[str] = []
    started = time.time()

    # ---- data ---------------------------------------------------------
    if demo_mode:
        dataset = make_synthetic_dataset(
            int(args.demo), seed=settings.models.random_seed
        )
        warnings.append("DỮ LIỆU MÔ PHỎNG – không phải kết quả xổ số thật.")
    else:
        dataset = load_dataset(
            settings, force_download=args.force_download, data_path=args.data
        )
    if not demo_mode and args.require_fresh:
        try:
            validate_data_freshness(
                dataset.dates[-1],
                timezone_name=settings.timezone,
                cutoff_hour=settings.draw_cutoff_hour,
            )
        except StaleDataError as exc:
            LOGGER.error("Bỏ qua dự đoán vì dữ liệu chưa đủ mới: %s", exc)
            print(f"  Bỏ qua       : {exc}")
            return 2
    if dataset.n_draws < 80:
        warnings.append(
            f"Chỉ có {dataset.n_draws} kỳ quay; mô hình và backtest có thể không ổn định."
        )

    # ---- SQLite history ------------------------------------------------
    db: Database | None = None
    try:
        db = Database(settings.db_path)
        ingest_started = time.time()
        ingest_stats = db.ingest_dataset(dataset, source=dataset.source_description)
        LOGGER.info(
            "SQLite ingest: %s draws, %s slots, %s number rows in %.1fs -> %s",
            ingest_stats["draws"],
            ingest_stats["slots"],
            ingest_stats["numbers"],
            time.time() - ingest_started,
            settings.db_path,
        )
    except Exception as exc:
        LOGGER.exception("SQLite ingestion failed: %s", exc)
        warnings.append(f"SQLite ingestion failed: {exc}")

    # ---- features ------------------------------------------------------
    historical = dataset.trimmed(settings.max_history_draws)
    based_on = historical.dates[-1]
    target, target_estimated = _target_date(settings, based_on)
    feature_started = time.time()
    feature_set = build_features(
        historical.dates,
        historical.counts,
        settings.features,
        future_date=target,
    )
    LOGGER.info(
        "Features built in %.1fs: %d draws, %d rows, %d features",
        time.time() - feature_started,
        feature_set.n_draws,
        feature_set.n_rows,
        feature_set.n_features,
    )

    # ---- walk-forward backtest ----------------------------------------
    backtest: BacktestResult | None = None
    if not args.no_backtest:
        try:
            backtest_started = time.time()
            backtest = run_backtest(
                feature_set,
                historical.counts,
                settings.models,
                settings.backtest,
                settings.ensemble,
                include_deep=settings.models.deep_backend != "off",
            )
            LOGGER.info("Backtest finished in %.1fs", time.time() - backtest_started)
        except Exception as exc:
            LOGGER.exception("Backtest failed: %s", exc)
            warnings.append(f"Backtest failed: {exc}")

    if backtest is not None:
        ensemble, calibrator, model_names = _build_ensemble_from_backtest(backtest)
    else:
        fallback_names = [model.name for model in create_base_models(settings.models)]
        if settings.models.deep_backend != "off":
            fallback_names.append("deep_sequence")
        model_names = fallback_names
        ensemble, calibrator = _uniform_ensemble(model_names)

    # ---- final fit + prediction ---------------------------------------
    models, latest_matrix, extra = _fit_final_models(
        feature_set, historical.counts, settings, model_names
    )
    calibrated = CalibratedEnsemble(ensemble, calibrator, {})
    probabilities = calibrated.predict(latest_matrix)
    probabilities = clip_probability(np.asarray(probabilities, dtype=np.float64))
    if RANKING_MODE == "baseline":
        # Mô hình chính: tần suất 100 kỳ gần nhất (đã đo không kém ensemble).
        # Ensemble vẫn được huấn luyện và báo cáo trong backtest để đối chứng.
        freq = np.asarray(
            feature_set.X[feature_set.draw_rows(feature_set.n_draws - 1), feature_set.index("freq_100")],
            dtype=np.float64,
        )
        probabilities = clip_probability(freq)

    explanations, explanation_summary = explain_rows(
        models,
        ensemble,
        calibrator,
        feature_set.X[feature_set.draw_rows(feature_set.n_draws - 1)],
        feature_set.features,
        extra["medians"],
        model_names=model_names,
        extra_probabilities=(
            {"deep_sequence": extra["deep_probability"]}
            if extra.get("deep_probability") is not None
            else None
        ),
        top_k=3,
    )

    payload = build_payload(
        dataset=historical,
        feature_set=feature_set,
        target=target,
        target_estimated=target_estimated,
        probabilities=probabilities,
        explanations=explanations,
        explanation_summary=explanation_summary,
        backtest=backtest,
        models=models,
        model_names=model_names,
        settings=settings,
        extra=extra,
        warnings=warnings,
    )

    output_path = settings.output_path
    _write_json_atomic(output_path, payload)
    published = _publish(payload, settings, output_path)
    if published is not None:
        LOGGER.info("Published copy -> %s", published)
    if not args.no_upload:
        _upload(output_path, settings)

    # ---- persistence of outputs ---------------------------------------
    if db is not None:
        try:
            db.save_prediction(payload, MODEL_VERSION)
            scored = db.score_predictions()
            history = db.history()
            history_path = settings.output_path.parent / "history.json"
            _write_json_atomic(history_path, {"schema_version": "1.0", "entries": history})
            if settings.publish_dir is not None:
                _write_json_atomic(settings.publish_dir / "history.json", {"schema_version": "1.0", "entries": history})
            LOGGER.info("Scored %d prediction rows against actual draws", scored)
            if backtest is not None:
                run_id = db.save_backtest_run(
                    name=MODEL_VERSION,
                    strategy=backtest.ensemble.strategy,
                    calibration=backtest.calibrator.describe().get("method", "none"),
                    metrics=backtest.metrics,
                    config=settings.as_public_dict(),
                    probabilities=backtest.save_rows(),
                )
                LOGGER.info("Saved backtest run #%d", run_id)
        except Exception as exc:
            LOGGER.warning("Saving pipeline results to SQLite failed: %s", exc)
        finally:
            db.close()

    _print_summary(payload, output_path)
    LOGGER.info("Pipeline finished in %.1fs", time.time() - started)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="XSMB statistical engine: train, backtest, and write predictions_next.json"
    )
    parser.add_argument("--data", help="local raw CSV/JSON/Parquet file")
    parser.add_argument("--url", help="raw data URL (overrides config)")
    parser.add_argument("--output", help="output JSON path")
    parser.add_argument("--db", help="SQLite database path")
    parser.add_argument("--publish-dir", help="extra directory that receives predictions_next.json")
    parser.add_argument("--demo", nargs="?", const=600, type=int, metavar="DRAWS",
                        help="run on deterministic synthetic data (clearly marked as demo)")
    parser.add_argument("--no-backtest", action="store_true", help="skip walk-forward evaluation")
    parser.add_argument("--quick", action="store_true", help="small/fast model settings")
    parser.add_argument("--force-download", action="store_true", help="ignore the raw-data cache")
    parser.add_argument("--max-history", type=int, help="maximum number of draws used")
    parser.add_argument(
        "--require-fresh",
        action="store_true",
        help="exit with code 2 when the newest draw is too old (CI safety)",
    )
    parser.add_argument("--no-upload", action="store_true", help="do not PUT to XSMB_UPLOAD_URL")
    parser.add_argument("--seed", type=int, help="random seed")
    parser.add_argument("--log-level", default="INFO", help="DEBUG, INFO, WARNING, ERROR")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.log_level)
    return run_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
