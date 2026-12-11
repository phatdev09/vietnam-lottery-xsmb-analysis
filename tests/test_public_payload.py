"""Verifies the JSON contract shared by backend, website and Android app."""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_PAYLOAD = ROOT / "docs" / "predictions_next.json"
ANDROID_ASSET = (
    ROOT / "android_app" / "app" / "src" / "main" / "assets" / "predictions_next.json"
)

REQUIRED_PREDICTION_FIELDS = {
    "num",
    "rank",
    "probability",
    "percent",
    "score",
    "gap",
    "count_last_draw",
    "ewma_20",
    "freq_100",
    "bayes_100",
    "hazard_geo",
    "hazard_weibull",
    "markov_next_hit",
    "hmm_hot",
    "hmm_next_hit",
    "mean_gap",
    "top_shap_feature",
    "top_shap_feature_label",
    "shap_impact",
    "explanations",
    "is_top10",
}


def _load(path: Path) -> dict:
    assert path.is_file(), f"Missing payload: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", [PUBLIC_PAYLOAD, ANDROID_ASSET], ids=["docs", "android-asset"])
def test_payload_matches_the_documented_contract(path: Path) -> None:
    payload = _load(path)

    assert payload["schema_version"] == "1.0"
    assert payload["model_version"].startswith("xsmb-engine-")
    datetime.fromisoformat(payload["generated_at"])
    datetime.fromisoformat(payload["based_on_draw_date"]).date()
    datetime.fromisoformat(payload["target_draw_date"]).date()

    baseline = payload["baseline"]
    assert baseline["formula"] == "1 - (99/100)^27"
    assert baseline["probability"] == pytest.approx(1.0 - (99.0 / 100.0) ** 27, abs=1e-6)

    disclaimer = payload["disclaimer"]
    assert disclaimer["statistical_only"] is True
    assert disclaimer["vi"].strip()
    assert "không" in disclaimer["vi"].lower()

    predictions = payload["predictions"]
    assert len(predictions) == 100
    assert len({row["num"] for row in predictions}) == 100
    assert {row["num"] for row in predictions} == {f"{value:02d}" for value in range(100)}
    assert [row["rank"] for row in predictions] == list(range(1, 101))
    assert sum(1 for row in predictions if row["is_top10"]) == 5

    probabilities = [row["probability"] for row in predictions]
    assert all(isinstance(value, (int, float)) and math.isfinite(value) for value in probabilities)
    assert probabilities == sorted(probabilities, reverse=True)
    assert all(0.0 < value < 1.0 for value in probabilities)

    for row in predictions:
        assert REQUIRED_PREDICTION_FIELDS <= set(row)
        assert len(row["num"]) == 2 and row["num"].isdigit()
        assert row["percent"] == pytest.approx(row["probability"] * 100.0, abs=1e-3)
        assert row["gap"] >= 0
        assert row["explanations"] is not None
        top = row["explanations"][0]
        assert {"feature", "label", "value", "impact", "direction"} <= set(top)
        assert top["direction"] in {"up", "down"}

    top10 = payload["summary"]["top10"]
    assert len(top10) == 5
    assert [item["num"] for item in top10] == [row["num"] for row in predictions[:5]]

    metrics = payload["metrics"]
    assert metrics["method"]
    assert metrics["holdout"]["draws"] > 0
    assert metrics["baseline_holdout"]["logloss"] > 0
    calibrated = metrics["ensembles"]["calibrated_holdout"]
    assert calibrated["logloss"] > 0
    assert calibrated["brier"] > 0
    assert calibrated["ece"] >= 0

    assert payload["data"]["draws_used"] > 0
    assert payload["data"]["source"]
    assert payload["models"]["available"]
    assert payload["models"]["feature_count"] > 0
