"""End-to-end pipeline / JSON contract / SQLite persistence test."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from backend_engine import pipeline
from backend_engine.config import TOP_K


def _assert_probability(value: float) -> None:
    assert isinstance(value, (int, float))
    assert 0.0 < float(value) < 1.0


def test_demo_pipeline_writes_complete_json_and_database(tmp_path: Path) -> None:
    output = tmp_path / "predictions_next.json"
    database = tmp_path / "lottery_core.db"
    exit_code = pipeline.main(
        [
            "--quick",
            "--demo",
            "200",
            "--output",
            str(output),
            "--db",
            str(database),
        ]
    )
    assert exit_code == 0
    assert output.exists()
    payload = json.loads(output.read_text(encoding="utf-8"))

    assert payload["schema_version"] == "1.0"
    assert payload["based_on_draw_date"] < payload["target_draw_date"]
    assert payload["baseline"]["probability"] == pytest.approx(1 - 0.99**27, abs=1e-6)

    rows = payload["predictions"]
    assert len(rows) == 100
    assert {row["num"] for row in rows} == {f"{num:02d}" for num in range(100)}
    assert [row["rank"] for row in rows] == list(range(1, 101))
    probabilities = [row["probability"] for row in rows]
    assert probabilities == sorted(probabilities, reverse=True)
    for row in rows:
        _assert_probability(row["probability"])
        assert 0.0 <= row["score"] <= 100.0
        assert isinstance(row["gap"], int)
        assert row["top_shap_feature"] in payload["models"]["feature_names"]
        assert row["explanations"]
        assert row["is_top10"] is (row["rank"] <= 5)
    assert len(payload["summary"]["top10"]) == 5
    assert sum(payload["summary"]["top10"][0]["num"] == row["num"] for row in rows[:TOP_K]) == 1

    metrics = payload["metrics"]
    assert metrics["method"] == "expanding_window_walk_forward"
    assert metrics["holdout_draws"] > 0
    for section in ("calibrated_holdout", "calibrated_selection"):
        values = metrics["ensembles"][section]
        assert values["logloss"] > 0
        assert values["brier"] > 0
    assert metrics["baseline_holdout"]["logloss"] > 0
    assert set(metrics["per_model_holdout"]) == set(payload["models"]["available"])

    assert payload["disclaimer"]["statistical_only"] is True
    assert "ngẫu nhiên" in payload["disclaimer"]["vi"]
    assert payload["data"]["draws_used"] == 200
    assert payload["models"]["sequence_model_backend"] is not None
    assert len(payload["models"]["feature_names"]) == payload["models"]["feature_count"]
    assert payload["warnings"]

    connection = sqlite3.connect(database)
    try:
        draws = connection.execute("SELECT COUNT(*) FROM draws").fetchone()[0]
        slots = connection.execute("SELECT COUNT(*) FROM draw_slots").fetchone()[0]
        numbers = connection.execute("SELECT COUNT(*) FROM draw_numbers").fetchone()[0]
        predictions = connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        backtests = connection.execute("SELECT COUNT(*) FROM backtest_runs").fetchone()[0]
        assert draws == 200
        assert slots == 200 * 27
        assert 0 < numbers <= 200 * 27
        assert predictions == 1
        assert backtests == 1
        total = connection.execute(
            "SELECT COUNT(*), SUM(count) FROM draw_numbers"
        ).fetchone()
        assert total[1] == 200 * 27
    finally:
        connection.close()




def test_rank_order_puts_highest_probability_first() -> None:
    """Rank 1 is the highest probability and ties go to the lower number."""
    import numpy as np

    probabilities = np.linspace(0.1, 0.5, 100)
    probabilities[42] = 0.9
    order = pipeline.rank_order(probabilities)
    assert order[0] == 42
    values = [probabilities[num] for num in order]
    assert values == sorted(values, reverse=True)
    tie = np.full(100, 0.2)
    assert pipeline.rank_order(tie)[:3] == [0, 1, 2]
