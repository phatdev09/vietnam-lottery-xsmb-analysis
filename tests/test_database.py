"""SQLite schema, ingestion and round-trip tests."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np

from backend_engine.database import Database
from backend_engine.synthetic import make_synthetic_dataset


def test_ingest_is_idempotent_and_loads_counts(tmp_path: Path) -> None:
    dataset = make_synthetic_dataset(12, seed=9, start_date=date(2025, 1, 1))
    path = tmp_path / "lottery_core.db"
    database = Database(path)
    try:
        stats = database.ingest_dataset(dataset, source="unit-test")
        assert stats["draws"] == 12
        assert stats["slots"] == 12 * 27
        assert stats["numbers"] > 0

        # Re-ingestion must not duplicate rows.
        database.ingest_dataset(dataset, source="unit-test")
        counts = database.stats()
        assert counts["draws"] == 12
        assert counts["draw_slots"] == 12 * 27
        assert counts["first_draw_date"] == "2025-01-01"
        assert counts["last_draw_date"] == "2025-01-12"

        dates, matrix = database.load_counts()
        assert dates == dataset.dates
        assert np.array_equal(matrix, dataset.counts)
        assert np.all(matrix.sum(axis=1) == 27)

        # Indexes required by the README/schema exist.
        indexes = {
            row[0]
            for row in database.connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            ).fetchall()
        }
        assert "idx_draws_date" in indexes
        assert "idx_numbers_num_date" in indexes
        assert "idx_slots_last2" in indexes
    finally:
        database.close()


def test_predictions_are_persisted(tmp_path: Path) -> None:
    database = Database(tmp_path / "predictions.db")
    payload = {
        "based_on_draw_date": "2026-01-01",
        "target_draw_date": "2026-01-02",
        "generated_at": "2026-01-01T19:00:00+07:00",
        "predictions": [{"num": "07", "probability": 0.25}],
    }
    try:
        row_id = database.save_prediction(payload, "xsmb-engine-test")
        assert row_id > 0
        latest = database.latest_predictions(limit=1)
        assert len(latest) == 1
        assert latest[0]["target_draw_date"] == "2026-01-02"
        assert latest[0]["model_version"] == "xsmb-engine-test"
    finally:
        database.close()
