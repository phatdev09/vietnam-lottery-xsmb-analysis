import json
from pathlib import Path

from backend_engine.database import Database


def test_score_predictions_records_hit_and_miss(tmp_path: Path) -> None:
    db = Database(tmp_path / "t.db")
    db.initialize()
    db.connection.execute(
        "INSERT INTO draws(draw_date, source, ingested_at) VALUES('2026-01-01', 't', '2026-01-02T00:00:00Z')"
    )
    draw_id = db.connection.execute(
        "SELECT id FROM draws WHERE draw_date = '2026-01-01'"
    ).fetchone()["id"]
    db.connection.execute(
        "INSERT INTO draw_numbers(draw_id, draw_date, num, count) VALUES(?, '2026-01-01', '07', 2)",
        (draw_id,),
    )
    db.connection.commit()
    payload = {
        "based_on_draw_date": "2025-12-31",
        "target_draw_date": "2026-01-01",
        "generated_at": "2025-12-31T19:00:00+07:00",
        "summary": {"top10": [
            {"num": "07", "probability": 0.25, "percent": 25.0},
            {"num": "08", "probability": 0.24, "percent": 24.0},
        ]},
    }
    db.save_prediction(payload, "test")
    assert db.score_predictions() == 2
    rows = db.connection.execute(
        "SELECT num, hit FROM prediction_outcomes ORDER BY rank"
    ).fetchall()
    assert [(r["num"], r["hit"]) for r in rows] == [("07", 1), ("08", 0)]
    assert db.score_predictions() == 0  # idempotent
    db.close()
