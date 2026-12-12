"""SQLite persistence for raw draws, analysis runs and predictions.

The schema keeps a normalized history (one row per prize slot) plus a dense
per-number view.  Indices on ``draw_date``, ``num`` and ``last2`` make lookups
by date or by specific two-digit ending cheap, which is exactly what the
feature builder and the audit tooling need.

Only non-zero per-draw number counts are stored in ``draw_numbers``; missing
rows mean a count of zero.  This keeps the database small while preserving all
information (a draw has 27 slots, so at most 27 numbers have a non-zero count).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from .data_loader import (
    N_NUMBERS,
    SLOT_GROUP,
    SLOT_INDEX,
    SLOT_NAMES,
    TOTAL_SLOTS,
    LotteryDataset,
)

SCHEMA_VERSION = "1"

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS draws (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    draw_date TEXT NOT NULL UNIQUE,
    source TEXT,
    ingested_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_draws_date ON draws(draw_date);

CREATE TABLE IF NOT EXISTS draw_slots (
    draw_id INTEGER NOT NULL REFERENCES draws(id) ON DELETE CASCADE,
    slot_index INTEGER NOT NULL,
    slot TEXT NOT NULL,
    prize_group TEXT NOT NULL,
    prize_index INTEGER NOT NULL,
    value TEXT NOT NULL,
    last2 TEXT NOT NULL CHECK (length(last2) = 2),
    PRIMARY KEY (draw_id, slot_index)
);
CREATE INDEX IF NOT EXISTS idx_slots_last2 ON draw_slots(last2);
CREATE INDEX IF NOT EXISTS idx_slots_draw ON draw_slots(draw_id, slot_index);

CREATE TABLE IF NOT EXISTS draw_numbers (
    draw_id INTEGER NOT NULL REFERENCES draws(id) ON DELETE CASCADE,
    draw_date TEXT NOT NULL,
    num TEXT NOT NULL CHECK (length(num) = 2),
    count INTEGER NOT NULL CHECK (count BETWEEN 1 AND 27),
    PRIMARY KEY (draw_id, num)
);
CREATE INDEX IF NOT EXISTS idx_numbers_num_date ON draw_numbers(num, draw_date);
CREATE INDEX IF NOT EXISTS idx_numbers_date ON draw_numbers(draw_date);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    based_on_draw_date TEXT NOT NULL,
    target_draw_date TEXT NOT NULL,
    generated_at TEXT NOT NULL,
    model_version TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_predictions_target ON predictions(target_draw_date, generated_at);

CREATE TABLE IF NOT EXISTS prediction_outcomes (
    target_draw_date TEXT NOT NULL,
    num TEXT NOT NULL,
    rank INTEGER NOT NULL,
    probability REAL NOT NULL,
    hit INTEGER NOT NULL,
    scored_at TEXT NOT NULL,
    PRIMARY KEY (target_draw_date, num)
);
CREATE INDEX IF NOT EXISTS idx_outcomes_date ON prediction_outcomes(target_draw_date);
CREATE TABLE IF NOT EXISTS backtest_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at TEXT NOT NULL,
    name TEXT NOT NULL,
    strategy TEXT NOT NULL,
    calibration TEXT NOT NULL,
    logloss REAL NOT NULL,
    brier REAL NOT NULL,
    baseline_logloss REAL NOT NULL,
    baseline_brier REAL NOT NULL,
    n_rows INTEGER NOT NULL,
    n_draws INTEGER NOT NULL,
    metrics_json TEXT NOT NULL,
    config_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_backtest_runs_at ON backtest_runs(run_at);

CREATE TABLE IF NOT EXISTS backtest_predictions (
    run_id INTEGER NOT NULL REFERENCES backtest_runs(id) ON DELETE CASCADE,
    draw_date TEXT NOT NULL,
    num TEXT NOT NULL,
    probability REAL NOT NULL,
    split TEXT NOT NULL CHECK (split IN ('selection', 'holdout')),
    PRIMARY KEY (run_id, draw_date, num)
);
CREATE INDEX IF NOT EXISTS idx_backtest_predictions_num ON backtest_predictions(num, draw_date);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    """Thin, explicit SQLite wrapper (no ORM, easy to audit)."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(self.path), timeout=60.0)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode = WAL")
        self.connection.execute("PRAGMA synchronous = NORMAL")
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.initialize()

    def initialize(self) -> None:
        self.connection.executescript(SCHEMA_SQL)
        self.connection.execute(
            "INSERT INTO schema_meta(key, value) VALUES('schema_version', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (SCHEMA_VERSION,),
        )
        self.connection.commit()

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is None:
            self.connection.commit()
        else:
            self.connection.rollback()
        self.close()

    def close(self) -> None:
        try:
            self.connection.commit()
        finally:
            self.connection.close()

    # ------------------------------------------------------------------
    # ingestion
    # ------------------------------------------------------------------

    def ingest_dataset(self, dataset: LotteryDataset, source: str = "") -> dict[str, int]:
        """Upsert every draw, slot and non-zero number count."""
        draws = dataset.draws
        if not draws:
            return {"draws": 0, "slots": 0, "numbers": 0}
        first_date = draws[0].draw_date.isoformat()
        last_date = draws[-1].draw_date.isoformat()
        now = utc_now_iso()
        cursor = self.connection.cursor()

        cursor.executemany(
            "INSERT INTO draws(draw_date, source, ingested_at) VALUES(?, ?, ?) "
            "ON CONFLICT(draw_date) DO UPDATE SET source = excluded.source, "
            "ingested_at = excluded.ingested_at",
            [(draw.draw_date.isoformat(), source, now) for draw in draws],
        )

        id_rows = cursor.execute(
            "SELECT id, draw_date FROM draws WHERE draw_date BETWEEN ? AND ?",
            (first_date, last_date),
        ).fetchall()
        id_by_date = {row["draw_date"]: int(row["id"]) for row in id_rows}

        # Replace the derived rows for the ingested range to keep it consistent
        # with the latest raw snapshot.
        cursor.execute(
            "DELETE FROM draw_slots WHERE draw_id IN "
            "(SELECT id FROM draws WHERE draw_date BETWEEN ? AND ?)",
            (first_date, last_date),
        )
        cursor.execute(
            "DELETE FROM draw_numbers WHERE draw_id IN "
            "(SELECT id FROM draws WHERE draw_date BETWEEN ? AND ?)",
            (first_date, last_date),
        )

        slot_rows: list[tuple[Any, ...]] = []
        number_rows: list[tuple[Any, ...]] = []
        for draw in draws:
            draw_id = id_by_date[draw.draw_date.isoformat()]
            for position, value in enumerate(draw.slots):
                slot_rows.append(
                    (
                        draw_id,
                        position,
                        SLOT_NAMES[position],
                        SLOT_GROUP[position],
                        SLOT_INDEX[position],
                        value,
                        value[-2:],
                    )
                )
            for num in range(N_NUMBERS):
                count = int(draw.counts[num])
                if count > 0:
                    number_rows.append((draw_id, draw.draw_date.isoformat(), f"{num:02d}", count))

        cursor.executemany(
            "INSERT INTO draw_slots(draw_id, slot_index, slot, prize_group, prize_index, value, last2) "
            "VALUES(?, ?, ?, ?, ?, ?, ?)",
            slot_rows,
        )
        cursor.executemany(
            "INSERT INTO draw_numbers(draw_id, draw_date, num, count) VALUES(?, ?, ?, ?)",
            number_rows,
        )
        self.connection.commit()
        cursor.execute("PRAGMA wal_checkpoint(PASSIVE)")
        return {
            "draws": len(draws),
            "slots": len(slot_rows),
            "numbers": len(number_rows),
        }

    # ------------------------------------------------------------------
    # read helpers
    # ------------------------------------------------------------------

    def load_counts(self, limit: int | None = None) -> tuple[list[date], Any]:
        """Load a dense (T, 100) int16 count matrix from the database."""
        import numpy as np

        query = "SELECT draw_date FROM draws ORDER BY draw_date"
        rows = self.connection.execute(query).fetchall()
        if limit is not None and limit > 0:
            rows = rows[-limit:]
        if not rows:
            return [], np.zeros((0, N_NUMBERS), dtype=np.int16)
        dates = [date.fromisoformat(row["draw_date"]) for row in rows]
        date_index = {value.isoformat(): i for i, value in enumerate(dates)}
        counts = np.zeros((len(dates), N_NUMBERS), dtype=np.int16)
        numbers = self.connection.execute(
            "SELECT draw_date, num, count FROM draw_numbers ORDER BY draw_date"
        ).fetchall()
        for row in numbers:
            row_index = date_index.get(row["draw_date"])
            if row_index is None:
                continue
            counts[row_index, int(row["num"])] = int(row["count"])
        return dates, counts

    def stats(self) -> dict[str, Any]:
        counts = {
            table: int(self.connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            for table in ("draws", "draw_slots", "draw_numbers", "predictions", "backtest_runs")
        }
        first_last = self.connection.execute(
            "SELECT MIN(draw_date), MAX(draw_date) FROM draws"
        ).fetchone()
        counts["first_draw_date"] = first_last[0]
        counts["last_draw_date"] = first_last[1]
        counts["db_size_bytes"] = self.path.stat().st_size if self.path.exists() else 0
        return counts

    # ------------------------------------------------------------------
    # analysis persistence
    # ------------------------------------------------------------------

    def history(self, limit: int = 60) -> list[dict[str, Any]]:
        """One entry per target draw: the latest top-5 forecast and its hit/miss result.

        Only target dates that have a recorded result are returned, so a forecast is
        never shown as a win or loss before the draw happened.
        """
        rows = self.connection.execute(
            "SELECT target_draw_date, payload_json FROM predictions "
            "WHERE target_draw_date IN (SELECT DISTINCT target_draw_date FROM prediction_outcomes) "
            "ORDER BY target_draw_date DESC, generated_at DESC"
        ).fetchall()
        seen: dict[str, dict[str, Any]] = {}
        for row in rows:
            target = row["target_draw_date"]
            if target in seen:
                continue  # keep only the most recent forecast for each target date
            outcomes = self.connection.execute(
                "SELECT num, rank, probability, hit FROM prediction_outcomes "
                "WHERE target_draw_date = ? ORDER BY rank",
                (target,),
            ).fetchall()
            seen[target] = {
                "target_draw_date": target,
                "picks": [
                    {"num": o["num"], "rank": o["rank"], "probability": o["probability"], "hit": bool(o["hit"])}
                    for o in outcomes
                ],
                "hits": sum(1 for o in outcomes if o["hit"]),
                "actual_numbers": sorted(
                    {
                        str(r["num"])
                        for r in self.connection.execute(
                            "SELECT num FROM draw_numbers WHERE draw_date = ? AND count > 0",
                            (target,),
                        ).fetchall()
                    }
                ),
            }
            if len(seen) >= limit:
                break
        return list(seen.values())

    def score_predictions(self) -> int:
        """Record hit/miss of each stored top-5 once its target draw is known.

        Stores one row per (target_draw_date, num) in ``prediction_outcomes``.
        Idempotent: already-scored target dates are skipped.  Returns rows written.
        """
        hits_by_date: dict[str, set[str]] = {}
        for row in self.connection.execute(
            "SELECT draw_date, num FROM draw_numbers WHERE count > 0"
        ).fetchall():
            hits_by_date.setdefault(row["draw_date"], set()).add(str(row["num"]))
        scored_dates = {
            row["target_draw_date"]
            for row in self.connection.execute(
                "SELECT DISTINCT target_draw_date FROM prediction_outcomes"
            ).fetchall()
        }
        written = 0
        now = utc_now_iso()
        for row in self.connection.execute(
            "SELECT target_draw_date, payload_json FROM predictions ORDER BY generated_at"
        ).fetchall():
            target = row["target_draw_date"]
            if target in scored_dates or target not in hits_by_date:
                continue
            payload = json.loads(row["payload_json"])
            top = payload.get("summary", {}).get("top10", [])
            hits = hits_by_date[target]
            for rank, item in enumerate(top, start=1):
                self.connection.execute(
                    "INSERT OR IGNORE INTO prediction_outcomes(target_draw_date, num, rank, "
                    "probability, hit, scored_at) VALUES(?, ?, ?, ?, ?, ?)",
                    (target, item["num"], rank, float(item["probability"]),
                     int(item["num"] in hits), now),
                )
                written += 1
            scored_dates.add(target)
        self.connection.commit()
        return written

    def save_prediction(self, payload: dict[str, Any], model_version: str) -> int:
        """Store one forecast per target draw: a re-run replaces the earlier one."""
        self.connection.execute(
            "DELETE FROM predictions WHERE target_draw_date = ?",
            (payload.get("target_draw_date", ""),),
        )
        cursor = self.connection.execute(
            "INSERT INTO predictions(based_on_draw_date, target_draw_date, generated_at, "
            "model_version, payload_json) VALUES(?, ?, ?, ?, ?)",
            (
                payload.get("based_on_draw_date", ""),
                payload.get("target_draw_date", ""),
                payload.get("generated_at", utc_now_iso()),
                model_version,
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            ),
        )
        self.connection.commit()
        return int(cursor.lastrowid)

    def save_backtest_run(
        self,
        *,
        name: str,
        strategy: str,
        calibration: str,
        metrics: dict[str, Any],
        config: dict[str, Any],
        probabilities: Iterable[tuple[str, int, float, str]],
    ) -> int:
        ensemble = metrics.get("ensembles", {}).get("calibrated_holdout", {})
        baseline = metrics.get("baseline_holdout", {})
        cursor = self.connection.execute(
            "INSERT INTO backtest_runs(run_at, name, strategy, calibration, logloss, brier, "
            "baseline_logloss, baseline_brier, n_rows, n_draws, metrics_json, config_json) "
            "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                utc_now_iso(),
                name,
                strategy,
                calibration,
                float(ensemble.get("logloss", 0.0)),
                float(ensemble.get("brier", 0.0)),
                float(baseline.get("logloss", 0.0)),
                float(baseline.get("brier", 0.0)),
                int(metrics.get("holdout_rows", 0)),
                int(metrics.get("holdout_draws", 0)),
                json.dumps(metrics, ensure_ascii=False),
                json.dumps(config, ensure_ascii=False),
            ),
        )
        run_id = int(cursor.lastrowid)
        rows = [
            (run_id, draw_date, f"{num:02d}", float(probability), split)
            for draw_date, num, probability, split in probabilities
        ]
        if rows:
            self.connection.executemany(
                "INSERT INTO backtest_predictions(run_id, draw_date, num, probability, split) "
                "VALUES(?, ?, ?, ?, ?)",
                rows,
            )
        self.connection.commit()
        return run_id

    def latest_predictions(self, limit: int = 3) -> list[sqlite3.Row]:
        return self.connection.execute(
            "SELECT * FROM predictions ORDER BY generated_at DESC LIMIT ?", (limit,)
        ).fetchall()
