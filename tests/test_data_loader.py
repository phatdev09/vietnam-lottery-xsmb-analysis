"""Data ingestion and normalization tests."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pytest

from backend_engine.data_loader import (
    PRIZE_GROUPS,
    SLOT_NAMES,
    TOTAL_SLOTS,
    DataSourceError,
    load_dataset,
    normalize_prize_value,
    normalize_table,
    parse_draw_date,
    resolve_columns,
)
from backend_engine.config import load_settings

UPSTREAM_COLUMNS = [
    "date",
    "special",
    "prize1",
    "prize2_1",
    "prize2_2",
    "prize3_1",
    "prize3_2",
    "prize3_3",
    "prize3_4",
    "prize3_5",
    "prize3_6",
    "prize4_1",
    "prize4_2",
    "prize4_3",
    "prize4_4",
    "prize5_1",
    "prize5_2",
    "prize5_3",
    "prize5_4",
    "prize5_5",
    "prize5_6",
    "prize6_1",
    "prize6_2",
    "prize6_3",
    "prize7_1",
    "prize7_2",
    "prize7_3",
    "prize7_4",
]


def _row(draw_date: str, base: int) -> dict[str, str]:
    """Build one valid upstream-shaped row with deterministic prize values."""
    row = {"date": draw_date}
    widths = {group.name: group.width for group in PRIZE_GROUPS}
    for column in UPSTREAM_COLUMNS[1:]:
        group = column.split("_")[0]
        width = widths[group]
        row[column] = str((base + len(column)) % (10**width)).zfill(width)
    return row


def test_resolve_upstream_columns() -> None:
    mapping = resolve_columns(UPSTREAM_COLUMNS)
    assert mapping.date_column == "date"
    assert not mapping.missing_slots
    assert not mapping.unknown_columns
    assert len(mapping.slot_columns) == TOTAL_SLOTS


def test_vietnamese_headers_are_recognized() -> None:
    mapping = resolve_columns(
        ["Ngày quay", "Giải đặc biệt", "Giải nhất", "Giải bảy 1", "Giải bảy 2"]
    )
    assert mapping.date_column == "Ngày quay"
    assert len(mapping.slot_columns) >= 3


def test_normalize_prize_value_pads_and_rejects() -> None:
    assert normalize_prize_value("04979", 5) == ("04979", False)
    assert normalize_prize_value("4979", 5) == ("04979", True)
    assert normalize_prize_value("12", 2) == ("12", False)
    assert normalize_prize_value(123, 5) == ("00123", True)
    assert normalize_prize_value("", 5) == (None, False)
    assert normalize_prize_value("12a", 5) == (None, False)
    assert normalize_prize_value(None, 2) == (None, False)


def test_parse_draw_date_formats() -> None:
    assert parse_draw_date("2026-12-11") == date(2026, 12, 11)
    assert parse_draw_date("11/12/2026") == date(2026, 12, 11)
    assert parse_draw_date("2026-12-11 18:30:00") == date(2026, 12, 11)
    assert parse_draw_date("not-a-date") is None


def test_normalize_sorts_dedupes_and_counts() -> None:
    rows = [
        _row("2026-01-03", 3),
        _row("2026-01-01", 1),
        _row("2026-01-02", 2),
        _row("2026-01-01", 9),  # duplicate: last one wins
    ]
    dataset = normalize_table(UPSTREAM_COLUMNS, rows, source="test")
    assert dataset.n_draws == 3
    assert dataset.dates == [date(2026, 1, 1), date(2026, 1, 2), date(2026, 1, 3)]
    assert dataset.report.duplicates_removed == 1
    assert dataset.report.rows_dropped == 0
    assert np.all(dataset.counts.sum(axis=1) == TOTAL_SLOTS)
    assert dataset.draws[0].slots[0].startswith("0")
    # The duplicate retained is the second occurrence (base=9).
    assert dataset.draws[0].slots[0] == _row("2026-01-01", 9)["special"]


def test_incomplete_draw_is_dropped() -> None:
    good = _row("2026-01-01", 1)
    bad = _row("2026-01-02", 2)
    bad["prize7_4"] = ""
    rows = [good, bad, _row("2026-01-03", 3)]
    dataset = normalize_table(UPSTREAM_COLUMNS, rows, source="test")
    assert dataset.n_draws == 2
    assert dataset.report.rows_dropped == 1
    assert date(2026, 1, 2) not in dataset.dates
    assert any("invalid prize7_4" in item for item in dataset.report.sample_errors)


def test_bad_date_rows_are_dropped() -> None:
    broken = _row("2026-01-02", 2)
    broken["date"] = "31/02/2026"
    dataset = normalize_table(
        UPSTREAM_COLUMNS, [_row("2026-01-01", 1), broken], source="test"
    )
    assert dataset.n_draws == 1
    assert dataset.report.rows_dropped == 1


def test_no_prize_columns_raises() -> None:
    with pytest.raises(DataSourceError):
        normalize_table(["date"], [{"date": "2026-01-01"}], source="test")


def test_load_dataset_from_csv_and_json(tmp_path: Path) -> None:
    import csv
    import json

    rows = [_row(f"2026-01-0{index + 1}", index + 1) for index in range(5)]
    csv_path = tmp_path / "xsmb.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=UPSTREAM_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    json_path = tmp_path / "xsmb.json"
    json_path.write_text(json.dumps(rows), encoding="utf-8")

    settings = load_settings()
    from_csv = load_dataset(settings, data_path=csv_path)
    from_json = load_dataset(settings, data_path=json_path)
    assert from_csv.dates == from_json.dates
    assert np.array_equal(from_csv.counts, from_json.counts)
    assert from_csv.report.rows_read == 5
