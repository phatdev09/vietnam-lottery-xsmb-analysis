"""Freshness rules for the XSMB dataset (stdlib only)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from backend_engine.freshness import StaleDataError, validate_data_freshness

TZ = timezone(timedelta(hours=7))


def _now(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=TZ)


def test_yesterday_is_valid_before_cutoff() -> None:
    validate_data_freshness(
        date(2026, 12, 10),
        timezone_name="Asia/Ho_Chi_Minh",
        cutoff_hour=18,
        now=_now(2026, 12, 11, 12),
    )


def test_yesterday_is_stale_after_cutoff() -> None:
    with pytest.raises(StaleDataError, match="trước 18:00"):
        validate_data_freshness(
            date(2026, 12, 10),
            timezone_name="Asia/Ho_Chi_Minh",
            cutoff_hour=18,
            now=_now(2026, 12, 11, 20, 5),
        )


def test_two_days_old_is_stale() -> None:
    with pytest.raises(StaleDataError, match="đã cũ 2 ngày"):
        validate_data_freshness(
            date(2026, 12, 9),
            timezone_name="Asia/Ho_Chi_Minh",
            cutoff_hour=18,
            now=_now(2026, 12, 11, 9),
        )


def test_today_is_valid_even_after_cutoff() -> None:
    validate_data_freshness(
        date(2026, 12, 11),
        timezone_name="Asia/Ho_Chi_Minh",
        cutoff_hour=18,
        now=_now(2026, 12, 11, 21),
    )


def test_future_date_is_rejected() -> None:
    with pytest.raises(StaleDataError, match="tương lai"):
        validate_data_freshness(
            date(2026, 12, 12),
            timezone_name="Asia/Ho_Chi_Minh",
            cutoff_hour=18,
            now=_now(2026, 12, 11, 9),
        )
