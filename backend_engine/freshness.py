"""Stdlib-only data freshness checks used by the CLI and GitHub Actions.

The engine must not spend minutes training on a stale CSV.  A prediction is
considered usable when the newest draw is either today or yesterday *before*
the daily draw cutoff.  Once the cutoff has passed, yesterday's data would
produce a prediction for a draw that has already happened.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo


class StaleDataError(RuntimeError):
    """Raised when the newest draw is too old for a trustworthy prediction."""


def local_now(timezone_name: str) -> datetime:
    """Return the current time in ``timezone_name`` with a fixed +07 fallback."""
    try:
        zone: Any = ZoneInfo(timezone_name)
    except Exception:
        # Termux/Android images may not ship the IANA tz database.
        fixed_offsets = {
            "Asia/Ho_Chi_Minh": 7,
            "Asia/Saigon": 7,
            "Asia/Bangkok": 7,
        }
        hours = fixed_offsets.get(timezone_name, 0)
        zone = timezone(timedelta(hours=hours), name=timezone_name)
    return datetime.now(zone)


def validate_data_freshness(
    last_draw: date,
    timezone_name: str = "Asia/Ho_Chi_Minh",
    cutoff_hour: int = 18,
    now: datetime | None = None,
) -> None:
    """Validate that ``last_draw`` can still be used for the next prediction.

    Rules (all in the configured local timezone):

    * a future draw date is invalid;
    * more than one day old is stale;
    * exactly one day old is valid only before ``cutoff_hour``;
    * today's draw is always valid.
    """
    current = now or local_now(timezone_name)
    age_days = (current.date() - last_draw).days
    cutoff = max(0, min(23, int(cutoff_hour)))

    if age_days < 0:
        raise StaleDataError(
            f"Kỳ mới nhất {last_draw.isoformat()} nằm trong tương lai so với "
            f"{current.date().isoformat()}."
        )
    if age_days > 1:
        raise StaleDataError(
            f"Kỳ mới nhất {last_draw.isoformat()} đã cũ {age_days} ngày; "
            "hãy chờ nguồn dữ liệu cập nhật thêm."
        )
    if age_days == 1 and current.hour >= cutoff:
        raise StaleDataError(
            f"Kỳ mới nhất {last_draw.isoformat()} chỉ còn dùng được trước "
            f"{cutoff:02d}:00 hôm nay; hiện đã {current.strftime('%H:%M')}."
        )
