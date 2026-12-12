"""Data ingestion and normalization for XSMB draws.

Supported raw formats
----------------------
* CSV / TSV (the upstream ``data/xsmb.csv`` layout is auto-detected)
* JSON (list of objects, ``{"data": [...]}`` or newline-delimited JSON)
* Parquet (requires the optional ``pyarrow`` package)

The normalizer accepts the upstream column names (``special``, ``prize1``,
``prize2_1`` ... ``prize7_4``), common Vietnamese aliases (``db``, ``g2_1``,
``giai_nhi_1`` ...), and group columns holding a list/space-separated values.

Every two-digit ending is preserved with leading zeros and one draw produces
exactly 27 prize slots.  Duplicate draw dates are removed deterministically
(the last record wins, matching "latest scrape wins" semantics).
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import logging
import math
import os
import re
import tempfile
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import urlparse

import numpy as np

from .config import Settings

LOGGER = logging.getLogger(__name__)

N_NUMBERS = 100


@dataclass(frozen=True)
class PrizeGroup:
    name: str
    count: int
    width: int
    label: str

    @property
    def start_slot(self) -> int:
        total = 0
        for group in PRIZE_GROUPS:
            if group.name == self.name:
                return total
            total += group.count
        raise KeyError(self.name)


PRIZE_GROUPS: tuple[PrizeGroup, ...] = (
    PrizeGroup("special", 1, 5, "Đặc biệt"),
    PrizeGroup("prize1", 1, 5, "Giải nhất"),
    PrizeGroup("prize2", 2, 5, "Giải nhì"),
    PrizeGroup("prize3", 6, 5, "Giải ba"),
    PrizeGroup("prize4", 4, 4, "Giải tư"),
    PrizeGroup("prize5", 6, 4, "Giải năm"),
    PrizeGroup("prize6", 3, 3, "Giải sáu"),
    PrizeGroup("prize7", 4, 2, "Giải bảy"),
)

# Canonical slot order and metadata (27 slots).
SLOT_NAMES: list[str] = []
SLOT_GROUP: list[str] = []
SLOT_INDEX: list[int] = []
SLOT_WIDTH: list[int] = []
SLOT_LABEL: list[str] = []
for _group in PRIZE_GROUPS:
    for _index in range(1, _group.count + 1):
        SLOT_NAMES.append(_group.name if _group.count == 1 else f"{_group.name}_{_index}")
        SLOT_GROUP.append(_group.name)
        SLOT_INDEX.append(_index)
        SLOT_WIDTH.append(_group.width)
        SLOT_LABEL.append(_group.label if _group.count == 1 else f"{_group.label} #{_index}")

TOTAL_SLOTS = len(SLOT_NAMES)
assert TOTAL_SLOTS == 27

GROUP_BY_NAME = {group.name: group for group in PRIZE_GROUPS}
GROUP_START = {group.name: group.start_slot for group in PRIZE_GROUPS}
SLOT_POSITION = {name: position for position, name in enumerate(SLOT_NAMES)}

DATE_ALIASES = {
    "date",
    "draw_date",
    "drawdate",
    "ngay",
    "ngay_quay",
    "ngay_quay_thuong",
    "ngay_xo",
    "ngay_xo_so",
    "ngay_kq",
    "ngay_kqxs",
    "ket_qua_ngay",
    "ky_quay",
    "thoi_gian",
}

SPECIAL_ALIASES = {
    "special",
    "db",
    "gdb",
    "dacbiet",
    "dac_biet",
    "giaidacbiet",
    "giai_dac_biet",
    "giải_đặc_biệt",
    "db_special",
}

ORDINAL_GROUPS = {
    "nhat": 1,
    "nhi": 2,
    "ba": 3,
    "tu": 4,
    "nam": 5,
    "sau": 6,
    "bay": 7,
}

_PRIZE_PREFIXES = ("prize", "giai", "g")
_DIGITS_RE = re.compile(r"^[0-9]+$")
_DATE_PATTERNS = (
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%Y/%m/%d",
    "%d.%m.%Y",
    "%Y%m%d",
    "%d/%m/%y",
    "%d-%m-%y",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
)


class DataSourceError(RuntimeError):
    """Raised when the raw data cannot be obtained or parsed."""


@dataclass
class LoadReport:
    source: str = ""
    rows_read: int = 0
    rows_valid: int = 0
    rows_dropped: int = 0
    duplicates_removed: int = 0
    slots_missing: int = 0
    invalid_values: int = 0
    short_values_filled: int = 0
    detected_columns: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    sample_errors: list[str] = field(default_factory=list)
    first_draw_date: str | None = None
    last_draw_date: str | None = None
    downloaded_from: str | None = None

    def warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)

    def error(self, message: str) -> None:
        if len(self.sample_errors) < 12:
            self.sample_errors.append(message)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "rows_read": self.rows_read,
            "rows_valid": self.rows_valid,
            "rows_dropped": self.rows_dropped,
            "duplicates_removed": self.duplicates_removed,
            "slots_missing": self.slots_missing,
            "invalid_values": self.invalid_values,
            "short_values_filled": self.short_values_filled,
            "detected_columns": self.detected_columns,
            "first_draw_date": self.first_draw_date,
            "last_draw_date": self.last_draw_date,
            "downloaded_from": self.downloaded_from,
            "warnings": self.warnings[:20],
            "sample_errors": self.sample_errors,
        }


@dataclass
class DrawRecord:
    draw_date: date
    slots: tuple[str, ...]  # 27 normalized prize values, canonical order
    counts: np.ndarray  # int16[100]

    @property
    def last2(self) -> list[str]:
        return [value[-2:] for value in self.slots]

    def to_dict(self) -> dict[str, Any]:
        payload = {"draw_date": self.draw_date.isoformat()}
        payload.update({name: value for name, value in zip(SLOT_NAMES, self.slots)})
        return payload


@dataclass
class LotteryDataset:
    draws: list[DrawRecord]
    counts: np.ndarray  # int16 (T, 100)
    report: LoadReport
    source_description: str = ""

    @property
    def dates(self) -> list[date]:
        return [draw.draw_date for draw in self.draws]

    @property
    def n_draws(self) -> int:
        return len(self.draws)

    def trimmed(self, max_draws: int) -> "LotteryDataset":
        if max_draws <= 0 or self.n_draws <= max_draws:
            return self
        draws = self.draws[-max_draws:]
        return LotteryDataset(
            draws=draws,
            counts=self.counts[-max_draws:].copy(),
            report=self.report,
            source_description=self.source_description,
        )

    def counts_frame(self) -> tuple[list[date], np.ndarray]:
        return self.dates, self.counts


# ---------------------------------------------------------------------------
# header / alias resolution
# ---------------------------------------------------------------------------


def ascii_header(value: str) -> str:
    """Normalize a header to lowercase ASCII with single underscores."""
    text = str(value).strip()
    text = text.replace("đ", "d").replace("Đ", "D")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text


def _parse_prize_header(normalized: str) -> tuple[int, int | None] | None:
    """Return (group_number, index or None) for a prize header."""
    for prefix in _PRIZE_PREFIXES:
        if not normalized.startswith(prefix):
            continue
        rest = normalized[len(prefix) :].lstrip("_")
        if not rest:
            continue
        ordinal = rest.split("_")[0]
        if ordinal in ORDINAL_GROUPS:
            suffix = rest[len(ordinal) :].lstrip("_")
            index = int(suffix) if suffix.isdigit() else None
            return ORDINAL_GROUPS[ordinal], index
        match = re.fullmatch(r"([1-7])(?:_?([0-9]{1,2}))?", rest)
        if match:
            return int(match.group(1)), int(match.group(2)) if match.group(2) else None
    if normalized in ORDINAL_GROUPS:
        return ORDINAL_GROUPS[normalized], None
    return None


def classify_header(header: str) -> tuple[str, int | None, int | None]:
    """Classify a raw header.

    Returns ``(kind, group, index)`` where kind is ``date``, ``special`` or
    ``prize``; group is 0 for date/special and 1..7 for prizes; index is the
    1-based prize index or ``None`` for a group/list column.
    """
    normalized = ascii_header(header)
    if normalized in DATE_ALIASES or normalized.startswith("ngay_quay"):
        return "date", None, None
    if normalized in SPECIAL_ALIASES or normalized in {"dacbiet", "giaidacbiet"}:
        return "special", 0, 1
    parsed = _parse_prize_header(normalized)
    if parsed is not None:
        return "prize", parsed[0], parsed[1]
    return "unknown", None, None


@dataclass
class ColumnMapping:
    date_column: str | None
    slot_columns: dict[int, str]  # canonical slot position -> raw column
    list_columns: dict[int, str]  # group number -> raw column holding N values
    unknown_columns: list[str]
    detected: dict[str, str]

    @property
    def missing_slots(self) -> list[int]:
        return [i for i in range(TOTAL_SLOTS) if i not in self.slot_columns]


def resolve_columns(columns: Sequence[str]) -> ColumnMapping:
    date_column: str | None = None
    slots: dict[int, str] = {}
    lists: dict[int, str] = {}
    unknown: list[str] = []
    detected: dict[str, str] = {}

    for raw in columns:
        if raw is None:
            continue
        kind, group, index = classify_header(raw)
        if kind == "date":
            date_column = raw
        elif kind == "special":
            slots[0] = raw
        elif kind == "prize" and group is not None:
            # Group numbers are 1..7 for prize1..prize7; index 0 is "special".
            prize_group = PRIZE_GROUPS[group]
            if index is None:
                if prize_group.count == 1:
                    slots[GROUP_START[prize_group.name]] = raw
                else:
                    lists[group] = raw
            elif 1 <= index <= prize_group.count:
                slots[GROUP_START[prize_group.name] + index - 1] = raw
            else:
                unknown.append(raw)
        else:
            unknown.append(raw)

    # Assign bare group columns to remaining slots when only one is missing.
    for group_no, raw in list(lists.items()):
        prize_group = PRIZE_GROUPS[group_no]
        missing = [
            GROUP_START[prize_group.name] + offset
            for offset in range(prize_group.count)
            if GROUP_START[prize_group.name] + offset not in slots
        ]
        if len(missing) == 1:
            slots[missing[0]] = raw
            del lists[group_no]

    # Positional fallback: no recognizable prize columns at all.
    if not slots:
        usable = [c for c in columns if c is not None]
        date_first = date_column is not None and usable and usable[0] == date_column
        expected = TOTAL_SLOTS + (1 if date_first else 0)
        if len(usable) == expected:
            offset = 1 if date_first else 0
            for position in range(TOTAL_SLOTS):
                slots[position] = usable[position + offset]
            if date_first and usable:
                date_column = usable[0]
        elif len(usable) == TOTAL_SLOTS and date_column is None:
            for position in range(TOTAL_SLOTS):
                slots[position] = usable[position]

    for position, raw in slots.items():
        detected[SLOT_NAMES[position]] = raw
    return ColumnMapping(
        date_column=date_column,
        slot_columns=slots,
        list_columns=lists,
        unknown_columns=unknown,
        detected=detected,
    )


# ---------------------------------------------------------------------------
# raw table readers
# ---------------------------------------------------------------------------


def _to_python(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (datetime, date)):
        return value
    return value


def _format_from_path(path: Path | str) -> str | None:
    lowered = str(path).lower().split("?")[0]
    if lowered.endswith(".parquet") or lowered.endswith(".pq"):
        return "parquet"
    if lowered.endswith(".json") or lowered.endswith(".jsonl") or lowered.endswith(".ndjson"):
        return "json"
    if lowered.endswith(".csv") or lowered.endswith(".tsv") or lowered.endswith(".txt"):
        return "csv"
    if lowered.endswith(".gz"):
        inner = lowered[:-3]
        if inner.endswith(".json"):
            return "json"
        return "csv"
    return None


def _open_text(path: Path) -> Any:
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    return open(path, "r", encoding="utf-8-sig", newline="")


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    with _open_text(path) as handle:
        sample = handle.read(65536)
        handle.seek(0)
        try:
            dialect: csv.Dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(handle, dialect=dialect)
        columns = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]
    if not columns:
        raise DataSourceError(f"CSV file has no header row: {path}")
    return columns, rows


def _read_json(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    with _open_text(path) as handle:
        text = handle.read()
    stripped = text.lstrip()
    if not stripped:
        raise DataSourceError(f"JSON file is empty: {path}")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        # Try newline-delimited JSON.
        rows: list[dict[str, Any]] = []
        for line_no, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                raise DataSourceError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(item, dict):
                raise DataSourceError(f"JSONL row {line_no} is not an object")
            rows.append(item)
        if not rows:
            raise DataSourceError(f"Invalid JSON file: {path}: {exc}") from exc
        return _union_columns(rows), rows

    if isinstance(payload, dict):
        for key in ("data", "records", "draws", "results", "items", "rows"):
            if key in payload and isinstance(payload[key], list):
                payload = payload[key]
                break
        else:
            lists = [value for value in payload.values() if isinstance(value, list)]
            if len(lists) == 1:
                payload = lists[0]

    if not isinstance(payload, list):
        raise DataSourceError("JSON root must be a list of draw objects")

    rows = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise DataSourceError(f"JSON item #{index} is not an object")
        rows.append(item)
    return _union_columns(rows), rows


def _union_columns(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    columns: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                columns.append(key)
    return columns


def _read_parquet(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    try:
        import pyarrow.parquet as parquet  # type: ignore
    except ImportError as exc:
        raise DataSourceError(
            "Parquet input requires pyarrow. Install it with "
            "`pip install pyarrow`, or use the CSV/JSON source instead."
        ) from exc
    table = parquet.read_table(path)
    columns = list(table.column_names)
    rows = [
        {key: _to_python(value) for key, value in row.items()}
        for row in table.to_pylist()
    ]
    return columns, rows


def read_table(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    fmt = _format_from_path(path)
    if fmt == "parquet":
        return _read_parquet(path)
    if fmt == "json":
        return _read_json(path)
    if fmt == "csv":
        return _read_csv(path)
    # Unknown extension: sniff.
    head = path.read_bytes()[:64].lstrip()
    if head.startswith(b"PAR1"):
        return _read_parquet(path)
    if head.startswith((b"{", b"[")):
        return _read_json(path)
    return _read_csv(path)


# ---------------------------------------------------------------------------
# remote download / cache
# ---------------------------------------------------------------------------


def _cache_file(settings: Settings) -> Path:
    suffix = "".join(Path(urlparse(settings.data_url).path).suffixes[-2:])
    if not suffix:
        suffix = ".csv"
    return Path(str(settings.cache_path) + suffix)


def _meta_file(cache_file: Path) -> Path:
    return cache_file.with_name(cache_file.name + ".meta.json")


def _is_fresh(path: Path, max_age_hours: int) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    if max_age_hours <= 0:
        return False
    age = datetime.now(timezone.utc).timestamp() - path.stat().st_mtime
    return age <= max_age_hours * 3600


def _read_meta(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _download(url: str, timeout: int, etag: str | None, token: str | None) -> tuple[bytes | None, str | None]:
    request = urllib.request.Request(url, headers={"User-Agent": "xsmb-engine/1.0"})
    if etag:
        request.add_header("If-None-Match", etag)
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        if response.status == 304:
            return None, etag
        payload = response.read()
        if not payload:
            raise DataSourceError("Downloaded file is empty")
        return payload, response.headers.get("ETag")


def fetch_source(settings: Settings, force: bool = False) -> tuple[Path, str]:
    """Return a local raw file, downloading it if needed.

    Returns ``(path, provenance)``.  A fresh cache is reused; a stale cache is
    used as a fallback if the network is unavailable (with a warning).
    """
    cache_file = _cache_file(settings)
    meta_path = _meta_file(cache_file)
    meta = _read_meta(meta_path)
    fresh = _is_fresh(cache_file, settings.cache_max_age_hours)

    if fresh and not force:
        return cache_file, "cache"

    LOGGER.info("Downloading XSMB data from %s", settings.data_url)
    try:
        try:
            payload, etag = _download(
                settings.data_url,
                settings.data_timeout_seconds,
                None if force else meta.get("etag"),
                settings.data_token,
            )
        except urllib.error.HTTPError as exc:
            if exc.code == 304 and cache_file.exists():
                meta["fetched_at"] = datetime.now(timezone.utc).isoformat()
                meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                os.utime(cache_file, None)
                return cache_file, "cache"
            raise
        if payload is None and cache_file.exists():
            meta["fetched_at"] = datetime.now(timezone.utc).isoformat()
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            os.utime(cache_file, None)
            return cache_file, "cache"
        if payload is None:
            raise DataSourceError("Server returned 304 but no cached file exists")
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=cache_file.parent, prefix=cache_file.name + ".", suffix=".tmp", delete=False
        ) as handle:
            handle.write(payload)
            temp_path = Path(handle.name)
        os.replace(temp_path, cache_file)
        meta_path.write_text(
            json.dumps(
                {
                    "url": settings.data_url,
                    "fetched_at": datetime.now(timezone.utc).isoformat(),
                    "etag": etag,
                    "bytes": len(payload),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        LOGGER.info("Downloaded %.1f KB -> %s", len(payload) / 1024, cache_file)
        return cache_file, "download"
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, DataSourceError) as exc:
        if cache_file.exists() and cache_file.stat().st_size > 0:
            LOGGER.warning("Download failed (%s); using cached file %s", exc, cache_file)
            return cache_file, "stale_cache"
        raise DataSourceError(
            f"Cannot download {settings.data_url}: {exc}. "
            "Set XSMB_DATA_PATH to a local file or XSMB_DATA_URL to a reachable source."
        ) from exc


def _check_local_data_path(path: Path) -> Path:
    if not path.exists():
        raise DataSourceError(f"Data file does not exist: {path}")
    if path.is_dir():
        raise DataSourceError(f"Data path is a directory, expected a file: {path}")
    if path.stat().st_size == 0:
        raise DataSourceError(f"Data file is empty: {path}")
    return path


# ---------------------------------------------------------------------------
# date and prize value normalization
# ---------------------------------------------------------------------------


def parse_draw_date(value: Any) -> date | None:
    """Parse a draw date from common Vietnamese and ISO representations."""
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value.date()
        return _valid_date(parsed)
    if isinstance(value, date):
        return _valid_date(value)
    if isinstance(value, np.datetime64):
        return _valid_date(value.astype("datetime64[D]").item())
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if not math.isfinite(number):
            return None
        # Excel serial date (1900 date system).
        if 20000 <= number <= 80000 and number.is_integer():
            try:
                return _valid_date(date(1899, 12, 30) + timedelta(days=int(number)))
            except OverflowError:
                return None
        text = str(int(number)) if number.is_integer() else str(number)
    else:
        text = str(value).strip()
    if not text:
        return None
    text = text.replace("Z", "+00:00")
    if re.fullmatch(r"\d{10}", text):
        return _valid_date(datetime.fromtimestamp(int(text), tz=timezone.utc).date())
    if re.fullmatch(r"\d{13}", text):
        return _valid_date(datetime.fromtimestamp(int(text) / 1000, tz=timezone.utc).date())

    iso_candidate = text[:10] if len(text) >= 10 else text
    for pattern in _DATE_PATTERNS:
        try:
            return _valid_date(datetime.strptime(text, pattern).date())
        except ValueError:
            continue
    try:
        return _valid_date(datetime.fromisoformat(text).date())
    except ValueError:
        pass

    # Last resort: extract dd/mm/yyyy or yyyy-mm-dd fragments.
    match = re.search(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", text)
    if match:
        try:
            return _valid_date(date(int(match.group(1)), int(match.group(2)), int(match.group(3))))
        except ValueError:
            return None
    match = re.search(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})", text)
    if match:
        year = int(match.group(3))
        if year < 100:
            year += 2000 if year < 70 else 1900
        try:
            return _valid_date(date(year, int(match.group(2)), int(match.group(1))))
        except ValueError:
            return None
    return None


def _valid_date(value: date) -> date | None:
    if 1990 <= value.year <= 2100:
        return value
    return None


def _stringify_value(value: Any) -> str:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return ""
        if value.is_integer():
            return str(int(value))
    if isinstance(value, bool):
        return ""
    return str(value).strip()


def split_multivalue(value: Any) -> list[str]:
    """Split a group cell holding several prizes into individual values."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [_stringify_value(item) for item in value if _stringify_value(item)]
    if isinstance(value, np.ndarray):
        return [_stringify_value(item) for item in value.tolist() if _stringify_value(item)]
    text = _stringify_value(value)
    if not text:
        return []
    if any(separator in text for separator in ("|", ";", "\n")):
        return [part.strip() for part in re.split(r"[|;\n]+", text) if part.strip()]
    # List-ish cells from JSON/parquet are handled above.  Space separated
    # values are only accepted when every token is a plausible prize number.
    tokens = text.split()
    if len(tokens) > 1 and all(token.isdigit() for token in tokens):
        return tokens
    return [text]


def normalize_prize_value(value: Any, width: int) -> tuple[str | None, bool]:
    """Return ``(digits, was_short)`` or ``(None, False)`` when invalid.

    Separators are removed, short numeric values are zero-padded to the exact
    prize width, and over-long values are rejected (never silently truncated).
    """
    if isinstance(value, (list, tuple, np.ndarray)):
        values = split_multivalue(value)
        if not values:
            return None, False
        value = values[0]
    text = _stringify_value(value)
    if not text or text.lower() in {"nan", "none", "null", "n/a", "na", "-"}:
        return None, False
    text = re.sub(r"[\s.,_\-/]", "", text)
    if not text or not text.isascii() or not text.isdigit():
        return None, False
    if len(text) > width:
        trimmed = text.lstrip("0")
        if not trimmed:
            text = "0" * width
        elif len(trimmed) <= width:
            text = trimmed
        else:
            return None, False
    return text.zfill(width), len(text) < width


# ---------------------------------------------------------------------------
# normalization pipeline
# ---------------------------------------------------------------------------


def _record_value(row: Mapping[str, Any], column: str | None) -> Any:
    if column is None:
        return None
    return row.get(column)


def _expand_slot_values(
    row: Mapping[str, Any], mapping: ColumnMapping
) -> tuple[list[Any], list[str]]:
    values: list[Any] = [None] * TOTAL_SLOTS
    problems: list[str] = []
    for position, column in mapping.slot_columns.items():
        values[position] = _record_value(row, column)
    for group_no, column in mapping.list_columns.items():
        group = PRIZE_GROUPS[group_no]
        parts = split_multivalue(_record_value(row, column))
        start = GROUP_START[group.name]
        if len(parts) == group.count:
            for offset, part in enumerate(parts):
                values[start + offset] = part
        elif len(parts) == 1:
            problems.append(f"group {group.name} expected {group.count} values, got 1")
        else:
            problems.append(f"group {group.name} expected {group.count} values, got {len(parts)}")
    return values, problems


def normalize_table(
    columns: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
    *,
    source: str = "raw",
) -> LotteryDataset:
    report = LoadReport(source=source, rows_read=len(rows))
    mapping = resolve_columns(columns)
    report.detected_columns = mapping.detected

    if mapping.date_column is None:
        # Try to find a date in the first column anyway (e.g. unnamed index).
        candidates = [column for column in columns if column is not None]
        for column in candidates[:2]:
            sample = [_record_value(row, column) for row in rows[:5] if _record_value(row, column) is not None]
            if sample and all(parse_draw_date(item) is not None for item in sample):
                mapping.date_column = column
                break
    if mapping.date_column is None:
        raise DataSourceError(
            "Cannot identify the draw date column. Expected one of: "
            + ", ".join(sorted(DATE_ALIASES))
        )
    if mapping.missing_slots:
        missing = ", ".join(SLOT_NAMES[i] for i in mapping.missing_slots)
        if len(mapping.missing_slots) == TOTAL_SLOTS:
            raise DataSourceError(
                "No prize columns were recognized. Expected columns such as "
                "special, prize1, prize2_1 ... prize7_4."
            )
        report.warn(f"Missing prize columns (draws will be dropped): {missing}")
    if mapping.unknown_columns:
        report.warn(f"Ignored unrecognized columns: {', '.join(mapping.unknown_columns[:10])}")

    parsed_records: list[tuple[int, DrawRecord]] = []
    for row_index, row in enumerate(rows):
        raw_date = _record_value(row, mapping.date_column)
        draw_date = parse_draw_date(raw_date)
        if draw_date is None:
            report.rows_dropped += 1
            report.error(f"row {row_index + 2}: invalid date {raw_date!r}")
            continue

        raw_values, problems = _expand_slot_values(row, mapping)
        for problem in problems:
            report.error(f"row {row_index + 2} ({draw_date}): {problem}")

        slots: list[str] = []
        row_invalid = False
        for position in range(TOTAL_SLOTS):
            raw = raw_values[position]
            value, was_short = normalize_prize_value(raw, SLOT_WIDTH[position])
            if value is None:
                row_invalid = True
                report.invalid_values += 1
                report.slots_missing += 1
                report.error(
                    f"row {row_index + 2} ({draw_date}): invalid {SLOT_NAMES[position]}={raw!r}"
                )
                slots.append("")
                continue
            if was_short:
                report.short_values_filled += 1
            slots.append(value)
        if row_invalid:
            report.rows_dropped += 1
            continue

        last2 = np.fromiter((int(value[-2:]) for value in slots), dtype=np.int16, count=TOTAL_SLOTS)
        counts = np.bincount(last2.astype(np.int64), minlength=N_NUMBERS).astype(np.int16)
        parsed_records.append((row_index, DrawRecord(draw_date, tuple(slots), counts)))

    if not parsed_records:
        raise DataSourceError("No valid draws after normalization. Check the raw columns and values.")

    # Deduplicate by draw date, keeping the last occurrence in source order.
    parsed_records.sort(key=lambda item: (item[1].draw_date, item[0]))
    deduped: dict[date, DrawRecord] = {}
    for _, record in parsed_records:
        deduped[record.draw_date] = record
    report.duplicates_removed = len(parsed_records) - len(deduped)

    draws = [deduped[key] for key in sorted(deduped)]
    counts = np.stack([draw.counts for draw in draws], axis=0).astype(np.int16)
    report.rows_valid = len(draws)
    report.first_draw_date = draws[0].draw_date.isoformat()
    report.last_draw_date = draws[-1].draw_date.isoformat()

    if len(draws) < 30:
        report.warn(f"Only {len(draws)} draws available; statistical estimates will be unstable.")
    if report.rows_read and report.rows_dropped > 0.01 * report.rows_read:
        report.warn(
            f"{report.rows_dropped}/{report.rows_read} dòng bị loại (>1%): kiểm tra định dạng nguồn."
        )
    if report.rows_dropped > 0.3 * max(report.rows_read, 1):
        report.warn(
            f"{report.rows_dropped}/{report.rows_read} rows were dropped during normalization."
        )

    LOGGER.info(
        "Normalized %d draws (%s .. %s), %d duplicates removed, %d dropped",
        len(draws),
        report.first_draw_date,
        report.last_draw_date,
        report.duplicates_removed,
        report.rows_dropped,
    )
    return LotteryDataset(
        draws=draws,
        counts=counts,
        report=report,
        source_description=source,
    )


def load_dataset(
    settings: Settings,
    *,
    force_download: bool = False,
    data_path: Path | str | None = None,
) -> LotteryDataset:
    """Load, cache and normalize the configured XSMB dataset."""
    if data_path is not None:
        path = _check_local_data_path(Path(data_path).expanduser())
        provenance = "local"
    elif settings.data_path is not None:
        path = _check_local_data_path(settings.data_path)
        provenance = "local"
    else:
        path, provenance = fetch_source(settings, force=force_download)

    LOGGER.info("Reading raw data from %s (%s)", path, provenance)
    columns, rows = read_table(path)
    display_name = path.name if provenance == "local" else str(path)
    dataset = normalize_table(columns, rows, source=display_name)
    if provenance in {"download", "stale_cache", "cache"}:
        dataset.report.downloaded_from = settings.data_url
        if provenance == "stale_cache":
            dataset.report.warn("Network unavailable: loaded a stale cached raw file.")
        elif provenance == "cache":
            dataset.report.warn("Loaded raw data from the local cache.")
    dataset.source_description = (
        f"local:{path.name}" if provenance == "local" else f"{provenance}:{path}"
    )
    return dataset


def dataset_to_arrow(dataset: LotteryDataset) -> Any:
    """Optional conversion to a pyarrow table (used by desktop tooling/tests)."""
    try:
        import pyarrow as pa  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise DataSourceError("pyarrow is not installed") from exc
    rows = [draw.to_dict() for draw in dataset.draws]
    return pa.Table.from_pylist(rows)
