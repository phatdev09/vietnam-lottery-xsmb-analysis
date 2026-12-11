"""Deterministic synthetic dataset for demos and tests.

The generated draws are simulated, not real lottery results.  The report says so
explicitly and the pipeline writes demo artefacts to separate paths by default.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from .data_loader import (
    SLOT_WIDTH,
    TOTAL_SLOTS,
    DrawRecord,
    LoadReport,
    LotteryDataset,
)


def make_synthetic_dataset(
    n_draws: int = 600,
    *,
    seed: int = 7,
    start_date: date | None = None,
    signal: float = 0.0,
) -> LotteryDataset:
    """Generate ``n_draws`` daily draws with 27 uniformly random prizes.

    ``signal`` (0..1) optionally biases a few numbers to appear more often, which
    is useful for testing that the learners can recover a known pattern.  Real
    demo runs should keep it at zero.
    """
    if n_draws < 10:
        raise ValueError("n_draws must be at least 10")
    rng = np.random.default_rng(seed)
    start = start_date or (date.today() - timedelta(days=n_draws - 1))
    biased_numbers = np.array([7, 23, 50, 77], dtype=np.int64)
    base_weights = np.ones(100, dtype=np.float64)
    if signal > 0:
        base_weights[biased_numbers] += 4.0 * float(min(max(signal, 0.0), 1.0))
    base_weights /= np.sum(base_weights)

    draws: list[DrawRecord] = []
    for offset in range(n_draws):
        draw_date = start + timedelta(days=offset)
        values: list[str] = []
        for width in SLOT_WIDTH:
            # Every prize has a two-digit ending; bias that ending, then fill
            # the leading digits randomly for prizes wider than two digits.
            ending = int(rng.choice(100, p=base_weights))
            if width > 2:
                prefix = int(rng.integers(0, 10 ** (width - 2)))
                number = prefix * 100 + ending
            else:
                number = ending
            values.append(str(number).zfill(width))
        last2 = np.fromiter((int(value[-2:]) for value in values), dtype=np.int16, count=TOTAL_SLOTS)
        counts = np.bincount(last2.astype(np.int64), minlength=100).astype(np.int16)
        draws.append(DrawRecord(draw_date, tuple(values), counts))

    report = LoadReport(
        source="synthetic-demo",
        rows_read=n_draws,
        rows_valid=n_draws,
        first_draw_date=draws[0].draw_date.isoformat(),
        last_draw_date=draws[-1].draw_date.isoformat(),
        warnings=[
            "DỮ LIỆU MÔ PHỎNG: không phải kết quả xổ số thật. Chỉ dùng để thử nghiệm."
        ],
    )
    counts_matrix = np.stack([draw.counts for draw in draws]).astype(np.int16)
    return LotteryDataset(
        draws=draws,
        counts=counts_matrix,
        report=report,
        source_description="synthetic-demo",
    )
