"""Report samples shared by deterministic checks and anomaly detectors."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd


def _normalize_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return value


def _sample_positions(mask: pd.Series, limit: int) -> Iterator[np.ndarray]:
    if limit < 0 or limit >= len(mask):
        # Full exports and Series.head(-n) both need the complete set of matches.
        yield np.flatnonzero(mask.to_numpy(dtype=bool, na_value=False))[:limit]
        return

    # Bound temporary arrays even when almost every row fails.
    block_size = 65536
    for start in range(0, len(mask), block_size):
        block = mask.iloc[start : start + block_size].to_numpy(dtype=bool, na_value=False)
        positions = np.flatnonzero(block)[:limit]
        if not positions.size:
            continue
        yield start + positions
        limit -= len(positions)
        if limit == 0:
            break


def build_samples(
    series: pd.Series,
    mask: Iterable[bool],
    sample_rows: int,
    *,
    z_scores: pd.Series | None = None,
) -> list[dict[str, Any]]:
    """Sample in input order. Index labels need not be unique."""
    if sample_rows == 0:
        return []
    if not isinstance(mask, pd.Series) or not mask.index.equals(series.index):
        mask = pd.Series(mask, index=series.index)
    samples = []
    for positions in _sample_positions(mask, sample_rows):
        scores = iter(z_scores.take(positions)) if z_scores is not None else None
        for label, value in series.take(positions).items():
            sample = {
                "row_index": int(label) if isinstance(label, (int, np.integer)) else str(label),
                "value": _normalize_value(value),
            }
            if scores is not None:
                z = next(scores)
                sample["z"] = None if pd.isna(z) else float(z)
            samples.append(sample)
    return samples
