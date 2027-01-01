"""Rule checks."""

from __future__ import annotations

import re
from typing import Any, Dict

import pandas as pd

from dq_agent.rules.base import RuleResult, build_samples, register_check


def _rule_result(
    name: str,
    column: str,
    series: pd.Series,
    fail_mask: pd.Series,
    sample_rows: int,
    threshold: float = 0.0,
) -> RuleResult:
    total_count = len(series)
    failed_count = int(fail_mask.sum())
    failing_ratio = failed_count / total_count if total_count else 0.0
    return RuleResult(
        rule_id=f"{name}:{column}",
        column=column,
        status="PASS" if failing_ratio <= threshold else "FAIL",
        failing_ratio=failing_ratio,
        failed_count=failed_count,
        total_count=total_count,
        samples=build_samples(series, fail_mask, sample_rows) if failed_count else [],
    )


@register_check("not_null")
def check_not_null(
    column: str,
    series: pd.Series,
    params: Dict[str, Any],
    sample_rows: int,
) -> RuleResult:
    max_null_rate = float(params.get("max_null_rate", 0.0))
    return _rule_result("not_null", column, series, series.isna(), sample_rows, max_null_rate)


@register_check("unique")
def check_unique(
    column: str,
    series: pd.Series,
    params: Dict[str, Any],
    sample_rows: int,
) -> RuleResult:
    dup_mask = series.notna() & series.duplicated(keep=False)
    return _rule_result("unique", column, series, dup_mask, sample_rows)


@register_check("range")
def check_range(
    column: str,
    series: pd.Series,
    params: Dict[str, Any],
    sample_rows: int,
) -> RuleResult:
    values = pd.to_numeric(series, errors="coerce")
    fail_mask = values.isna()
    if "min" in params and params["min"] is not None:
        fail_mask |= values < float(params["min"])
    if "max" in params and params["max"] is not None:
        fail_mask |= values > float(params["max"])
    return _rule_result("range", column, series, fail_mask, sample_rows)


@register_check("allowed_values")
def check_allowed_values(
    column: str,
    series: pd.Series,
    params: Dict[str, Any],
    sample_rows: int,
) -> RuleResult:
    allowed = set(params.get("values", []))
    return _rule_result("allowed_values", column, series, ~series.isin(allowed), sample_rows)


@register_check("string_noise")
def check_string_noise(
    column: str,
    series: pd.Series,
    params: Dict[str, Any],
    sample_rows: int,
) -> RuleResult:
    """Detect "string noise" by simple substring / regex pattern matching.

    This is intentionally lightweight and configurable.

    Params:
      - contains: list[str]      # literal substrings (NOT regex)
      - regex: list[str]         # regex patterns
      - ignore_case: bool        # default False
      - strip: bool              # default True
      - treat_empty_as_null: bool  # default True
      - max_rate: float          # tolerated noisy rate, default 0.0
    """

    contains = params.get("contains") or []
    regex = params.get("regex") or []
    ignore_case = bool(params.get("ignore_case", False))
    strip = bool(params.get("strip", True))
    treat_empty_as_null = bool(params.get("treat_empty_as_null", True))
    max_rate = float(params.get("max_rate", 0.0))

    # No patterns configured => always PASS (opt-in check).
    if not contains and not regex:
        return RuleResult(
            rule_id=f"string_noise:{column}",
            column=column,
            status="PASS",
            failing_ratio=0.0,
            failed_count=0,
            total_count=len(series),
            samples=[],
        )

    # Normalize into pandas' string dtype; keep nulls as <NA>
    s = series.astype("string")
    if strip:
        s = s.str.strip()
    if regex and treat_empty_as_null:
        s = s.replace("", pd.NA)

    # Only literals can safely share one scan. Regexes may have their own flags or groups.
    literals = dict.fromkeys(str(sub) for sub in contains if sub is not None)
    pattern = "|".join(re.escape(sub) for sub in literals if sub)
    if pattern:
        mask = s.str.contains(pattern, case=not ignore_case, na=False)
    else:
        mask = pd.Series(False, index=s.index)

    flags = re.IGNORECASE if ignore_case else 0
    for pat in regex:
        if pat is None:
            continue
        pat = str(pat)
        if pat == "":
            continue
        mask |= s.str.contains(pat, flags=flags, na=False)

    return _rule_result("string_noise", column, series, mask, sample_rows, max_rate)
