import pandas as pd

from dq_agent.config import ColumnConfig, Config, ReportConfig
from dq_agent.rules import run_rules


def _run_single_rule(df: pd.DataFrame, column: str, check: dict) -> dict:
    cfg = Config(columns={column: ColumnConfig(checks=[check])}, report=ReportConfig(sample_rows=5))
    results = run_rules(df, cfg)
    assert len(results) == 1
    return results[0].to_dict()


def test_not_null_rule_pass_and_fail():
    df = pd.DataFrame({"user_id": ["a", None, "b", "c"]})
    passing = _run_single_rule(df, "user_id", {"not_null": {"max_null_rate": 0.5}})
    failing = _run_single_rule(df, "user_id", {"not_null": {"max_null_rate": 0.1}})
    assert passing["status"] == "PASS"
    assert failing["status"] == "FAIL"
    assert failing["failed_count"] == 1


def test_unique_rule_pass_and_fail():
    df_pass = pd.DataFrame({"order_id": ["1", "2", "3"]})
    df_fail = pd.DataFrame({"order_id": ["1", "2", "2", "3"]})
    passing = _run_single_rule(df_pass, "order_id", {"unique": True})
    failing = _run_single_rule(df_fail, "order_id", {"unique": True})
    assert passing["status"] == "PASS"
    assert failing["failed_count"] == 2


def test_range_rule_pass_and_fail():
    df = pd.DataFrame({"amount": [10, 20, -5, 50]})
    passing = _run_single_rule(df.head(2), "amount", {"range": {"min": 0, "max": 100}})
    failing = _run_single_rule(df, "amount", {"range": {"min": 0, "max": 100}})
    assert passing["status"] == "PASS"
    assert failing["status"] == "FAIL"
    assert failing["failed_count"] == 1


def test_allowed_values_rule_pass_and_fail():
    df = pd.DataFrame({"status": ["PAID", "REFUND", "UNKNOWN"]})
    passing = _run_single_rule(df.head(2), "status", {"allowed_values": {"values": ["PAID", "REFUND"]}})
    failing = _run_single_rule(df, "status", {"allowed_values": {"values": ["PAID", "REFUND"]}})
    assert passing["status"] == "PASS"
    assert failing["status"] == "FAIL"
    assert failing["failed_count"] == 1


def test_string_noise_rule_detects_literal_patterns():
    df = pd.DataFrame({"txt": ["ok", "bad*", "also '' bad", None]})
    result = _run_single_rule(
        df,
        "txt",
        {"string_noise": {"contains": ["*", "''"], "max_rate": 0.0}},
    )

    assert result["status"] == "FAIL"
    # only 2 non-null values match the patterns
    assert result["failed_count"] == 2
    assert any(s["value"] == "bad*" for s in result["samples"])


def test_string_noise_counts_each_row_once_and_keeps_original_values():
    df = pd.DataFrame({"txt": [" ok ", "  A|B *  ", "a", "B", "ID-123", None, " ", "x.y"]})
    params = {
        "contains": ["a|b", "*", ".", "", None, "*"],
        "regex": ["^id-[0-9]+$", "^$"],
        "ignore_case": True,
        "max_rate": 3 / 8,
    }
    result = _run_single_rule(df, "txt", {"string_noise": params})

    assert result["status"] == "PASS"
    assert result["failed_count"] == 3
    assert result["failing_ratio"] == 3 / 8
    assert result["samples"] == [
        {"row_index": 1, "value": "  A|B *  "},
        {"row_index": 4, "value": "ID-123"},
        {"row_index": 7, "value": "x.y"},
    ]


def test_sample_limit_does_not_truncate_failure_counts():
    df = pd.DataFrame({"amount": pd.array([1, None, -1, -2, -3], dtype="Int64")}, index=[5, 9, 9, 2, 3])
    cfg = Config(columns={"amount": ColumnConfig(checks=[{"range": {"min": 0}}])})

    cfg.report.sample_rows = 2
    result = run_rules(df, cfg)[0]
    assert result.failed_count == 4
    assert result.samples == [{"row_index": 9, "value": None}, {"row_index": 9, "value": -1}]

    cfg.report.sample_rows = 0
    result = run_rules(df, cfg)[0]
    assert result.failed_count == 4
    assert result.samples == []


def test_samples_preserve_order_across_sparse_failures_and_full_exports():
    df = pd.DataFrame({"status": ["ok"] * 140_000})
    df.loc[[2, 90_000, 139_999], "status"] = "bad"
    expected = [{"row_index": idx, "value": "bad"} for idx in [2, 90_000, 139_999]]
    column = ColumnConfig(checks=[{"allowed_values": {"values": ["ok"]}}])
    cfg = Config(columns={"status": column})

    for limit in (2, len(df), -1):
        cfg.report.sample_rows = limit
        result = run_rules(df, cfg)[0]
        assert result.failed_count == 3
        assert result.samples == expected[:limit]
