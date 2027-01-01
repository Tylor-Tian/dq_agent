import pandas as pd
import pytest

from dq_agent.anomalies.detectors import missing_rate, outlier_mad


def test_missing_rate_detector_fails_on_high_null_rate():
    df = pd.DataFrame({"value": [1, None, 2, None]})
    result = missing_rate("value", df["value"], {"max_rate": 0.3}, sample_rows=10)

    assert result.status == "FAIL"
    assert result.metric["null_count"] == 2
    assert result.metric["null_rate"] == 0.5
    assert result.samples, "Expected samples for missing values"


def test_outlier_mad_detector_flags_outlier():
    df = pd.DataFrame({"value": [10, 11, 9, 10, 100]})
    result = outlier_mad("value", df["value"], {"z": 6.0}, sample_rows=5)

    assert result.status == "FAIL"
    assert result.metric["max_z"] > 6.0
    assert any(sample["value"] == 100 for sample in result.samples)


def test_mad_pairs_scores_with_rows_when_index_labels_repeat():
    series = pd.Series([9, 10, 11, 10, 100, -90], index=["a", "dup", "b", "c", "dup", "dup"])

    result = outlier_mad("amount", series, {"z": 6}, sample_rows=2)

    assert result.status == "FAIL"
    assert result.samples == [
        {"row_index": "dup", "value": 100, "z": pytest.approx(60.705)},
        {"row_index": "dup", "value": -90, "z": pytest.approx(-67.45)},
    ]
