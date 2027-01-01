"""Offline CLI benchmark. Run from the checkout with python -m scripts.bench_string_noise."""

import argparse
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import pandas as pd

from dq_agent.cli import main
from dq_agent.run_record import canonicalize_report


VALUES = ["good_id", "ok", "ok", "alpha_beta", None, "name*", "''", "test", "[x]", "BAD"]
LITERALS = ["*", "''", "BAD", "...", "?", "~!", "[x]", "|"]


def benchmark(directory: Path, rows: int, patterns: int, repeats: int) -> None:
    data = directory / "data.parquet"
    config = directory / "rules.json"
    pd.DataFrame({"user_id": VALUES * (rows // len(VALUES))}).to_parquet(data, index=False)
    column = {
        "type": "string",
        "checks": [{"not_null": {}}, {"string_noise": {"contains": LITERALS[:patterns]}}],
        "anomalies": [{"missing_rate": {}}],
    }
    config.write_text(json.dumps({"columns": {"user_id": column}}), encoding="utf-8")
    args = ["run", "--data", str(data), "--config", str(config), "--output-dir", str(directory)]
    reference = None
    cli_times, rule_times = [], []

    for run in range(repeats + 1):
        with redirect_stdout(io.StringIO()) as stdout:
            start = perf_counter()
            code = main(args)
            elapsed_ms = (perf_counter() - start) * 1000
        if code:
            raise RuntimeError(stdout.getvalue())
        path = Path(json.loads(stdout.getvalue())["report_json_path"])
        report = json.loads(path.read_text(encoding="utf-8"))
        result = report["rule_results"][1]
        expected = rows // 10 * (2 if patterns == 2 else 4)
        assert report["summary"]["rows"] == rows
        assert report["anomalies"][0]["metric"]["null_count"] == rows // 10
        assert result["failed_count"] == expected and len(result["samples"]) == min(20, expected)
        if run == 0:  # Warm up imports, file reads and regex compilation.
            reference = canonicalize_report(report)
            continue
        assert canonicalize_report(report) == reference
        cli_times.append(elapsed_ms)
        rule_times.append(report["observability"]["timing_ms"]["rules"])

    print(f"{rows} rows, {patterns} literals, {expected} matches, {repeats} timed runs")
    for name, times in (("CLI", cli_times), ("Rules", rule_times)):
        print(f"{name} median {median(times):.2f} ms (range {min(times):.2f} to {max(times):.2f} ms)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=500_000)
    parser.add_argument("--patterns", type=int, choices=(2, 8), default=8)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.rows <= 0 or args.rows % len(VALUES) or args.repeats < 1:
        parser.error("rows must be a positive multiple of 10, repeats must be positive")
    with TemporaryDirectory() as tmp:
        benchmark(Path(tmp), args.rows, args.patterns, args.repeats)
