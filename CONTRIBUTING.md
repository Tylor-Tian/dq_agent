# Contributing

Thanks for contributing to `dq_agent`.

## Environment

- Python 3.11+
- Linux/macOS shell (examples use `bash`)

## Local development setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
pip install -e ".[test]"
```

## Run tests

```bash
python -m pytest -q
```

## Run demo

```bash
python -m dq_agent demo
```

## Add a new rule

1. Implement the check function in `dq_agent/rules/checks.py`.
2. Register it with `@register_check("your_check_name")` from `dq_agent/rules/base.py`.
3. Add/extend tests under `tests/` for behavior, edge cases, and failure modes.
4. Run `python -m pytest -q`.

## Add a new anomaly detector

1. Implement the detector in `dq_agent/anomalies/detectors.py`.
2. Register it with `@register_anomaly("your_detector_name")` from `dq_agent/anomalies/base.py`.
3. Add/extend tests under `tests/` for correctness and threshold behavior.
4. Run `python -m pytest -q`.

## Check string matching performance offline

Run the same command in each checkout with the same Python environment.

```bash
python -m scripts.bench_string_noise --patterns 2
python -m scripts.bench_string_noise --patterns 8
```

The script repeats a ten-row fixture to generate 500,000 Parquet rows. It checks
the expected 100,000 or 200,000 matches and compares each report with the warm-up
report after removing run-specific fields. It prints median and range over seven
runs for the rules stage and the full in-process CLI, including file reads and
artifact writes. Use `--rows 1000 --repeats 2` for a quick smoke test.

## Update benchmarks

Run the benchmark scripts and refresh benchmark summaries:

```bash
bash scripts/run_raha_and_save.sh
bash scripts/run_ped_and_save.sh
python scripts/update_readme_benchmarks.py
```

If you only need quick checks, use the smoke scripts:

```bash
OUTPUT_DIR=/tmp/dq_artifacts bash scripts/smoke_replay.sh
OUTPUT_DIR=/tmp/dq_artifacts bash scripts/smoke_failure.sh
```

## Pull request checklist

- Keep core behavior stable unless the PR explicitly changes behavior.
- Include tests for any functional change.
- Keep docs and examples in sync with output schema changes.
- Ensure CI passes.
