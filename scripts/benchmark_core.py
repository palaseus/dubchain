#!/usr/bin/env python3
"""Run bounded core benchmarks; optionally compare a saved baseline."""

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dubchain import __version__
from dubchain.performance.benchmarks import BenchmarkConfig, BenchmarkSuite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--max-regression-percent", type=float, default=25.0)
    args = parser.parse_args()
    if args.max_regression_percent < 0:
        parser.error("Regression threshold must be non-negative")
    config = BenchmarkConfig(
        warmup_iterations=5,
        min_iterations=20,
        max_iterations=100,
        max_duration=1.0,
        generate_reports=False,
    )
    samples = {}
    for _ in range(3):
        suite = BenchmarkSuite(config)
        suite._run_core_benchmarks()
        for result in suite.results:
            samples.setdefault(result.name, []).append(result.mean_time)
    report = {
        "version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "timestamp": time.time(),
        "benchmarks": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "unit": "seconds per operation",
        "regressions": [],
    }
    if args.baseline:
        baseline = json.loads(args.baseline.read_text())
        if (
            baseline["python"] != report["python"]
            or baseline["platform"] != report["platform"]
        ):
            parser.error("Baseline must use the same Python version and platform")
        for name, current in report["benchmarks"].items():
            previous = baseline["benchmarks"].get(name)
            if previous is None or previous <= 0:
                parser.error(f"Missing or invalid baseline for {name}")
            change = (current / previous - 1) * 100
            if change > args.max_regression_percent:
                report["regressions"].append({"name": name, "change_percent": change})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    return bool(report["regressions"])


if __name__ == "__main__":
    raise SystemExit(main())
