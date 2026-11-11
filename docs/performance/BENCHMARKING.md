# Benchmarking

Install the core package and run from the repository root:

```bash
python -m pip install -e .
python scripts/benchmark_core.py --output performance-results.json
```

The script warms up operations, runs three bounded core suites and records median
mean operation times, Python/platform metadata and the project version. Units are
seconds per operation. Workloads use valid core operations and propagate execution
errors. This is a local microbenchmark, not distributed throughput measurement.

## Baseline comparison

```bash
python scripts/benchmark_core.py --output candidate.json --baseline baseline.json --max-regression-percent 25
```

The CLI requires matching Python/platform metadata and a positive measurement for
every benchmark. It reports threshold violations and exits unsuccessfully when
regressions are detected. Compare on the same hardware, dependency versions and
load conditions; a matching platform string alone cannot eliminate measurement noise.

The [workflow](../../.github/workflows/performance-regression.yml) publishes
`performance-results.json`. It is informational until a reviewed compatible
baseline is supplied. `pytest-benchmark` and `py-spy` are not installed by the
`dev` extra, and the old `tests/benchmark` directory does not exist. Use the script
above for the current supported report.

Broader experiments can be run with `python -m pytest tests/performance --timeout=30`
after installing their dependencies; they are not claimed to pass. GPU results
require actual compatible hardware and independently validated kernels. See
[testing scope](../testing/README.md).
