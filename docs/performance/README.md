# Performance measurement

Performance claims must come from a reproducible workload and a compatible
baseline. Version 0.3.0 provides a bounded core benchmark that exercises valid
operations and fails on execution errors.

```bash
python scripts/benchmark_core.py --output performance-results.json
```

The report records Python/platform/version metadata, median operation times in
seconds and detected regressions. CI publishes it as an artifact; it does not
currently enforce universal throughput, memory budgets or GPU speedups.

```bash
python scripts/benchmark_core.py --output candidate.json --baseline baseline.json --max-regression-percent 25
```

The baseline must use the same Python version and platform, and contain valid
matching measurements. Shared-runner noise can still affect comparisons. See
[benchmarking](BENCHMARKING.md) for details.

The older broad profiling workload and optional ML/accelerator integrations still
have outdated interfaces and unverified paths. Historical optimization completion
and 100% coverage claims have been withdrawn. Local unit success does not
establish a passing performance/stress/hardware suite.

- [Optimization guide](OPTIMIZATION_GUIDE.md)
- [Budget targets](PERFORMANCE_BUDGETS.md)
- [Current optimization scope](PERFORMANCE_OPTIMIZATION_SUMMARY.md)
- [Testing](../testing/README.md)

## Batch features and profiling

The CPU feature pipeline accepts both ML and bridge transaction objects. It
builds the transaction graph once per batch and calculates network centralities
once for that graph. `FeatureConfig.max_global_graph_nodes` defaults to 256.
Above that budget, expensive network and graph metrics are omitted and
`global_metrics_available` is false on each result. Degree and weighted degree
remain available. Consumers must check that flag before interpreting default
values as measured global statistics. Triangle counts count actual triangles.

Bayesian fitting uses numeric parameter vectors normalized to their configured
bounds. Search budgets remain explicit through `ParameterConfig`; neural models
still require their optional dependencies. Heuristic routing and topology outputs
are research suggestions, and do not alter managed ledger consensus settings.

Memory profiling releases tracing that it owns when the last session finishes,
including exceptional exits. Existing external tracing is preserved, snapshots
are released after analysis, and reported peak allocation sizes are bytes.
