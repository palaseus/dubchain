# Optimization implementation scope

The earlier claim that all optimization work was complete and production-ready
was unsupported and has been withdrawn. Version 0.3.0 fixes core benchmark inputs,
real signature verification, CPU batching, GPU memory-query locking and logging
shutdown. These fixes do not validate all optimization integrations.

Use the [bounded benchmark](BENCHMARKING.md) and [testing guide](../testing/README.md).
CI publishes a core timing report; performance enforcement requires an explicit
compatible baseline. No 100% coverage, universal speedup, end-to-end throughput
or GPU hardware validation is claimed. Older broad profiling, ML and experimental
network optimization paths still require separate integration work.

See [performance measurement](README.md) for commands and limitations.
