"""Profiler sessions must release tracing and report actual byte counts."""

import tracemalloc

import pytest

from dubchain.performance.profiling import (
    MemoryProfiler,
    PerformanceProfiler,
    ProfilingConfig,
)


def test_nested_memory_sessions_preserve_external_tracing():
    external = tracemalloc.is_tracing()
    first, second = MemoryProfiler(ProfilingConfig()), MemoryProfiler(ProfilingConfig())
    first.start()
    second.start()
    allocation = bytearray(200000)
    result = first.stop()
    assert result.memory_peak >= len(allocation)
    assert tracemalloc.is_tracing()
    second.stop()
    assert tracemalloc.is_tracing() == external
    assert not first.snapshots and not second.snapshots


def test_failed_profile_releases_owned_memory_trace():
    external = tracemalloc.is_tracing()
    profiler = PerformanceProfiler(ProfilingConfig())

    def fail():
        raise ValueError("original failure")

    with pytest.raises(ValueError, match="original failure"):
        profiler.profile_function(fail)
    assert not profiler.memory_profiler.tracemalloc_started
    assert tracemalloc.is_tracing() == external
