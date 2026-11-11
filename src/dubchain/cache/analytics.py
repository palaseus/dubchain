"""Bounded cache metrics, sampled profiling, reporting and monitoring."""

from collections import defaultdict
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import io
import json
import random
import statistics
import threading
import time
import weakref


def _percentiles(values):
    values = sorted(values)
    if not values:
        return {}
    result = {}
    for percentile in (50, 90, 95, 99):
        position = (len(values) - 1) * percentile / 100
        lower = int(position)
        upper = min(lower + 1, len(values) - 1)
        result[percentile] = values[lower] + (values[upper] - values[lower]) * (
            position - lower
        )
    return result


@dataclass
class CacheMetrics:
    total_requests: int = 0
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expirations: int = 0
    average_response_time: float = 0.0
    min_response_time: float = float("inf")
    max_response_time: float = 0.0
    response_time_percentiles: dict = field(default_factory=dict)
    current_size: int = 0
    max_size: int = 0
    size_utilization: float = 0.0
    memory_usage_bytes: int = 0
    max_memory_bytes: int = 0
    memory_utilization: float = 0.0
    hit_rate: float = 0.0
    miss_rate: float = 0.0
    eviction_rate: float = 0.0
    expiration_rate: float = 0.0
    cache_efficiency: float = 0.0
    memory_efficiency: float = 0.0
    compression_ratio: float = 0.0
    prefetch_hit_rate: float = 0.0
    response_times: list = field(default_factory=list)
    hit_rates: list = field(default_factory=list)
    size_history: list = field(default_factory=list)

    def update_percentiles(self):
        self.response_time_percentiles = _percentiles(self.response_times)

    def add_response_time(self, duration):
        self.response_times.append(duration)
        self.response_times[:] = self.response_times[-1000:]
        self.average_response_time = statistics.mean(self.response_times)
        self.min_response_time = min(self.response_times)
        self.max_response_time = max(self.response_times)
        self.update_percentiles()

    def add_hit_rate(self, rate):
        self.hit_rates.append(rate)
        self.hit_rates[:] = self.hit_rates[-100:]

    def add_size_measurement(self, size):
        self.size_history.append(size)
        self.size_history[:] = self.size_history[-100:]


class CacheProfiler:
    def __init__(self):
        self.enabled = True
        self.sample_rate = 0.1
        self.max_samples = 10000
        self.operation_times = defaultdict(list)
        self.operation_counts = defaultdict(int)
        self.slow_operations = []
        self._lock = threading.RLock()

    def start_profiling(self, operation):
        return (
            time.time() if self.enabled and random.random() < self.sample_rate else None
        )

    def end_profiling(self, operation, start_time):
        if start_time is None:
            return
        duration = max(0.0, time.time() - start_time)
        with self._lock:
            self.operation_times[operation].append(duration)
            self.operation_times[operation][:] = self.operation_times[operation][
                -self.max_samples :
            ]
            self.operation_counts[operation] += 1
            if duration > 1.0:
                self.slow_operations.append(
                    (operation, duration, datetime.now(timezone.utc).isoformat())
                )
                self.slow_operations[:] = self.slow_operations[-100:]

    def get_operation_stats(self, operation):
        with self._lock:
            values = self.operation_times.get(operation, [])
            if not values:
                return {}
            return {
                "count": self.operation_counts[operation],
                "average_time": statistics.mean(values),
                "min_time": min(values),
                "max_time": max(values),
                "median_time": statistics.median(values),
                "std_dev": statistics.stdev(values) if len(values) > 1 else 0.0,
                "percentiles": _percentiles(values),
            }

    def get_all_operation_stats(self):
        with self._lock:
            return {
                operation: self.get_operation_stats(operation)
                for operation in self.operation_times
            }

    def get_slow_operations(self):
        with self._lock:
            return list(self.slow_operations)

    def reset(self):
        with self._lock:
            self.operation_times.clear()
            self.operation_counts.clear()
            self.slow_operations.clear()


class CacheAnalytics:
    def __init__(self, cache_backend):
        self.cache_backend = cache_backend
        self.metrics = CacheMetrics()
        self.profiler = CacheProfiler()
        self._historical_data = []
        self._max_historical_entries = 1000
        self._monitoring_thread = None
        self._monitoring_interval = 60.0
        self._running = False
        self._stop_event = threading.Event()
        self._lock = threading.RLock()

    def start_monitoring(self, interval=None):
        with self._lock:
            if self._running:
                return
            if interval is not None:
                if interval <= 0:
                    raise ValueError("Monitoring interval must be positive")
                self._monitoring_interval = interval
            self._running = True
            self._stop_event.clear()
            ref, event, interval = (
                weakref.ref(self),
                self._stop_event,
                self._monitoring_interval,
            )

            def monitor():
                while not event.wait(interval):
                    analytics = ref()
                    if analytics is None:
                        break
                    analytics._collect_metrics()
                    analytics._store_historical_data()
                    del analytics

            self._monitoring_thread = threading.Thread(target=monitor, daemon=True)
            self._monitoring_thread.start()

    def stop_monitoring(self):
        self._running = False
        self._stop_event.set()
        if (
            self._monitoring_thread
            and self._monitoring_thread is not threading.current_thread()
        ):
            self._monitoring_thread.join(timeout=2)

    def _collect_metrics(self):
        stats = self.cache_backend.get_stats()
        with self._lock:
            for key in (
                "total_requests",
                "hits",
                "misses",
                "evictions",
                "expirations",
                "hit_rate",
                "miss_rate",
                "cache_efficiency",
                "memory_efficiency",
            ):
                setattr(self.metrics, key, getattr(stats, key))
            self.metrics.average_response_time = stats.average_execution_time
            self.metrics.current_size = stats.entry_count
            self.metrics.memory_usage_bytes = stats.memory_usage
            policy = self.cache_backend.config.policy
            # Configuration objects are concrete dataclasses in normal use.
            if isinstance(policy.max_size, (int, float)) and policy.max_size > 0:
                self.metrics.max_size = policy.max_size
                self.metrics.size_utilization = stats.entry_count / policy.max_size
            if (
                isinstance(policy.max_memory_bytes, (int, float))
                and policy.max_memory_bytes > 0
            ):
                self.metrics.max_memory_bytes = policy.max_memory_bytes
                self.metrics.memory_utilization = (
                    stats.memory_usage / policy.max_memory_bytes
                )

    def _store_historical_data(self):
        with self._lock:
            metrics = self.metrics
            self._historical_data.append(
                {
                    "timestamp": time.time(),
                    "hit_rate": metrics.hit_rate,
                    "miss_rate": metrics.miss_rate,
                    "current_size": metrics.current_size,
                    "memory_usage": metrics.memory_usage_bytes,
                    "average_response_time": metrics.average_response_time,
                    "evictions": metrics.evictions,
                    "expirations": metrics.expirations,
                }
            )
            self._historical_data[:] = self._historical_data[
                -self._max_historical_entries :
            ]

    def record_operation(self, operation, duration, success=True):
        with self._lock:
            metrics = self.metrics
            if operation == "get":
                metrics.total_requests += 1
                if success:
                    metrics.hits += 1
                else:
                    metrics.misses += 1
            elif operation == "evict":
                metrics.evictions += 1
            elif operation == "expire":
                metrics.expirations += 1
            metrics.add_response_time(duration)
            if metrics.total_requests:
                metrics.hit_rate = metrics.hits / metrics.total_requests
                metrics.miss_rate = metrics.misses / metrics.total_requests

    def _calculate_trend(self, values):
        if len(values) < 2:
            return "stable"
        delta = values[-1] - values[0]
        tolerance = max(1e-9, abs(values[0]) * 0.01)
        return (
            "increasing"
            if delta > tolerance
            else "decreasing"
            if delta < -tolerance
            else "stable"
        )

    def _get_historical_trends(self):
        if len(self._historical_data) < 10:
            return {}
        return {
            name: self._calculate_trend([point[key] for point in self._historical_data])
            for name, key in {
                "hit_rate_trend": "hit_rate",
                "size_trend": "current_size",
                "response_time_trend": "average_response_time",
                "memory_usage_trend": "memory_usage",
            }.items()
        }

    def get_performance_report(self):
        with self._lock:
            metrics = self.metrics
            return {
                "cache_name": self.cache_backend.config.name,
                "cache_level": self.cache_backend.config.level.value,
                "timestamp": time.time(),
                "metrics": {
                    "hit_rate": metrics.hit_rate,
                    "miss_rate": metrics.miss_rate,
                    "average_response_time": metrics.average_response_time,
                    "current_size": metrics.current_size,
                    "memory_usage": metrics.memory_usage_bytes,
                    "evictions": metrics.evictions,
                    "expirations": metrics.expirations,
                    "cache_efficiency": metrics.cache_efficiency,
                    "memory_efficiency": metrics.memory_efficiency,
                    "response_time_percentiles": dict(
                        metrics.response_time_percentiles
                    ),
                },
                "operation_stats": self.profiler.get_all_operation_stats(),
                "slow_operations": self.profiler.get_slow_operations(),
                "historical_trends": self._get_historical_trends(),
            }

    def get_recommendations(self):
        metrics = self.metrics
        recommendations = []
        if metrics.hit_rate < 0.8:
            recommendations.append(
                "Review cache size and key access patterns to improve hit rate."
            )
        if metrics.memory_utilization > 0.9:
            recommendations.append("Reduce memory usage or increase the memory limit.")
        if metrics.average_response_time > 0.1:
            recommendations.append("Investigate high cache response time.")
        if metrics.eviction_rate > 0.1:
            recommendations.append("Review eviction policy and working set size.")
        if metrics.size_utilization > 0.95:
            recommendations.append("Review high size utilization and capacity.")
        return recommendations

    def export_metrics(self, format="json"):
        if format == "json":
            return json.dumps(self.get_performance_report())
        if format == "csv":
            with self._lock:
                if not self._historical_data:
                    self._store_historical_data()
                output = io.StringIO()
                writer = csv.DictWriter(
                    output, fieldnames=list(self._historical_data[0])
                )
                writer.writeheader()
                writer.writerows(self._historical_data)
                return output.getvalue()
        raise ValueError(f"Unsupported export format: {format}")

    def reset_analytics(self):
        with self._lock:
            self.metrics = CacheMetrics()
            self._historical_data.clear()
            self.profiler.reset()

    def __enter__(self):
        self.start_monitoring()
        return self

    def __exit__(self, *_):
        self.stop_monitoring()
