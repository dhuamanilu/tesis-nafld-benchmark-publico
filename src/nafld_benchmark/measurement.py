from __future__ import annotations

import threading
import time

import psutil
import torch


class ResourceMeasurement:
    """Sample this process tree, including native allocations, not just Python."""

    def __init__(self, interval: float = 0.01, cuda: bool = False):
        if interval <= 0:
            raise ValueError("Sampling interval must be positive")
        self.interval = interval
        self.cuda = cuda and torch.cuda.is_available()
        self.result: dict = {}
        self._stop = threading.Event()
        self._process = psutil.Process()
        self._peak = 0
        self._sample_count = 0

    def _sample(self):
        total = 0
        for process in [self._process, *self._process.children(recursive=True)]:
            try:
                total += process.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        self._peak = max(self._peak, total)
        self._sample_count += 1
        return total

    def _poll(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def __enter__(self):
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self._baseline = self._sample()
        self._started = time.perf_counter()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if self.cuda:
                torch.cuda.synchronize()
        finally:
            self._stop.set()
            self._thread.join()
        elapsed = time.perf_counter() - self._started
        self._sample()
        self.result = {
            "seconds": elapsed, "rss_baseline_bytes": self._baseline,
            "rss_peak_observed_bytes": self._peak,
            "rss_peak_increment_bytes": max(0, self._peak - self._baseline),
            "rss_sampling_interval_ms": self.interval * 1000,
            "rss_samples": self._sample_count,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if self.cuda else None,
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved() if self.cuda else None,
            "status": "failed" if exc_type else "ok",
        }
        return False
