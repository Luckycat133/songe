"""Measure host process trees and the selected device across whole phases."""

import os
import threading
import time
from contextlib import AbstractContextManager

from ..memory import process_tree_bytes, snapshot


class Meter(AbstractContextManager):
    def __init__(self, platform, baseline, backend=None, interval=0.1):
        self.platform, self.baseline, self.backend = platform, baseline, backend
        self.interval = interval
        self.done = threading.Event()
        self.host = self.device = 0
        self.error = None
        # Diagnostics only: these never feed the admission/guard maxima.
        self._component_lock = threading.Lock()
        self._component_peaks = {"owned_tree": 0, "available_decline": 0, "allocator": None}
        self._component_peak_sample = None
        self._component_samples = 0
        self._component_error = None
        # Calibration must measure the same tree as the outer guard, including
        # its Python group leader. Otherwise a precise peak always looks exceeded.
        leader = os.environ.get("SONGE_GUARD_PID", "")
        self.pid = (
            int(leader)
            if leader.isdigit() and int(leader) == os.getppid()
            else os.getpid()
        )

    def sample(self):
        sample = snapshot(self.platform)
        rss = process_tree_bytes(self.platform, self.pid)
        decline = self.baseline.available - sample.available
        self.host = max(self.host, rss, decline)
        allocator = None
        if self.backend and not sample.vram:
            allocator = self.backend.peak_memory()
            self.host = max(self.host, allocator)
        if sample.vram:
            self.device = max(
                self.device,
                *(
                    max(0, a.memory_free - b.memory_free)
                    for a, b in zip(self.baseline.vram, sample.vram, strict=True)
                ),
            )
            if self.backend:
                self.device = max(self.device, self.backend.peak_memory())
        # Reuse the values already sampled above; no additional memory sensor,
        # allocator call, framework import or reset is introduced.
        try:
            self._record_components(sample, rss, decline, allocator)
        except Exception as exc:
            # Optional diagnostics cannot turn a successful measurement into
            # a failure or replace the original telemetry exception contract.
            self._component_error = type(exc).__name__

    def _record_components(self, sample, owned, decline, allocator):
        components = {"owned_tree": owned, "available_decline": decline, "allocator": allocator}
        measured = max(0, *(value for value in components.values() if value is not None))
        with self._component_lock:
            self._component_samples += 1
            for key, value in components.items():
                if value is not None:
                    prior = self._component_peaks[key]
                    self._component_peaks[key] = value if prior is None else max(prior, value)
            if self._component_peak_sample is None or measured > self._component_peak_sample["host_peak_bytes"]:
                self._component_peak_sample = {
                    "sample_index": self._component_samples,
                    "monotonic_seconds": time.monotonic(),
                    "host_peak_bytes": measured,
                    "sources": [key for key, value in components.items() if value == measured],
                    "component_bytes": components,
                    "baseline_available_bytes": self.baseline.available,
                    "available_bytes": sample.available,
                }

    def __enter__(self):
        self.sample()
        self.entry_host, self.entry_device = self.host, self.device

        def watch():
            while not self.done.wait(self.interval):
                try:
                    self.sample()
                except Exception as exc:
                    self.error = exc
                    return

        self.watcher = threading.Thread(target=watch, daemon=True)
        self.watcher.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.watcher.join()
        self.sample()
        if self.error and not exc[0]:
            raise self.error

    def result(self):
        with self._component_lock:
            peak = self._component_peak_sample
            complete = self._component_error is None and peak is not None and peak["host_peak_bytes"] == self.host
            # Copy nested values so a caller cannot alter future diagnostics.
            at_peak = (peak | {"sources": list(peak["sources"]),
                               "component_bytes": dict(peak["component_bytes"])}) if complete else None
            observations = {"schema": 1, "sample_count": self._component_samples,
                            "component_peak_bytes": dict(self._component_peaks),
                            "at_host_peak": at_peak, "complete": complete,
                            "error_type": self._component_error}
        return {
            "host_peak_bytes": self.host,
            "device_peak_bytes": self.device,
            "extra_host_bytes": max(0, self.host - self.entry_host),
            "extra_device_bytes": max(0, self.device - self.entry_device),
            "host_component_observations": observations,
        }
