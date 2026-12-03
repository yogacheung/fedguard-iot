"""
Concept Drift Detection & Adaptive Anomaly Thresholding for IoT Traffic Streams.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional


@dataclass
class DriftStatus:
    drift_detected: bool
    cumulative_sum: float
    running_mean: float
    samples_seen: int


class PageHinkleyDriftDetector:
    """Detects upward shifts in reconstruction error indicating traffic drift or sustained attack."""

    def __init__(self, delta: float = 0.005, threshold: float = 0.5, min_samples: int = 20):
        self.delta = delta
        self.threshold = threshold
        self.min_samples = min_samples
        self._n = 0
        self._mean = 0.0
        self._cum_sum = 0.0
        self._min_cum_sum = 0.0

    def update(self, value: float) -> DriftStatus:
        self._n += 1
        self._mean += (value - self._mean) / self._n
        self._cum_sum += value - self._mean - self.delta
        self._min_cum_sum = min(self._min_cum_sum, self._cum_sum)
        diff = self._cum_sum - self._min_cum_sum
        detected = self._n >= self.min_samples and diff > self.threshold
        return DriftStatus(
            drift_detected=detected,
            cumulative_sum=round(diff, 6),
            running_mean=round(self._mean, 6),
            samples_seen=self._n,
        )

    def reset(self):
        self._n = 0
        self._mean = 0.0
        self._cum_sum = 0.0
        self._min_cum_sum = 0.0


class AdaptiveThresholdCalibrator:
    """Maintains a sliding window of benign scores and computes a dynamic percentile threshold."""

    def __init__(self, window_size: int = 200, percentile: float = 0.95, floor: float = 0.05):
        if not (0.0 < percentile < 1.0):
            raise ValueError("percentile must be in (0, 1)")
        self.window: Deque[float] = deque(maxlen=window_size)
        self.percentile = percentile
        self.floor = floor

    def observe(self, score: float):
        self.window.append(float(score))

    @property
    def threshold(self) -> float:
        if not self.window:
            return self.floor
        ordered = sorted(self.window)
        idx = min(len(ordered) - 1, int(self.percentile * len(ordered)))
        return max(self.floor, round(ordered[idx], 6))

    def is_anomaly(self, score: float, update_if_normal: bool = True) -> bool:
        thresh = self.threshold
        if score > thresh:
            return True
        if update_if_normal:
            self.observe(score)
        return False
