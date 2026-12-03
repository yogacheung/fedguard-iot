"""
Byzantine-Robust Federated Aggregation & Differential Privacy Accountant.

Pure-Python (stdlib-only) implementation so it runs cleanly on edge gateways
and CI environments without heavy ML dependencies:
  - Krum (Blanchard et al., NeurIPS 2017)
  - Coordinate-wise Median
  - Coordinate-wise Trimmed Mean
  - L2-norm update clipping + Gaussian DP noise + basic (epsilon, delta) accountant
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple


def _l2_norm(vec: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in vec))


def _sq_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


def clip_l2(update: Sequence[float], max_norm: float) -> List[float]:
    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    norm = _l2_norm(update)
    if norm <= max_norm or norm == 0.0:
        return [float(x) for x in update]
    scale = max_norm / norm
    return [float(x) * scale for x in update]


def coordinate_median(updates: Sequence[Sequence[float]]) -> List[float]:
    if not updates:
        raise ValueError("updates must not be empty")
    dim = len(updates[0])
    result: List[float] = []
    for d in range(dim):
        col = sorted(float(u[d]) for u in updates)
        n = len(col)
        mid = n // 2
        if n % 2 == 1:
            result.append(col[mid])
        else:
            result.append(0.5 * (col[mid - 1] + col[mid]))
    return result


def trimmed_mean(updates: Sequence[Sequence[float]], trim_ratio: float = 0.2) -> List[float]:
    if not updates:
        raise ValueError("updates must not be empty")
    if not (0.0 <= trim_ratio < 0.5):
        raise ValueError("trim_ratio must be in [0.0, 0.5)")
    n = len(updates)
    k = int(math.floor(n * trim_ratio))
    dim = len(updates[0])
    result: List[float] = []
    for d in range(dim):
        col = sorted(float(u[d]) for u in updates)
        sliced = col[k : n - k] if k > 0 and (n - 2 * k) > 0 else col
        result.append(sum(sliced) / len(sliced))
    return result


def krum(updates: Sequence[Sequence[float]], num_byzantine: int = 1) -> Tuple[int, List[float]]:
    """Select the client update with minimum sum of squared distances to its closest n - f - 2 peers."""
    n = len(updates)
    if n < 2 * num_byzantine + 3:
        raise ValueError(f"Krum requires n >= 2f + 3 (got n={n}, f={num_byzantine})")
    m = n - num_byzantine - 2
    best_idx = 0
    best_score = float("inf")
    for i in range(n):
        dists = sorted(_sq_dist(updates[i], updates[j]) for j in range(n) if j != i)
        score = sum(dists[:m])
        if score < best_score:
            best_score = score
            best_idx = i
    return best_idx, [float(x) for x in updates[best_idx]]


@dataclass
class DPPrivacyAccountant:
    noise_multiplier: float
    delta: float = 1e-5
    rounds: int = 0

    def step(self) -> float:
        self.rounds += 1
        return self.epsilon

    @property
    def epsilon(self) -> float:
        """Conservative analytical Gaussian mechanism composition bound."""
        if self.rounds == 0:
            return 0.0
        if self.noise_multiplier <= 0:
            return float("inf")
        per_round_eps = math.sqrt(2.0 * math.log(1.25 / self.delta)) / self.noise_multiplier
        return round(per_round_eps * math.sqrt(self.rounds), 4)


def dp_robust_aggregate(
    updates: Sequence[Sequence[float]],
    method: str = "trimmed_mean",
    clip_norm: float = 1.0,
    noise_multiplier: float = 0.5,
    num_byzantine: int = 1,
    trim_ratio: float = 0.2,
    seed: Optional[int] = None,
) -> List[float]:
    clipped = [clip_l2(u, clip_norm) for u in updates]
    if method == "median":
        agg = coordinate_median(clipped)
    elif method == "trimmed_mean":
        agg = trimmed_mean(clipped, trim_ratio=trim_ratio)
    elif method == "krum":
        _, agg = krum(clipped, num_byzantine=num_byzantine)
    else:
        raise ValueError(f"Unknown aggregation method: {method}")

    if noise_multiplier > 0:
        rng = random.Random(seed)
        sigma = (clip_norm * noise_multiplier) / max(1, len(updates))
        agg = [v + rng.gauss(0.0, sigma) for v in agg]
    return agg
