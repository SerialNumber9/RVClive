"""Strata-inspired live streaming memory & compute orchestrator.

Brings Strata's inference capabilities to real-time RVC live streaming:
1. --reserve headroom: Leaves explicit VRAM free for OBS & games.
2. --vram-elastic: Dynamically shrinks/expands the hot phoneme/feature cache at
   runtime without dropping the audio stream.
3. --idle-unload: Offloads GPU weights to RAM after N seconds of mic silence,
   and wakes seamlessly on next speech.
4. L1 Hot Phoneme Cache + L2 Pinned RAM Arena: Keeps the most frequently matched
   speaker feature clusters in fast L1 cache while keeping full FAISS in RAM.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
import time
from typing import Any
import numpy as np


@dataclass
class StrataLiveBudget:
    total_vram_mb: float
    reserve_vram_mb: float
    elastic_cache_mb: float
    max_hot_clusters: int
    idle_unload_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_live_budget(
    total_vram_mb: float,
    reserve_vram_mb: float = 1024.0,
    idle_unload_sec: float = 60.0,
) -> StrataLiveBudget:
    """Reserve VRAM for OBS/games and size the elastic hot-cluster cache."""
    usable = max(0.0, total_vram_mb - reserve_vram_mb)
    # Live RVC FP16 vocoder + ContentVec + FCPE baseline takes ~1200 MB
    elastic = max(64.0, min(1024.0, usable - 1200.0)) if usable > 1200.0 else 64.0
    # ~0.25 MB per cached cluster slot (including metadata/fast index)
    max_clusters = max(64, int(elastic * 4))
    return StrataLiveBudget(
        total_vram_mb=round(total_vram_mb, 1),
        reserve_vram_mb=round(reserve_vram_mb, 1),
        elastic_cache_mb=round(elastic, 1),
        max_hot_clusters=max_clusters,
        idle_unload_sec=idle_unload_sec,
    )


class HotPhonemeCache:
    """Adaptive L1 hot-cluster cache backed by an L2 Pinned RAM Arena."""

    def __init__(self, max_slots: int = 512, feature_dim: int = 256) -> None:
        self.max_slots = max(16, int(max_slots))
        self.feature_dim = int(feature_dim)
        self._l1: OrderedDict[int, np.ndarray] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total, 4) if total > 0 else 0.0

    def resize(self, new_max_slots: int) -> int:
        """Elastic --vram-elastic resize: evicts coldest slots without stopping stream."""
        self.max_slots = max(16, int(new_max_slots))
        evicted = 0
        while len(self._l1) > self.max_slots:
            self._l1.popitem(last=False)
            evicted += 1
        return evicted

    def lookup(self, cluster_id: int, l2_arena: np.ndarray | None = None) -> np.ndarray:
        """Fetch cluster vector from L1 hot cache, falling back to L2 Pinned RAM."""
        if cluster_id in self._l1:
            self.hits += 1
            self._l1.move_to_end(cluster_id)
            return self._l1[cluster_id]

        self.misses += 1
        if l2_arena is not None and 0 <= cluster_id < len(l2_arena):
            vec = np.asarray(l2_arena[cluster_id], dtype=np.float32)
        else:
            vec = np.zeros(self.feature_dim, dtype=np.float32)

        self._l1[cluster_id] = vec
        if len(self._l1) > self.max_slots:
            self._l1.popitem(last=False)
        return vec


class IdleUnloadMonitor:
    """Strata --idle-unload: yields GPU VRAM during prolonged mic silence."""

    def __init__(self, idle_unload_sec: float = 60.0) -> None:
        self.idle_unload_sec = max(0.0, float(idle_unload_sec))
        self.last_active_ts = time.monotonic()
        self.offloaded_to_ram = False

    def record_speech(self, now: float | None = None) -> bool:
        """Mark speech activity; returns True if weights need reload from RAM."""
        self.last_active_ts = time.monotonic() if now is None else now
        if self.offloaded_to_ram:
            self.offloaded_to_ram = False
            return True
        return False

    def check_idle(self, now: float | None = None) -> bool:
        """Return True if idle threshold just triggered an offload to RAM."""
        if self.idle_unload_sec <= 0 or self.offloaded_to_ram:
            return False
        cur = time.monotonic() if now is None else now
        if (cur - self.last_active_ts) >= self.idle_unload_sec:
            self.offloaded_to_ram = True
            return True
        return False
