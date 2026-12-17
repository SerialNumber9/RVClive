"""Heterogeneous CPU+GPU parallel executor and causal feature state cache.

Reduces live generation latency via two mechanisms:
1. CausalFeatureCache: Caches previously computed ContentVec/HuBERT context
   frames so each incoming block only computes new frames instead of
   recomputing the entire sliding context window.
2. HeterogeneousExecutor: Runs CPU-bound tasks (FCPE ONNX + FAISS SQ8 lookup)
   concurrently with GPU-bound tasks (ContentVec extraction) using GIL-free
   worker threads so total wait is max(cpu, gpu) instead of cpu + gpu.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time
from typing import Callable, TypeVar
import numpy as np

T_cpu = TypeVar("T_cpu")
T_gpu = TypeVar("T_gpu")


class CausalFeatureCache:
    """Rolling state cache avoiding redundant history-frame recomputation."""

    def __init__(self, context_frames: int = 16, feature_dim: int = 256) -> None:
        self.context_frames = max(1, int(context_frames))
        self.feature_dim = int(feature_dim)
        self._history = np.zeros((0, self.feature_dim), dtype=np.float32)
        self.reused_frames = 0
        self.computed_frames = 0

    def reset(self) -> None:
        self._history = np.zeros((0, self.feature_dim), dtype=np.float32)
        self.reused_frames = 0
        self.computed_frames = 0

    def step(self, new_audio_block: np.ndarray, extract_fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """Extract features ONLY for ``new_audio_block`` and prepend cached history."""
        new_feats = np.asarray(extract_fn(new_audio_block), dtype=np.float32)
        self.computed_frames += len(new_feats)
        self.reused_frames += len(self._history)

        if len(self._history) > 0:
            combined = np.concatenate((self._history, new_feats), axis=0)
        else:
            combined = new_feats

        self._history = combined[-self.context_frames :].copy()
        return combined


@dataclass(frozen=True)
class ParallelStepMetrics:
    cpu_ms: float
    gpu_ms: float
    wall_ms: float
    saved_ms: float


class HeterogeneousExecutor:
    """Runs independent CPU (FCPE/FAISS) and GPU (ContentVec) branches in parallel."""

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="rvc-hetero")

    def run_concurrent(
        self,
        cpu_fn: Callable[[], T_cpu],
        gpu_fn: Callable[[], T_gpu],
    ) -> tuple[T_cpu, T_gpu, ParallelStepMetrics]:
        t_wall_start = time.perf_counter()

        def _timed_cpu() -> tuple[T_cpu, float]:
            t0 = time.perf_counter()
            res = cpu_fn()
            return res, (time.perf_counter() - t0) * 1000.0

        def _timed_gpu() -> tuple[T_gpu, float]:
            t0 = time.perf_counter()
            res = gpu_fn()
            return res, (time.perf_counter() - t0) * 1000.0

        fut_cpu = self._pool.submit(_timed_cpu)
        fut_gpu = self._pool.submit(_timed_gpu)

        cpu_res, cpu_ms = fut_cpu.result()
        gpu_res, gpu_ms = fut_gpu.result()
        wall_ms = (time.perf_counter() - t_wall_start) * 1000.0
        saved_ms = max(0.0, (cpu_ms + gpu_ms) - wall_ms)

        metrics = ParallelStepMetrics(
            cpu_ms=round(cpu_ms, 3),
            gpu_ms=round(gpu_ms, 3),
            wall_ms=round(wall_ms, 3),
            saved_ms=round(saved_ms, 3),
        )
        return cpu_res, gpu_res, metrics

    def close(self) -> None:
        self._pool.shutdown(wait=False)
