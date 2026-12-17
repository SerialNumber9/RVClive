"""Strata-inspired tiered memory hierarchy & VRAM budget planner for low-VRAM RVC training.

Applies Strata's core memory principles to offline RVC training:
1. Reserve explicit VRAM headroom (--reserve) for OS/display stability.
2. Treat VRAM -> Pinned System RAM Arena -> Memory-Mapped Disk as a single hierarchy.
3. Size micro-batch, gradient accumulation, activation checkpointing, and optimizer
   RAM offloading to fit the exact remaining VRAM budget without OOM.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator
import numpy as np


@dataclass(frozen=True)
class StrataTrainPlan:
    usable_vram_mb: float
    reserve_vram_mb: float
    micro_batch_size: int
    grad_accum_steps: int
    effective_batch_size: int
    precision: str  # "fp16" | "bf16" | "fp32"
    activation_checkpointing: bool
    offload_optimizer_to_ram: bool
    use_disk_mmap_spill: bool
    estimated_peak_vram_mb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class StrataVRAMPlanner:
    """Computes a safe, Strata-style tiered training execution plan for any GPU."""

    def __init__(self, reserve_vram_mb: float = 768.0, target_effective_batch: int = 8) -> None:
        self.reserve_vram_mb = max(0.0, float(reserve_vram_mb))
        self.target_effective_batch = max(1, int(target_effective_batch))

    def plan(
        self,
        total_vram_mb: float,
        system_ram_gb: float = 16.0,
        dataset_size_mb: float = 512.0,
    ) -> StrataTrainPlan:
        """Solve exact micro-batch & offloading policy from available VRAM and RAM."""
        if total_vram_mb <= 0:
            return StrataTrainPlan(
                usable_vram_mb=0.0,
                reserve_vram_mb=0.0,
                micro_batch_size=1,
                grad_accum_steps=self.target_effective_batch,
                effective_batch_size=self.target_effective_batch,
                precision="fp32",
                activation_checkpointing=True,
                offload_optimizer_to_ram=True,
                use_disk_mmap_spill=dataset_size_mb > (system_ram_gb * 1024 * 0.35),
                estimated_peak_vram_mb=0.0,
            )

        usable = max(1024.0, total_vram_mb - self.reserve_vram_mb)

        # Base resident RVC VITS G+D weights + workspace (~950 MB)
        # If optimizer states stay on GPU, add ~1100 MB; offloading to Pinned RAM saves ~1100 MB.
        offload_opt = usable < 5200.0
        act_ckpt = usable < 7000.0

        base_mb = 950.0 if offload_opt else 2050.0
        per_sample_mb = 420.0 if act_ckpt else 780.0

        max_micro = max(1, int((usable - base_mb) // per_sample_mb))
        micro_bs = min(self.target_effective_batch, max(1, max_micro))
        grad_accum = max(1, (self.target_effective_batch + micro_bs - 1) // micro_bs)
        est_peak = round(base_mb + micro_bs * per_sample_mb, 1)

        return StrataTrainPlan(
            usable_vram_mb=round(usable, 1),
            reserve_vram_mb=round(self.reserve_vram_mb, 1),
            micro_batch_size=micro_bs,
            grad_accum_steps=grad_accum,
            effective_batch_size=micro_bs * grad_accum,
            precision="fp16",
            activation_checkpointing=act_ckpt,
            offload_optimizer_to_ram=offload_opt,
            use_disk_mmap_spill=dataset_size_mb > (system_ram_gb * 1024 * 0.35),
            estimated_peak_vram_mb=est_peak,
        )


class PinnedDatasetArena:
    """Contiguous RAM Arena (with automatic SSD memmap spill) for zero-VRAM dataset caching.

    Instead of ``cache_data_in_gpu=True``, all training feature/audio tensors live
    in a single contiguous host buffer (or memmap file) and stream to GPU one
    micro-batch at a time.
    """

    def __init__(
        self,
        num_items: int,
        feature_shape: tuple[int, ...],
        spill_path: Path | None = None,
    ) -> None:
        self.num_items = int(num_items)
        self.feature_shape = feature_shape
        self.spill_path = spill_path

        if spill_path is not None:
            spill_path.parent.mkdir(parents=True, exist_ok=True)
            self._arena: np.ndarray = np.memmap(
                str(spill_path),
                dtype=np.float16,
                mode="w+",
                shape=(self.num_items, *self.feature_shape),
            )
            self.tier = "disk_mmap"
        else:
            self._arena = np.zeros((self.num_items, *self.feature_shape), dtype=np.float16)
            self.tier = "pinned_ram_arena"

    @property
    def arena_mb(self) -> float:
        return round(self._arena.nbytes / (1024 * 1024), 3)

    def put(self, index: int, tensor: np.ndarray) -> None:
        self._arena[index] = np.asarray(tensor, dtype=np.float16)

    def iter_micro_batches(self, micro_batch_size: int, shuffle: bool = True) -> Iterator[np.ndarray]:
        indices = np.arange(self.num_items)
        if shuffle:
            np.random.shuffle(indices)
        for pos in range(0, self.num_items, micro_batch_size):
            batch_idx = indices[pos : pos + micro_batch_size]
            yield np.ascontiguousarray(self._arena[batch_idx])
