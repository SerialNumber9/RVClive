"""Native multi-GPU + iGPU + CPU heterogeneous device pool & weighted chunk scheduler.

Supports flexible topologies requested by local workstations:
- dgpu_only: Single discrete GPU
- igpu_plus_dgpu: Integrated GPU (DirectML/OpenVINO/MPS) + Discrete GPU
- dual_dgpu: Dual Discrete GPUs
- dual_dgpu_plus_igpu: Dual Discrete GPUs + Integrated GPU
- all_hybrid: Dual Discrete GPUs + Integrated GPU + CPU working concurrently
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any, Callable, TypeVar
import numpy as np

T = TypeVar("T")


@dataclass
class ComputeDevice:
    device_id: str  # e.g. "cuda:0", "cuda:1", "igpu:dml:0", "cpu:0"
    kind: str  # "dgpu" | "igpu" | "cpu"
    backend: str  # "cuda" | "directml" | "openvino" | "mps" | "onnx_cpu"
    name: str
    vram_mb: float
    compute_weight: float  # Relative throughput weight for chunk distribution
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_compute_devices() -> list[ComputeDevice]:
    """Probe available CUDA dGPUs, DirectML/MPS iGPUs, and CPU."""
    devices: list[ComputeDevice] = []

    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                vram_mb = round(props.total_memory / (1024 ** 2), 1)
                devices.append(
                    ComputeDevice(
                        device_id=f"cuda:{idx}",
                        kind="dgpu",
                        backend="cuda",
                        name=props.name,
                        vram_mb=vram_mb,
                        compute_weight=max(4.0, round(vram_mb / 2048.0, 2)),
                    )
                )
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            devices.append(
                ComputeDevice(
                    device_id="mps:0",
                    kind="igpu",
                    backend="mps",
                    name="Apple Silicon Unified GPU",
                    vram_mb=8192.0,
                    compute_weight=4.0,
                )
            )
    except Exception:
        pass

    # Probe ONNX Runtime DirectML / OpenVINO for Windows/Intel/AMD iGPU acceleration.
    try:
        import onnxruntime as ort  # type: ignore

        providers = ort.get_available_providers()
        if "DmlExecutionProvider" in providers:
            devices.append(
                ComputeDevice(
                    device_id="igpu:dml:0",
                    kind="igpu",
                    backend="directml",
                    name="Integrated / Secondary GPU (DirectML)",
                    vram_mb=2048.0,
                    compute_weight=1.8,
                )
            )
        elif "OpenVINOExecutionProvider" in providers:
            devices.append(
                ComputeDevice(
                    device_id="igpu:ov:0",
                    kind="igpu",
                    backend="openvino",
                    name="Intel Integrated GPU (OpenVINO)",
                    vram_mb=2048.0,
                    compute_weight=1.8,
                )
            )
    except Exception:
        pass

    devices.append(
        ComputeDevice(
            device_id="cpu:0",
            kind="cpu",
            backend="onnx_cpu",
            name="Host Multi-Core CPU (SIMD/ONNX)",
            vram_mb=0.0,
            compute_weight=1.0,
        )
    )
    return devices


def build_topology(
    topology: str,
    devices: list[ComputeDevice] | None = None,
) -> list[ComputeDevice]:
    """Select or synthesize a device topology for heterogeneous execution."""
    pool = devices if devices is not None else detect_compute_devices()
    if topology == "auto":
        return [d for d in pool if d.enabled]

    # When user explicitly requests a multi-device topology on a single-device
    # dev machine, keep real devices first and filter by requested kinds.
    dgpus = [d for d in pool if d.kind == "dgpu"]
    igpus = [d for d in pool if d.kind == "igpu"]
    cpus = [d for d in pool if d.kind == "cpu"]

    selected: list[ComputeDevice] = []
    if topology == "dgpu_only":
        selected = dgpus[:1]
    elif topology == "igpu_plus_dgpu":
        selected = dgpus[:1] + igpus[:1]
    elif topology == "dual_dgpu":
        selected = dgpus[:2]
    elif topology == "dual_dgpu_plus_igpu":
        selected = dgpus[:2] + igpus[:1]
    elif topology == "all_hybrid":
        selected = dgpus[:2] + igpus[:1] + cpus[:1]
    else:
        raise ValueError(f"Unknown topology: {topology}")

    return selected if selected else cpus[:1]


class HeterogeneousChunkScheduler:
    """Dispatches pipeline stages and weighted audio chunks across dGPU + iGPU + CPU."""

    def __init__(self, devices: list[ComputeDevice] | None = None) -> None:
        self.devices = [d for d in (devices or detect_compute_devices()) if d.enabled]
        if not self.devices:
            self.devices = [
                ComputeDevice("cpu:0", "cpu", "onnx_cpu", "Host CPU", 0.0, 1.0)
            ]
        self._pool = ThreadPoolExecutor(
            max_workers=max(2, len(self.devices)),
            thread_name_prefix="rvc-multi-dev",
        )

    def assign_live_stages(self) -> dict[str, str]:
        """Map live RVC stages onto distinct devices so all compute units run in parallel.

        - vocoder_synth -> strongest dGPU (cuda:0)
        - feature_extract -> secondary dGPU (cuda:1) or iGPU, else dGPU0
        - pitch_f0 / faiss_lookup / sola -> CPU (or iGPU if spare)
        """
        dgpus = [d for d in self.devices if d.kind == "dgpu"]
        igpus = [d for d in self.devices if d.kind == "igpu"]
        cpus = [d for d in self.devices if d.kind == "cpu"]

        vocoder_dev = dgpus[0] if dgpus else (igpus[0] if igpus else self.devices[0])
        if len(dgpus) >= 2:
            feat_dev = dgpus[1]
        elif igpus:
            feat_dev = igpus[0]
        else:
            feat_dev = vocoder_dev

        cpu_dev = cpus[0] if cpus else self.devices[-1]
        return {
            "vocoder_synth": vocoder_dev.device_id,
            "feature_extract": feat_dev.device_id,
            "pitch_f0": igpus[0].device_id if (len(dgpus) >= 2 and igpus) else cpu_dev.device_id,
            "faiss_lookup": cpu_dev.device_id,
            "sola_splice": cpu_dev.device_id,
        }

    def dispatch_chunks(
        self,
        chunks: list[np.ndarray],
        worker_fn: Callable[[np.ndarray, ComputeDevice], T],
    ) -> tuple[list[T], dict[str, int]]:
        """Distribute chunks across all active devices weighted by ``compute_weight``."""
        if not chunks:
            return [], {}

        weights = np.array([max(0.1, d.compute_weight) for d in self.devices], dtype=np.float32)
        probs = weights / np.sum(weights)
        cumulative = np.cumsum(probs)

        assignments: list[ComputeDevice] = []
        counts: dict[str, int] = {d.device_id: 0 for d in self.devices}
        n = len(chunks)
        for i in range(n):
            pos = (i + 0.5) / n
            dev_idx = int(np.searchsorted(cumulative, pos, side="left"))
            dev_idx = min(dev_idx, len(self.devices) - 1)
            dev = self.devices[dev_idx]
            assignments.append(dev)
            counts[dev.device_id] += 1

        futures = [
            self._pool.submit(worker_fn, chunk, dev)
            for chunk, dev in zip(chunks, assignments)
        ]
        results = [f.result() for f in futures]
        return results, counts

    def close(self) -> None:
        self._pool.shutdown(wait=False)
