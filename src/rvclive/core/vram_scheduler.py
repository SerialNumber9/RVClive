"""Live-streaming VRAM profile & residency manager (always resident, FP16 vocoder)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
from typing import Any


@dataclass(frozen=True)
class LiveVRAMProfile:
    tier: str  # "cpu", "live_compact", "live_turbo"
    device: str
    vram_gb: float
    vocoder_dtype: str
    f0_method: str
    recommended_block_ms: int
    faiss_on_cpu: bool
    use_cuda_graph: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_live_vram_profile(override_vram_gb: float | None = None) -> LiveVRAMProfile:
    """Detect GPU memory and pick optimal real-time streaming settings."""
    vram_gb = 0.0
    device = "cpu"

    if override_vram_gb is not None:
        vram_gb = max(0.0, float(override_vram_gb))
        device = "cuda" if vram_gb > 0 else "cpu"
    else:
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                vram_gb = round(props.total_memory / (1024 ** 3), 2)
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
                vram_gb = 8.0
        except Exception:
            device = "cpu"

    if device == "cpu" or vram_gb <= 0:
        return LiveVRAMProfile(
            tier="cpu",
            device="cpu",
            vram_gb=0.0,
            vocoder_dtype="fp32",
            f0_method="fcpe",
            recommended_block_ms=120,
            faiss_on_cpu=True,
            use_cuda_graph=False,
        )

    if vram_gb < 6.0:
        return LiveVRAMProfile(
            tier="live_compact",
            device=device,
            vram_gb=vram_gb,
            vocoder_dtype="fp16",
            f0_method="fcpe",
            recommended_block_ms=100,
            faiss_on_cpu=True,
            use_cuda_graph=True,
        )

    return LiveVRAMProfile(
        tier="live_turbo",
        device=device,
        vram_gb=vram_gb,
        vocoder_dtype="fp16",
        f0_method="fcpe",
        recommended_block_ms=80,
        faiss_on_cpu=True,
        use_cuda_graph=True,
    )


class LiveVRAMScheduler:
    """Keeps the single live RVC engine resident and flushes cache on hot-swap."""

    def __init__(self, profile: LiveVRAMProfile | None = None) -> None:
        self.profile = profile or detect_live_vram_profile()

    def release_vram(self) -> None:
        gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
