"""Live streaming presets and configuration dataclasses."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


LIVE_PRESETS: dict[str, dict[str, Any]] = {
    "live_balanced": {
        "label": "直播均衡（低延迟 + 因果防电音）",
        "block_ms": 80,
        "context_ms": 160,
        "sola_overlap_ms": 20,
        "sola_search_ms": 10,
        "vad_threshold_db": -42.0,
        "index_rate": 0.55,
        "ema_alpha": 0.45,
        "f0_method": "fcpe",
        "protect": 0.30,
    },
    "live_fast_talk": {
        "label": "语速偏快 / 含糊口语保护",
        "block_ms": 80,
        "context_ms": 160,
        "sola_overlap_ms": 20,
        "sola_search_ms": 10,
        "vad_threshold_db": -40.0,
        "index_rate": 0.30,
        "ema_alpha": 0.35,
        "f0_method": "fcpe",
        "protect": 0.22,
    },
    "live_ultra_low": {
        "label": "极限低延迟（60ms 切片）",
        "block_ms": 60,
        "context_ms": 120,
        "sola_overlap_ms": 15,
        "sola_search_ms": 8,
        "vad_threshold_db": -44.0,
        "index_rate": 0.45,
        "ema_alpha": 0.55,
        "f0_method": "fcpe",
        "protect": 0.33,
    },
}


@dataclass
class LiveStreamConfig:
    sample_rate: int = 16000
    block_ms: int = 80
    context_ms: int = 160
    sola_overlap_ms: int = 20
    sola_search_ms: int = 10
    vad_threshold_db: float = -42.0
    pitch_shift: int = 0
    index_rate: float = 0.55
    use_confidence_gate: bool = True
    ema_alpha: float = 0.45
    protect: float = 0.30
    highpass_hz: float = 85.0
    model_path: Path | None = None
    index_path: Path | None = None


@dataclass
class LiveFrameResult:
    audio_out: Any  # np.ndarray
    vad_active: bool
    rms_db: float
    mean_alpha: float
    sola_offset: int
    latency_ms: float
    overrun: bool
    parallel_saved_ms: float = 0.0
