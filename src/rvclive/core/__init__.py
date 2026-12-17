"""Core live-streaming & heterogeneous multi-device components for RVClive."""

from rvclive.core.confidence_gate import CausalConfidenceGate, ConfidenceGateConfig
from rvclive.core.device_pool import (
    ComputeDevice,
    HeterogeneousChunkScheduler,
    build_topology,
    detect_compute_devices,
)
from rvclive.core.hetero_pipeline import CausalFeatureCache, HeterogeneousExecutor
from rvclive.core.ring_buffer import AudioRingBuffer
from rvclive.core.sola import SOLAMixer
from rvclive.core.vad_gate import VADConfig, VADGate
from rvclive.core.vram_scheduler import LiveVRAMProfile, LiveVRAMScheduler, detect_live_vram_profile

__all__ = [
    "AudioRingBuffer",
    "CausalConfidenceGate",
    "ConfidenceGateConfig",
    "ComputeDevice",
    "HeterogeneousChunkScheduler",
    "build_topology",
    "detect_compute_devices",
    "CausalFeatureCache",
    "HeterogeneousExecutor",
    "SOLAMixer",
    "VADConfig",
    "VADGate",
    "LiveVRAMProfile",
    "LiveVRAMScheduler",
    "detect_live_vram_profile",
]
