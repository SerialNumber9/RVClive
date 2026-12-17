"""Core live-streaming & heterogeneous multi-device components for RVC-Workbench."""

from rvc_workbench.core.confidence_gate import CausalConfidenceGate, ConfidenceGateConfig
from rvc_workbench.core.device_pool import (
    ComputeDevice,
    HeterogeneousChunkScheduler,
    build_topology,
    detect_compute_devices,
)
from rvc_workbench.core.hetero_pipeline import CausalFeatureCache, HeterogeneousExecutor
from rvc_workbench.core.ring_buffer import AudioRingBuffer
from rvc_workbench.core.sola import SOLAMixer
from rvc_workbench.core.vad_gate import VADConfig, VADGate
from rvc_workbench.core.vram_scheduler import LiveVRAMProfile, LiveVRAMScheduler, detect_live_vram_profile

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
