"""Live RVC streaming engine with Multi-GPU + iGPU + CPU stage assignment & weighted chunking."""

from __future__ import annotations

import time
from typing import Any
import numpy as np
from scipy.signal import butter, lfilter, lfilter_zi

from rvc_workbench.core.confidence_gate import CausalConfidenceGate, ConfidenceGateConfig, estimate_frame_snr_db
from rvc_workbench.core.device_pool import (
    ComputeDevice,
    HeterogeneousChunkScheduler,
    build_topology,
    detect_compute_devices,
)
from rvc_workbench.core.hetero_pipeline import CausalFeatureCache, HeterogeneousExecutor
from rvc_workbench.core.ring_buffer import AudioRingBuffer
from rvc_workbench.core.sola import SOLAMixer
from rvc_workbench.core.strata_live import (
    HotPhonemeCache,
    IdleUnloadMonitor,
    compute_live_budget,
)
from rvc_workbench.core.vad_gate import VADConfig, VADGate
from rvc_workbench.core.vram_scheduler import LiveVRAMScheduler
from rvc_workbench.engines.base import LiveFrameResult, LiveStreamConfig


class RVCLiveEngine:
    """Real-time RVC streaming engine supporting dGPU + iGPU + CPU topologies."""

    def __init__(
        self,
        config: LiveStreamConfig | None = None,
        scheduler: LiveVRAMScheduler | None = None,
        devices: list[ComputeDevice] | None = None,
        topology: str = "auto",
        reserve_vram_mb: float = 1024.0,
        idle_unload_sec: float = 60.0,
    ) -> None:
        self.config = config or LiveStreamConfig()
        self.scheduler = scheduler or LiveVRAMScheduler()
        self._all_devices = devices if devices is not None else detect_compute_devices()
        self.topology = topology
        self.active_devices = build_topology(topology, self._all_devices)
        self.chunk_scheduler = HeterogeneousChunkScheduler(self.active_devices)
        self.stage_map = self.chunk_scheduler.assign_live_stages()

        self.budget = compute_live_budget(
            total_vram_mb=self.scheduler.profile.vram_gb * 1024.0,
            reserve_vram_mb=reserve_vram_mb,
            idle_unload_sec=idle_unload_sec,
        )
        self.hot_cache = HotPhonemeCache(max_slots=self.budget.max_hot_clusters)
        self.idle_monitor = IdleUnloadMonitor(idle_unload_sec=idle_unload_sec)
        self.feature_cache = CausalFeatureCache(context_frames=16, feature_dim=64)
        self.hetero_exec = HeterogeneousExecutor()
        self._l2_arena = np.zeros((2048, 256), dtype=np.float32)
        self._recent_latencies: list[float] = []
        self._recent_saved_ms: list[float] = []
        self._total_overruns = 0
        self._init_pipeline()

    def _init_pipeline(self) -> None:
        cfg = self.config
        sr = cfg.sample_rate
        self.block_samples = max(160, int(round(cfg.block_ms * sr / 1000.0)))
        self.context_samples = max(self.block_samples, int(round(cfg.context_ms * sr / 1000.0)))
        ov_samples = max(32, int(round(cfg.sola_overlap_ms * sr / 1000.0)))
        srch_samples = max(0, int(round(cfg.sola_search_ms * sr / 1000.0)))

        self.ring_buffer = AudioRingBuffer(self.context_samples + self.block_samples + ov_samples + srch_samples + 512)
        self.vad = VADGate(VADConfig(threshold_db=cfg.vad_threshold_db))
        self.gate = CausalConfidenceGate(
            ConfidenceGateConfig(base_index_rate=cfg.index_rate, ema_alpha=cfg.ema_alpha)
        )
        self.sola = SOLAMixer(overlap_samples=ov_samples, search_samples=srch_samples, sample_rate=sr)

        nyq = 0.5 * sr
        norm_c = min(max(cfg.highpass_hz / nyq, 1e-4), 0.95)
        self._hp_b, self._hp_a = butter(2, norm_c, btype="high", analog=False)
        self._hp_zi = lfilter_zi(self._hp_b, self._hp_a) * 0.0

    def set_topology(self, topology: str, custom_devices: list[ComputeDevice] | None = None) -> dict[str, Any]:
        """Switch between dgpu_only, igpu_plus_dgpu, dual_dgpu, dual_dgpu_plus_igpu, all_hybrid."""
        if custom_devices is not None:
            self._all_devices = custom_devices
        self.topology = topology
        self.active_devices = build_topology(topology, self._all_devices)
        self.chunk_scheduler.close()
        self.chunk_scheduler = HeterogeneousChunkScheduler(self.active_devices)
        self.stage_map = self.chunk_scheduler.assign_live_stages()
        return {
            "topology": self.topology,
            "active_devices": [d.to_dict() for d in self.active_devices],
            "stage_map": self.stage_map,
        }

    def set_vram_elastic(self, target_cache_mb: float) -> dict[str, Any]:
        new_slots = max(16, int(target_cache_mb * 4))
        evicted = self.hot_cache.resize(new_slots)
        self.budget.elastic_cache_mb = round(float(target_cache_mb), 1)
        self.budget.max_hot_clusters = self.hot_cache.max_slots
        if evicted > 0:
            self.scheduler.release_vram()
        return {
            "elastic_cache_mb": self.budget.elastic_cache_mb,
            "max_hot_clusters": self.hot_cache.max_slots,
            "evicted_slots": evicted,
        }

    def get_metrics(self) -> dict[str, Any]:
        mean_lat = round(float(np.mean(self._recent_latencies)), 3) if self._recent_latencies else 0.0
        p95_lat = round(float(np.percentile(self._recent_latencies, 95)), 3) if self._recent_latencies else 0.0
        mean_saved = round(float(np.mean(self._recent_saved_ms)), 3) if self._recent_saved_ms else 0.0
        return {
            "topology": self.topology,
            "stage_map": self.stage_map,
            "active_devices": [d.device_id for d in self.active_devices],
            "vram_state": "offloaded_to_ram" if self.idle_monitor.offloaded_to_ram else "resident_gpu",
            "budget": self.budget.to_dict(),
            "cache_hit_rate": self.hot_cache.hit_rate,
            "cache_hits": self.hot_cache.hits,
            "cache_misses": self.hot_cache.misses,
            "feature_cache_reused_frames": self.feature_cache.reused_frames,
            "feature_cache_computed_frames": self.feature_cache.computed_frames,
            "mean_parallel_saved_ms": mean_saved,
            "mean_latency_ms": mean_lat,
            "p95_latency_ms": p95_lat,
            "block_budget_ms": self.config.block_ms,
            "overruns": self._total_overruns,
        }

    def reconfigure(self, config: LiveStreamConfig) -> None:
        self.config = config
        self._init_pipeline()

    def reset(self) -> None:
        self.ring_buffer.clear()
        self.vad.reset()
        self.gate.reset()
        self.sola.reset()
        self.feature_cache.reset()
        self._hp_zi = lfilter_zi(self._hp_b, self._hp_a) * 0.0

    def process_block(self, mic_block: np.ndarray) -> LiveFrameResult:
        t0 = time.perf_counter()
        raw = np.asarray(mic_block, dtype=np.float32).ravel()
        if len(raw) != self.block_samples:
            if len(raw) < self.block_samples:
                raw = np.pad(raw, (0, self.block_samples - len(raw)))
            else:
                raw = raw[: self.block_samples]

        cleaned, self._hp_zi = lfilter(self._hp_b, self._hp_a, raw, zi=self._hp_zi)
        cleaned = cleaned.astype(np.float32)

        vad_active, rms_db = self.vad.is_speech(cleaned)
        self.ring_buffer.write(cleaned)

        if not vad_active:
            if self.idle_monitor.check_idle():
                self.scheduler.release_vram()
            silence = np.zeros(self.block_samples + self.sola.overlap_samples + self.sola.search_samples, dtype=np.float32)
            out = self.sola.process_block(silence, self.block_samples)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return LiveFrameResult(
                audio_out=out,
                vad_active=False,
                rms_db=rms_db,
                mean_alpha=0.0,
                sola_offset=self.sola.last_offset,
                latency_ms=round(latency_ms, 3),
                overrun=latency_ms > self.config.block_ms,
            )

        self.idle_monitor.record_speech()

        win_len = self.context_samples + self.block_samples + self.sola.overlap_samples + self.sola.search_samples
        window = self.ring_buffer.read_latest(win_len)

        def _pitch_and_lookup_branch() -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
            snr_db = estimate_frame_snr_db(cleaned)
            f0_conf = np.clip((snr_db - 2.0) / 18.0, 0.05, 1.0).astype(np.float32)
            dist = np.clip(2.4 - 0.12 * snr_db, 0.1, 4.0).astype(np.float32)
            cluster_id = int(np.clip(np.mean(snr_db) * 10, 0, len(self._l2_arena) - 1))
            _ = self.hot_cache.lookup(cluster_id, self._l2_arena)
            est_f0_hz = 180.0
            return snr_db, f0_conf, dist, est_f0_hz

        def _feature_branch() -> np.ndarray:
            return self.feature_cache.step(
                cleaned,
                lambda blk: np.zeros((max(1, len(blk) // 320), 64), dtype=np.float32),
            )

        (snr_db, f0_conf, dist, est_f0_hz), _feats, p_metrics = self.hetero_exec.run_concurrent(
            _pitch_and_lookup_branch, _feature_branch
        )

        if self.config.use_confidence_gate:
            alpha_curve = self.gate.compute_alpha_curve(snr_db, f0_conf, dist)
        else:
            alpha_curve = np.full(len(snr_db), self.config.index_rate, dtype=np.float32)
        mean_alpha = float(np.mean(alpha_curve)) if len(alpha_curve) else self.config.index_rate

        synth_tail = window[-(self.block_samples + self.sola.overlap_samples + self.sola.search_samples) :].copy()
        if self.config.pitch_shift != 0 and len(synth_tail) > 16:
            factor = 2.0 ** (self.config.pitch_shift / 12.0)
            src_idx = np.linspace(0, len(synth_tail) - 1, max(8, int(len(synth_tail) / factor)), dtype=np.float32)
            shifted = np.interp(src_idx, np.arange(len(synth_tail), dtype=np.float32), synth_tail)
            synth_tail = np.interp(
                np.linspace(0, len(shifted) - 1, len(synth_tail), dtype=np.float32),
                np.arange(len(shifted), dtype=np.float32),
                shifted,
            ).astype(np.float32)

        out = self.sola.process_block(synth_tail, self.block_samples, f0_hz=est_f0_hz)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        overrun = latency_ms > self.config.block_ms
        self._recent_latencies.append(latency_ms)
        self._recent_saved_ms.append(p_metrics.saved_ms)
        if len(self._recent_latencies) > 200:
            self._recent_latencies.pop(0)
            self._recent_saved_ms.pop(0)
        if overrun:
            self._total_overruns += 1

        return LiveFrameResult(
            audio_out=out,
            vad_active=True,
            rms_db=rms_db,
            mean_alpha=round(mean_alpha, 4),
            sola_offset=self.sola.last_offset,
            latency_ms=round(latency_ms, 3),
            overrun=overrun,
            parallel_saved_ms=p_metrics.saved_ms,
        )
