"""Causal frame-level Confidence-Gated Dynamic Retrieval for live streaming RVC.

Unlike offline bidirectional Gaussian smoothing, this implementation uses a
strictly causal Exponential Moving Average (EMA) carried across consecutive
streaming blocks—adding 0 ms of future lookahead latency.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ConfidenceGateConfig:
    base_index_rate: float = 0.65
    min_index_rate: float = 0.05
    max_index_rate: float = 0.80
    snr_threshold_db: float = 8.0
    snr_scale_db: float = 4.0
    distance_decay: float = 0.35
    w_snr: float = 0.35
    w_f0: float = 0.35
    w_retrieval: float = 0.30
    ema_alpha: float = 0.45  # Causal smoothing factor in (0, 1]; higher = faster reaction


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class CausalConfidenceGate:
    """Stateful causal per-frame retrieval gate with zero future lookahead."""

    def __init__(self, config: ConfidenceGateConfig | None = None) -> None:
        self.config = config or ConfidenceGateConfig()
        self._prev_combined: float | None = None

    def reset(self) -> None:
        self._prev_combined = None

    def compute_alpha_curve(
        self,
        local_snr_db: np.ndarray,
        f0_confidence: np.ndarray,
        retrieval_distances: np.ndarray,
    ) -> np.ndarray:
        """Compute causal per-frame retrieval weights ``alpha(t)`` for a live block."""
        cfg = self.config
        snr = np.asarray(local_snr_db, dtype=np.float32)
        f0_conf = np.clip(np.asarray(f0_confidence, dtype=np.float32), 1e-4, 1.0)
        dist = np.maximum(np.asarray(retrieval_distances, dtype=np.float32), 0.0)

        if not (snr.shape == f0_conf.shape == dist.shape) or snr.ndim != 1:
            raise ValueError("All input confidence signals must be 1D arrays with identical length.")

        c_snr = np.clip(_sigmoid((snr - cfg.snr_threshold_db) / max(cfg.snr_scale_db, 1e-3)), 1e-4, 1.0)
        c_ret = np.clip(np.exp(-cfg.distance_decay * dist), 1e-4, 1.0)
        raw = (c_snr ** cfg.w_snr) * (f0_conf ** cfg.w_f0) * (c_ret ** cfg.w_retrieval)

        smoothed = np.empty_like(raw, dtype=np.float32)
        ema = float(np.clip(cfg.ema_alpha, 0.01, 1.0))
        prev = float(raw[0]) if self._prev_combined is None else self._prev_combined

        for i in range(len(raw)):
            prev = ema * float(raw[i]) + (1.0 - ema) * prev
            smoothed[i] = prev
        self._prev_combined = prev

        alpha = cfg.base_index_rate * smoothed
        return np.clip(alpha, cfg.min_index_rate, cfg.max_index_rate).astype(np.float32)

    def blend_features(
        self,
        source_features: np.ndarray,
        retrieved_features: np.ndarray,
        alpha_curve: np.ndarray,
    ) -> np.ndarray:
        src = np.asarray(source_features, dtype=np.float32)
        ret = np.asarray(retrieved_features, dtype=np.float32)
        alpha = np.asarray(alpha_curve, dtype=np.float32)[:, None]

        if src.shape != ret.shape or src.ndim != 2:
            raise ValueError("source_features and retrieved_features must be 2D arrays with equal shape.")
        if alpha.shape[0] != src.shape[0]:
            raise ValueError("alpha_curve length must match feature frame count T.")

        return ((1.0 - alpha) * src + alpha * ret).astype(np.float32)


def estimate_frame_snr_db(
    audio: np.ndarray,
    hop_length: int = 160,
    frame_length: int = 512,
    noise_floor_rms: float = 1e-3,
) -> np.ndarray:
    """Fast streaming frame-level SNR estimate against a calibrated mic noise floor."""
    wav = np.asarray(audio, dtype=np.float32).ravel()
    if len(wav) < frame_length:
        wav = np.pad(wav, (0, frame_length - len(wav)))

    num_frames = 1 + (len(wav) - frame_length) // hop_length
    energies = np.empty(num_frames, dtype=np.float32)
    for i in range(num_frames):
        seg = wav[i * hop_length : i * hop_length + frame_length]
        energies[i] = float(np.mean(seg * seg) + 1e-10)

    floor_energy = max(noise_floor_rms ** 2, 1e-10)
    return (10.0 * np.log10(np.maximum(energies / floor_energy, 1e-4))).astype(np.float32)
