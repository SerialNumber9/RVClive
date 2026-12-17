"""Lightweight CPU Voice Activity Detection (VAD) gate with hangover hysteresis."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class VADConfig:
    threshold_db: float = -42.0
    hangover_blocks: int = 4  # Keep gate open briefly after speech ends to protect tails
    min_speech_zcr: float = 0.002
    max_speech_zcr: float = 0.45


class VADGate:
    """Sub-millisecond CPU VAD gate that bypasses silence and non-speech mic noise."""

    def __init__(self, config: VADConfig | None = None) -> None:
        self.config = config or VADConfig()
        self._hangover_left = 0

    def reset(self) -> None:
        self._hangover_left = 0

    def is_speech(self, block: np.ndarray) -> tuple[bool, float]:
        """Evaluate whether a live audio block contains active speech.

        Returns:
            Tuple of ``(is_active, rms_db)``.
        """
        wav = np.asarray(block, dtype=np.float32).ravel()
        if len(wav) == 0:
            return False, -100.0

        rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
        rms_db = 20.0 * float(np.log10(max(rms, 1e-6)))

        # Zero-crossing rate helps reject steady DC hum or pure high-freq hiss.
        signs = np.signbit(wav)
        zcr = float(np.mean(signs[1:] != signs[:-1])) if len(wav) > 1 else 0.0

        cfg = self.config
        speech_now = (rms_db >= cfg.threshold_db) and (cfg.min_speech_zcr <= zcr <= cfg.max_speech_zcr)

        if speech_now:
            self._hangover_left = cfg.hangover_blocks
            return True, round(rms_db, 2)

        if self._hangover_left > 0:
            self._hangover_left -= 1
            return True, round(rms_db, 2)

        return False, round(rms_db, 2)
