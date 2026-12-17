"""SOLA (Synchronized Overlap-Add) phase-aligned mixer with optional F0-guided fast search."""

from __future__ import annotations

import numpy as np


class SOLAMixer:
    """Aligns phase at short chunk boundaries via normalized cross-correlation."""

    def __init__(self, overlap_samples: int = 320, search_samples: int = 160, sample_rate: int = 16000) -> None:
        if overlap_samples <= 0 or search_samples < 0:
            raise ValueError("overlap_samples must be > 0 and search_samples >= 0.")
        self.overlap_samples = int(overlap_samples)
        self.search_samples = int(search_samples)
        self.sample_rate = int(sample_rate)
        self._tail = np.zeros(self.overlap_samples, dtype=np.float32)

        fade = np.linspace(0.0, np.pi, self.overlap_samples, dtype=np.float32)
        self._fade_in = 0.5 * (1.0 - np.cos(fade))
        self._fade_out = 1.0 - self._fade_in
        self._last_offset = 0
        self._last_search_width = 0

    @property
    def last_offset(self) -> int:
        return self._last_offset

    @property
    def last_search_width(self) -> int:
        return self._last_search_width

    def reset(self) -> None:
        self._tail.fill(0.0)
        self._last_offset = 0
        self._last_search_width = 0

    def process_block(
        self,
        new_block: np.ndarray,
        block_size: int,
        f0_hz: float | None = None,
    ) -> np.ndarray:
        """Stitch ``new_block`` into a ``block_size`` output.

        When ``f0_hz`` is provided for voiced speech, narrows the correlation
        search window around one pitch period ``T0 = fs / f0`` to cut CPU time.
        """
        buf = np.asarray(new_block, dtype=np.float32).ravel()
        ov = self.overlap_samples
        max_srch = min(self.search_samples, max(0, len(buf) - block_size - ov))

        if f0_hz is not None and f0_hz > 50.0 and max_srch > 16:
            pitch_period = int(round(self.sample_rate / float(f0_hz)))
            srch = min(max_srch, max(16, pitch_period))
        else:
            srch = max_srch

        self._last_search_width = srch
        best_offset = 0
        if srch > 0 and np.any(self._tail):
            ref = self._tail
            ref_norm = float(np.sqrt(np.sum(ref * ref)) + 1e-9)
            best_score = -1e9
            for d in range(srch + 1):
                cand = buf[d : d + ov]
                cand_norm = float(np.sqrt(np.sum(cand * cand)) + 1e-9)
                score = float(np.dot(ref, cand)) / (ref_norm * cand_norm)
                if score > best_score:
                    best_score = score
                    best_offset = d

        self._last_offset = best_offset
        aligned = buf[best_offset:]
        if len(aligned) < block_size + ov:
            aligned = np.pad(aligned, (0, block_size + ov - len(aligned)))

        out = aligned[:block_size].copy()
        out[:ov] = self._tail * self._fade_out + aligned[:ov] * self._fade_in
        self._tail = aligned[block_size : block_size + ov].copy()
        return out.astype(np.float32)
