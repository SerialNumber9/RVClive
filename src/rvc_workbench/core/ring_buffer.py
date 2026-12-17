"""Pre-allocated circular audio buffer for steady-state streaming."""

from __future__ import annotations

import numpy as np


class AudioRingBuffer:
    """Fixed-capacity 1D float32 circular buffer with zero runtime reallocation."""

    def __init__(self, capacity_samples: int) -> None:
        if capacity_samples <= 0:
            raise ValueError("capacity_samples must be positive.")
        self.capacity = int(capacity_samples)
        self._buf = np.zeros(self.capacity, dtype=np.float32)
        self._write_pos = 0
        self._total_written = 0

    @property
    def total_written(self) -> int:
        return self._total_written

    def write(self, samples: np.ndarray) -> None:
        """Append 1D float32 audio samples into the ring buffer."""
        data = np.asarray(samples, dtype=np.float32).ravel()
        n = len(data)
        if n == 0:
            return
        if n >= self.capacity:
            self._buf[:] = data[-self.capacity :]
            self._write_pos = 0
            self._total_written += n
            return

        end = self._write_pos + n
        if end <= self.capacity:
            self._buf[self._write_pos : end] = data
        else:
            first = self.capacity - self._write_pos
            self._buf[self._write_pos :] = data[:first]
            self._buf[: n - first] = data[first:]
        self._write_pos = end % self.capacity
        self._total_written += n

    def read_latest(self, num_samples: int) -> np.ndarray:
        """Return the most recent ``num_samples`` in chronological order."""
        if num_samples <= 0:
            return np.zeros(0, dtype=np.float32)
        n = min(int(num_samples), self.capacity)
        start = (self._write_pos - n) % self.capacity
        if start < self._write_pos:
            return self._buf[start : self._write_pos].copy()
        if n == self.capacity and self._write_pos == 0:
            return self._buf.copy()
        return np.concatenate((self._buf[start:], self._buf[: self._write_pos])).astype(np.float32)

    def clear(self) -> None:
        self._buf.fill(0.0)
        self._write_pos = 0
        self._total_written = 0
