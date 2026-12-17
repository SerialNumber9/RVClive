"""Direct local audio I/O loop (ASIO / WASAPI / PortAudio) bypassing WebSocket overhead."""

from __future__ import annotations

import numpy as np

from rvc_workbench.engines.base import LiveFrameResult
from rvc_workbench.engines.rvc_live_engine import RVCLiveEngine


class LocalAudioLoop:
    """Zero-serialization direct callback bridge between soundcard and RVCLiveEngine."""

    def __init__(self, engine: RVCLiveEngine) -> None:
        self.engine = engine
        self._stream = None
        self.running = False

    def simulate_callback(self, indata: np.ndarray) -> tuple[np.ndarray, LiveFrameResult]:
        """Deterministic callback entry point (also used by PortAudio stream)."""
        mono = indata[:, 0] if indata.ndim > 1 else indata
        res = self.engine.process_block(mono)
        out = res.audio_out.reshape(-1, 1) if indata.ndim > 1 else res.audio_out
        return out, res

    def start(self, input_device: int | None = None, output_device: int | None = None) -> None:
        """Start real-time sounddevice stream (requires ``pip install sounddevice``)."""
        try:
            import sounddevice as sd  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "sounddevice is not installed. Run `pip install -e '.[live-audio]'` for direct ASIO/WASAPI I/O."
            ) from exc

        def _callback(indata: np.ndarray, outdata: np.ndarray, frames: int, time_info: object, status: object) -> None:
            out, _ = self.simulate_callback(indata)
            outdata[: len(out), 0] = out[:frames].ravel()

        self._stream = sd.Stream(
            samplerate=self.engine.config.sample_rate,
            blocksize=self.engine.block_samples,
            device=(input_device, output_device),
            channels=1,
            dtype="float32",
            latency="low",
            callback=_callback,
        )
        self._stream.start()
        self.running = True

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self.running = False
