"""Offline dataset preprocessing: high-pass clean, VAD silence slicing, and RMS normalization."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, filtfilt


@dataclass(frozen=True)
class DatasetStats:
    source_files: int
    segments_created: int
    total_duration_sec: float
    output_dir: str


def _load_wav(path: Path) -> tuple[np.ndarray, int]:
    sr, data = wavfile.read(str(path))
    if data.dtype == np.int16:
        wav = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        wav = data.astype(np.float32) / 2147483648.0
    else:
        wav = data.astype(np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    return np.clip(wav, -1.0, 1.0).astype(np.float32), int(sr)


def _save_wav(path: Path, wav: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16)
    wavfile.write(str(path), sr, pcm)


class DatasetPreparer:
    """Slices raw recordings into clean, uniform segments for low-VRAM training."""

    def __init__(
        self,
        highpass_hz: float = 80.0,
        silence_threshold_db: float = -40.0,
        min_seg_sec: float = 1.5,
        max_seg_sec: float = 8.0,
    ) -> None:
        self.highpass_hz = highpass_hz
        self.silence_threshold_db = silence_threshold_db
        self.min_seg_sec = min_seg_sec
        self.max_seg_sec = max_seg_sec

    def prepare_directory(self, raw_dir: str | Path, out_dir: str | Path) -> DatasetStats:
        src_root = Path(raw_dir)
        dst_root = Path(out_dir)
        dst_root.mkdir(parents=True, exist_ok=True)

        wav_files = sorted(src_root.glob("*.wav"))
        manifest: list[dict[str, float | str | int]] = []
        total_sec = 0.0
        seg_idx = 0

        for wf in wav_files:
            wav, sr = _load_wav(wf)
            if len(wav) > 32 and self.highpass_hz > 0:
                nyq = 0.5 * sr
                b, a = butter(4, min(max(self.highpass_hz / nyq, 1e-4), 0.95), btype="high")
                wav = filtfilt(b, a, wav).astype(np.float32)

            win = max(1, int(0.05 * sr))
            thresh_rms = 10.0 ** (self.silence_threshold_db / 20.0)
            active_ranges: list[tuple[int, int]] = []
            cur_start: int | None = None

            for pos in range(0, len(wav), win):
                chunk = wav[pos : pos + win]
                rms = float(np.sqrt(np.mean(chunk * chunk) + 1e-12))
                if rms >= thresh_rms:
                    if cur_start is None:
                        cur_start = pos
                else:
                    if cur_start is not None:
                        active_ranges.append((cur_start, pos))
                        cur_start = None
            if cur_start is not None:
                active_ranges.append((cur_start, len(wav)))

            min_samples = int(self.min_seg_sec * sr)
            max_samples = int(self.max_seg_sec * sr)

            for s, e in active_ranges:
                for p in range(s, e, max_samples):
                    sub_end = min(p + max_samples, e)
                    if sub_end - p < min_samples:
                        continue
                    seg = wav[p:sub_end]
                    rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
                    seg = np.clip(seg * (0.1 / max(rms, 1e-6)), -0.98, 0.98).astype(np.float32)

                    seg_name = f"seg_{seg_idx:05d}.wav"
                    seg_path = dst_root / seg_name
                    _save_wav(seg_path, seg, sr)
                    dur = round(len(seg) / float(sr), 3)
                    total_sec += dur
                    manifest.append({"file": seg_name, "sample_rate": sr, "duration_sec": dur})
                    seg_idx += 1

        (dst_root / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return DatasetStats(
            source_files=len(wav_files),
            segments_created=seg_idx,
            total_duration_sec=round(total_sec, 3),
            output_dir=str(dst_root),
        )
