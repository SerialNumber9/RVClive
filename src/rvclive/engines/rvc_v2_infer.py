"""Open-source RVC v1/v2 (.pth + .index) checkpoint inspector & real PyTorch GPU inference worker.

Runs full RVC v2 neural voice conversion:
  16 kHz sliding context -> ContentVec/HuBERT (768-dim) -> FAISS .index retrieval
  -> torchfcpe F0 pitch -> SynthesizerTrnMs768NSFsid (FP16 CUDA) -> 16/48 kHz output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys
from typing import Any

import numpy as np
from scipy.signal import resample_poly
from scipy.fft import rfft, irfft
from scipy.ndimage import maximum_filter1d, uniform_filter1d


def inspect_rvc_checkpoint(pth_path: str | Path) -> dict[str, Any]:
    """Inspect a community RVC .pth file and return version/sr/f0 metadata."""
    path = Path(pth_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    info: dict[str, Any] = {
        "path": str(path),
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "version": "v2",
        "sample_rate": 40000,
        "f0": True,
        "torch_available": False,
        "valid_rvc": False,
    }
    try:
        import torch  # type: ignore

        info["torch_available"] = True
        ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
        if isinstance(ckpt, dict):
            ver = str(ckpt.get("version", "v2"))
            sr_raw = ckpt.get("sr", 40000)
            if isinstance(sr_raw, str):
                sr = int(sr_raw.lower().replace("k", "000"))
            else:
                sr = int(sr_raw)
            info["version"] = ver
            info["sample_rate"] = sr
            info["f0"] = bool(ckpt.get("f0", 1))
            info["valid_rvc"] = "weight" in ckpt or "config" in ckpt
    except ImportError:
        info["note"] = "PyTorch not installed; install `pip install -e \".[gpu-cu128]\"` for neural inference."
    except Exception as exc:
        info["note"] = f"Checkpoint inspect warning: {exc}"
    return info


def _f0_to_coarse(f0: np.ndarray, f0_min: float = 50.0, f0_max: float = 1100.0) -> np.ndarray:
    f0_mel_min = 1127.0 * np.log(1.0 + f0_min / 700.0)
    f0_mel_max = 1127.0 * np.log(1.0 + f0_max / 700.0)
    f0_mel = 1127.0 * np.log(1.0 + np.maximum(f0, 0.0) / 700.0)
    voiced = f0_mel > 0
    f0_mel[voiced] = (f0_mel[voiced] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
    f0_mel[f0_mel <= 1.0] = 1.0
    f0_mel[f0_mel > 255.0] = 255.0
    return np.rint(f0_mel).astype(np.int64)


def _air_mask(clean: np.ndarray, f0: np.ndarray) -> np.ndarray:
    """Estimate sustained aperiodic energy on the 10 ms pitch grid at 16 kHz."""
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(clean, 320), 640)[::160][:len(f0)]
    frames = frames - frames.mean(axis=1, keepdims=True)
    corr = irfft(np.abs(rfft(frames, 1280)) ** 2)
    strength = corr[:, 32:268].max(axis=1) / np.maximum(corr[:, 0], 1e-8)
    # FCPE can hallucinate a note on an inhale. Require periodic evidence too.
    limit = np.where(f0 > 0, 0.53, 0.68)
    voiced = np.clip((strength - limit + 0.18) / 0.18, 0, 1)
    # Protect consonants and transitions near a voiced syllable.
    guard = maximum_filter1d(voiced, 5, mode="nearest")
    return uniform_filter1d(1 - guard, 5, mode="nearest").astype(np.float32)


def _render_air(mic, model, hop, rng):
    """Noise vocoder with broad spectral envelopes, no dry speech passthrough."""
    width = 2 * hop
    window = np.hanning(width).astype(np.float32)

    def envelope(signal):
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(signal, hop), width)[::hop]
        # Smooth across roughly 750 Hz to remove individual harmonics.
        bands = uniform_filter1d(np.abs(rfft(frames * window)), 15, axis=1)
        return bands / np.maximum(bands.max(axis=1, keepdims=True), 1e-7)

    source = envelope(mic)
    target = envelope(model)
    shape = source ** 0.6 * (0.04 + target) ** 0.4
    shape[:, :3] = 0
    noise = rng.standard_normal((len(shape), width), dtype=np.float32)
    frames = irfft(rfft(noise) * shape)
    frames /= np.maximum(frames.std(axis=1, keepdims=True), 1e-6)
    air = np.zeros(len(mic) + width, dtype=np.float32)
    for i, frame in enumerate(frames):
        air[i * hop:i * hop + width] += frame * window
    return air[hop:hop + len(mic)]


class _Replay:
    """Capture one fixed shape per CUDA stage after eager kernel warmup."""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.steps = 0
        self.graph = None

    def __call__(self, fn, *args):
        self.steps += 1
        if not self.enabled or self.steps < 4:
            return fn(*args)
        import torch

        if self.graph is None:
            self.inputs = tuple(t.clone() for t in args)
            try:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    self.output = fn(*self.inputs)
                self.graph = graph
            except RuntimeError as exc:
                self.enabled = False
                print(f"Graph unavailable, using eager mode: {exc}", file=sys.stderr)
                return fn(*args)
        if any(dst.shape != src.shape for dst, src in zip(self.inputs, args)):
            return fn(*args)
        for dst, src in zip(self.inputs, args):
            dst.copy_(src)
        self.graph.replay()
        return self.output


class RVCv2InferenceSession:
    """Full PyTorch GPU RVC v2 streaming inference session (ContentVec + FCPE + FAISS + HiFi-GAN)."""

    def __init__(
        self,
        model_path: str | Path,
        index_path: str | Path | None = None,
        device: str = "auto",
        pitch_shift: int = 0,
        index_rate: float = 0.35,
        io_sample_rate: int = 48000,
    ) -> None:
        import torch  # type: ignore
        from transformers import HubertModel  # type: ignore
        import torchfcpe  # type: ignore
        from rvclive.engines.rvc_v2_models import SynthesizerTrnMs768NSFsid

        self.model_path = Path(model_path)
        self.index_path = Path(index_path) if index_path else None
        self.pitch_shift = int(pitch_shift)
        self.index_rate = float(index_rate)
        self.meta = {"path": str(self.model_path)}

        if device == "auto":
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.is_half = self.device.startswith("cuda")
        self.dtype = torch.float16 if self.is_half else torch.float32

        # 1. Load RVC v2 Synthesizer (SynthesizerTrnMs768NSFsid)
        ckpt = torch.load(str(self.model_path), map_location="cpu", weights_only=True)
        self.target_sr = int(ckpt["config"][-1])
        if ckpt.get("version", "v2") != "v2" or not int(ckpt.get("f0", 1)):
            raise ValueError("Only RVC v2 F0 checkpoints are supported")
        self.meta.update(sample_rate=self.target_sr, version="v2", f0=True)
        self.net_g = SynthesizerTrnMs768NSFsid(*ckpt["config"])
        missing, _ = self.net_g.load_state_dict(ckpt["weight"], strict=False)
        if missing:
            raise ValueError(f"Incomplete RVC v2 F0 weights: {missing[:3]}")
        del ckpt
        for module in self.net_g.modules():
            if hasattr(module, "weight_g"):
                torch.nn.utils.remove_weight_norm(module)
        self.net_g = self.net_g.to(self.device, dtype=self.dtype)
        if self.is_half:
            self.net_g = self.net_g.half()
        self.net_g.eval()

        # Packaged Windows workers never resolve weights from a shared cache.
        local = Path(sys.executable).parent / "contentvec"
        source = str(local) if local.is_dir() else "lengyue233/content-vec-best"
        self.hubert = HubertModel.from_pretrained(
            source, local_files_only=True, use_safetensors=True,
        ).to(self.device, dtype=self.dtype)
        self.hubert.eval()

        # 3. Load torchfcpe fast F0 extractor
        self.fcpe = torchfcpe.spawn_bundled_infer_model(device=self.device)

        # Keep retrieval on the CPU. IVF searches avoid a second copy of the
        # complete training set in VRAM and cap query memory at eight neighbours.
        self.index = None
        self.index_bytes = 0
        if self.index_path and self.index_rate > 0:
            import faiss
            faiss.omp_set_num_threads(2)
            import psutil
            process = psutil.Process()
            before = process.memory_info().rss
            if sys.platform == "win32" and not str(self.index_path).isascii():
                # FAISS uses narrow filenames on Windows. Stream via Python's Unicode file API.
                with self.index_path.open("rb") as stream:
                    reader = faiss.PyCallbackIOReader(stream.read)
                    index = faiss.read_index(reader)
            else:
                index = faiss.read_index(str(self.index_path))
            self.index_bytes = max(0, process.memory_info().rss - before)
            if index.d != 768 or index.ntotal == 0:
                raise ValueError("Expected a non-empty 768-dimensional v2 index")
            self.index = index

        # Autotuning can block the capture queue for seconds on first speech.
        if self.is_half:
            torch.backends.cudnn.benchmark = False
        self.io_sr = int(io_sample_rate)
        self.ctx_io = np.zeros(round(self.io_sr * 0.80), dtype=np.float32)
        self.encode_graph = _Replay(self.is_half)
        self.decode_graph = _Replay(self.is_half)
        self.air_rng = np.random.default_rng()
        self.floor = 0.00012
        self.fade_len = self.io_sr // 50
        fade = np.linspace(0.0, np.pi, self.fade_len, dtype=np.float32)
        self.fade_in = 0.5 * (1.0 - np.cos(fade))
        self.fade_out = 1.0 - self.fade_in
        self.prev_tail = np.zeros(self.fade_len, dtype=np.float32)
        self.backend = f"pytorch_rvc_v2_{self.device}"

    def process_block(self, audio_in: np.ndarray) -> np.ndarray:
        """Convert a streaming float32 block (48 kHz WASAPI) into target voice cleanly."""
        import torch  # type: ignore

        wav = np.asarray(audio_in, dtype=np.float32).ravel()
        n = len(wav)
        if n == 0:
            return wav
        # Update 48 kHz sliding context
        if n >= len(self.ctx_io):
            self.ctx_io[:] = wav[-len(self.ctx_io) :]
        else:
            self.ctx_io[:-n] = self.ctx_io[n:]
            self.ctx_io[-n:] = wav

        # Keep silence on the timeline. Never normalize mic hiss to full volume.
        if np.max(np.abs(self.ctx_io[-(n + self.io_sr // 6):])) < 1e-5:
            self.prev_tail.fill(0)
            return np.zeros_like(wav)

        with torch.inference_mode():
            clean = resample_poly(self.ctx_io, 16000, self.io_sr).astype(np.float32)
            # Restore headroom for quiet microphones without boosting silence indefinitely.
            level = np.sqrt(np.mean(clean ** 2))
            clean *= np.clip(0.045 / max(level, 1e-6), 0.4, 18.0)
            np.clip(clean, -1, 1, out=clean)
            ctx_16k_t = torch.from_numpy(clean).to(self.device)
            feats_in = ctx_16k_t.unsqueeze(0).to(dtype=self.dtype)
            feats = self.encode_graph(lambda x: self.hubert(x).last_hidden_state, feats_in)
            p_len = feats.shape[1] * 2
            # FCPE F0 extraction on CUDA GPU
            f0_t = self.fcpe.infer(
                ctx_16k_t.unsqueeze(0).unsqueeze(-1),
                sr=16000,
                decoder_mode="local_argmax",
                threshold=0.03,
            )
            f0_np = f0_t.squeeze().float().cpu().numpy()
            if self.pitch_shift != 0:
                f0_np = f0_np * (2.0 ** (self.pitch_shift / 12.0))
            # Both grids start at zero and advance in 10 ms steps.
            f0_np = np.pad(f0_np, (0, max(0, p_len - len(f0_np))))[:p_len]

            # Suppress isolated octave errors without quantizing sustained pitch.
            from scipy.ndimage import median_filter
            f0_np = median_filter(f0_np, size=3, mode="nearest")
            air = _air_mask(clean, f0_np)
            f0_np[air > 0.65] = 0
            # Blend neighbours on the native 20 ms grid. A hard nearest match can
            # jump between unrelated vowels every frame.
            if self.index is not None:
                q = feats[0].float().cpu().numpy()
                dist, ids, vectors = self.index.search_and_reconstruct(q, min(8, self.index.ntotal))
                w = np.where(ids >= 0, np.maximum(dist, 1e-4) ** -2, 0)
                den = w.sum(1, keepdims=True)
                w /= np.maximum(den, 1e-20)
                vectors[ids < 0] = 0
                blend = np.einsum("ij,ijk->ik", w, vectors)
                rate = np.where(den > 0, self.index_rate, 0).astype(np.float32)
                rate *= 1 - air.reshape(-1, 2).mean(axis=1, keepdims=True)
                feats = torch.from_numpy(q + rate * (blend - q)).to(self.device, dtype=self.dtype)[None]
            feats = feats.repeat_interleave(2, dim=1)

            pitch = torch.from_numpy(_f0_to_coarse(f0_np)).unsqueeze(0).to(self.device)
            nsff0 = torch.from_numpy(f0_np.astype(np.float32)).unsqueeze(0).to(self.device)
            plen_t = torch.tensor([p_len], device=self.device, dtype=torch.long)
            sid = torch.tensor([0], device=self.device, dtype=torch.long)

            if n <= self.io_sr * 16 // 100:
                audio_out = self.decode_graph(
                    lambda *xs: self.net_g.infer(*xs, tail_frames=32),
                    feats, plen_t, pitch, nsff0, sid,
                )
            else:
                audio_out = self.net_g.infer(feats, plen_t, pitch, nsff0, sid)
            out_np = audio_out.squeeze().float().cpu().numpy()

        # Keep native 48 kHz output (only resample if model target_sr != io_sr)
        if self.target_sr != self.io_sr:
            out_io = resample_poly(out_np, self.io_sr, self.target_sr).astype(np.float32)
        else:
            out_io = out_np.astype(np.float32)

        # Leave right context for the vocoder. Search +/- 6 ms
        # around the nominal cut without accumulating clock drift.
        fl = self.fade_len
        radius = self.io_sr * 6 // 1000
        right_ms = 22 if n == self.io_sr // 25 else 30
        start = len(out_io) - self.io_sr * right_ms // 1000 - fl - n
        if start < radius:
            raise ValueError("Audio block exceeds inference context")
        offset = 0
        if np.dot(self.prev_tail, self.prev_tail) > 1e-6:
            probe = out_io[start-radius:start+radius+fl]
            corr = np.correlate(probe, self.prev_tail, mode="valid")
            power = np.concatenate(([0.0], np.cumsum(probe ** 2, dtype=np.float64)))
            score = corr / np.sqrt(power[fl:] - power[:-fl] + 1e-8)
            offset = int(score.argmax()) - radius
        pos = start + offset
        segment = out_io[pos:pos+n+fl].copy()

        # Smooth 30 ms input envelope, interpolated at 5 ms intervals.
        hop = self.io_sr // 200
        centers = np.arange(0, n + fl + hop, hop)
        power = np.concatenate(([0.0], np.cumsum(self.ctx_io ** 2, dtype=np.float64)))
        ref_pos = pos + p_len * (self.io_sr // 100) - len(out_io)
        left = ref_pos + centers - 3 * hop
        right = ref_pos + centers + 3 * hop
        rms = np.sqrt((power[right] - power[left]) / (6 * hop))
        # Match the local dynamics of the mic, not the absolute model volume.
        # Measure before crossfade, with context on both sides of the cut.
        audio_power = np.concatenate(([0.0], np.cumsum(out_io ** 2, dtype=np.float64)))
        out_rms = np.sqrt((audio_power[right-ref_pos+pos] - audio_power[left-ref_pos+pos]) / (6 * hop))
        target = 0.085 * np.clip(rms / 0.0016, 0, 2.5) ** 0.5
        balance = np.clip((target / (out_rms + 0.001)) ** 0.78, 0.35, 3.5)
        gate = np.clip((rms - self.floor) / max(3 * self.floor, 1e-6), 0, 1)
        gain = balance * gate
        samples = np.arange(len(segment))
        segment *= np.interp(samples, centers, gain)
        # Only synthesize the air component where the microphone is aperiodic.
        # Use the same SOLA offset and gate as speech so neither drifts nor leaks.
        mix = np.interp((ref_pos + samples) / (2 * hop), np.arange(len(air)), air)
        if mix.max() > 0.01:
            mic = self.ctx_io[ref_pos:ref_pos + len(segment)]
            breath = _render_air(mic, segment, 2 * hop, self.air_rng)
            volume = np.minimum(0.32 * target, 12 * rms) * gate
            breath *= np.interp(samples, centers, volume)
            segment += mix * (breath - segment)
        segment[:fl] = self.prev_tail * self.fade_out + segment[:fl] * self.fade_in
        self.prev_tail[:] = segment[n:]
        chunk = segment[:n]
        return np.tanh(chunk).astype(np.float32)


def _run_stdio_worker(args: argparse.Namespace) -> None:
    # Reserve the original pipe exclusively for framed float32 audio.
    stdout = sys.stdout.buffer
    log_stream = sys.stderr
    import contextlib
    with contextlib.redirect_stdout(log_stream):
        _serve_audio(args, stdout)


def _serve_audio(args: argparse.Namespace, stdout: Any) -> None:
    session = RVCv2InferenceSession(
        model_path=args.model,
        index_path=args.index,
        device=args.device,
        pitch_shift=args.pitch_shift,
        index_rate=args.index_rate,
    )
    session.floor = 10 ** (args.floor_db / 20)
    if args.live:
        # Compile kernels before accepting live speech. Clear the warmup context.
        for _ in range(7):
            session.process_block(np.full(args.block, 0.0002, dtype=np.float32))
        session.ctx_io.fill(0)
        session.prev_tail.fill(0)
        if args.report_memory:
            stdout.write(struct.pack("<4sQ", b"RVC2", session.index_bytes))
        else:
            stdout.write(b"RVC1")
        stdout.flush()
    stdin = sys.stdin.buffer
    while True:
        hdr = stdin.read(4)
        if len(hdr) < 4:
            break
        (n_bytes,) = struct.unpack("<I", hdr)
        if n_bytes == 0 or n_bytes > (1 << 20):
            break
        raw = stdin.read(n_bytes)
        if len(raw) < n_bytes:
            break
        block = np.frombuffer(raw, dtype=np.float32)
        if args.input_rate != 48000:
            block = resample_poly(block, 48000, args.input_rate).astype(np.float32)
        result = session.process_block(block)
        if not np.isfinite(result).all():
            raise RuntimeError("Non-finite model output")
        stdout.write(struct.pack("<I", result.nbytes))
        stdout.write(result.tobytes())
        stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="RVC v1/v2 Checkpoint Inspector & Real PyTorch GPU Worker")
    parser.add_argument("--floor-db", type=float, default=-78)
    parser.add_argument("--input-rate", type=int, default=48000)
    parser.add_argument("--report-memory", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--block", type=int, default=3840)
    parser.add_argument("--inspect", help="Inspect a .pth file and print JSON metadata")
    parser.add_argument("--model", help="Path to RVC .pth model for stdio inference worker")
    parser.add_argument("--index", default=None, help="Optional FAISS .index path")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pitch-shift", type=int, default=0)
    parser.add_argument("--index-rate", type=float, default=0.22)
    args = parser.parse_args()

    if args.inspect:
        print(json.dumps(inspect_rvc_checkpoint(args.inspect), ensure_ascii=False))
        return
    if args.model:
        _run_stdio_worker(args)
        return
    parser.error("Specify --inspect <path> or --model <path>.")


if __name__ == "__main__":
    main()
