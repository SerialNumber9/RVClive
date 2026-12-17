<div align="center">

# RVC-Workbench

**Local-first, ultra-low-latency RVC voice conversion & elastic-VRAM isolated training workbench.**

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey.svg)](#optional-hardware-extras)
[![Tech](https://img.shields.io/badge/Tauri%20v2-Rust%20%2B%20Python-orange.svg)](desktop/src-tauri/Cargo.toml)
[![Release](https://img.shields.io/badge/Release-v0.1.0--alpha.1-f59e0b.svg)](https://github.com/SerialNumber9/RVC-Workbench/releases/tag/v0.1.0-alpha.1)

**English** | [简体中文](README.zh-CN.md)

</div>

---

RVC-Workbench separates **real-time live voice conversion** from **isolated offline model training** under strict VRAM mutual exclusion, combining zero-lookahead acoustic gating, heterogeneous CPU+GPU pipelining, native multi-GPU/iGPU/CPU weighted chunking, and elastic VRAM management (inspired by Strata).

## Key Features

1. **Ultra-Low-Latency Live Pipeline (`≤ 100 ms` target)**
   - **Zero-Copy Ring Buffer (`core/ring_buffer.py`)**: Pre-allocated contiguous buffer with sliding context reads to eliminate GC jitter and per-block allocations.
   - **CPU Millisecond VAD Gate (`core/vad_gate.py`)**: Short-time energy + zero-crossing rate with hangover state machine; bypasses GPU inference during silence or keyboard noise.
   - **Causal Confidence Gate (`core/confidence_gate.py`)**: Unidirectional EMA smoothing (`0 ms` future lookahead) dynamically modulates FAISS retrieval weight $\alpha(t)$ to prevent metallic artifacts on fast or slurred speech.
   - **F0-Guided SOLA Splicing (`core/sola.py`)**: Pitch-period-aware cross-correlation phase alignment + Hann window overlap-add eliminates periodic tremolo across `60–120 ms` blocks.
   - **Direct Local Audio Loop (`engines/local_audio_io.py`)**: Optional `sounddevice` callback path bypassing WebSocket serialization for minimal end-to-end latency.

2. **CPU + GPU Heterogeneous Parallelism & Native Multi-GPU Chunking**
   - **Causal Feature Cache & Heterogeneous Executor (`core/hetero_pipeline.py`)**: Overlaps CPU-side VAD/SOLA/FAISS retrieval with GPU-side F0/vocoder execution while reusing historical context frames.
   - **Native Multi-Device Pool (`core/device_pool.py`)**: Supports `dgpu_only`, `igpu_plus_dgpu`, `dual_dgpu`, `dual_dgpu_plus_igpu`, and `all_hybrid` topologies with compute-weighted chunking across discrete GPUs, integrated GPUs, and CPU.

3. **Elastic VRAM Management (Live + Training)**
   - **Live Elastic VRAM (`core/strata_live.py`)**: Inspired by Strata, computes dynamic VRAM budgets (`compute_live_budget`), maintains an L1 `HotPhonemeCache` to skip redundant FAISS lookups, and supports `IdleUnloadMonitor` for automatic idle release.
   - **Isolated Low-VRAM Training (`training/`)**: Runs in an isolated subprocess (`OfflineTrainer`) with strict live/train VRAM mutual exclusion, dynamic VRAM planner (`--reserve-mb` OS/display headroom), and `PinnedDatasetArena` (`np.memmap` disk spill for large datasets).

4. **Native Desktop App, Virtual Soundcard & Local Registry**
   - **Tauri v2 Frameless Desktop UI**: Clean `#FFFFFF` light interface with built-in Usage Guide, live logs viewer, and GitHub update checker.
   - **Built-in Rust WASAPI Audio Router (`rust/src/audio_io.py` / `audio_io.rs`)**: Real-time microphone-to-virtual-cable routing, live input/output gain & buffer controls, independent headphone monitor toggle, and one-click bundled VB-Cable driver & control panel support.
   - **FAISS Index Compression & Local Registry**: One-click `SQ8` / `IVF-PQ` index compression (`engines/faiss_compress.py`) and local model registry (`storage/registry.py`).

## Quick Start

### Option 1: Windows Desktop Installer (Recommended)

Download `RVC-Workbench_0.1.0-alpha.1_x64-setup.exe` from [GitHub Releases](https://github.com/SerialNumber9/RVC-Workbench/releases/tag/v0.1.0-alpha.1) and run the NSIS installer (no admin rights required).

### Option 2: Python CLI / Developer Mode

```bash
pip install -e .
rvc-workbench serve
```

Open `http://127.0.0.1:8765` for the Live Console (supports `/ws/stream` WebSocket streaming, `/api/live/vram-elastic`, and `/api/metrics`).

```bash
# Detect GPU VRAM and inspect live & training memory profiles
rvc-workbench vram --reserve-mb 768

# Benchmark live streaming block latency
rvc-workbench bench --block-ms 80 --blocks 50

# Run isolated low-VRAM offline training
rvc-workbench train --name my_voice --raw-dir ./wavs --epochs 20 --reserve-mb 768

# Compress a FAISS .index file to reduce memory & lookup latency
rvc-workbench compress-index --input model.index --output model_sq8.index --mode sq8
```

## Optional Hardware Extras

| Hardware / Use Case | Install Command |
| :--- | :--- |
| NVIDIA RTX 50-series (CUDA 12.8) | `pip install -e ".[gpu-cu128,live-audio]"` |
| NVIDIA RTX 40-series & earlier (CUDA 11.8) | `pip install -e ".[gpu-cu118,live-audio]"` |
| CPU-only / Development | `pip install -e ".[dev]"` |

## Project Structure

```text
RVC-Workbench/
├── desktop/src-tauri/     # Tauri v2 desktop app & Windows NSIS bundler
├── docs/                  # Architecture specification
├── rust/                  # Native Rust DSP, WASAPI audio router & Axum control plane
└── src/rvc_workbench/
    ├── api/               # Python FastAPI REST & /ws/stream WebSocket server
    ├── core/              # RingBuffer, VAD, Causal Gate, SOLA, Hetero Pipeline, DevicePool, Elastic VRAM
    ├── engines/           # Live RVC engine, LocalAudioLoop, FAISS SQ8/IVF-PQ compression
    ├── storage/           # SQLite model & config registry
    ├── training/          # Isolated low-VRAM trainer, dataset prep & memmap arena
    ├── web/               # Built-in frameless light desktop Web UI
    ├── security.py        # Localhost Host/Origin guards & model name validation
    └── cli.py             # CLI entry point
```

## License

Licensed under the [GNU Affero General Public License v3.0](LICENSE) (`AGPL-3.0-or-later`).
