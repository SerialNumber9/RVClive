<div align="center">

# RVClive

**An RVC workbench built for live streaming, focused on low resource usage, low latency, and high-fidelity voice conversion.**

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](LICENSE)
[![Windows x64](https://img.shields.io/badge/Windows-x64-0078D4.svg)](#setup)
[![Tauri v2, Rust and Python](https://img.shields.io/badge/Tauri%20v2-Rust%20%2B%20Python-orange.svg)](desktop/src-tauri/Cargo.toml)
[![Release v0.1.0](https://img.shields.io/badge/Release-v0.1.0-f59e0b.svg)](https://github.com/SerialNumber9/RVClive/releases/tag/v0.1.0)

**[Download the Windows x64 online installer](https://github.com/SerialNumber9/RVClive/releases/download/v0.1.0/RVClive_0.1.0_x64-online-setup.exe)** · [Release notes and checksums](https://github.com/SerialNumber9/RVClive/releases/tag/v0.1.0)

**English** · [简体中文](README.zh-CN.md)

</div>

---

Windows x64 real-time voice conversion with a Tauri desktop UI, WASAPI audio routing and a persistent RVC v2 inference worker. The worker warms up before capture starts. ContentVec and FCPE extract speech features and pitch. Optional FAISS retrieval runs on CPU. The vocoder decodes only the recent tail and SOLA aligns overlapping waveforms.

## Setup

Run the Windows x64 online installer with 16 GB of free disk space. It checks and reuses compatible private installations. Fresh installs download Python 3.12, pinned wheels and ContentVec from python.org, PyPI, PyTorch and Hugging Face, verifying SHA-256 before use. Setup selects CUDA 12.8 for compatible NVIDIA drivers and CPU otherwise (about 0.7–3.4 GB total). Voice conversion works offline after setup. No system Python or separate script is required. WebView2 and the GPU driver are system prerequisites. Install [VB-CABLE](https://vb-audio.com/Cable/) separately if needed.

Import a trusted RVC v2 F0 checkpoint and optionally its matching 768-dimensional FAISS index. Use voices you have permission to use. Choose the physical microphone and CABLE Input. Select CABLE Output as the microphone in your receiving app. The 40 ms preset uses 20 ms buffering and 0.22 retrieval weight by default. Try 80 ms blocks and a 40 ms buffer if the GPU cannot keep up. CUDA graphs replay the encoder and decoder when supported. Restart conversion after changing model, pitch, retrieval, block or buffer settings.

## Model pairing and device load

Browse for either a `.pth` or an `.index` file. RVClive first looks for the same base name in the same folder. It also recognizes pairs such as `voice_e500_s13000.pth` and `voice.index`. If several files match, choose one manually.

The sidebar and device pool refresh every two seconds. CPU and GPU utilization, system RAM, dedicated VRAM and shared memory reflect system-wide use, even for disabled devices. The memory card shows system RAM usage as a percentage and an absolute amount. During conversion it also shows the inference worker’s resident memory. The **FAISS load delta** estimates index memory from the change in resident memory during loading. Do not add it to the worker total.

The UI reports inference time and stream counters. Block time excludes capture, lookahead and playback. Check `%LOCALAPPDATA%\RVClive\inference.log` for startup errors. Desktop conversion uses one inference device. The separate DSP benchmark and development server do not measure this neural path.

## Build and verify

Use Rust MSVC, Visual Studio C++ tools, .NET Framework 4.8 and NSIS 3. Use Python 3.11+ to package the installer.

~~~powershell
cargo build --release --manifest-path desktop/src-tauri/Cargo.toml
New-Item -ItemType Directory -Force dist
python packaging/bundle.py
~~~

For the optional Windows integration test select a local model, configure a 48 kHz default input, install VB-CABLE, and set RVCLIVE_TEST_SPEECH to a mono 48 kHz PCM16 WAV. Run `cargo test --release --manifest-path desktop/src-tauri/Cargo.toml wasapi_live -- --ignored --nocapture`. The test substitutes the recording at capture time and routes converted audio to CABLE Input. Disconnect any downstream live calls before testing.

Licensed under AGPL-3.0-or-later. External models, drivers and datasets are not included.
