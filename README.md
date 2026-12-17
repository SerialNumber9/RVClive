# RVClive

[简体中文](README.zh-CN.md) · [Releases](../../releases/latest)

Windows x64 real-time voice conversion with a Tauri desktop UI, WASAPI audio routing and a persistent RVC v2 inference worker. The worker warms up before capture starts. ContentVec and FCPE extract speech features and pitch. Optional FAISS retrieval runs on CPU. The vocoder decodes only the recent tail and SOLA aligns overlapping waveforms.

## Setup

Install Python 3.12 x64 and WebView2. Run the installer, then run `.\setup-runtime.ps1` in the installation folder using PowerShell. This downloads PyTorch for CUDA 12.8, ContentVec and other dependencies. Use `-Cpu` for CPU-only installations. Real-time speed depends on hardware. Install [VB-CABLE](https://vb-audio.com/Cable/) separately if needed.

Import a trusted RVC v2 F0 checkpoint and optionally its matching 768-dimensional FAISS index. Use voices you have permission to use. Choose the physical microphone and CABLE Input. Select CABLE Output as the microphone in your receiving app. The 40 ms preset uses 20 ms buffering and 0.22 retrieval weight by default. Try 80 ms blocks and a 40 ms buffer if the GPU cannot keep up. CUDA graphs replay the encoder and decoder when supported. Restart conversion after changing model, pitch, retrieval, block or buffer settings.

The UI reports inference time and stream counters. Block time excludes capture, lookahead and playback. Check `%LOCALAPPDATA%\RVClive\inference.log` for startup errors. Desktop conversion uses one inference device. The separate DSP benchmark and development server do not measure this neural path.

## Build and verify

Use Rust MSVC, Visual Studio C++ build tools and NSIS 3.

~~~powershell
cargo build --release --manifest-path desktop/src-tauri/Cargo.toml
New-Item -ItemType Directory -Force dist
makensis installer.nsi
~~~

For the optional Windows integration test select a local model, configure a 48 kHz default input, install VB-CABLE, and set RVCLIVE_TEST_SPEECH to a mono 48 kHz PCM16 WAV. Run `cargo test --release --manifest-path desktop/src-tauri/Cargo.toml wasapi_live -- --ignored --nocapture`. The test substitutes the recording at capture time and routes converted audio to CABLE Input. Disconnect any downstream live calls before testing.

Licensed under AGPL-3.0-or-later. External models, drivers and datasets are not included.
