<div align="center">

# RVClive

**在 Windows 上用自己的 RVC v2 模型实时变声，安装后可离线使用。**

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](LICENSE)
[![Windows x64](https://img.shields.io/badge/Windows-x64-0078D4.svg)](#首次使用)
[![Tauri v2, Rust and Python](https://img.shields.io/badge/Tauri%20v2-Rust%20%2B%20Python-orange.svg)](desktop/src-tauri/Cargo.toml)
[![Release v0.1.0](https://img.shields.io/badge/Release-v0.1.0-f59e0b.svg)](https://github.com/SerialNumber9/RVClive/releases/tag/v0.1.0)

**[下载 Windows x64 在线安装包](https://github.com/SerialNumber9/RVClive/releases/download/v0.1.0/RVClive_0.1.0_x64-online-setup.exe)** · [发行说明与校验文件](https://github.com/SerialNumber9/RVClive/releases/tag/v0.1.0)

[English](README.md) · **简体中文**

</div>

---

RVClive 是 Windows x64 本地实时变声器。桌面版用 Rust 和 WASAPI 管理声卡，通过独立 Python 进程执行 RVC v2 带基频模型的推理。用户音色权重、索引和训练音频不随程序发布。

## 首次使用

1. 安装 WebView2 和最新显卡驱动。需要向聊天软件输出时，另行安装 [VB-CABLE](https://vb-audio.com/Cable/) 并重启。
2. 运行 Windows x64 在线安装包，预留约 16 GB 空间。安装器会自检并复用兼容环境，否则从 python.org、PyPI、PyTorch 和 Hugging Face 下载固定版本并校验 SHA-256。NVIDIA 驱动支持 CUDA 12.8 时下载 GPU 版，其他情况下载 CPU 版。首次下载约 0.7–3.4 GB。安装后可离线变声，无需系统 Python 或手动运行脚本。安装失败时查看 %LOCALAPPDATA%\RVClive\install-error.log。
3. 打开 RVClive，在模型资产库导入可信的 v2 F0 模型（.pth）和可选的同模型 768 维 FAISS 索引（.index）。只使用有权使用的声音。旧版 v1 和无基频模型不适用。
4. 选物理麦克风和 CABLE Input，在接收软件中选 CABLE Output。返听请用耳机。点启动，等模型预热完成。程序在收到预热握手后才打开音频流。
5. 低延迟模式默认 40 ms 分块、20 ms 缓冲、0.22 检索率。若显卡负载较高或出现丢块，切换到 80 ms 分块和 40 ms 缓冲。低声线转高声线可试 +5 到 +8 半音。电音明显时先降低检索率。小声说话断字时调高输入增益或降低弱音保护门限。切换模型、音调、分块、缓冲后重新启动变声。

## 模型配对与设备负载

在模型资产库浏览选择 `.pth` 或 `.index` 文件时，RVClive 会优先匹配同目录下同名的另一个文件。若没有完全同名的文件，也能识别 `voice_e500_s13000.pth` 和 `voice.index` 这样的组合。找到多个候选时，请手动选择。

侧栏和设备池每两秒刷新一次，显示整机 CPU 和 GPU 利用率、系统内存、专用显存及共享内存。停用设备仍会显示系统占用。独立的内存卡片显示整机内存占用百分比和已用容量。开始变声后，卡片还会显示推理进程的驻留内存。**FAISS 加载增量**是加载索引前后驻留内存的差值，用于估算索引占用，不能与进程总量相加。

## 诊断与构建

主窗口显示每块推理耗时、超时次数和丢块 / 欠载计数。每块耗时不包括采集、右侧上下文、播放缓冲和虚拟声卡延迟。出现启动失败请检查 `%LOCALAPPDATA%\RVClive\inference.log`。模型注册信息和专用运行环境也保存在该目录。卸载时移除专用运行环境，保留用户模型注册信息。

使用 Rust MSVC、Visual Studio C++ 构建工具及 NSIS 3，安装 .NET Framework 4.8 和 Python 3.11 或更高版本后，从仓库根目录运行以下命令。

~~~powershell
cargo build --release --manifest-path desktop/src-tauri/Cargo.toml
New-Item -ItemType Directory -Force dist
python packaging/bundle.py
~~~

桌面实时路径使用 ContentVec、FCPE、CPU FAISS 和 GPU 或 CPU 声码器，暂不支持多 GPU 拆分。开发用的 Python 服务和 DSP 基准不代表桌面端的实际变声性能。
