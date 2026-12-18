# RVClive

[English](README.md) · [最新发布](../../releases/latest)

RVClive 是 Windows x64 本地实时变声器。桌面版用 Rust 和 WASAPI 管理声卡，通过独立 Python 进程执行 RVC v2 带基频模型的推理。用户音色权重、索引和训练音频不随程序发布。

## 首次使用

1. 安装 WebView2 和最新显卡驱动。需要向聊天软件输出时，另行安装 [VB-CABLE](https://vb-audio.com/Cable/) 并重启。
2. 运行 Windows x64 离线安装包，预留约 12 GB 空间。安装程序自动安装并验证专用 Python 3.12、PyTorch CUDA 12.8、FCPE 和 ContentVec。无需手动运行脚本，也不依赖系统 Python。
3. 打开 RVClive，在模型资产库导入可信的 v2 F0 模型（.pth）和可选的同模型 768 维 FAISS 索引（.index）。只使用有权使用的声音。旧版 v1 和无基频模型不适用。
4. 选物理麦克风和 CABLE Input，在接收软件中选 CABLE Output。返听请用耳机。点启动，等模型预热完成。程序在收到预热握手后才打开音频流。
5. 低延迟模式默认 40 ms 分块、20 ms 缓冲、0.22 检索率。若显卡负载较高或出现丢块，切换到 80 ms 分块和 40 ms 缓冲。低声线转高声线可试 +5 到 +8 半音。电音明显时先降低检索率。小声说话断字时调高输入增益或降低弱音保护门限。切换模型、音调、分块、缓冲后重新启动变声。

## 诊断与构建

主窗口显示每块推理耗时、超时次数和丢块 / 欠载计数。每块耗时不包括采集、右侧上下文、播放缓冲和虚拟声卡延迟。出现启动失败请检查 `%LOCALAPPDATA%\RVClive\inference.log`。模型注册信息和专用运行环境也保存在该目录。卸载时移除专用运行环境，保留用户模型注册信息。

使用 Rust MSVC、Visual Studio C++ 构建工具及 NSIS 3，在已准备好推理依赖和 ContentVec 缓存的独立 Python 3.12 x64 环境中，从仓库根目录运行以下命令。

~~~powershell
cargo build --release --manifest-path desktop/src-tauri/Cargo.toml
New-Item -ItemType Directory -Force dist
python packaging/build_runtime.py
python packaging/bundle.py
~~~

桌面实时路径使用 ContentVec、FCPE、CPU FAISS 和 GPU 或 CPU 声码器，暂不支持多 GPU 拆分。开发用的 Python 服务和 DSP 基准不代表桌面端的实际变声性能。
