<div align="center">

# RVC-Workbench

**面向本地部署的超低延迟实时 RVC 变声与弹性显存隔离训练工作台。**

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey.svg)](#硬件可选依赖)
[![Tech](https://img.shields.io/badge/Tauri%20v2-Rust%20%2B%20Python-orange.svg)](desktop/src-tauri/Cargo.toml)
[![Release](https://img.shields.io/badge/Release-v0.1.0--alpha.1-f59e0b.svg)](https://github.com/SerialNumber9/RVC-Workbench/releases/tag/v0.1.0-alpha.1)

[English](README.md) | **简体中文**

</div>

---

RVC-Workbench 将**实时直播变声**与**隔离式离线训练**彻底解耦并在显存上严格互斥，结合零前瞻因果声学门控、CPU+GPU 异构流水线、原生多 GPU / 核显 / CPU 加权分块以及弹性显存调度（思路来自 Strata），兼顾低延迟实时性与低显存稳定性。

## 核心特性

1. **超低延迟直播链路（目标 `≤ 100 ms`）**
   - **零拷贝环形缓冲区（`core/ring_buffer.py`）**：预分配定长连续缓冲并支持滑动上下文读取，消除实时音频流中的频繁内存分配与 GC 抖动。
   - **CPU 毫秒级 VAD 静音门控（`core/vad_gate.py`）**：短时能量 + 过零率配合迟滞（Hangover）状态机，静音或键盘敲击时直接旁路输出，避免 GPU 空转。
   - **因果置信度门控（`core/confidence_gate.py`）**：仅基于当前与历史帧做单向 EMA 平滑（**0 ms 未来帧前瞻延迟**），动态调节 FAISS 检索权重 $\alpha(t)$，压制语速过快或含糊吞音时的错误吸附电音。
   - **F0 引导 SOLA 相位对齐拼接（`core/sola.py`）**：结合基频周期引导的互相关相位搜索与 Hann 窗重叠相加，消除 `60–120 ms` 短切片拼接的周期性颤音。
   - **本地声卡直连回路（`engines/local_audio_io.py`）**：可选基于 `sounddevice` 的本地回调直连路径，绕过 WebSocket 序列化进一步压低端到端延迟。

2. **CPU + GPU 异构并行与原生多设备分块**
   - **因果特征缓存与异构执行器（`core/hetero_pipeline.py`）**：复用历史上下文特征帧，并将 CPU 侧 VAD / SOLA / FAISS 检索与 GPU 侧 F0 / 声码器计算流水线重叠。
   - **原生多设备池（`core/device_pool.py`）**：支持 `dgpu_only`、`igpu_plus_dgpu`（核显+独显）、`dual_dgpu`（双独显）、`dual_dgpu_plus_igpu`（双独显+核显）及 `all_hybrid`（多卡+核显+CPU）按算力权重分块推理。

3. **弹性显存调度（直播 + 训练双端，思路来自 Strata）**
   - **直播弹性显存（`core/strata_live.py`）**：动态计算直播显存预算（`compute_live_budget`），内置 `HotPhonemeCache` 一级热音素缓存减少 FAISS 重复检索，支持 `IdleUnloadMonitor` 空闲自动卸载。
   - **低显存隔离训练（`training/`）**：通过独立子进程（`OfflineTrainer`）运行离线训练，与直播模式严格互斥；集成显存规划器（`--reserve-mb` 预留系统/桌面显存）与 `PinnedDatasetArena`（超大规模数据集自动 `np.memmap` 溢写磁盘）。

4. **原生桌面端、内置虚拟声卡路由与本地模型库**
   - **Tauri v2 无边框浅色桌面端**：极简 `#FFFFFF` 界面，内置使用说明、全参数详解、实时日志查看与一键检查更新。
   - **Rust 原生 WASAPI 音频路由（`rust/src/audio_io.rs`）**：支持物理麦克风直通虚拟声卡、实时输入/输出增益与缓冲调节、独立开关控制的耳机返听输出，以及随包内置 VB-Cable 驱动与控制面板支持。
   - **FAISS 索引压缩与本地模型库**：内置 `SQ8 / IVF-PQ` 一键索引压缩（`engines/faiss_compress.py`）与本地模型资产库（`storage/registry.py`）。

## 快速开始

### 方式一：Windows 桌面端安装包（推荐）

前往 [GitHub Releases](https://github.com/SerialNumber9/RVC-Workbench/releases/tag/v0.1.0-alpha.1) 下载 `RVC-Workbench_0.1.0-alpha.1_x64-setup.exe` 一键安装（免管理员权限）。

### 方式二：Python CLI / 开发模式

```bash
pip install -e .
rvc-workbench serve
```

浏览器打开 `http://127.0.0.1:8765` 即可使用控制台（支持 `/ws/stream` 实时推流、`/api/live/vram-elastic` 与 `/api/metrics` 监控）。

```bash
# 探测显卡显存并输出直播与训练显存配置建议
rvc-workbench vram --reserve-mb 768

# 运行流式单块延迟基准测试
rvc-workbench bench --block-ms 80 --blocks 50

# 启动隔离式低显存离线训练
rvc-workbench train --name my_voice --raw-dir ./wavs --epochs 20 --reserve-mb 768

# 压缩 FAISS .index 文件以降低内存与检索延迟
rvc-workbench compress-index --input model.index --output model_sq8.index --mode sq8
```

## 硬件可选依赖

| 本地硬件 / 场景 | 推荐安装命令 |
| :--- | :--- |
| NVIDIA RTX 50 系 (CUDA 12.8) | `pip install -e ".[gpu-cu128,live-audio]"` |
| NVIDIA RTX 40 系及更早 (CUDA 11.8) | `pip install -e ".[gpu-cu118,live-audio]"` |
| 仅 CPU / 开发环境 | `pip install -e ".[dev]"` |

## 目录结构

```text
RVC-Workbench/
├── desktop/src-tauri/     # Tauri v2 桌面端与 Windows NSIS 安装包配置
├── docs/                  # 架构技术规格书
├── rust/                  # Rust 原生 DSP、WASAPI 虚拟声卡路由与 Axum 控制面
└── src/rvc_workbench/
    ├── api/               # Python FastAPI REST 与 /ws/stream WebSocket 服务
    ├── core/              # 环形缓冲区、VAD、因果门控、SOLA、异构流水线、多设备池、弹性显存调度
    ├── engines/           # 实时 RVC 引擎、本地声卡直连、FAISS SQ8/IVF-PQ 压缩
    ├── storage/           # SQLite 模型资产与配置管理
    ├── training/          # 隔离式低显存训练器、数据预处理与 memmap 内存池
    ├── web/               # 内置浅色无边框桌面端前端界面
    ├── security.py        # 本地回环 Host/Origin 守卫与模型名白名单校验
    └── cli.py             # 命令行入口
```

## 开源协议

本项目基于 [GNU Affero General Public License v3.0](LICENSE)（`AGPL-3.0-or-later`）开源。
