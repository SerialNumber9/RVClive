# RVC-Workbench Live Edition 架构说明

## 1. 精简原则

本分支专为**实时直播变声（端到端 ≤ 100ms）**设计，剔除以下离线重型模块：
- 人声伴奏分离（省去 3–8GB 显存与秒级延迟）
- 本地 VITS G/D 对抗训练（省去 4–16GB 显存）
- 离线闭环异常重绘与 DAG 磁盘缓存（省去上下文缓冲与硬盘 I/O）

## 2. 实时流水线

1. **环形缓冲区（`core/ring_buffer.py`）**：预分配定长缓冲区，稳态运行零内存重分配。
2. **VAD 静音门控（`core/vad_gate.py`）**：CPU 亚毫秒级短时能量 + 过零率门控，带 4 个切片的迟滞保护（Hangover）防止句尾被截断。
3. **因果置信度门控（`core/confidence_gate.py`）**：使用单向 EMA 滑动平均计算 $\alpha(t)$，**0ms 未来帧延迟**。
4. **SOLA 相位对齐拼接（`core/sola.py`）**：在 `[0, search_samples]` 搜索窗口内计算归一化互相关，对齐波形相位后再用 Hann 窗叠加，消除短切片拼接颤音。
