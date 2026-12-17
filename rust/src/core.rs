//! Core ultra-low-latency DSP & memory primitives:
//! RingBuffer, VADGate, CausalConfidenceGate, SOLAMixer, HotPhonemeCache, IdleUnloadMonitor,
//! DevicePool & HeterogeneousChunkScheduler, LiveVRAMProfile.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::time::{SystemTime, UNIX_EPOCH};

// ---------------------------------------------------------------------------
// 1. Zero-copy pre-allocated RingBuffer
// ---------------------------------------------------------------------------
pub struct AudioRingBuffer {
    buf: Vec<f32>,
    write_pos: usize,
    total_written: usize,
}

impl AudioRingBuffer {
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "capacity must be > 0");
        Self {
            buf: vec![0.0; capacity],
            write_pos: 0,
            total_written: 0,
        }
    }

    #[allow(dead_code)]
    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    pub fn write(&mut self, samples: &[f32]) {
        let n = samples.len();
        let cap = self.buf.len();
        if n == 0 {
            return;
        }
        if n >= cap {
            self.buf.copy_from_slice(&samples[n - cap..]);
            self.write_pos = 0;
            self.total_written += n;
            return;
        }
        let end = self.write_pos + n;
        if end <= cap {
            self.buf[self.write_pos..end].copy_from_slice(samples);
        } else {
            let first = cap - self.write_pos;
            self.buf[self.write_pos..].copy_from_slice(&samples[..first]);
            self.buf[..n - first].copy_from_slice(&samples[first..]);
        }
        self.write_pos = end % cap;
        self.total_written += n;
    }

    pub fn read_latest(&self, num_samples: usize) -> Vec<f32> {
        let cap = self.buf.len();
        let n = num_samples.min(cap);
        if n == 0 {
            return Vec::new();
        }
        let start = (self.write_pos + cap - n) % cap;
        if start < self.write_pos {
            self.buf[start..self.write_pos].to_vec()
        } else if n == cap && self.write_pos == 0 {
            self.buf.clone()
        } else {
            let mut out = Vec::with_capacity(n);
            out.extend_from_slice(&self.buf[start..]);
            out.extend_from_slice(&self.buf[..self.write_pos]);
            out
        }
    }

    pub fn clear(&mut self) {
        self.buf.fill(0.0);
        self.write_pos = 0;
        self.total_written = 0;
    }
}

// ---------------------------------------------------------------------------
// 2. CPU Millisecond VAD Gate with Hangover Hysteresis
// ---------------------------------------------------------------------------
#[derive(Debug, Clone)]
pub struct VadConfig {
    pub threshold_db: f32,
    pub hangover_blocks: usize,
    pub min_speech_zcr: f32,
    pub max_speech_zcr: f32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            threshold_db: -42.0,
            hangover_blocks: 4,
            min_speech_zcr: 0.002,
            max_speech_zcr: 0.45,
        }
    }
}

pub struct VadGate {
    cfg: VadConfig,
    hangover_left: usize,
}

impl VadGate {
    pub fn new(cfg: VadConfig) -> Self {
        Self {
            cfg,
            hangover_left: 0,
        }
    }

    pub fn reset(&mut self) {
        self.hangover_left = 0;
    }

    pub fn is_speech(&mut self, block: &[f32]) -> (bool, f32) {
        if block.is_empty() {
            return (false, -100.0);
        }
        let energy: f32 = block.iter().map(|x| x * x).sum::<f32>() / block.len() as f32;
        let rms = (energy + 1e-12).sqrt();
        let rms_db = 20.0 * rms.max(1e-6).log10();

        let mut crossings = 0usize;
        for w in block.windows(2) {
            if (w[0] >= 0.0) != (w[1] >= 0.0) {
                crossings += 1;
            }
        }
        let zcr = crossings as f32 / block.len().max(1) as f32;

        if rms_db >= self.cfg.threshold_db
            && zcr >= self.cfg.min_speech_zcr
            && zcr <= self.cfg.max_speech_zcr
        {
            self.hangover_left = self.cfg.hangover_blocks;
            (true, rms_db)
        } else if self.hangover_left > 0 {
            self.hangover_left -= 1;
            (true, rms_db)
        } else {
            (false, rms_db)
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Causal Confidence Gate (0 ms future lookahead)
// ---------------------------------------------------------------------------
#[derive(Debug, Clone)]
pub struct ConfidenceGateConfig {
    pub base_index_rate: f32,
    pub min_index_rate: f32,
    pub max_index_rate: f32,
    pub snr_threshold_db: f32,
    pub snr_scale_db: f32,
    pub distance_decay: f32,
    pub w_snr: f32,
    pub w_f0: f32,
    pub w_retrieval: f32,
    pub ema_alpha: f32,
}

impl Default for ConfidenceGateConfig {
    fn default() -> Self {
        Self {
            base_index_rate: 0.55,
            min_index_rate: 0.05,
            max_index_rate: 0.80,
            snr_threshold_db: 8.0,
            snr_scale_db: 4.0,
            distance_decay: 0.35,
            w_snr: 0.35,
            w_f0: 0.35,
            w_retrieval: 0.30,
            ema_alpha: 0.45,
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    let c = x.clamp(-30.0, 30.0);
    1.0 / (1.0 + (-c).exp())
}

pub fn estimate_frame_snr_db(block: &[f32], frame_len: usize) -> Vec<f32> {
    let fl = frame_len.max(1);
    let mut snrs = Vec::new();
    let noise_floor = 1e-4f32;
    for chunk in block.chunks(fl) {
        let rms = (chunk.iter().map(|x| x * x).sum::<f32>() / chunk.len() as f32 + 1e-12).sqrt();
        let snr = 20.0 * (rms / noise_floor).max(1e-6).log10() - 20.0;
        snrs.push(snr.clamp(-10.0, 40.0));
    }
    if snrs.is_empty() {
        snrs.push(0.0);
    }
    snrs
}

pub struct CausalConfidenceGate {
    cfg: ConfidenceGateConfig,
    prev_combined: Option<f32>,
}

impl CausalConfidenceGate {
    pub fn new(cfg: ConfidenceGateConfig) -> Self {
        Self {
            cfg,
            prev_combined: None,
        }
    }

    pub fn reset(&mut self) {
        self.prev_combined = None;
    }

    pub fn compute_alpha_curve(&mut self, snr_db: &[f32], f0_conf: &[f32], dist: &[f32]) -> Vec<f32> {
        let n = snr_db.len().min(f0_conf.len()).min(dist.len());
        let mut out = Vec::with_capacity(n);
        let a = self.cfg.ema_alpha.clamp(0.01, 1.0);
        for i in 0..n {
            let c_snr = sigmoid((snr_db[i] - self.cfg.snr_threshold_db) / self.cfg.snr_scale_db.max(1e-3));
            let c_f0 = f0_conf[i].clamp(0.0, 1.0);
            let c_ret = (-self.cfg.distance_decay * dist[i].max(0.0)).exp();
            let raw = (self.cfg.w_snr * c_snr + self.cfg.w_f0 * c_f0 + self.cfg.w_retrieval * c_ret)
                .clamp(0.0, 1.0);
            let smoothed = match self.prev_combined {
                Some(prev) => a * raw + (1.0 - a) * prev,
                None => raw,
            };
            self.prev_combined = Some(smoothed);
            let alpha = (self.cfg.base_index_rate * smoothed)
                .clamp(self.cfg.min_index_rate, self.cfg.max_index_rate);
            out.push(alpha);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// 4. F0-Guided SOLA Phase-Aligned Mixer
// ---------------------------------------------------------------------------
pub struct SolaMixer {
    pub overlap_samples: usize,
    pub search_samples: usize,
    pub sample_rate: usize,
    tail: Vec<f32>,
    fade_in: Vec<f32>,
    fade_out: Vec<f32>,
    pub last_offset: usize,
    pub last_search_width: usize,
}

impl SolaMixer {
    pub fn new(overlap_samples: usize, search_samples: usize, sample_rate: usize) -> Self {
        let ov = overlap_samples.max(1);
        let mut fade_in = Vec::with_capacity(ov);
        let mut fade_out = Vec::with_capacity(ov);
        for i in 0..ov {
            let phase = std::f32::consts::PI * (i as f32) / (ov.saturating_sub(1).max(1) as f32);
            let fi = 0.5 * (1.0 - phase.cos());
            fade_in.push(fi);
            fade_out.push(1.0 - fi);
        }
        Self {
            overlap_samples: ov,
            search_samples,
            sample_rate,
            tail: vec![0.0; ov],
            fade_in,
            fade_out,
            last_offset: 0,
            last_search_width: 0,
        }
    }

    pub fn reset(&mut self) {
        self.tail.fill(0.0);
        self.last_offset = 0;
        self.last_search_width = 0;
    }

    pub fn process_block(&mut self, new_block: &[f32], block_size: usize, f0_hz: Option<f32>) -> Vec<f32> {
        let ov = self.overlap_samples;
        let max_search = if new_block.len() > block_size + ov {
            (new_block.len() - block_size - ov).min(self.search_samples)
        } else {
            0
        };

        let search_w = if let Some(f0) = f0_hz {
            if f0 > 40.0 {
                ((self.sample_rate as f32 / f0).round() as usize).min(max_search)
            } else {
                max_search
            }
        } else {
            max_search
        };
        self.last_search_width = search_w;

        let mut best_off = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        if search_w > 0 && new_block.len() >= ov + search_w {
            let tail_norm: f32 = self.tail.iter().map(|x| x * x).sum::<f32>().sqrt() + 1e-8;
            for off in 0..=search_w {
                let cand = &new_block[off..off + ov];
                let dot: f32 = self.tail.iter().zip(cand).map(|(a, b)| a * b).sum();
                let cand_norm: f32 = cand.iter().map(|x| x * x).sum::<f32>().sqrt() + 1e-8;
                let score = dot / (tail_norm * cand_norm);
                if score > best_score {
                    best_score = score;
                    best_off = off;
                }
            }
        }
        self.last_offset = best_off;

        let mut out = vec![0.0f32; block_size];
        let avail = new_block.len().saturating_sub(best_off);
        let copy_len = block_size.min(avail);
        out[..copy_len].copy_from_slice(&new_block[best_off..best_off + copy_len]);

        let blend = ov.min(block_size);
        for i in 0..blend {
            out[i] = self.tail[i] * self.fade_out[i] + out[i] * self.fade_in[i];
        }

        let tail_start = best_off + block_size;
        self.tail.fill(0.0);
        if tail_start < new_block.len() {
            let tail_len = ov.min(new_block.len() - tail_start);
            self.tail[..tail_len].copy_from_slice(&new_block[tail_start..tail_start + tail_len]);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// 5. Strata Live Budget, HotPhonemeCache & IdleUnloadMonitor
// ---------------------------------------------------------------------------
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrataLiveBudget {
    pub total_vram_mb: f32,
    pub reserve_vram_mb: f32,
    pub elastic_cache_mb: f32,
    pub max_hot_clusters: usize,
    pub idle_unload_sec: f64,
}

pub fn compute_live_budget(total_vram_mb: f32, reserve_vram_mb: f32, idle_unload_sec: f64) -> StrataLiveBudget {
    let usable = (total_vram_mb - reserve_vram_mb).max(0.0);
    let elastic = (usable * 0.15).clamp(32.0, 512.0);
    let max_hot = ((elastic * 4.0) as usize).max(16);
    StrataLiveBudget {
        total_vram_mb,
        reserve_vram_mb,
        elastic_cache_mb: (elastic * 10.0).round() / 10.0,
        max_hot_clusters: max_hot,
        idle_unload_sec,
    }
}

pub struct HotPhonemeCache {
    pub max_slots: usize,
    order: VecDeque<usize>,
    pub hits: u64,
    pub misses: u64,
}

impl HotPhonemeCache {
    pub fn new(max_slots: usize) -> Self {
        Self {
            max_slots: max_slots.max(16),
            order: VecDeque::new(),
            hits: 0,
            misses: 0,
        }
    }

    pub fn lookup(&mut self, cluster_id: usize) -> bool {
        if let Some(pos) = self.order.iter().position(|&c| c == cluster_id) {
            self.order.remove(pos);
            self.order.push_back(cluster_id);
            self.hits += 1;
            true
        } else {
            self.misses += 1;
            if self.order.len() >= self.max_slots {
                self.order.pop_front();
            }
            self.order.push_back(cluster_id);
            false
        }
    }

    pub fn resize(&mut self, new_slots: usize) -> usize {
        self.max_slots = new_slots.max(16);
        let mut evicted = 0;
        while self.order.len() > self.max_slots {
            self.order.pop_front();
            evicted += 1;
        }
        evicted
    }

    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            ((self.hits as f64 / total as f64) * 10000.0).round() / 10000.0
        }
    }
}

pub struct IdleUnloadMonitor {
    pub idle_unload_sec: f64,
    last_speech_ts: f64,
    pub offloaded_to_ram: bool,
}

fn now_sec() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

impl IdleUnloadMonitor {
    pub fn new(idle_unload_sec: f64) -> Self {
        Self {
            idle_unload_sec,
            last_speech_ts: now_sec(),
            offloaded_to_ram: false,
        }
    }

    pub fn record_speech(&mut self) -> bool {
        self.last_speech_ts = now_sec();
        let woke = self.offloaded_to_ram;
        self.offloaded_to_ram = false;
        woke
    }

    pub fn check_idle(&mut self) -> bool {
        if !self.offloaded_to_ram && (now_sec() - self.last_speech_ts) >= self.idle_unload_sec {
            self.offloaded_to_ram = true;
            true
        } else {
            false
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Device Pool, Topologies & VRAM Profile
// ---------------------------------------------------------------------------
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComputeDevice {
    pub device_id: String,
    pub kind: String,    // "dgpu" | "igpu" | "cpu"
    pub backend: String, // "cuda" | "directml" | "openvino" | "mps" | "onnx_cpu"
    pub name: String,
    pub vram_mb: f32,
    pub compute_weight: f32,
    pub enabled: bool,
}

pub fn detect_compute_devices() -> Vec<ComputeDevice> {
    let mut devices = Vec::new();
    // Probe NVIDIA GPUs via nvidia-smi if available
    if let Ok(out) = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
        .output()
    {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            for (idx, line) in text.lines().enumerate() {
                let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                if parts.len() >= 2 {
                    let vram_mb: f32 = parts[1].parse().unwrap_or(4096.0);
                    devices.push(ComputeDevice {
                        device_id: format!("cuda:{idx}"),
                        kind: "dgpu".into(),
                        backend: "cuda".into(),
                        name: parts[0].to_string(),
                        vram_mb,
                        compute_weight: (vram_mb / 2048.0).max(4.0),
                        enabled: true,
                    });
                }
            }
        }
    }
    // Probe integrated GPUs (AMD Radeon / Intel Graphics) on Windows via WMI (DirectML)
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        if let Ok(out) = std::process::Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | ForEach-Object { \"$($_.Name)|$($_.AdapterRAM)\" }",
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
        {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout);
                let mut igpu_idx = 0usize;
                for line in text.lines() {
                    let parts: Vec<&str> = line.split('|').collect();
                    if parts.is_empty() {
                        continue;
                    }
                    let name = parts[0].trim();
                    let lower = name.to_ascii_lowercase();
                    if name.is_empty()
                        || lower.contains("nvidia")
                        || lower.contains("virtual")
                        || lower.contains("mumu")
                        || lower.contains("microsoft basic")
                        || lower.contains("parsec")
                        || lower.contains("citrix")
                    {
                        continue;
                    }
                    if lower.contains("amd") || lower.contains("radeon") || lower.contains("intel") {
                        let ram_bytes: f64 = parts.get(1).and_then(|s| s.trim().parse().ok()).unwrap_or(536870912.0);
                        let vram_mb = ((ram_bytes / (1024.0 * 1024.0)) as f32).max(512.0).round();
                        devices.push(ComputeDevice {
                            device_id: format!("igpu:dml:{igpu_idx}"),
                            kind: "igpu".into(),
                            backend: "directml".into(),
                            name: name.to_string(),
                            vram_mb,
                            compute_weight: 1.8,
                            enabled: true,
                        });
                        igpu_idx += 1;
                    }
                }
            }
        }
    }

    devices.push(ComputeDevice {
        device_id: "cpu:0".into(),
        kind: "cpu".into(),
        backend: "onnx_cpu".into(),
        name: "Host Multi-Core CPU (Native Rust SIMD)".into(),
        vram_mb: 0.0,
        compute_weight: 1.0,
        enabled: true,
    });
    devices
}

pub fn build_topology(topology: &str, pool: &[ComputeDevice]) -> Result<Vec<ComputeDevice>, String> {
    if topology == "auto" {
        return Ok(pool.iter().filter(|d| d.enabled).cloned().collect());
    }
    let dgpus: Vec<_> = pool.iter().filter(|d| d.kind == "dgpu").cloned().collect();
    let igpus: Vec<_> = pool.iter().filter(|d| d.kind == "igpu").cloned().collect();
    let cpus: Vec<_> = pool.iter().filter(|d| d.kind == "cpu").cloned().collect();

    let mut sel = Vec::new();
    match topology {
        "dgpu_only" => sel.extend(dgpus.into_iter().take(1)),
        "igpu_plus_dgpu" => {
            sel.extend(dgpus.into_iter().take(1));
            sel.extend(igpus.into_iter().take(1));
        }
        "dual_dgpu" => sel.extend(dgpus.into_iter().take(2)),
        "dual_dgpu_plus_igpu" => {
            sel.extend(dgpus.into_iter().take(2));
            sel.extend(igpus.into_iter().take(1));
        }
        "all_hybrid" => {
            sel.extend(dgpus.into_iter().take(2));
            sel.extend(igpus.into_iter().take(1));
            sel.extend(cpus.iter().take(1).cloned());
        }
        _ => return Err(format!("Unknown topology: {topology}")),
    }
    if sel.is_empty() {
        Ok(cpus.into_iter().take(1).collect())
    } else {
        Ok(sel)
    }
}

pub fn assign_live_stages(devices: &[ComputeDevice]) -> serde_json::Value {
    let dgpus: Vec<_> = devices.iter().filter(|d| d.kind == "dgpu").collect();
    let igpus: Vec<_> = devices.iter().filter(|d| d.kind == "igpu").collect();
    let cpus: Vec<_> = devices.iter().filter(|d| d.kind == "cpu").collect();

    let fallback = "cpu:0";
    let vocoder = dgpus
        .first()
        .copied()
        .or_else(|| igpus.first().copied())
        .or_else(|| devices.first())
        .map(|d| d.device_id.as_str())
        .unwrap_or(fallback);
    let feat = if dgpus.len() >= 2 {
        dgpus[1].device_id.as_str()
    } else if let Some(ig) = igpus.first() {
        ig.device_id.as_str()
    } else {
        vocoder
    };
    let cpu_dev = cpus
        .first()
        .copied()
        .or_else(|| devices.last())
        .map(|d| d.device_id.as_str())
        .unwrap_or(fallback);
    let pitch = if dgpus.len() >= 2 && !igpus.is_empty() {
        igpus[0].device_id.as_str()
    } else {
        cpu_dev
    };
    serde_json::json!({
        "vocoder_synth": vocoder,
        "feature_extract": feat,
        "pitch_f0": pitch,
        "faiss_lookup": cpu_dev,
        "sola_splice": cpu_dev,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveVramProfile {
    pub tier: String,
    pub device: String,
    pub vram_gb: f32,
    pub vocoder_dtype: String,
    pub f0_method: String,
    pub recommended_block_ms: usize,
    pub faiss_on_cpu: bool,
    pub use_cuda_graph: bool,
}

pub fn detect_live_vram_profile(devices: &[ComputeDevice]) -> LiveVramProfile {
    let max_vram_mb = devices
        .iter()
        .filter(|d| d.kind == "dgpu")
        .map(|d| d.vram_mb)
        .fold(0.0f32, f32::max);
    let vram_gb = ((max_vram_mb / 1024.0) * 10.0).round() / 10.0;
    if vram_gb <= 0.1 {
        LiveVramProfile {
            tier: "cpu".into(),
            device: "cpu".into(),
            vram_gb: 0.0,
            vocoder_dtype: "fp32".into(),
            f0_method: "fcpe".into(),
            recommended_block_ms: 80,
            faiss_on_cpu: true,
            use_cuda_graph: false,
        }
    } else if vram_gb < 6.5 {
        LiveVramProfile {
            tier: "live_compact".into(),
            device: "cuda:0".into(),
            vram_gb,
            vocoder_dtype: "fp16".into(),
            f0_method: "fcpe".into(),
            recommended_block_ms: 80,
            faiss_on_cpu: true,
            use_cuda_graph: false,
        }
    } else {
        LiveVramProfile {
            tier: "live_turbo".into(),
            device: "cuda:0".into(),
            vram_gb,
            vocoder_dtype: "fp16".into(),
            f0_method: "fcpe".into(),
            recommended_block_ms: 60,
            faiss_on_cpu: true,
            use_cuda_graph: true,
        }
    }
}
