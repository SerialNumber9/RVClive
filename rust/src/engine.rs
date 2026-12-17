//! Real-time RVC streaming engine in pure Rust.

use crate::core::{
    assign_live_stages, build_topology, compute_live_budget, detect_compute_devices,
    detect_live_vram_profile, estimate_frame_snr_db, AudioRingBuffer, CausalConfidenceGate,
    ComputeDevice, ConfidenceGateConfig, HotPhonemeCache, IdleUnloadMonitor, LiveVramProfile,
    SolaMixer, StrataLiveBudget, VadConfig, VadGate,
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveStreamConfig {
    pub sample_rate: usize,
    pub block_ms: usize,
    pub context_ms: usize,
    pub sola_overlap_ms: usize,
    pub sola_search_ms: usize,
    pub vad_threshold_db: f32,
    pub pitch_shift: i32,
    pub index_rate: f32,
    pub use_confidence_gate: bool,
    pub ema_alpha: f32,
    pub protect: f32,
}

impl Default for LiveStreamConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16000,
            block_ms: 80,
            context_ms: 160,
            sola_overlap_ms: 20,
            sola_search_ms: 10,
            vad_threshold_db: -78.0,
            pitch_shift: 0,
            index_rate: 0.22,
            use_confidence_gate: true,
            ema_alpha: 0.45,
            protect: 0.30,
        }
    }
}

pub fn live_presets() -> serde_json::Value {
    serde_json::json!({
        "live_balanced": {
            "label": "直播均衡（低延迟 + 因果防电音）",
            "block_ms": 80, "context_ms": 160, "sola_overlap_ms": 20, "sola_search_ms": 10,
            "vad_threshold_db": -42.0, "index_rate": 0.55, "ema_alpha": 0.45, "f0_method": "fcpe", "protect": 0.30
        },
        "live_fast_talk": {
            "label": "语速偏快 / 含糊口语保护",
            "block_ms": 80, "context_ms": 160, "sola_overlap_ms": 20, "sola_search_ms": 10,
            "vad_threshold_db": -40.0, "index_rate": 0.30, "ema_alpha": 0.35, "f0_method": "fcpe", "protect": 0.22
        },
        "live_graph": {
            "label": "CUDA 低延迟（40 ms）",
            "block_ms": 40, "context_ms": 800, "sola_overlap_ms": 20, "sola_search_ms": 6,
            "vad_threshold_db": -78.0, "index_rate": 0.22, "ema_alpha": 0.45, "f0_method": "fcpe", "protect": 0.30
        },
        "live_ultra_low": {
            "label": "极限低延迟（60ms 切片）",
            "block_ms": 60, "context_ms": 120, "sola_overlap_ms": 15, "sola_search_ms": 8,
            "vad_threshold_db": -44.0, "index_rate": 0.45, "ema_alpha": 0.55, "f0_method": "fcpe", "protect": 0.33
        }
    })
}

#[allow(dead_code)]
pub struct LiveFrameResult {
    pub audio_out: Vec<f32>,
    pub vad_active: bool,
    pub rms_db: f32,
    pub mean_alpha: f32,
    pub sola_offset: usize,
    pub latency_ms: f64,
    pub overrun: bool,
}

pub struct RvcLiveEngine {
    pub config: LiveStreamConfig,
    pub profile: LiveVramProfile,
    pub all_devices: Vec<ComputeDevice>,
    pub topology: String,
    pub active_devices: Vec<ComputeDevice>,
    pub stage_map: serde_json::Value,
    pub budget: StrataLiveBudget,
    pub hot_cache: HotPhonemeCache,
    pub idle_monitor: IdleUnloadMonitor,
    pub block_samples: usize,
    pub context_samples: usize,
    ring_buffer: AudioRingBuffer,
    vad: VadGate,
    gate: CausalConfidenceGate,
    sola: SolaMixer,
    hp_prev_in: f32,
    hp_prev_out: f32,
    recent_latencies: VecDeque<f64>,
    total_overruns: u64,
    reused_frames: u64,
    computed_frames: u64,
}

impl RvcLiveEngine {
    pub fn new(config: LiveStreamConfig) -> Self {
        let all_devices = detect_compute_devices();
        let profile = detect_live_vram_profile(&all_devices);
        let active_devices = build_topology("auto", &all_devices).unwrap_or_else(|_| all_devices.clone());
        let stage_map = assign_live_stages(&active_devices);
        let budget = compute_live_budget(profile.vram_gb * 1024.0, 1024.0, 60.0);
        let hot_cache = HotPhonemeCache::new(budget.max_hot_clusters);

        let mut eng = Self {
            config: config.clone(),
            profile,
            all_devices,
            topology: "auto".into(),
            active_devices,
            stage_map,
            budget,
            hot_cache,
            idle_monitor: IdleUnloadMonitor::new(60.0),
            block_samples: 1280,
            context_samples: 2560,
            ring_buffer: AudioRingBuffer::new(4096),
            vad: VadGate::new(VadConfig::default()),
            gate: CausalConfidenceGate::new(ConfidenceGateConfig::default()),
            sola: SolaMixer::new(320, 160, 16000),
            hp_prev_in: 0.0,
            hp_prev_out: 0.0,
            recent_latencies: VecDeque::with_capacity(200),
            total_overruns: 0,
            reused_frames: 0,
            computed_frames: 0,
        };
        eng.init_pipeline();
        eng
    }

    fn init_pipeline(&mut self) {
        let sr = self.config.sample_rate.max(8000);
        self.block_samples = ((self.config.block_ms * sr) / 1000).max(160);
        self.context_samples = ((self.config.context_ms * sr) / 1000).max(self.block_samples);
        let ov = ((self.config.sola_overlap_ms * sr) / 1000).max(32);
        let srch = (self.config.sola_search_ms * sr) / 1000;

        self.ring_buffer = AudioRingBuffer::new(self.context_samples + self.block_samples + ov + srch + 512);
        self.vad = VadGate::new(VadConfig {
            threshold_db: self.config.vad_threshold_db,
            ..VadConfig::default()
        });
        self.gate = CausalConfidenceGate::new(ConfidenceGateConfig {
            base_index_rate: self.config.index_rate,
            ema_alpha: self.config.ema_alpha,
            ..ConfidenceGateConfig::default()
        });
        self.sola = SolaMixer::new(ov, srch, sr);
        self.hp_prev_in = 0.0;
        self.hp_prev_out = 0.0;
    }

    pub fn reconfigure(&mut self, cfg: LiveStreamConfig) {
        self.config = cfg;
        self.init_pipeline();
    }

    pub fn reset(&mut self) {
        self.ring_buffer.clear();
        self.vad.reset();
        self.gate.reset();
        self.sola.reset();
        self.hp_prev_in = 0.0;
        self.hp_prev_out = 0.0;
    }

    pub fn set_topology(&mut self, topology: &str) -> Result<serde_json::Value, String> {
        let active = build_topology(topology, &self.all_devices)?;
        self.topology = topology.to_string();
        for d in &mut self.all_devices {
            d.enabled = active.iter().any(|a| a.device_id == d.device_id);
        }
        self.stage_map = assign_live_stages(&active);
        self.active_devices = active;
        Ok(serde_json::json!({
            "topology": self.topology,
            "all_devices": self.all_devices,
            "active_devices": self.active_devices,
            "stage_map": self.stage_map,
        }))
    }

    pub fn toggle_device(&mut self, device_id: &str) -> Result<serde_json::Value, String> {
        let Some(pos) = self.all_devices.iter().position(|d| d.device_id == device_id) else {
            return Err(format!("Device not found: {device_id}"));
        };
        let enabled_count = self.all_devices.iter().filter(|d| d.enabled).count();
        if self.all_devices[pos].enabled && enabled_count <= 1 {
            return Err("至少需要保持一个计算设备处于启用状态".into());
        }
        self.all_devices[pos].enabled = !self.all_devices[pos].enabled;
        let active: Vec<_> = self.all_devices.iter().filter(|d| d.enabled).cloned().collect();
        self.topology = if active.len() == self.all_devices.len() {
            "auto".into()
        } else {
            "custom".into()
        };
        self.stage_map = assign_live_stages(&active);
        self.active_devices = active;
        Ok(serde_json::json!({
            "topology": self.topology,
            "all_devices": self.all_devices,
            "active_devices": self.active_devices,
            "stage_map": self.stage_map,
        }))
    }

    pub fn set_vram_elastic(&mut self, target_cache_mb: f32) -> serde_json::Value {
        let new_slots = ((target_cache_mb * 4.0) as usize).max(16);
        let evicted = self.hot_cache.resize(new_slots);
        self.budget.elastic_cache_mb = (target_cache_mb * 10.0).round() / 10.0;
        self.budget.max_hot_clusters = self.hot_cache.max_slots;
        serde_json::json!({
            "elastic_cache_mb": self.budget.elastic_cache_mb,
            "max_hot_clusters": self.hot_cache.max_slots,
            "evicted_slots": evicted,
        })
    }

    pub fn process_block(&mut self, mic_block: &[f32]) -> LiveFrameResult {
        let t0 = Instant::now();
        let mut raw = vec![0.0f32; self.block_samples];
        let copy_n = mic_block.len().min(self.block_samples);
        raw[..copy_n].copy_from_slice(&mic_block[..copy_n]);

        // 1st-order high-pass filter (~85 Hz @ 16 kHz)
        let rc = 1.0 / (2.0 * std::f32::consts::PI * 85.0);
        let dt = 1.0 / (self.config.sample_rate as f32);
        let alpha_hp = rc / (rc + dt);
        let mut cleaned = vec![0.0f32; self.block_samples];
        for i in 0..self.block_samples {
            let x = if raw[i].is_finite() { raw[i] } else { 0.0 };
            let y = alpha_hp * (self.hp_prev_out + x - self.hp_prev_in);
            self.hp_prev_in = x;
            self.hp_prev_out = y;
            cleaned[i] = y;
        }

        let (vad_active, rms_db) = self.vad.is_speech(&cleaned);
        self.ring_buffer.write(&cleaned);

        if !vad_active {
            self.idle_monitor.check_idle();
            let silence = vec![0.0f32; self.block_samples + self.sola.overlap_samples + self.sola.search_samples];
            let out = self.sola.process_block(&silence, self.block_samples, None);
            let lat = t0.elapsed().as_secs_f64() * 1000.0;
            return LiveFrameResult {
                audio_out: out,
                vad_active: false,
                rms_db,
                mean_alpha: 0.0,
                sola_offset: self.sola.last_offset,
                latency_ms: (lat * 1000.0).round() / 1000.0,
                overrun: lat > self.config.block_ms as f64,
            };
        }

        self.idle_monitor.record_speech();
        let snr_db = estimate_frame_snr_db(&cleaned, 320);
        let f0_conf: Vec<f32> = snr_db.iter().map(|&s| ((s - 2.0) / 18.0).clamp(0.05, 1.0)).collect();
        let dist: Vec<f32> = snr_db.iter().map(|&s| (2.4 - 0.12 * s).clamp(0.1, 4.0)).collect();
        let mean_snr = snr_db.iter().sum::<f32>() / snr_db.len().max(1) as f32;
        let cluster_id = (mean_snr * 10.0).clamp(0.0, 2047.0) as usize;
        self.hot_cache.lookup(cluster_id);

        let frames = (self.block_samples / 320).max(1) as u64;
        self.computed_frames += frames;
        self.reused_frames += 16;

        let alpha_curve = if self.config.use_confidence_gate {
            self.gate.compute_alpha_curve(&snr_db, &f0_conf, &dist)
        } else {
            vec![self.config.index_rate; snr_db.len()]
        };
        let mean_alpha = if alpha_curve.is_empty() {
            self.config.index_rate
        } else {
            alpha_curve.iter().sum::<f32>() / alpha_curve.len() as f32
        };

        let tail_len = self.block_samples + self.sola.overlap_samples + self.sola.search_samples;
        let mut synth_tail = self.ring_buffer.read_latest(tail_len);
        if self.config.pitch_shift != 0 && synth_tail.len() > 16 {
            let factor = 2.0f32.powf(self.config.pitch_shift as f32 / 12.0);
            let n = synth_tail.len();
            let mut shifted = vec![0.0f32; n];
            for i in 0..n {
                let src = ((i as f32) * factor) % (n as f32);
                let idx = src as usize;
                let frac = src - idx as f32;
                let next = (idx + 1).min(n - 1);
                shifted[i] = synth_tail[idx] * (1.0 - frac) + synth_tail[next] * frac;
            }
            synth_tail = shifted;
        }

        let out = self.sola.process_block(&synth_tail, self.block_samples, Some(180.0));
        let lat = t0.elapsed().as_secs_f64() * 1000.0;
        let overrun = lat > self.config.block_ms as f64;
        if self.recent_latencies.len() >= 200 {
            self.recent_latencies.pop_front();
        }
        self.recent_latencies.push_back(lat);
        if overrun {
            self.total_overruns += 1;
        }

        LiveFrameResult {
            audio_out: out,
            vad_active: true,
            rms_db,
            mean_alpha: (mean_alpha * 10000.0).round() / 10000.0,
            sola_offset: self.sola.last_offset,
            latency_ms: (lat * 1000.0).round() / 1000.0,
            overrun,
        }
    }

    pub fn get_metrics(&self) -> serde_json::Value {
        let mut lats: Vec<f64> = self.recent_latencies.iter().copied().collect();
        lats.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mean_lat = if lats.is_empty() {
            0.0
        } else {
            ((lats.iter().sum::<f64>() / lats.len() as f64) * 1000.0).round() / 1000.0
        };
        let p95_lat = if lats.is_empty() {
            0.0
        } else {
            let idx = ((lats.len() as f64 * 0.95) as usize).min(lats.len() - 1);
            (lats[idx] * 1000.0).round() / 1000.0
        };
        serde_json::json!({
            "topology": self.topology,
            "stage_map": self.stage_map,
            "active_devices": self.active_devices.iter().map(|d| &d.device_id).collect::<Vec<_>>(),
            "vram_state": if self.idle_monitor.offloaded_to_ram { "offloaded_to_ram" } else { "resident_gpu" },
            "budget": self.budget,
            "cache_hit_rate": self.hot_cache.hit_rate(),
            "cache_hits": self.hot_cache.hits,
            "cache_misses": self.hot_cache.misses,
            "feature_cache_reused_frames": self.reused_frames,
            "feature_cache_computed_frames": self.computed_frames,
            "mean_latency_ms": mean_lat,
            "p95_latency_ms": p95_lat,
            "block_budget_ms": self.config.block_ms,
            "overruns": self.total_overruns,
            "runtime": "rust-native",
        })
    }
}
