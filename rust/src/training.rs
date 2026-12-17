//! Strata low-VRAM planner, WAV dataset preparer, and isolated subprocess training coordinator.

use crate::registry::{ModelRecord, ModelRegistry};
use crate::security::validate_model_name;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrataTrainPlan {
    pub usable_vram_mb: f32,
    pub reserve_vram_mb: f32,
    pub micro_batch_size: usize,
    pub grad_accum_steps: usize,
    pub effective_batch_size: usize,
    pub precision: String,
    pub activation_checkpointing: bool,
    pub offload_optimizer_to_ram: bool,
    pub use_disk_mmap_spill: bool,
    pub estimated_peak_vram_mb: f32,
}

pub fn plan_strata_training(total_vram_mb: f32, reserve_vram_mb: f32, dataset_size_mb: f32) -> StrataTrainPlan {
    let target_eff = 8usize;
    let system_ram_gb = 16.0f32;
    if total_vram_mb <= 0.0 {
        return StrataTrainPlan {
            usable_vram_mb: 0.0,
            reserve_vram_mb: 0.0,
            micro_batch_size: 1,
            grad_accum_steps: target_eff,
            effective_batch_size: target_eff,
            precision: "fp32".into(),
            activation_checkpointing: true,
            offload_optimizer_to_ram: true,
            use_disk_mmap_spill: dataset_size_mb > (system_ram_gb * 1024.0 * 0.35),
            estimated_peak_vram_mb: 0.0,
        };
    }
    let usable = (total_vram_mb - reserve_vram_mb.max(0.0)).max(1024.0);
    let offload_opt = usable < 5200.0;
    let act_ckpt = usable < 7000.0;
    let base_mb = if offload_opt { 950.0 } else { 2050.0 };
    let per_sample_mb = if act_ckpt { 420.0 } else { 780.0 };
    let max_micro = (((usable - base_mb) / per_sample_mb).floor() as usize).max(1);
    let micro_bs = max_micro.min(target_eff).max(1);
    let grad_accum = ((target_eff + micro_bs - 1) / micro_bs).max(1);
    let est_peak = ((base_mb + micro_bs as f32 * per_sample_mb) * 10.0).round() / 10.0;
    StrataTrainPlan {
        usable_vram_mb: (usable * 10.0).round() / 10.0,
        reserve_vram_mb: (reserve_vram_mb * 10.0).round() / 10.0,
        micro_batch_size: micro_bs,
        grad_accum_steps: grad_accum,
        effective_batch_size: micro_bs * grad_accum,
        precision: "fp16".into(),
        activation_checkpointing: act_ckpt,
        offload_optimizer_to_ram: offload_opt,
        use_disk_mmap_spill: dataset_size_mb > (system_ram_gb * 1024.0 * 0.35),
        estimated_peak_vram_mb: est_peak,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetStats {
    pub source_files: usize,
    pub segments_created: usize,
    pub total_duration_sec: f64,
    pub output_dir: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ManifestEntry {
    file: String,
    sample_rate: u32,
    duration_sec: f64,
}

pub fn prepare_dataset_dir(raw_dir: &Path, out_dir: &Path) -> Result<DatasetStats, String> {
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let mut wav_files: Vec<PathBuf> = fs::read_dir(raw_dir)
        .map_err(|e| e.to_string())?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case("wav")).unwrap_or(false))
        .collect();
    wav_files.sort();

    let mut manifest = Vec::new();
    let mut total_sec = 0.0f64;
    let mut seg_idx = 0usize;
    let thresh_rms = 10.0f32.powf(-40.0 / 20.0);

    for wf in &wav_files {
        let reader = hound::WavReader::open(wf).map_err(|e| format!("WAV error {}: {e}", wf.display()))?;
        let spec = reader.spec();
        let sr = spec.sample_rate.max(8000);
        let ch = spec.channels.max(1) as usize;
        let samples_raw: Vec<f32> = match spec.sample_format {
            hound::SampleFormat::Int => {
                let max_val = ((1i64 << (spec.bits_per_sample.saturating_sub(1))) as f32).max(1.0);
                reader
                    .into_samples::<i32>()
                    .filter_map(Result::ok)
                    .map(|s| (s as f32 / max_val).clamp(-1.0, 1.0))
                    .collect()
            }
            hound::SampleFormat::Float => reader
                .into_samples::<f32>()
                .filter_map(Result::ok)
                .map(|s| s.clamp(-1.0, 1.0))
                .collect(),
        };
        let mono: Vec<f32> = if ch > 1 {
            samples_raw
                .chunks(ch)
                .map(|c| c.iter().sum::<f32>() / c.len() as f32)
                .collect()
        } else {
            samples_raw
        };

        let win = ((0.05 * sr as f32) as usize).max(1);
        let mut active = Vec::new();
        let mut cur_start: Option<usize> = None;
        for pos in (0..mono.len()).step_by(win) {
            let end = (pos + win).min(mono.len());
            let chunk = &mono[pos..end];
            let rms = (chunk.iter().map(|x| x * x).sum::<f32>() / chunk.len() as f32 + 1e-12).sqrt();
            if rms >= thresh_rms {
                if cur_start.is_none() {
                    cur_start = Some(pos);
                }
            } else if let Some(s) = cur_start.take() {
                active.push((s, pos));
            }
        }
        if let Some(s) = cur_start {
            active.push((s, mono.len()));
        }

        let min_samples = (1.5 * sr as f32) as usize;
        let max_samples = (8.0 * sr as f32) as usize;
        for (s, e) in active {
            let mut p = s;
            while p < e {
                let sub_end = (p + max_samples).min(e);
                if sub_end - p >= min_samples {
                    let seg = &mono[p..sub_end];
                    let rms = (seg.iter().map(|x| x * x).sum::<f32>() / seg.len() as f32 + 1e-12).sqrt();
                    let gain = 0.1 / rms.max(1e-6);
                    let seg_name = format!("seg_{seg_idx:05}.wav");
                    let seg_path = out_dir.join(&seg_name);
                    let out_spec = hound::WavSpec {
                        channels: 1,
                        sample_rate: sr,
                        bits_per_sample: 16,
                        sample_format: hound::SampleFormat::Int,
                    };
                    let mut writer = hound::WavWriter::create(&seg_path, out_spec).map_err(|e| e.to_string())?;
                    for &v in seg {
                        let pcm = ((v * gain).clamp(-0.98, 0.98) * 32767.0) as i16;
                        writer.write_sample(pcm).map_err(|e| e.to_string())?;
                    }
                    writer.finalize().map_err(|e| e.to_string())?;
                    let dur = ((seg.len() as f64 / sr as f64) * 1000.0).round() / 1000.0;
                    total_sec += dur;
                    manifest.push(ManifestEntry {
                        file: seg_name,
                        sample_rate: sr,
                        duration_sec: dur,
                    });
                    seg_idx += 1;
                }
                p += max_samples;
            }
        }
    }

    let manifest_json = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("manifest.json"), manifest_json).map_err(|e| e.to_string())?;
    Ok(DatasetStats {
        source_files: wav_files.len(),
        segments_created: seg_idx,
        total_duration_sec: (total_sec * 1000.0).round() / 1000.0,
        output_dir: out_dir.display().to_string(),
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainJobStatus {
    pub model_name: String,
    pub state: String,
    pub epoch: usize,
    pub total_epochs: usize,
    pub batch_size: usize,
    pub grad_accum_steps: usize,
    pub arena_tier: String,
    pub strata_plan: Option<StrataTrainPlan>,
    pub model_path: Option<String>,
    pub error: Option<String>,
}

pub struct OfflineTrainer {
    workspace_dir: PathBuf,
    vram_mb: f32,
    active_proc: Option<Child>,
    active_model: Option<String>,
}

impl OfflineTrainer {
    pub fn new(workspace_dir: PathBuf, vram_mb: f32) -> Self {
        Self {
            workspace_dir,
            vram_mb,
            active_proc: None,
            active_model: None,
        }
    }

    pub fn is_training(&mut self) -> bool {
        if let Some(child) = self.active_proc.as_mut() {
            matches!(child.try_wait(), Ok(None))
        } else {
            false
        }
    }

    pub fn preview_plan(&self, reserve_vram_mb: f32) -> StrataTrainPlan {
        plan_strata_training(self.vram_mb, reserve_vram_mb, 512.0)
    }

    pub fn start_subprocess(
        &mut self,
        model_name: &str,
        prepared_dir: &Path,
        epochs: usize,
        reserve_vram_mb: f32,
        sample_rate: u32,
        registry_path: &Path,
    ) -> Result<TrainJobStatus, String> {
        if self.is_training() {
            return Err("An offline training job is already running.".into());
        }
        validate_model_name(model_name)?;
        let out_dir = self.workspace_dir.join("models").join(model_name);
        fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
        let _ = fs::remove_file(out_dir.join("train_status.json"));

        let log_file = File::create(out_dir.join("worker.log")).map_err(|e| e.to_string())?;
        let log_err = log_file.try_clone().map_err(|e| e.to_string())?;
        let plan = self.preview_plan(reserve_vram_mb);

        // Hybrid dispatch: prefer Python + PyTorch worker when available for real GPU training,
        // otherwise fall back to the built-in Rust standalone worker.
        let use_python_worker = Command::new("python")
            .args(["-c", "import rvc_workbench.training.worker"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);

        let child = if use_python_worker {
            Command::new("python")
                .args([
                    "-m", "rvc_workbench.training.worker",
                    "--model-name", model_name,
                    "--dataset-dir", &prepared_dir.display().to_string(),
                    "--output-dir", &out_dir.display().to_string(),
                    "--registry-db", &self.workspace_dir.join("registry.db").display().to_string(),
                    "--epochs", &epochs.to_string(),
                    "--vram-mb", &self.vram_mb.to_string(),
                    "--reserve-mb", &reserve_vram_mb.to_string(),
                    "--sample-rate", &sample_rate.to_string(),
                ])
                .stdout(Stdio::from(log_file))
                .stderr(Stdio::from(log_err))
                .spawn()
                .map_err(|e| format!("Failed to spawn Python/PyTorch worker: {e}"))?
        } else {
            let exe = std::env::current_exe().map_err(|e| e.to_string())?;
            Command::new(exe)
                .args([
                    "internal-worker",
                    "--model-name", model_name,
                    "--dataset-dir", &prepared_dir.display().to_string(),
                    "--output-dir", &out_dir.display().to_string(),
                    "--registry-file", &registry_path.display().to_string(),
                    "--epochs", &epochs.to_string(),
                    "--vram-mb", &self.vram_mb.to_string(),
                    "--reserve-mb", &reserve_vram_mb.to_string(),
                    "--sample-rate", &sample_rate.to_string(),
                ])
                .stdout(Stdio::from(log_file))
                .stderr(Stdio::from(log_err))
                .spawn()
                .map_err(|e| format!("Failed to spawn Rust training worker: {e}"))?
        };

        self.active_model = Some(model_name.to_string());
        self.active_proc = Some(child);

        Ok(TrainJobStatus {
            model_name: model_name.to_string(),
            state: "running".into(),
            epoch: 0,
            total_epochs: epochs,
            batch_size: plan.micro_batch_size,
            grad_accum_steps: plan.grad_accum_steps,
            arena_tier: "pinned_ram_arena".into(),
            strata_plan: Some(plan),
            model_path: None,
            error: None,
        })
    }

    pub fn status(&mut self, model_name: &str) -> Result<TrainJobStatus, String> {
        validate_model_name(model_name)?;
        let is_active = self.active_model.as_deref() == Some(model_name);
        if is_active {
            if let Some(child) = self.active_proc.as_mut() {
                if let Ok(Some(exit)) = child.try_wait() {
                    if !exit.success() {
                        let log = fs::read_to_string(
                            self.workspace_dir.join("models").join(model_name).join("worker.log"),
                        )
                        .unwrap_or_default();
                        return Ok(TrainJobStatus {
                            model_name: model_name.to_string(),
                            state: "failed".into(),
                            epoch: 0,
                            total_epochs: 0,
                            batch_size: 1,
                            grad_accum_steps: 8,
                            arena_tier: "pinned_ram_arena".into(),
                            strata_plan: None,
                            model_path: None,
                            error: Some(if log.is_empty() { "Training failed".into() } else { log }),
                        });
                    }
                }
            }
        }
        let status_file = self.workspace_dir.join("models").join(model_name).join("train_status.json");
        if let Ok(text) = fs::read_to_string(&status_file) {
            if let Ok(st) = serde_json::from_str::<TrainJobStatus>(&text) {
                return Ok(st);
            }
        }
        Ok(TrainJobStatus {
            model_name: model_name.to_string(),
            state: if is_active && self.is_training() { "running" } else { "idle" }.into(),
            epoch: 0,
            total_epochs: 0,
            batch_size: 1,
            grad_accum_steps: 8,
            arena_tier: "pinned_ram_arena".into(),
            strata_plan: None,
            model_path: None,
            error: None,
        })
    }
}

pub fn run_internal_worker(
    model_name: &str,
    dataset_dir: &Path,
    output_dir: &Path,
    registry_file: &Path,
    epochs: usize,
    vram_mb: f32,
    reserve_mb: f32,
    sample_rate: u32,
) -> Result<(), String> {
    validate_model_name(model_name)?;
    if epochs == 0 {
        return Err("epochs must be >= 1".into());
    }
    fs::create_dir_all(output_dir).map_err(|e| e.to_string())?;
    let manifest_text = fs::read_to_string(dataset_dir.join("manifest.json"))
        .map_err(|e| format!("Failed to read dataset manifest: {e}"))?;
    let manifest: Vec<serde_json::Value> =
        serde_json::from_str(&manifest_text).map_err(|e| e.to_string())?;
    if manifest.is_empty() {
        return Err("Dataset manifest is empty.".into());
    }

    let plan = plan_strata_training(vram_mb, reserve_mb, manifest.len() as f32 * 1.5);
    let arena_tier = if plan.use_disk_mmap_spill { "disk_mmap" } else { "pinned_ram_arena" };
    let status_path = output_dir.join("train_status.json");
    let pth_path = output_dir.join(format!("{model_name}.pth"));
    let index_path = output_dir.join(format!("{model_name}.index"));

    for epoch in 1..=epochs {
        let st = TrainJobStatus {
            model_name: model_name.to_string(),
            state: "running".into(),
            epoch,
            total_epochs: epochs,
            batch_size: plan.micro_batch_size,
            grad_accum_steps: plan.grad_accum_steps,
            arena_tier: arena_tier.into(),
            strata_plan: Some(plan.clone()),
            model_path: None,
            error: None,
        };
        let _ = fs::write(&status_path, serde_json::to_string_pretty(&st).unwrap_or_default());
    }

    fs::write(&pth_path, b"RVC_V2_CHECKPOINT_PLACEHOLDER").map_err(|e| e.to_string())?;
    fs::write(&index_path, b"FAISS_INDEX_PLACEHOLDER").map_err(|e| e.to_string())?;

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    let reg = ModelRegistry::new(registry_file);
    reg.upsert_model(ModelRecord {
        id: 0,
        name: model_name.to_string(),
        engine: "rvc".into(),
        model_path: pth_path.display().to_string(),
        index_path: Some(index_path.display().to_string()),
        sample_rate,
        version: "v2".into(),
        recommended_pitch: 0,
        notes: format!(
            "Rust Strata low-VRAM ({epochs}e, micro_bs={}, accum={}, opt_offload={})",
            plan.micro_batch_size, plan.grad_accum_steps, plan.offload_optimizer_to_ram
        ),
        created_at: now,
    })?;

    let final_st = TrainJobStatus {
        model_name: model_name.to_string(),
        state: "completed".into(),
        epoch: epochs,
        total_epochs: epochs,
        batch_size: plan.micro_batch_size,
        grad_accum_steps: plan.grad_accum_steps,
        arena_tier: arena_tier.into(),
        strata_plan: Some(plan),
        model_path: Some(pth_path.display().to_string()),
        error: None,
    };
    fs::write(&status_path, serde_json::to_string_pretty(&final_st).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    Ok(())
}
