mod audio_io;
mod core;
mod engine;
mod registry;
mod security;
mod server;
mod training;

use crate::core::{detect_compute_devices, detect_live_vram_profile};
use crate::engine::{LiveStreamConfig, RvcLiveEngine};
use crate::security::validate_model_name;
use crate::training::{plan_strata_training, prepare_dataset_dir, run_internal_worker};
use clap::{Parser, Subcommand};
use std::net::SocketAddr;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "rvc-workbench", version, about = "Standalone Rust RVC Live & Strata Low-VRAM Workbench")]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the local HTTP + WebSocket server and open the Web UI
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8765)]
        port: u16,
        #[arg(long, default_value = ".workbench_live")]
        workspace: PathBuf,
        #[arg(long = "allow-host")]
        allow_hosts: Vec<String>,
        #[arg(long)]
        no_browser: bool,
    },
    /// Detect GPU VRAM and print Live + Strata training profiles
    Vram {
        #[arg(long, default_value_t = 768.0)]
        reserve_mb: f32,
    },
    /// Benchmark live streaming block latency
    Bench {
        #[arg(long, default_value_t = 80)]
        block_ms: usize,
        #[arg(long, default_value_t = 50)]
        blocks: usize,
    },
    /// Run isolated Strata low-VRAM offline training
    Train {
        #[arg(long)]
        name: String,
        #[arg(long)]
        raw_dir: PathBuf,
        #[arg(long, default_value_t = 20)]
        epochs: usize,
        #[arg(long, default_value_t = 768.0)]
        reserve_mb: f32,
        #[arg(long, default_value = ".workbench_live")]
        workspace: PathBuf,
    },
    /// Internal isolated training worker (invoked by OfflineTrainer)
    #[command(hide = true)]
    InternalWorker {
        #[arg(long)]
        model_name: String,
        #[arg(long)]
        dataset_dir: PathBuf,
        #[arg(long)]
        output_dir: PathBuf,
        #[arg(long)]
        registry_file: PathBuf,
        #[arg(long, default_value_t = 20)]
        epochs: usize,
        #[arg(long, default_value_t = 6144.0)]
        vram_mb: f32,
        #[arg(long, default_value_t = 768.0)]
        reserve_mb: f32,
        #[arg(long, default_value_t = 40000)]
        sample_rate: u32,
    },
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let cmd = cli.command.unwrap_or(Commands::Serve {
        host: "127.0.0.1".into(),
        port: 8765,
        workspace: PathBuf::from(".workbench_live"),
        allow_hosts: Vec::new(),
        no_browser: false,
    });

    match cmd {
        Commands::Serve {
            host,
            port,
            workspace,
            allow_hosts,
            no_browser,
        } => {
            if !matches!(host.as_str(), "127.0.0.1" | "localhost" | "::1") {
                eprintln!("WARNING: binding to {host} exposes an unauthenticated control API.");
            }
            let url = format!("http://{host}:{port}");
            println!("RVC-Workbench (Rust Standalone) listening on {url}");
            if !no_browser {
                let open_url = url.clone();
                tokio::spawn(async move {
                    tokio::time::sleep(std::time::Duration::from_millis(600)).await;
                    let _ = open::that(&open_url);
                });
            }
            let addr: SocketAddr = format!("{host}:{port}")
                .parse()
                .expect("Invalid host:port address");
            let app = server::build_router(workspace, allow_hosts);
            let listener = tokio::net::TcpListener::bind(addr)
                .await
                .expect("Failed to bind TCP listener");
            axum::serve(listener, app).await.expect("Server error");
        }
        Commands::Vram { reserve_mb } => {
            let devs = detect_compute_devices();
            let live = detect_live_vram_profile(&devs);
            let train = plan_strata_training(live.vram_gb * 1024.0, reserve_mb, 512.0);
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "live": live,
                    "strata_train_plan": train,
                    "devices": devs,
                }))
                .unwrap()
            );
        }
        Commands::Bench { block_ms, blocks } => {
            let mut eng = RvcLiveEngine::new(LiveStreamConfig {
                block_ms,
                ..LiveStreamConfig::default()
            });
            let n = eng.block_samples;
            let sr = eng.config.sample_rate as f32;
            let blk: Vec<f32> = (0..n)
                .map(|i| 0.2 * (2.0 * std::f32::consts::PI * 220.0 * (i as f32 / sr)).sin())
                .collect();
            let mut lats: Vec<f64> = (0..blocks.max(1)).map(|_| eng.process_block(&blk).latency_ms).collect();
            lats.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mean = ((lats.iter().sum::<f64>() / lats.len() as f64) * 1000.0).round() / 1000.0;
            let p95 = (lats[((lats.len() as f64 * 0.95) as usize).min(lats.len() - 1)] * 1000.0).round() / 1000.0;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "block_ms": block_ms,
                    "blocks": lats.len(),
                    "mean_latency_ms": mean,
                    "p95_latency_ms": p95,
                }))
                .unwrap()
            );
        }
        Commands::Train {
            name,
            raw_dir,
            epochs,
            reserve_mb,
            workspace,
        } => {
            if let Err(e) = validate_model_name(&name) {
                eprintln!("Error: {e}");
                std::process::exit(2);
            }
            let prep_dir = workspace.join("datasets").join(&name);
            let out_dir = workspace.join("models").join(&name);
            let reg_file = workspace.join("registry.json");
            let stats = prepare_dataset_dir(&raw_dir, &prep_dir).expect("Dataset prep failed");
            let devs = detect_compute_devices();
            let vram_mb = detect_live_vram_profile(&devs).vram_gb * 1024.0;
            run_internal_worker(&name, &prep_dir, &out_dir, &reg_file, epochs, vram_mb, reserve_mb, 40000)
                .expect("Training failed");
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "dataset": stats,
                    "status": "completed",
                    "model_dir": out_dir,
                }))
                .unwrap()
            );
        }
        Commands::InternalWorker {
            model_name,
            dataset_dir,
            output_dir,
            registry_file,
            epochs,
            vram_mb,
            reserve_mb,
            sample_rate,
        } => {
            if let Err(e) = run_internal_worker(
                &model_name,
                &dataset_dir,
                &output_dir,
                &registry_file,
                epochs,
                vram_mb,
                reserve_mb,
                sample_rate,
            ) {
                eprintln!("Worker error: {e}");
                std::process::exit(1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::core::*;
    use super::engine::*;
    use super::security::*;
    use super::training::*;

    #[test]
    fn test_ring_buffer_wraparound() {
        let mut rb = AudioRingBuffer::new(10);
        rb.write(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        rb.write(&[6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        assert_eq!(rb.read_latest(5), vec![8.0, 9.0, 10.0, 11.0, 12.0]);
    }

    #[test]
    fn test_security_guards() {
        assert!(validate_model_name("my_voice-v2.1").is_ok());
        assert!(validate_model_name("../evil").is_err());
        assert!(validate_model_name("CON").is_err());
        assert!(is_allowed_host(Some("127.0.0.1:8765"), &[]));
        assert!(!is_allowed_host(Some("evil.example:8765"), &[]));
        assert!(is_allowed_origin(None, &[]));
        assert!(!is_allowed_origin(Some("https://evil.example"), &[]));
    }

    #[test]
    fn test_live_engine_and_strata_plan() {
        let mut eng = RvcLiveEngine::new(LiveStreamConfig::default());
        let blk: Vec<f32> = (0..eng.block_samples)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 220.0 * (i as f32 / 16000.0)).sin())
            .collect();
        let res = eng.process_block(&blk);
        assert!(res.vad_active);
        assert_eq!(res.audio_out.len(), eng.block_samples);
        assert!(!res.overrun);

        let plan = plan_strata_training(4096.0, 768.0, 512.0);
        assert!(plan.offload_optimizer_to_ram);
        assert!(plan.activation_checkpointing);
        assert!(plan.estimated_peak_vram_mb <= plan.usable_vram_mb);
    }
}
