//! Native WASAPI/CoreAudio/ALSA real-time audio router & virtual soundcard bridge via cpal.

use crate::{engine::RvcLiveEngine, registry::ModelRecord};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Instant;

#[derive(Default, Serialize)]
struct LiveStats {
    ready: bool,
    index_bytes: Option<u64>,
    blocks: u64,
    dropped: u64,
    underruns: u64,
    overruns: u64,
    last_ms: f64,
    mean_ms: f64,
    p95_ms: f64,
    peak_ms: f64,
    queue_ms: usize,
    block_ms: usize,
    error: Option<String>,
}

pub fn runtime(workspace: &std::path::Path) -> PathBuf {
    if cfg!(windows) {
        workspace.join("runtime").join("python.exe")
    } else {
        workspace.join("venv/bin/python")
    }
}
pub fn runtime_ready(workspace: &std::path::Path) -> bool {
    runtime(workspace).is_file()
        && (!cfg!(windows)
            || [
                "runtime/verified.txt",
                "runtime/contentvec/config.json",
                "runtime/contentvec/model.safetensors",
                "runtime/Lib/site-packages/torch/__init__.py",
                "runtime/Lib/site-packages/torchfcpe/__init__.py",
                "runtime/Lib/site-packages/faiss/__init__.py",
            ]
            .iter()
            .all(|f| workspace.join(f).is_file()))
}
pub fn sources() -> PathBuf {
    let installed = std::env::current_exe()
        .unwrap()
        .parent()
        .unwrap()
        .join("src");
    if installed.join("rvclive/engines/rvc_v2_infer.py").is_file() {
        return installed;
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dev = root.join("../../src");
    if dev.join("rvclive").is_dir() {
        dev
    } else {
        root.join("../src")
    }
}

fn enqueue(q: &Mutex<VecDeque<f32>>, samples: &[f32], rate: usize, pad: usize, first: bool) {
    let mut q = q.lock().unwrap();
    if first {
        q.extend(std::iter::repeat(0.0).take(rate * pad / 1000));
    }
    let cap = rate * pad / 1000 + samples.len() * 2;
    if q.len() + samples.len() > cap {
        let n = q.len() + samples.len() - cap;
        q.drain(..n);
    }
    q.extend(samples.iter().copied());
}

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VirtualAudioConfig {
    pub sample_rate: u32,
    pub buffer_ms: u32,
    pub input_gain_db: f32,
    pub output_gain_db: f32,
    pub stereo_mirror: bool,
    pub muted: bool,
    #[serde(default)]
    pub monitor_enabled: bool,
}

impl Default for VirtualAudioConfig {
    fn default() -> Self {
        Self {
            sample_rate: 48000,
            buffer_ms: 40,
            input_gain_db: -18.0,
            output_gain_db: 0.0,
            stereo_mirror: true,
            muted: false,
            monitor_enabled: false,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct AudioDeviceInfo {
    pub id: usize,
    pub name: String,
    pub is_default: bool,
    pub is_virtual: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct AudioDevicesSnapshot {
    pub inputs: Vec<AudioDeviceInfo>,
    pub outputs: Vec<AudioDeviceInfo>,
    pub virtual_cable_detected: bool,
}

fn is_virtual_device_name(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    l.contains("cable")
        || l.contains("virtual")
        || l.contains("voicemeeter")
        || l.contains("vb-audio")
        || l.contains("blackhole")
        || l.contains("loopback")
}

pub fn list_audio_devices() -> AudioDevicesSnapshot {
    let host = cpal::default_host();
    let def_in = host.default_input_device().and_then(|d| d.name().ok());
    let def_out = host.default_output_device().and_then(|d| d.name().ok());

    let mut inputs = Vec::new();
    if let Ok(devs) = host.input_devices() {
        for (id, d) in devs.enumerate() {
            if let Ok(name) = d.name() {
                inputs.push(AudioDeviceInfo {
                    id,
                    is_default: def_in.as_deref() == Some(name.as_str()),
                    is_virtual: is_virtual_device_name(&name),
                    name,
                });
            }
        }
    }

    let mut outputs = Vec::new();
    let mut virtual_cable_detected = false;
    if let Ok(devs) = host.output_devices() {
        for (id, d) in devs.enumerate() {
            if let Ok(name) = d.name() {
                let virt = is_virtual_device_name(&name);
                if virt {
                    virtual_cable_detected = true;
                }
                outputs.push(AudioDeviceInfo {
                    id,
                    is_default: def_out.as_deref() == Some(name.as_str()),
                    is_virtual: virt,
                    name,
                });
            }
        }
    }

    AudioDevicesSnapshot {
        inputs,
        outputs,
        virtual_cable_detected,
    }
}

pub struct AudioRouter {
    running: Arc<AtomicBool>,
    pub config: Arc<Mutex<VirtualAudioConfig>>,
    input_name: Option<String>,
    output_name: Option<String>,
    stats: Arc<Mutex<LiveStats>>,
    child: Option<std::process::Child>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl AudioRouter {
    pub fn new() -> Self {
        Self {
            running: Arc::new(AtomicBool::new(false)),
            config: Arc::new(Mutex::new(VirtualAudioConfig::default())),
            input_name: None,
            output_name: None,
            stats: Default::default(),
            child: None,
            worker: None,
        }
    }

    pub fn get_config(&self) -> VirtualAudioConfig {
        self.config.lock().unwrap().clone()
    }

    pub fn set_config(&self, cfg: VirtualAudioConfig) -> VirtualAudioConfig {
        let mut c = self.config.lock().unwrap();
        c.sample_rate = match cfg.sample_rate {
            16000 | 44100 | 48000 => cfg.sample_rate,
            _ => 48000,
        };
        c.buffer_ms = cfg.buffer_ms.clamp(10, 250);
        c.input_gain_db = cfg.input_gain_db.clamp(-24.0, 24.0);
        c.output_gain_db = cfg.output_gain_db.clamp(-36.0, 18.0);
        c.stereo_mirror = cfg.stereo_mirror;
        c.muted = cfg.muted;
        c.monitor_enabled = cfg.monitor_enabled;
        c.clone()
    }

    pub fn status(&self) -> serde_json::Value {
        serde_json::json!({
            "running": self.running.load(Ordering::Relaxed),
            "input_device": self.input_name,
            "output_device": self.output_name,
            "config": self.get_config(), "live": &*self.stats.lock().unwrap(),
        })
    }

    pub fn memory(&self) -> serde_json::Value {
        if !self.running.load(Ordering::Relaxed) {
            return serde_json::Value::Null;
        }
        #[cfg(windows)]
        let resident = self.child.as_ref().and_then(|child| {
            use std::os::windows::io::AsRawHandle;
            use windows::Win32::Foundation::HANDLE;
            use windows::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
            let mut info = PROCESS_MEMORY_COUNTERS::default();
            // The router owns the child handle for the entire query.
            let size = std::mem::size_of_val(&info) as u32;
            unsafe { GetProcessMemoryInfo(HANDLE(child.as_raw_handle()), &mut info, size) }.ok()?;
            Some(info.WorkingSetSize)
        });
        #[cfg(not(windows))]
        let resident: Option<usize> = None;
        let stats = self.stats.lock().unwrap();
        serde_json::json!({"resident_bytes":resident,"index_bytes":stats.index_bytes,"ready":stats.ready})
    }

    pub fn stop(&mut self) {
        self.running.store(false, Ordering::SeqCst);
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
        self.input_name = None;
        self.output_name = None;
    }

    pub fn start(
        &mut self,
        input_id: Option<usize>,
        output_id: Option<usize>,
        monitor_output_id: Option<usize>,
        engine: Arc<Mutex<RvcLiveEngine>>,
        model: ModelRecord,
        workspace: PathBuf,
    ) -> Result<serde_json::Value, String> {
        self.stop();

        let host = cpal::default_host();
        let in_dev = match input_id {
            Some(idx) => host
                .input_devices()
                .map_err(|e| e.to_string())?
                .nth(idx)
                .ok_or_else(|| format!("Input device #{idx} not found"))?,
            None => host
                .default_input_device()
                .ok_or_else(|| "No default input microphone found".to_string())?,
        };
        let out_dev = match output_id {
            Some(idx) => host
                .output_devices()
                .map_err(|e| e.to_string())?
                .nth(idx)
                .ok_or_else(|| format!("Output device #{idx} not found"))?,
            None => host
                .default_output_device()
                .ok_or_else(|| "No default output device found".to_string())?,
        };

        let in_name = in_dev.name().unwrap_or_else(|_| "Input".into());
        let out_name = out_dev.name().unwrap_or_else(|_| "Output".into());
        let in_cfg = in_dev.default_input_config().map_err(|e| e.to_string())?;
        let out_cfg = out_dev.default_output_config().map_err(|e| e.to_string())?;
        let in_channels = in_cfg.channels() as usize;
        let out_channels = out_cfg.channels() as usize;

        // Optional secondary monitor output device (headphones / speakers)
        let mon_dev_opt = match monitor_output_id {
            Some(idx) if Some(idx) != output_id => {
                host.output_devices().ok().and_then(|mut it| it.nth(idx))
            }
            _ => None,
        };

        let input_rate = in_cfg.sample_rate().0 as usize;
        let output_rate = out_cfg.sample_rate().0 as usize;
        let monitor_rate = mon_dev_opt
            .as_ref()
            .and_then(|d| d.default_output_config().ok())
            .map(|c| c.sample_rate().0 as usize);
        let config = engine.lock().unwrap().config.clone();
        let ms = ((config.block_ms + 10) / 20 * 20).clamp(40, 160);
        let count = input_rate * ms / 1000;
        let pad = self.get_config().buffer_ms.clamp(10, 120) as usize;
        let mut cmd = Command::new(runtime(&workspace));
        cmd.env_remove("PYTHONHOME")
            .env("PYTHONPATH", sources())
            .env("PYTHONNOUSERSITE", "1")
            .env("HF_HUB_OFFLINE", "1")
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .env("PYTHONUTF8", "1")
            .current_dir(&workspace)
            .args([
                "-P",
                "-m",
                "rvclive.engines.rvc_v2_infer",
                "--live",
                "--report-memory",
                "--model",
                &model.model_path,
                "--block",
                &(48 * ms).to_string(),
                "--floor-db",
                &if config.use_confidence_gate {
                    config.vad_threshold_db
                } else {
                    -120.
                }
                .to_string(),
                "--input-rate",
                &input_rate.to_string(),
                "--pitch-shift",
                &config.pitch_shift.to_string(),
                "--index-rate",
                &config.index_rate.to_string(),
            ]);
        if let Some(idx) = model.index_path.filter(|v| !v.is_empty()) {
            cmd.arg("--index").arg(idx);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000);
        }
        let log =
            std::fs::File::create(workspace.join("inference.log")).map_err(|e| e.to_string())?;
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(log)
            .spawn()
            .map_err(|e| e.to_string())?;
        let mut tx = child.stdin.take().unwrap();
        let mut rx = child.stdout.take().unwrap();
        self.child = Some(child);
        self.stats = Arc::new(Mutex::new(LiveStats {
            block_ms: ms,
            ..Default::default()
        }));
        let stats = self.stats.clone();
        let flag = self.running.clone();
        flag.store(true, Ordering::SeqCst);
        let cfg_arc = self.config.clone();
        let handle = std::thread::spawn(move || {
            let run = || -> Result<(), String> {
                let mut header = [0; 4];
                rx.read_exact(&mut header)
                    .map_err(|_| "模型加载失败，请查看 inference.log".to_string())?;
                if &header == b"RVC2" {
                    let mut bytes = [0; 8];
                    rx.read_exact(&mut bytes).map_err(|e| e.to_string())?;
                    stats.lock().unwrap().index_bytes = Some(u64::from_le_bytes(bytes));
                } else if &header != b"RVC1" {
                    return Err("Invalid worker handshake".into());
                }
                let queue = Arc::new(Mutex::new(VecDeque::with_capacity(output_rate)));
                let mon_queue = Arc::new(Mutex::new(VecDeque::with_capacity(
                    monitor_rate.unwrap_or(0),
                )));
                let (send, recv) = std::sync::mpsc::sync_channel(1);
                let incfg = cfg_arc.clone();
                let mut acc = Vec::with_capacity(count);
                let captured = stats.clone();
                #[cfg(test)]
                let mut fixture = std::env::var_os("RVCLIVE_TEST_SPEECH").map(|path| {
                    let reader = hound::WavReader::open(path).unwrap();
                    assert_eq!(reader.spec().sample_rate, input_rate as u32);
                    assert_eq!(reader.spec().channels, 1);
                    reader
                        .into_samples::<i16>()
                        .map(|s| s.unwrap() as f32 / 32768.)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .cycle()
                });
                #[cfg(test)]
                let mut first_sample = true;
                let in_stream = in_dev.build_input_stream(
                    &in_cfg.into(),
                    move |data: &[f32], _| {
                        #[cfg(test)]
                        if first_sample {
                            println!(
                                "capture_epoch {}",
                                std::time::SystemTime::now()
                                    .duration_since(std::time::UNIX_EPOCH)
                                    .unwrap()
                                    .as_secs_f64()
                            );
                            first_sample = false;
                        }
                        let gain = 10f32.powf(incfg.lock().unwrap().input_gain_db / 20.);
                        for frame in data.chunks_exact(in_channels) {
                            let sample = frame[0];
                            #[cfg(test)]
                            let sample = fixture.as_mut().and_then(|f| f.next()).unwrap_or(sample);
                            acc.push((sample * gain).clamp(-1., 1.));
                            if acc.len() == count {
                                if send
                                    .try_send(std::mem::replace(
                                        &mut acc,
                                        Vec::with_capacity(count),
                                    ))
                                    .is_err()
                                {
                                    captured.lock().unwrap().dropped += 1;
                                }
                            }
                        }
                    },
                    |_| {},
                    None,
                );
                let out_q = queue.clone();
                let played = stats.clone();
                let mut started = false;
                let cfg_out = cfg_arc.clone();
                let out_stream = out_dev.build_output_stream(
                    &out_cfg.into(),
                    move |data: &mut [f32], _| {
                        let (out_gain, stereo_mirror, muted) = {
                            let c = cfg_out.lock().unwrap();
                            (
                                10.0f32.powf(c.output_gain_db / 20.0),
                                c.stereo_mirror,
                                c.muted,
                            )
                        };
                        let mut q = out_q.lock().unwrap();
                        if !q.is_empty() {
                            started = true;
                        }
                        if started && q.len() < data.len() / out_channels {
                            played.lock().unwrap().underruns += 1;
                        }
                        for frame in data.chunks_mut(out_channels.max(1)) {
                            let raw_s = q.pop_front().unwrap_or(0.0);
                            let s = if muted {
                                0.0
                            } else {
                                (raw_s * out_gain).clamp(-1.0, 1.0)
                            };
                            for (idx, ch) in frame.iter_mut().enumerate() {
                                *ch = if stereo_mirror || idx == 0 { s } else { 0.0 };
                            }
                        }
                    },
                    |_| {},
                    None,
                );

                let mon_stream = mon_dev_opt.and_then(|mdev| {
                    let mcfg = mdev.default_output_config().ok()?;
                    let mch = mcfg.channels() as usize;
                    let mq = mon_queue.clone();
                    let cfg_m = cfg_arc.clone();
                    mdev.build_output_stream(
                        &mcfg.into(),
                        move |data: &mut [f32], _| {
                            let (out_gain, mon_on) = {
                                let c = cfg_m.lock().unwrap();
                                (10.0f32.powf(c.output_gain_db / 20.0), c.monitor_enabled)
                            };
                            let mut q = mq.lock().unwrap();
                            for frame in data.chunks_mut(mch.max(1)) {
                                let raw_s = q.pop_front().unwrap_or(0.0);
                                let s = if mon_on {
                                    (raw_s * out_gain).clamp(-1.0, 1.0)
                                } else {
                                    0.0
                                };
                                for ch in frame.iter_mut() {
                                    *ch = s;
                                }
                            }
                        },
                        |_| {},
                        None,
                    )
                    .ok()
                });

                let input = in_stream.map_err(|e| e.to_string())?;
                let output = out_stream.map_err(|e| e.to_string())?;
                output.play().map_err(|e| e.to_string())?;
                if let Some(m) = &mon_stream {
                    m.play().map_err(|e| e.to_string())?;
                }
                input.play().map_err(|e| e.to_string())?;
                stats.lock().unwrap().ready = true;
                let mut first = true;
                let mut timings = VecDeque::with_capacity(128);
                let mut buf = Vec::with_capacity(count * 4);
                while flag.load(Ordering::Relaxed) {
                    let Ok(samples) = recv.recv_timeout(std::time::Duration::from_millis(200))
                    else {
                        continue;
                    };
                    let start = Instant::now();
                    buf.clear();
                    for sample in samples {
                        buf.extend_from_slice(&sample.to_le_bytes());
                    }
                    tx.write_all(&(buf.len() as u32).to_le_bytes())
                        .and_then(|_| tx.write_all(&buf))
                        .map_err(|e| e.to_string())?;
                    rx.read_exact(&mut header).map_err(|e| e.to_string())?;
                    let n = u32::from_le_bytes(header) as usize;
                    if n != ms * 48 * 4 {
                        return Err("Invalid audio response".into());
                    }
                    buf.resize(n, 0);
                    rx.read_exact(&mut buf).map_err(|e| e.to_string())?;
                    let pcm: Vec<_> = buf
                        .chunks_exact(4)
                        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                        .collect();
                    // A silent first reply can arrive before the speech processing budget.
                    let pad = if first && pcm.iter().all(|x| *x == 0.) {
                        pad + ms / 2
                    } else {
                        pad
                    };
                    let push = |q: &Mutex<VecDeque<f32>>, rate: usize| {
                        if rate == 48000 {
                            enqueue(q, &pcm, rate, pad, first);
                        } else {
                            let resampled: Vec<f32> = (0..rate * ms / 1000)
                                .map(|i| {
                                    let x = i as f64 * 48000. / rate as f64;
                                    let j = x as usize;
                                    pcm[j]
                                        + (pcm[(j + 1).min(pcm.len() - 1)] - pcm[j])
                                            * x.fract() as f32
                                })
                                .collect();
                            enqueue(q, &resampled, rate, pad, first);
                        }
                    };
                    push(&queue, output_rate);
                    if let Some(rate) = monitor_rate {
                        push(&mon_queue, rate);
                    }
                    first = false;
                    let queued = queue.lock().unwrap().len() * 1000 / output_rate;
                    let mut st = stats.lock().unwrap();
                    st.blocks += 1;
                    st.queue_ms = queued;
                    st.last_ms = start.elapsed().as_secs_f64() * 1000.;
                    st.mean_ms += (st.last_ms - st.mean_ms) / st.blocks as f64;
                    st.peak_ms = st.peak_ms.max(st.last_ms);
                    if timings.len() == 128 {
                        timings.pop_front();
                    }
                    timings.push_back(st.last_ms);
                    let mut sorted: Vec<f64> = timings.iter().copied().collect();
                    sorted.sort_unstable_by(f64::total_cmp);
                    st.p95_ms = sorted[(sorted.len() - 1) * 95 / 100];
                    if st.last_ms > ms as f64 {
                        st.overruns += 1;
                    }
                }
                Ok(())
            };
            let outcome = run();
            if flag.swap(false, Ordering::SeqCst) {
                stats.lock().unwrap().error = outcome.err();
            }
            stats.lock().unwrap().ready = false;
        });

        self.input_name = Some(in_name.clone());
        self.output_name = Some(out_name.clone());
        self.worker = Some(handle);

        Ok(serde_json::json!({
            "running": true,
            "input_device": in_name,
            "output_device": out_name,
        }))
    }
}

pub fn install_virtual_cable_driver() -> Result<serde_json::Value, String> {
    let mut setup_path = None;
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let bundled = dir
                .join("resources")
                .join("drivers")
                .join("vbcable")
                .join("VBCABLE_Setup_x64.exe");
            if bundled.is_file() {
                setup_path = Some(bundled);
            }
        }
    }
    let Some(path) = setup_path else {
        return Err(
            "未找到内置虚拟声卡驱动文件 (resources/drivers/vbcable/VBCABLE_Setup_x64.exe)".into(),
        );
    };

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        let script = format!(
            "Start-Process -FilePath '{}' -Verb RunAs",
            path.display().to_string().replace('\'', "''")
        );
        std::process::Command::new("powershell")
            .args(["-NoProfile", "-Command", &script])
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .map_err(|e| format!("拉起驱动安装程序失败: {e}"))?;
    }

    Ok(serde_json::json!({
        "status": "launched",
        "installer": path.display().to_string(),
    }))
}

pub fn open_vbcable_control_panel() -> Result<serde_json::Value, String> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let panel = dir
                .join("resources")
                .join("drivers")
                .join("vbcable")
                .join("VBCABLE_ControlPanel.exe");
            if panel.is_file() {
                #[cfg(target_os = "windows")]
                {
                    use std::os::windows::process::CommandExt;
                    const CREATE_NO_WINDOW: u32 = 0x08000000;
                    let script = format!(
                        "Start-Process -FilePath '{}' -Verb RunAs",
                        panel.display().to_string().replace('\'', "''")
                    );
                    std::process::Command::new("powershell")
                        .args(["-NoProfile", "-Command", &script])
                        .creation_flags(CREATE_NO_WINDOW)
                        .spawn()
                        .map_err(|e| format!("打开控制面板失败: {e}"))?;
                }
                #[cfg(not(target_os = "windows"))]
                {
                    std::process::Command::new(&panel)
                        .spawn()
                        .map_err(|e| format!("打开控制面板失败: {e}"))?;
                }
                return Ok(serde_json::json!({"status": "opened"}));
            }
        }
    }
    Err("未找到内置 VB-Cable 控制面板 (VBCABLE_ControlPanel.exe)".into())
}

impl Drop for AudioRouter {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
#[test]
#[ignore = "Requires configured local model, speech WAV and VB-CABLE"]
fn wasapi_live() {
    let workspace = PathBuf::from(std::env::var_os("LOCALAPPDATA").unwrap()).join("RVClive");
    assert!(std::env::var_os("RVCLIVE_TEST_SPEECH").is_some());
    let selected = std::fs::read_to_string(workspace.join("selected.txt")).unwrap();
    let model = crate::registry::ModelRegistry::new(workspace.join("registry.json"))
        .list_models()
        .into_iter()
        .find(|v| v.name == selected.trim())
        .unwrap();
    let devices = list_audio_devices();
    let output = devices
        .outputs
        .iter()
        .find(|d| d.name.contains("CABLE Input"))
        .unwrap();
    let mut router = AudioRouter::new();
    router.config.lock().unwrap().input_gain_db = -18.;
    router.config.lock().unwrap().buffer_ms = std::env::var("RVCLIVE_TEST_PAD")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40);
    let mut cfg = crate::engine::LiveStreamConfig::default();
    cfg.pitch_shift = model.recommended_pitch;
    cfg.block_ms = std::env::var("RVCLIVE_TEST_MS")
        .ok()
        .and_then(|x| x.parse().ok())
        .unwrap_or(80);
    let engine = Arc::new(Mutex::new(RvcLiveEngine::new(cfg)));
    router
        .start(None, Some(output.id), None, engine, model, workspace)
        .unwrap();
    let start = Instant::now();
    loop {
        let st = router.status();
        assert_eq!(st["running"], true, "{st}");
        if st["live"]["blocks"].as_u64().unwrap() >= 300 {
            println!("{st}");
            router.stop();
            assert_eq!(st["live"]["dropped"], 0);
            assert_eq!(st["live"]["underruns"], 0);
            break;
        }
        assert!(start.elapsed().as_secs() < 120, "{st}");
        std::thread::park_timeout(std::time::Duration::from_millis(100));
    }
}
