//! Native WASAPI/CoreAudio/ALSA real-time audio router & virtual soundcard bridge via cpal.

use crate::engine::RvcLiveEngine;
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
            input_gain_db: 0.0,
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
    worker: Option<std::thread::JoinHandle<()>>,
}

impl AudioRouter {
    pub fn new() -> Self {
        Self {
            running: Arc::new(AtomicBool::new(false)),
            config: Arc::new(Mutex::new(VirtualAudioConfig::default())),
            input_name: None,
            output_name: None,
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
            "config": self.get_config(),
        })
    }

    pub fn stop(&mut self) {
        self.running.store(false, Ordering::SeqCst);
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
            Some(idx) if Some(idx) != output_id => host.output_devices().ok().and_then(|mut it| it.nth(idx)),
            _ => None,
        };

        let running = self.running.clone();
        running.store(true, Ordering::SeqCst);

        let flag = running.clone();
        let cfg_arc = self.config.clone();
        let handle = std::thread::spawn(move || {
            let queue = Arc::new(Mutex::new(VecDeque::<f32>::with_capacity(16384)));
            let mon_queue = Arc::new(Mutex::new(VecDeque::<f32>::with_capacity(16384)));
            let in_q = queue.clone();
            let in_mq = mon_queue.clone();
            let has_mon = mon_dev_opt.is_some();
            let eng_in = engine.clone();
            let cfg_in = cfg_arc.clone();
            let acc = Arc::new(Mutex::new(Vec::<f32>::with_capacity(2048)));

            let in_stream = in_dev.build_input_stream(
                &in_cfg.into(),
                move |data: &[f32], _| {
                    let (in_gain, max_q) = {
                        let c = cfg_in.lock().unwrap();
                        let g = 10.0f32.powf(c.input_gain_db / 20.0);
                        let mq = ((c.sample_rate as usize * c.buffer_ms as usize) / 1000).max(1024);
                        (g, mq)
                    };
                    let mut buf = acc.lock().unwrap();
                    for frame in data.chunks(in_channels.max(1)) {
                        buf.push((frame[0] * in_gain).clamp(-1.0, 1.0));
                    }
                    let blk_n = eng_in.lock().unwrap().block_samples;
                    while buf.len() >= blk_n {
                        let block: Vec<f32> = buf.drain(..blk_n).collect();
                        let processed = eng_in.lock().unwrap().process_block(&block).audio_out;
                        if has_mon {
                            let mut mq = in_mq.lock().unwrap();
                            if mq.len() > max_q * 2 {
                                let drop_n = mq.len() - max_q;
                                mq.drain(..drop_n);
                            }
                            mq.extend(processed.iter().copied());
                        }
                        let mut q = in_q.lock().unwrap();
                        if q.len() > max_q * 2 {
                            let drop_n = q.len() - max_q;
                            q.drain(..drop_n);
                        }
                        q.extend(processed);
                    }
                },
                |_| {},
                None,
            );

            let out_q = queue.clone();
            let cfg_out = cfg_arc.clone();
            let out_stream = out_dev.build_output_stream(
                &out_cfg.into(),
                move |data: &mut [f32], _| {
                    let (out_gain, stereo_mirror, muted) = {
                        let c = cfg_out.lock().unwrap();
                        (10.0f32.powf(c.output_gain_db / 20.0), c.stereo_mirror, c.muted)
                    };
                    let mut q = out_q.lock().unwrap();
                    for frame in data.chunks_mut(out_channels.max(1)) {
                        let raw_s = q.pop_front().unwrap_or(0.0);
                        let s = if muted { 0.0 } else { (raw_s * out_gain).clamp(-1.0, 1.0) };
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
                            let s = if mon_on { (raw_s * out_gain).clamp(-1.0, 1.0) } else { 0.0 };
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

            if let (Ok(is), Ok(os)) = (in_stream, out_stream) {
                let _ = is.play();
                let _ = os.play();
                if let Some(ref ms) = mon_stream {
                    let _ = ms.play();
                }
                while flag.load(Ordering::Relaxed) {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
            }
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
        return Err("未找到内置虚拟声卡驱动文件 (resources/drivers/vbcable/VBCABLE_Setup_x64.exe)".into());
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
