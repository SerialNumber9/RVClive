//! System-wide readings. The inference worker's block timing is a different metric.
use crate::core::ComputeDevice;
use serde::Serialize;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Default, Serialize)]
struct Reading {
    load_pct: Option<f64>,
    used_mb: Option<u64>,
    total_mb: Option<u64>,
    shared_mb: Option<u64>,
    shared_total_mb: Option<u64>,
}

pub struct Monitor(Arc<Mutex<Option<(Instant, Vec<Reading>)>>>);

impl Monitor {
    pub fn start(devices: Vec<ComputeDevice>) -> Self {
        let data = Arc::new(Mutex::new(None));
        let out = Arc::downgrade(&data);
        std::thread::spawn(move || {
            let mut sampler = platform::Sampler::new(&devices);
            while let Some(cache) = out.upgrade() {
                let values = sampler.read(&devices);
                *cache.lock().unwrap() = Some((Instant::now(), values));
                drop(cache);
                std::thread::sleep(Duration::from_secs(2));
            }
        });
        Self(data)
    }

    pub fn view(&self, devices: &[ComputeDevice]) -> serde_json::Value {
        let cache = self.0.lock().unwrap();
        let sample = cache
            .as_ref()
            .filter(|(at, _)| at.elapsed() < Duration::from_secs(7));
        let units: Vec<_> = devices
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let mut v = serde_json::to_value(
                    sample
                        .and_then(|(_, values)| values.get(i))
                        .cloned()
                        .unwrap_or_default(),
                )
                .unwrap();
                v["id"] = d.device_id.clone().into();
                v["name"] = d.name.clone().into();
                v["kind"] = d.kind.clone().into();
                v["enabled"] = d.enabled.into();
                v
            })
            .collect();
        serde_json::json!({"units":units,"scope":"system","fresh":sample.is_some()})
    }
}

#[cfg(not(windows))]
mod platform {
    use super::*;
    pub struct Sampler;
    impl Sampler {
        pub fn new(_: &[ComputeDevice]) -> Self {
            Self
        }
        pub fn read(&mut self, devices: &[ComputeDevice]) -> Vec<Reading> {
            vec![Reading::default(); devices.len()]
        }
    }
}

#[cfg(windows)]
mod platform {
    use super::*;
    use std::collections::HashMap;
    use windows::{
        core::{w, PCWSTR},
        Win32::{
            Foundation::FILETIME,
            Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1},
            System::{
                Performance::*,
                SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX},
                Threading::GetSystemTimes,
            },
        },
    };

    struct Adapter {
        name: String,
        key: String,
        dedicated: u64,
        shared: u64,
    }
    fn adapters() -> Vec<Adapter> {
        let mut list = vec![];
        // DXGI exposes the same 64-bit LUID as Windows GPU performance counters.
        unsafe {
            let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else {
                return list;
            };
            for i in 0.. {
                let Ok(adapter) = factory.EnumAdapters1(i) else {
                    break;
                };
                let Ok(desc) = adapter.GetDesc1() else {
                    continue;
                };
                let name = String::from_utf16_lossy(&desc.Description)
                    .trim_end_matches('\0')
                    .trim()
                    .to_ascii_lowercase();
                let luid = desc.AdapterLuid;
                list.push(Adapter {
                    name,
                    key: format!(
                        "luid_0x{:08x}_0x{:08x}_",
                        luid.HighPart as u32, luid.LowPart
                    ),
                    dedicated: desc.DedicatedVideoMemory as u64 >> 20,
                    shared: desc.SharedSystemMemory as u64 >> 20,
                });
            }
        }
        list
    }

    // PDH returns the array and UTF-16 instance names in one caller-owned buffer.
    fn values(handle: isize) -> Vec<(String, f64)> {
        let mut entries = vec![];
        if handle == 0 {
            return entries;
        }
        unsafe {
            let (mut bytes, mut count) = (0, 0);
            for _ in 0..3 {
                let mut buf = vec![0u64; (bytes as usize + 7) / 8];
                let ptr = buf.as_mut_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>();
                let rc = PdhGetFormattedCounterArrayW(
                    handle,
                    PDH_FMT_DOUBLE,
                    &mut bytes,
                    &mut count,
                    if buf.is_empty() { None } else { Some(ptr) },
                );
                if rc == PDH_MORE_DATA {
                    continue;
                }
                if rc != 0
                    || count as usize * std::mem::size_of::<PDH_FMT_COUNTERVALUE_ITEM_W>()
                        > buf.len() * 8
                {
                    break;
                }
                for item in std::slice::from_raw_parts(ptr, count as usize) {
                    let val = item.FmtValue.Anonymous.doubleValue;
                    if item.FmtValue.CStatus <= 1 && val.is_finite() && !item.szName.is_null() {
                        if let Ok(name) = item.szName.to_string() {
                            entries.push((name.to_ascii_lowercase(), val));
                        }
                    }
                }
                break;
            }
        }
        entries
    }

    fn cpu_times() -> Option<(u64, u64)> {
        fn ticks(t: FILETIME) -> u64 {
            ((t.dwHighDateTime as u64) << 32) | t.dwLowDateTime as u64
        }
        let (mut idle, mut kernel, mut user) = (
            FILETIME::default(),
            FILETIME::default(),
            FILETIME::default(),
        );
        unsafe {
            GetSystemTimes(Some(&mut idle), Some(&mut kernel), Some(&mut user)).ok()?;
        }
        Some((ticks(idle), ticks(kernel) + ticks(user)))
    }
    fn busiest(key: &str, rows: &[(String, f64)]) -> Option<f64> {
        // Sum processes on the same physical engine. Concurrent engines overlap.
        let mut totals = HashMap::new();
        for (name, pct) in rows {
            if let Some((_, engine)) = name.split_once(key) {
                *totals
                    .entry(engine.split("_engtype_").next()?)
                    .or_insert(0.) += pct;
            }
        }
        totals
            .into_values()
            .reduce(f64::max)
            .map(|v| v.clamp(0., 100.))
    }

    pub struct Sampler {
        query: isize,
        counters: [isize; 3],
        last: Option<(u64, u64)>,
        cards: Vec<Option<Adapter>>,
    }
    impl Drop for Sampler {
        fn drop(&mut self) {
            if self.query != 0 {
                unsafe {
                    PdhCloseQuery(self.query);
                }
            }
        }
    }
    impl Sampler {
        pub fn new(devices: &[ComputeDevice]) -> Self {
            let mut pool = adapters();
            let cards = devices
                .iter()
                .map(|dev| {
                    let i = pool
                        .iter()
                        .position(|a| a.name.eq_ignore_ascii_case(dev.name.trim()))?;
                    Some(pool.remove(i))
                })
                .collect();
            let mut s = Self {
                query: 0,
                counters: [0; 3],
                last: None,
                cards,
            };
            unsafe {
                if PdhOpenQueryW(PCWSTR::null(), 0, &mut s.query) == 0 {
                    for (i, path) in [
                        w!(r"\GPU Engine(*)\Utilization Percentage"),
                        w!(r"\GPU Adapter Memory(*)\Dedicated Usage"),
                        w!(r"\GPU Adapter Memory(*)\Shared Usage"),
                    ]
                    .iter()
                    .enumerate()
                    {
                        PdhAddEnglishCounterW(s.query, *path, 0, &mut s.counters[i]);
                    }
                }
            }
            s
        }

        pub fn read(&mut self, devices: &[ComputeDevice]) -> Vec<Reading> {
            let mut cpu = Reading::default();
            if let Some((idle, total)) = cpu_times() {
                if let Some((i, t)) = self.last.replace((idle, total)) {
                    if total > t {
                        cpu.load_pct = Some(
                            (100. - 100. * idle.saturating_sub(i) as f64 / (total - t) as f64)
                                .clamp(0., 100.),
                        );
                    }
                }
            }
            let mut mem = MEMORYSTATUSEX {
                dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
                ..Default::default()
            };
            if unsafe { GlobalMemoryStatusEx(&mut mem) }.is_ok() {
                cpu.total_mb = Some(mem.ullTotalPhys >> 20);
                cpu.used_mb = Some((mem.ullTotalPhys - mem.ullAvailPhys) >> 20);
            }
            let [engines, dedicated, shared] =
                if self.query != 0 && unsafe { PdhCollectQueryData(self.query) } == 0 {
                    self.counters.map(values)
                } else {
                    Default::default()
                };
            devices
                .iter()
                .zip(&self.cards)
                .map(|(dev, card)| {
                    if dev.kind == "cpu" {
                        return cpu.clone();
                    }
                    let Some(card) = card else {
                        return Reading::default();
                    };
                    let mb = |rows: &[(String, f64)]| {
                        rows.iter()
                            .filter(|(k, _)| k.starts_with(&card.key))
                            .map(|(_, v)| *v)
                            .reduce(|a, b| a + b)
                            .map(|v| (v / 1048576.).round() as u64)
                    };
                    Reading {
                        load_pct: busiest(&card.key, &engines),
                        used_mb: mb(&dedicated),
                        total_mb: Some(card.dedicated),
                        shared_mb: mb(&shared),
                        shared_total_mb: Some(card.shared),
                    }
                })
                .collect()
        }
    }
    #[test]
    fn engine_totals() {
        let rows = vec![
            ("pid_1_luid_a_phys_0_eng_1".into(), 30.),
            ("pid_2_luid_a_phys_0_eng_1".into(), 40.),
            ("pid_1_luid_a_phys_0_eng_2".into(), 60.),
            ("pid_1_luid_b_phys_0_eng_1".into(), 90.),
        ];
        assert_eq!(busiest("luid_a_", &rows), Some(70.));
        assert_eq!(busiest("luid_c_", &rows), None);
    }
}

#[cfg(all(test, windows))]
#[test]
#[ignore = "Requires local hardware counters"]
fn sample_hardware() {
    let pool = crate::core::detect_compute_devices();
    let mut sampler = platform::Sampler::new(&pool);
    sampler.read(&pool);
    std::thread::sleep(Duration::from_secs(2));
    let samples = sampler.read(&pool);
    for (dev, s) in pool.iter().zip(samples) {
        println!(
            "{} {} {}",
            dev.device_id,
            dev.name,
            serde_json::to_string(&s).unwrap()
        );
        assert!(s.load_pct.is_some() && s.used_mb.is_some());
    }
}
