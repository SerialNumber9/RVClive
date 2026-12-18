//! Axum local HTTP & WebSocket control plane with Host/Origin guards and embedded Web UI.

#[path = "telemetry.rs"]
mod telemetry;
use crate::audio_io::{
    install_virtual_cable_driver, list_audio_devices, open_vbcable_control_panel, AudioRouter,
    VirtualAudioConfig,
};
use crate::engine::{live_presets, LiveStreamConfig, RvcLiveEngine};
use crate::registry::{ModelRecord, ModelRegistry};
use crate::security::{is_allowed_host, is_allowed_origin, validate_model_name};
use crate::training::{prepare_dataset_dir, OfflineTrainer};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path as AxumPath, Query, Request, State};
use axum::http::{HeaderMap, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::Deserialize;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

const MAX_WS_FRAME_BYTES: usize = 1 << 20; // 1 MiB
const VERSION: &str = env!("CARGO_PKG_VERSION");

pub struct AppState {
    monitor: telemetry::Monitor,
    pub workspace: PathBuf,
    pub registry_file: PathBuf,
    pub extra_hosts: Vec<String>,
    pub engine: Arc<Mutex<RvcLiveEngine>>,
    pub trainer: Mutex<OfflineTrainer>,
    pub audio_router: Mutex<AudioRouter>,
}

pub fn build_router(workspace: PathBuf, extra_hosts: Vec<String>) -> Router {
    let _ = std::fs::create_dir_all(&workspace);
    let registry_file = workspace.join("registry.json");
    let engine = RvcLiveEngine::new(LiveStreamConfig::default());
    let vram_mb = engine.profile.vram_gb * 1024.0;
    let trainer = OfflineTrainer::new(workspace.clone(), vram_mb);

    let state = Arc::new(AppState {
        monitor: telemetry::Monitor::start(engine.all_devices.clone()),
        workspace,
        registry_file,
        extra_hosts: extra_hosts
            .into_iter()
            .map(|h| h.to_ascii_lowercase())
            .collect(),
        engine: Arc::new(Mutex::new(engine)),
        trainer: Mutex::new(trainer),
        audio_router: Mutex::new(AudioRouter::new()),
    });

    Router::new()
        .route("/", get(index_handler))
        .route("/api/health", get(health_handler))
        .route("/api/devices", get(devices_handler))
        .route("/api/devices/topology", post(set_topology_handler))
        .route("/api/devices/toggle", post(toggle_device_handler))
        .route("/api/metrics", get(metrics_handler))
        .route("/api/vram-profile", get(vram_profile_handler))
        .route("/api/presets", get(presets_handler))
        .route("/api/live/config", post(live_config_handler))
        .route("/api/live/vram-elastic", post(vram_elastic_handler))
        .route("/api/live/reset", post(live_reset_handler))
        .route("/api/live/bench", post(live_bench_handler))
        .route("/api/audio/devices", get(audio_devices_handler))
        .route("/api/audio/status", get(audio_status_handler))
        .route("/api/audio/start", post(audio_start_handler))
        .route("/api/audio/stop", post(audio_stop_handler))
        .route(
            "/api/audio/config",
            get(audio_config_get_handler).post(audio_config_set_handler),
        )
        .route(
            "/api/audio/install-driver",
            post(audio_install_driver_handler),
        )
        .route(
            "/api/audio/control-panel",
            post(audio_control_panel_handler),
        )
        .route("/api/app/logs", get(app_logs_handler))
        .route("/api/app/open-workspace", post(app_open_workspace_handler))
        .route("/api/app/check-update", get(app_check_update_handler))
        .route("/ws/stream", get(ws_stream_handler))
        .route("/api/train/plan", get(train_plan_handler))
        .route("/api/train/start", post(train_start_handler))
        .route("/api/train/status/:model_name", get(train_status_handler))
        .route(
            "/api/models",
            get(list_models_handler).post(create_model_handler),
        )
        .route("/api/models/active", get(active))
        .route("/api/models/activate", post(activate))
        .route("/api/models/browse", post(browse))
        .route("/api/env/check", get(env_status))
        .route("/api/system/load", get(system_load))
        .route("/api/models/:name", delete(delete_model_handler))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            local_origin_guard,
        ))
        .with_state(state)
}

async fn local_origin_guard(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    let host = req.headers().get("host").and_then(|v| v.to_str().ok());
    if !is_allowed_host(host, &state.extra_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({"detail": "Host not allowed"})),
        )
            .into_response();
    }
    if !matches!(*req.method(), Method::GET | Method::HEAD | Method::OPTIONS) {
        let origin = req.headers().get("origin").and_then(|v| v.to_str().ok());
        if !is_allowed_origin(origin, &state.extra_hosts) {
            return (
                StatusCode::FORBIDDEN,
                Json(serde_json::json!({"detail": "Cross-origin request blocked"})),
            )
                .into_response();
        }
    }
    next.run(req).await
}

async fn index_handler() -> Html<&'static str> {
    Html(include_str!("../../src/rvclive/web/index.html"))
}

async fn health_handler(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let is_tr = state.trainer.lock().unwrap().is_training();
    let eng = state.engine.lock().unwrap();
    Json(serde_json::json!({
        "status": "ok",
        "version": VERSION,
        "runtime": "WASAPI + RVC v2",
        "active_mode": if is_tr { "training" } else { "live" },
        "vram_tier": eng.profile.tier,
        "topology": eng.topology,
    }))
}

async fn devices_handler(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let eng = state.engine.lock().unwrap();
    Json(serde_json::json!({
        "topology": eng.topology,
        "all_devices": eng.all_devices,
        "active_devices": eng.active_devices,
        "stage_map": eng.stage_map,
    }))
}

#[derive(Deserialize)]
struct ToggleDevicePayload {
    device_id: String,
}

async fn toggle_device_handler(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<ToggleDevicePayload>,
) -> Response {
    let mut eng = state.engine.lock().unwrap();
    match eng.toggle_device(&payload.device_id) {
        Ok(v) => Json(v).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"detail": e})),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct TopologyPayload {
    topology: String,
}

async fn set_topology_handler(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<TopologyPayload>,
) -> Response {
    let mut eng = state.engine.lock().unwrap();
    match eng.set_topology(&payload.topology) {
        Ok(v) => Json(v).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"detail": e})),
        )
            .into_response(),
    }
}

async fn metrics_handler(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let st = state.audio_router.lock().unwrap().status();
    let live = &st["live"];
    Json(
        serde_json::json!({"mean_latency_ms":live["mean_ms"], "p95_latency_ms":live["p95_ms"],
        "block_budget_ms":live["block_ms"],"overruns":live["overruns"],"dropped":live["dropped"],
        "underruns":live["underruns"],"vram_state":if live["ready"]==true{"ready"}else{"idle"},
        "topology":"ContentVec + FCPE + FAISS","runtime":"RVC v2"}),
    )
}

async fn vram_profile_handler(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let eng = state.engine.lock().unwrap();
    let plan = state.trainer.lock().unwrap().preview_plan(768.0);
    Json(serde_json::json!({
        "live": eng.profile,
        "live_strata_budget": eng.budget,
        "strata_train_plan": plan,
        "stage_map": eng.stage_map,
    }))
}

async fn presets_handler() -> Json<serde_json::Value> {
    Json(live_presets())
}

#[derive(Deserialize)]
struct LiveConfigPayload {
    preset: Option<String>,
    block_ms: Option<usize>,
    context_ms: Option<usize>,
    sola_overlap_ms: Option<usize>,
    sola_search_ms: Option<usize>,
    vad_threshold_db: Option<f32>,
    pitch_shift: Option<i32>,
    index_rate: Option<f32>,
    use_confidence_gate: Option<bool>,
    ema_alpha: Option<f32>,
}

async fn live_config_handler(
    State(state): State<Arc<AppState>>,
    Json(p): Json<LiveConfigPayload>,
) -> Response {
    let presets = live_presets();
    let mut cfg = LiveStreamConfig::default();
    if let Some(ref name) = p.preset {
        let Some(preset) = presets.get(name) else {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"detail": format!("Unknown preset: {name}")})),
            )
                .into_response();
        };
        cfg.block_ms = preset["block_ms"].as_u64().unwrap_or(80) as usize;
        cfg.context_ms = preset["context_ms"].as_u64().unwrap_or(160) as usize;
        cfg.sola_overlap_ms = preset["sola_overlap_ms"].as_u64().unwrap_or(20) as usize;
        cfg.sola_search_ms = preset["sola_search_ms"].as_u64().unwrap_or(10) as usize;
        cfg.vad_threshold_db = preset["vad_threshold_db"].as_f64().unwrap_or(-42.0) as f32;
        cfg.index_rate = preset["index_rate"].as_f64().unwrap_or(0.55) as f32;
        cfg.ema_alpha = preset["ema_alpha"].as_f64().unwrap_or(0.45) as f32;
    }
    if let Some(v) = p.block_ms {
        if !(10..=1000).contains(&v) {
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(serde_json::json!({"detail": "block_ms out of range"})),
            )
                .into_response();
        }
        cfg.block_ms = v;
    }
    if let Some(v) = p.context_ms {
        cfg.context_ms = v.min(4000);
    }
    if let Some(v) = p.sola_overlap_ms {
        cfg.sola_overlap_ms = v.clamp(1, 200);
    }
    if let Some(v) = p.sola_search_ms {
        cfg.sola_search_ms = v.min(200);
    }
    if let Some(v) = p.vad_threshold_db {
        cfg.vad_threshold_db = v.clamp(-120.0, 0.0);
    }
    if let Some(v) = p.pitch_shift {
        cfg.pitch_shift = v.clamp(-24, 24);
    }
    if let Some(v) = p.index_rate {
        cfg.index_rate = v.clamp(0.0, 1.0);
    }
    if let Some(v) = p.use_confidence_gate {
        cfg.use_confidence_gate = v;
    }
    if let Some(v) = p.ema_alpha {
        cfg.ema_alpha = v.clamp(0.0, 1.0);
    }

    let block_ms = cfg.block_ms;
    let index_rate = cfg.index_rate;
    state.engine.lock().unwrap().reconfigure(cfg);
    Json(serde_json::json!({"status": "updated", "block_ms": block_ms, "index_rate": index_rate}))
        .into_response()
}

#[derive(Deserialize)]
struct ElasticPayload {
    target_cache_mb: f32,
}

async fn vram_elastic_handler(
    State(state): State<Arc<AppState>>,
    Json(p): Json<ElasticPayload>,
) -> Response {
    if !(0.0..=8192.0).contains(&p.target_cache_mb) {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(serde_json::json!({"detail": "target_cache_mb out of range"})),
        )
            .into_response();
    }
    Json(
        state
            .engine
            .lock()
            .unwrap()
            .set_vram_elastic(p.target_cache_mb),
    )
    .into_response()
}

async fn live_reset_handler(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    state.engine.lock().unwrap().reset();
    Json(serde_json::json!({"status": "reset"}))
}

#[derive(Deserialize)]
struct BenchQuery {
    blocks: Option<usize>,
}

async fn live_bench_handler(
    State(state): State<Arc<AppState>>,
    Query(q): Query<BenchQuery>,
) -> Response {
    if state.trainer.lock().unwrap().is_training() {
        return (
            StatusCode::CONFLICT,
            Json(serde_json::json!({"detail": "Offline training in progress; live mode paused."})),
        )
            .into_response();
    }
    let blocks = q.blocks.unwrap_or(20).clamp(1, 200);
    let mut eng = state.engine.lock().unwrap();
    let n = eng.block_samples;
    let sr = eng.config.sample_rate as f32;
    let sample_block: Vec<f32> = (0..n)
        .map(|i| 0.2 * (2.0 * std::f32::consts::PI * 220.0 * (i as f32 / sr)).sin())
        .collect();
    let mut lats = Vec::with_capacity(blocks);
    let mut overruns = 0u64;
    for _ in 0..blocks {
        let res = eng.process_block(&sample_block);
        lats.push(res.latency_ms);
        if res.overrun {
            overruns += 1;
        }
    }
    lats.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean = ((lats.iter().sum::<f64>() / lats.len() as f64) * 1000.0).round() / 1000.0;
    let p95 =
        (lats[((lats.len() as f64 * 0.95) as usize).min(lats.len() - 1)] * 1000.0).round() / 1000.0;
    Json(serde_json::json!({
        "blocks": lats.len(),
        "block_budget_ms": eng.config.block_ms,
        "mean_latency_ms": mean,
        "p95_latency_ms": p95,
        "overruns": overruns,
        "cache_hit_rate": eng.hot_cache.hit_rate(),
    }))
    .into_response()
}

async fn ws_stream_handler(
    ws: WebSocketUpgrade,
    headers: HeaderMap,
    State(state): State<Arc<AppState>>,
) -> Response {
    let host = headers.get("host").and_then(|v| v.to_str().ok());
    let origin = headers.get("origin").and_then(|v| v.to_str().ok());
    if !is_allowed_host(host, &state.extra_hosts) || !is_allowed_origin(origin, &state.extra_hosts)
    {
        return (StatusCode::FORBIDDEN, "Origin not allowed").into_response();
    }
    if state.trainer.lock().unwrap().is_training() {
        return (StatusCode::SERVICE_UNAVAILABLE, "Offline training active").into_response();
    }
    ws.on_upgrade(move |socket| handle_ws(socket, state))
}

async fn handle_ws(mut socket: WebSocket, state: Arc<AppState>) {
    state.engine.lock().unwrap().reset();
    while let Some(Ok(msg)) = socket.recv().await {
        match msg {
            Message::Binary(raw) => {
                if raw.len() > MAX_WS_FRAME_BYTES || raw.len() % 4 != 0 {
                    let _ = socket.close().await;
                    break;
                }
                if state.trainer.lock().unwrap().is_training() {
                    let _ = socket.close().await;
                    break;
                }
                let samples: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|b| {
                        let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                        if v.is_finite() {
                            v
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let out = state
                    .engine
                    .lock()
                    .unwrap()
                    .process_block(&samples)
                    .audio_out;
                let mut out_bytes = Vec::with_capacity(out.len() * 4);
                for s in out {
                    out_bytes.extend_from_slice(&s.to_le_bytes());
                }
                if socket.send(Message::Binary(out_bytes)).await.is_err() {
                    break;
                }
            }
            Message::Close(_) => break,
            _ => {}
        }
    }
    state.engine.lock().unwrap().reset();
}

#[derive(Deserialize)]
struct PlanQuery {
    reserve_vram_mb: Option<f32>,
}

async fn train_plan_handler(
    State(state): State<Arc<AppState>>,
    Query(q): Query<PlanQuery>,
) -> Json<serde_json::Value> {
    let reserve = q.reserve_vram_mb.unwrap_or(768.0).clamp(0.0, 65536.0);
    let plan = state.trainer.lock().unwrap().preview_plan(reserve);
    Json(serde_json::to_value(plan).unwrap_or_default())
}

#[derive(Deserialize)]
struct TrainStartPayload {
    model_name: String,
    raw_audio_dir: String,
    epochs: Option<usize>,
    reserve_vram_mb: Option<f32>,
    sample_rate: Option<u32>,
}

async fn train_start_handler(
    State(state): State<Arc<AppState>>,
    Json(p): Json<TrainStartPayload>,
) -> Response {
    if let Err(e) = validate_model_name(&p.model_name) {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(serde_json::json!({"detail": e})),
        )
            .into_response();
    }
    let epochs = p.epochs.unwrap_or(20);
    if !(1..=10000).contains(&epochs) {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(serde_json::json!({"detail": "epochs out of range"})),
        )
            .into_response();
    }
    let sr = p.sample_rate.unwrap_or(40000);
    if !matches!(sr, 16000 | 22050 | 32000 | 40000 | 44100 | 48000) {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(serde_json::json!({"detail": "unsupported sample_rate"})),
        )
            .into_response();
    }
    if state.trainer.lock().unwrap().is_training() {
        return (
            StatusCode::CONFLICT,
            Json(serde_json::json!({"detail": "A training job is already running."})),
        )
            .into_response();
    }
    let raw_dir = PathBuf::from(&p.raw_audio_dir);
    if !raw_dir.is_dir() {
        return (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"detail": format!("Raw audio directory not found: {}", raw_dir.display())})),
        )
            .into_response();
    }
    state.engine.lock().unwrap().reset();
    let prep_dir = state.workspace.join("datasets").join(&p.model_name);
    let stats = match prepare_dataset_dir(&raw_dir, &prep_dir) {
        Ok(s) => s,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"detail": e})),
            )
                .into_response()
        }
    };
    if stats.segments_created == 0 {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"detail": "No valid speech segments found in raw_audio_dir."})),
        )
            .into_response();
    }
    let reserve = p.reserve_vram_mb.unwrap_or(768.0).clamp(0.0, 65536.0);
    match state.trainer.lock().unwrap().start_subprocess(
        &p.model_name,
        &prep_dir,
        epochs,
        reserve,
        sr,
        &state.registry_file,
    ) {
        Ok(job) => Json(serde_json::json!({"dataset": stats, "job": job})).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"detail": e})),
        )
            .into_response(),
    }
}

async fn train_status_handler(
    State(state): State<Arc<AppState>>,
    AxumPath(model_name): AxumPath<String>,
) -> Response {
    match state.trainer.lock().unwrap().status(&model_name) {
        Ok(st) => Json(st).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"detail": e})),
        )
            .into_response(),
    }
}

async fn list_models_handler(State(state): State<Arc<AppState>>) -> Json<Vec<ModelRecord>> {
    Json(ModelRegistry::new(&state.registry_file).list_models())
}

#[derive(Deserialize)]
struct ModelCreatePayload {
    name: String,
    model_path: String,
    index_path: Option<String>,
    sample_rate: Option<u32>,
    version: Option<String>,
    recommended_pitch: Option<i32>,
    notes: Option<String>,
}

async fn create_model_handler(
    State(state): State<Arc<AppState>>,
    Json(p): Json<ModelCreatePayload>,
) -> Response {
    if let Err(e) = validate_model_name(&p.name) {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(serde_json::json!({"detail": e})),
        )
            .into_response();
    }
    let reg = ModelRegistry::new(&state.registry_file);
    let rec = ModelRecord {
        id: 0,
        name: p.name,
        engine: "rvc".into(),
        model_path: p.model_path,
        index_path: p.index_path,
        sample_rate: p.sample_rate.unwrap_or(40000),
        version: p.version.unwrap_or_else(|| "v2".into()),
        recommended_pitch: p.recommended_pitch.unwrap_or(0).clamp(-24, 24),
        notes: p.notes.unwrap_or_default(),
        created_at: 0.0,
    };
    match reg.add_model(rec) {
        Ok(r) => Json(r).into_response(),
        Err(e) => (StatusCode::CONFLICT, Json(serde_json::json!({"detail": e}))).into_response(),
    }
}

async fn delete_model_handler(
    State(state): State<Arc<AppState>>,
    AxumPath(name): AxumPath<String>,
) -> Json<serde_json::Value> {
    let deleted = ModelRegistry::new(&state.registry_file).delete_model(&name);
    Json(serde_json::json!({"deleted": deleted}))
}

async fn audio_devices_handler() -> Json<serde_json::Value> {
    Json(serde_json::to_value(list_audio_devices()).unwrap_or_default())
}

async fn audio_status_handler(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let mut status = state.audio_router.lock().unwrap().status();
    status["pitch_shift"] = state.engine.lock().unwrap().config.pitch_shift.into();
    Json(status)
}

#[derive(Deserialize)]
struct AudioStartPayload {
    input_id: Option<usize>,
    output_id: Option<usize>,
    monitor_output_id: Option<usize>,
}

async fn audio_start_handler(
    State(state): State<Arc<AppState>>,
    Json(p): Json<AudioStartPayload>,
) -> Response {
    if state.trainer.lock().unwrap().is_training() {
        return (
            StatusCode::CONFLICT,
            Json(serde_json::json!({"detail": "Offline training active; live audio routing paused."})),
        )
            .into_response();
    }
    let Some(model) = selected(&state) else {
        return (
            StatusCode::PRECONDITION_FAILED,
            Json(serde_json::json!({"detail":"请先启用模型"})),
        )
            .into_response();
    };
    if !crate::audio_io::runtime_ready(&state.workspace) {
        return (
            StatusCode::PRECONDITION_FAILED,
            Json(serde_json::json!({"detail":"请重新运行 RVClive 完整安装包"})),
        )
            .into_response();
    }
    let eng = state.engine.clone();
    match state.audio_router.lock().unwrap().start(
        p.input_id,
        p.output_id,
        p.monitor_output_id,
        eng,
        model,
        state.workspace.clone(),
    ) {
        Ok(v) => Json(v).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"detail": e})),
        )
            .into_response(),
    }
}

async fn audio_stop_handler(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    state.audio_router.lock().unwrap().stop();
    Json(serde_json::json!({"running": false}))
}

async fn audio_install_driver_handler() -> Response {
    match install_virtual_cable_driver() {
        Ok(v) => Json(v).into_response(),
        Err(e) => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"detail": e})),
        )
            .into_response(),
    }
}

async fn audio_config_get_handler(State(state): State<Arc<AppState>>) -> Json<VirtualAudioConfig> {
    Json(state.audio_router.lock().unwrap().get_config())
}

async fn audio_config_set_handler(
    State(state): State<Arc<AppState>>,
    Json(cfg): Json<VirtualAudioConfig>,
) -> Json<VirtualAudioConfig> {
    Json(state.audio_router.lock().unwrap().set_config(cfg))
}

async fn audio_control_panel_handler() -> Response {
    match open_vbcable_control_panel() {
        Ok(v) => Json(v).into_response(),
        Err(e) => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"detail": e})),
        )
            .into_response(),
    }
}

async fn app_logs_handler(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let eng = state.engine.lock().unwrap();
    let audio = state.audio_router.lock().unwrap().status();
    let mut lines = vec![
        format!("[INFO] RVClive v{VERSION} (Tauri v2 + Rust DSP/WASAPI)"),
        format!("[INFO] Workspace: {}", state.workspace.display()),
        format!(
            "[INFO] Hardware Tier: {} ({} GB VRAM), Topology: {}",
            eng.profile.tier, eng.profile.vram_gb, eng.topology
        ),
        format!(
            "[INFO] Audio Router: running={}, in={:?}, out={:?}",
            audio["running"], audio["input_device"], audio["output_device"]
        ),
    ];
    let models_dir = state.workspace.join("models");
    if let Ok(entries) = std::fs::read_dir(&models_dir) {
        for e in entries.flatten() {
            let log_p = e.path().join("worker.log");
            if let Ok(txt) = std::fs::read_to_string(&log_p) {
                if !txt.trim().is_empty() {
                    lines.push(format!(
                        "--- worker.log ({}) ---",
                        e.file_name().to_string_lossy()
                    ));
                    lines.push(
                        txt.chars()
                            .rev()
                            .take(1500)
                            .collect::<String>()
                            .chars()
                            .rev()
                            .collect(),
                    );
                }
            }
        }
    }
    Json(serde_json::json!({
        "workspace": state.workspace.display().to_string(),
        "version": VERSION,
        "logs": lines.join("\n"),
    }))
}

async fn app_open_workspace_handler(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let _ = std::fs::create_dir_all(&state.workspace);
    #[cfg(target_os = "windows")]
    {
        let _ = std::process::Command::new("explorer")
            .arg(&state.workspace)
            .spawn();
    }
    Json(serde_json::json!({
        "opened": state.workspace.display().to_string(),
    }))
}

async fn app_check_update_handler() -> Json<serde_json::Value> {
    let mut latest = None;
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        let cmd = "try { (Invoke-RestMethod -Uri 'https://api.github.com/repos/SerialNumber9/RVClive/releases/latest' -TimeoutSec 5).tag_name } catch { '' }";
        if let Ok(out) = std::process::Command::new("powershell")
            .args(["-NoProfile", "-Command", cmd])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
        {
            let tag = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !tag.is_empty() {
                latest = Some(tag);
            }
        }
    }
    let has_update = latest
        .as_deref()
        .map(|t| t.trim_start_matches('v') != VERSION)
        .unwrap_or(false);
    Json(serde_json::json!({
        "current": format!("v{VERSION}"),
        "latest": latest,
        "has_update": has_update,
        "repo_url": "https://github.com/SerialNumber9/RVClive",
    }))
}

fn selected(state: &AppState) -> Option<ModelRecord> {
    let name = std::fs::read_to_string(state.workspace.join("selected.txt")).ok()?;
    ModelRegistry::new(&state.registry_file)
        .list_models()
        .into_iter()
        .find(|m| m.name == name.trim())
}
async fn active(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let model = selected(&state);
    Json(
        serde_json::json!({"active":model.is_some(),"name":model.map(|m|m.name),"backend":"RVC v2"}),
    )
}
async fn activate(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<serde_json::Value>,
) -> Response {
    let models = ModelRegistry::new(&state.registry_file).list_models();
    let Some(m) = models.iter().find(|m| payload["name"] == m.name) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    if !std::path::Path::new(&m.model_path).is_file() || m.version != "v2" {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"detail":"需要本地 RVC v2 F0 模型"})),
        )
            .into_response();
    }
    if std::fs::write(state.workspace.join("selected.txt"), &m.name).is_err() {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    }
    active(State(state)).await.into_response()
}
async fn browse(Json(p): Json<serde_json::Value>) -> Json<serde_json::Value> {
    let ext = if p["kind"] == "pth" { "pth" } else { "index" };
    let script=format!("Add-Type -AssemblyName System.Windows.Forms; $d=New-Object System.Windows.Forms.OpenFileDialog; $d.Filter='RVC|*.{ext}'; if($d.ShowDialog() -eq 'OK'){{[Console]::OutputEncoding=[Text.Encoding]::UTF8;[Console]::Write($d.FileName)}}");
    let mut cmd = std::process::Command::new("powershell.exe");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let path = cmd
        .args(["-NoProfile", "-STA", "-Command", &script])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    Json(model_selection(std::path::Path::new(&path)))
}

fn checkpoint_name(stem: &str) -> &str {
    let Some((prefix, steps)) = stem.rsplit_once("_s") else { return stem };
    let Some((base, epochs)) = prefix.rsplit_once("_e") else { return stem };
    if !base.is_empty() && [steps, epochs].iter().all(|n| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit())) {
        base
    } else {
        stem
    }
}

fn model_selection(path: &std::path::Path) -> serde_json::Value {
    let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or_default();
    let is_model = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("pth"));
    let ext = if is_model { "index" } else { "pth" };
    let mut exact = Vec::new();
    let mut fallback = Vec::new();
    if let Some(dir) = path.parent().filter(|_| path.is_file()) {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let file = entry.path();
            if !file.extension().is_some_and(|e| e.eq_ignore_ascii_case(ext)) || !file.is_file() {
                continue;
            }
            let Some(stem) = file.file_stem().and_then(|s| s.to_str()) else { continue };
            if stem.eq_ignore_ascii_case(name) {
                exact.push(file);
            } else if (is_model && checkpoint_name(name).eq_ignore_ascii_case(stem))
                || (!is_model && checkpoint_name(stem).eq_ignore_ascii_case(name)) {
                fallback.push(file);
            }
        }
    }
    let candidates = if exact.is_empty() { fallback } else { exact };
    let paired = if candidates.len() == 1 { candidates.first() } else { None };
    let suggested = if is_model { Some(name) } else {
        paired.and_then(|f| f.file_stem()?.to_str())
    };
    serde_json::json!({"path":path, "suggested_name":suggested, "paired_path":paired,
        "ambiguous":candidates.len()>1})
}

#[cfg(test)]
#[test]
fn model_selection_pairs() {
    let dir = std::env::temp_dir().join(format!("rvclive-pair-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let touch = |name: &str| {
        let p = dir.join(name);
        std::fs::write(&p, b"").unwrap();
        p
    };
    let idx = touch("测试.a.INDEX");
    touch("other.pth");
    assert!(model_selection(&idx)["paired_path"].is_null());
    let trained = touch("测试.a_e500_s13000.pth");
    assert_eq!(model_selection(&idx)["paired_path"], serde_json::json!(trained));
    assert_eq!(model_selection(&trained)["paired_path"], serde_json::json!(idx));
    touch("测试.a_e501_s13100.pth");
    assert_eq!(model_selection(&idx)["ambiguous"], true);
    assert!(model_selection(&idx)["paired_path"].is_null());
    let exact = touch("测试.a.pth");
    assert_eq!(model_selection(&idx)["paired_path"], serde_json::json!(exact));
    assert_eq!(model_selection(&exact)["paired_path"], serde_json::json!(idx));
    std::fs::remove_dir_all(dir).unwrap();
}

async fn env_status(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let ok = crate::audio_io::runtime_ready(&state.workspace)
        && crate::audio_io::sources()
            .join("rvclive/engines/rvc_v2_infer.py")
            .is_file();
    Json(
        serde_json::json!({"ready":ok,"items":[{"label":"Python / RVC v2","ok":ok,"detail":if ok{"已安装"}else{"请重新安装 RVClive"}}]}),
    )
}
async fn system_load(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let devices = state.engine.lock().unwrap().all_devices.clone();
    let mut view = state.monitor.view(&devices);
    view["inference"] = state.audio_router.lock().unwrap().memory();
    Json(view)
}
