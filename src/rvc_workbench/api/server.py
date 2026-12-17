"""FastAPI local control plane with Multi-GPU/iGPU/CPU topology & chunking endpoints."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import sqlite3
import sys
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
import numpy as np
from pydantic import BaseModel, Field, field_validator

from rvc_workbench import __version__
from rvc_workbench.security import is_allowed_host, is_allowed_origin, validate_model_name
from rvc_workbench.core.vram_scheduler import LiveVRAMScheduler, detect_live_vram_profile
from rvc_workbench.engines.base import LIVE_PRESETS, LiveStreamConfig
from rvc_workbench.engines.rvc_live_engine import RVCLiveEngine
from rvc_workbench.storage.registry import ModelRecord, ModelRegistry
from rvc_workbench.training.dataset_prep import DatasetPreparer
from rvc_workbench.training.trainer import OfflineTrainer, TrainConfig


MAX_WS_FRAME_BYTES = 1 << 20  # 1 MiB per audio block (~16 s @16 kHz float32)
ALLOWED_SAMPLE_RATES = {16000, 22050, 32000, 40000, 44100, 48000}


class LiveConfigPayload(BaseModel):
    preset: str | None = None
    block_ms: int = Field(80, ge=10, le=1000)
    context_ms: int = Field(160, ge=0, le=4000)
    sola_overlap_ms: int = Field(20, ge=1, le=200)
    sola_search_ms: int = Field(10, ge=0, le=200)
    vad_threshold_db: float = Field(-42.0, ge=-120.0, le=0.0)
    pitch_shift: int = Field(0, ge=-24, le=24)
    index_rate: float = Field(0.55, ge=0.0, le=1.0)
    use_confidence_gate: bool = True
    ema_alpha: float = Field(0.45, ge=0.0, le=1.0)


class TopologyPayload(BaseModel):
    topology: str = "auto"  # auto | dgpu_only | igpu_plus_dgpu | dual_dgpu | dual_dgpu_plus_igpu | all_hybrid


class ElasticVRAMPayload(BaseModel):
    target_cache_mb: float = Field(128.0, ge=0.0, le=8192.0)


class TrainStartPayload(BaseModel):
    model_name: str
    raw_audio_dir: str
    epochs: int = Field(20, ge=1, le=10000)
    reserve_vram_mb: float = Field(768.0, ge=0.0, le=65536.0)
    sample_rate: int = 40000

    @field_validator("model_name")
    @classmethod
    def _check_name(cls, v: str) -> str:
        return validate_model_name(v)

    @field_validator("sample_rate")
    @classmethod
    def _check_sr(cls, v: int) -> int:
        if v not in ALLOWED_SAMPLE_RATES:
            raise ValueError(f"sample_rate must be one of {sorted(ALLOWED_SAMPLE_RATES)}")
        return v


class ModelCreatePayload(BaseModel):
    name: str
    model_path: str = Field(..., max_length=4096)
    index_path: str | None = Field(None, max_length=4096)
    sample_rate: int = 40000
    version: str = Field("v2", max_length=16)
    recommended_pitch: int = Field(0, ge=-24, le=24)
    notes: str = Field("", max_length=2000)

    @field_validator("name")
    @classmethod
    def _check_name(cls, v: str) -> str:
        return validate_model_name(v)


def create_app(
    workspace_dir: str | Path = ".workbench_live",
    allowed_hosts: set[str] | frozenset[str] = frozenset(),
) -> FastAPI:
    ws = Path(workspace_dir).resolve()
    extra_hosts = frozenset(h.lower() for h in allowed_hosts)
    ws.mkdir(parents=True, exist_ok=True)

    scheduler = LiveVRAMScheduler(detect_live_vram_profile())
    registry = ModelRegistry(ws / "registry.db")
    live_engine = RVCLiveEngine(
        config=LiveStreamConfig(block_ms=scheduler.profile.recommended_block_ms),
        scheduler=scheduler,
    )
    trainer = OfflineTrainer(workspace_dir=ws, scheduler=scheduler)

    app = FastAPI(title="RVC-Workbench (Multi-Device Live + Strata Training)", version=__version__)
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        web_index = Path(sys._MEIPASS) / "rvc_workbench" / "web" / "index.html"
    else:
        web_index = Path(__file__).resolve().parent.parent / "web" / "index.html"

    @app.middleware("http")
    async def local_origin_guard(request: Request, call_next):  # type: ignore[no-untyped-def]
        # Block DNS rebinding (foreign Host) and cross-site browser requests (foreign Origin).
        if not is_allowed_host(request.headers.get("host"), extra_hosts):
            return JSONResponse({"detail": "Host not allowed"}, status_code=403)
        if request.method not in ("GET", "HEAD", "OPTIONS") and not is_allowed_origin(
            request.headers.get("origin"), extra_hosts
        ):
            return JSONResponse({"detail": "Cross-origin request blocked"}, status_code=403)
        return await call_next(request)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        if web_index.exists():
            return HTMLResponse(web_index.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>RVC-Workbench API Running</h1>")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "active_mode": "training" if trainer.is_training else "live",
            "vram_tier": scheduler.profile.tier,
            "topology": live_engine.topology,
        }

    @app.get("/api/devices")
    def get_devices() -> dict[str, Any]:
        return {
            "topology": live_engine.topology,
            "active_devices": [d.to_dict() for d in live_engine.active_devices],
            "stage_map": live_engine.stage_map,
        }

    @app.post("/api/devices/topology")
    def set_topology(payload: TopologyPayload) -> dict[str, Any]:
        try:
            return live_engine.set_topology(payload.topology)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/metrics")
    def metrics() -> dict[str, Any]:
        return live_engine.get_metrics()

    @app.get("/api/vram-profile")
    def vram_profile() -> dict[str, Any]:
        return {
            "live": scheduler.profile.to_dict(),
            "live_strata_budget": live_engine.budget.to_dict(),
            "strata_train_plan": trainer.preview_strata_plan().to_dict(),
            "stage_map": live_engine.stage_map,
        }

    @app.get("/api/presets")
    def presets() -> dict[str, Any]:
        return LIVE_PRESETS

    @app.post("/api/live/config")
    def update_live_config(payload: LiveConfigPayload) -> dict[str, Any]:
        if payload.preset and payload.preset not in LIVE_PRESETS:
            raise HTTPException(status_code=400, detail=f"Unknown preset: {payload.preset}")
        p = LIVE_PRESETS.get(payload.preset, {}) if payload.preset else {}
        cfg = LiveStreamConfig(
            block_ms=int(p.get("block_ms", payload.block_ms)),
            context_ms=int(p.get("context_ms", payload.context_ms)),
            sola_overlap_ms=int(p.get("sola_overlap_ms", payload.sola_overlap_ms)),
            sola_search_ms=int(p.get("sola_search_ms", payload.sola_search_ms)),
            vad_threshold_db=float(p.get("vad_threshold_db", payload.vad_threshold_db)),
            pitch_shift=payload.pitch_shift,
            index_rate=float(p.get("index_rate", payload.index_rate)),
            use_confidence_gate=payload.use_confidence_gate,
            ema_alpha=float(p.get("ema_alpha", payload.ema_alpha)),
            protect=float(p.get("protect", 0.30)),
        )
        live_engine.reconfigure(cfg)
        return {"status": "updated", "block_ms": cfg.block_ms, "index_rate": cfg.index_rate}

    @app.post("/api/live/vram-elastic")
    def vram_elastic(payload: ElasticVRAMPayload) -> dict[str, Any]:
        return live_engine.set_vram_elastic(payload.target_cache_mb)

    @app.post("/api/live/reset")
    def reset_stream() -> dict[str, str]:
        live_engine.reset()
        return {"status": "reset"}

    @app.post("/api/live/bench")
    def run_stream_bench(blocks: int = 20) -> dict[str, Any]:  # clamped to [1, 200] below
        if trainer.is_training:
            raise HTTPException(status_code=409, detail="Offline training in progress; live mode paused.")
        sr = live_engine.config.sample_rate
        n = live_engine.block_samples
        t = np.linspace(0.0, n / sr, n, endpoint=False, dtype=np.float32)
        sample_block = 0.2 * np.sin(2.0 * np.pi * 220.0 * t)
        latencies: list[float] = []
        overruns = 0
        for _ in range(max(1, min(blocks, 200))):
            res = live_engine.process_block(sample_block)
            latencies.append(res.latency_ms)
            if res.overrun:
                overruns += 1
        return {
            "blocks": len(latencies),
            "block_budget_ms": live_engine.config.block_ms,
            "mean_latency_ms": round(float(np.mean(latencies)), 3),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3),
            "overruns": overruns,
            "cache_hit_rate": live_engine.hot_cache.hit_rate,
        }

    @app.websocket("/ws/stream")
    async def ws_stream(websocket: WebSocket) -> None:
        # Browsers do not apply CORS to WebSockets: enforce Host/Origin manually (CSWSH).
        if not is_allowed_host(websocket.headers.get("host"), extra_hosts) or not is_allowed_origin(
            websocket.headers.get("origin"), extra_hosts
        ):
            await websocket.close(code=1008, reason="Origin not allowed")
            return
        if trainer.is_training:
            await websocket.close(code=1013, reason="Offline training active")
            return
        await websocket.accept()
        live_engine.reset()
        try:
            while True:
                raw_bytes = await websocket.receive_bytes()
                if len(raw_bytes) > MAX_WS_FRAME_BYTES or len(raw_bytes) % 4 != 0:
                    await websocket.close(code=1009, reason="Invalid audio frame size")
                    live_engine.reset()
                    return
                if trainer.is_training:
                    await websocket.close(code=1013, reason="Offline training active")
                    return
                block = np.nan_to_num(np.frombuffer(raw_bytes, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                res = live_engine.process_block(block)
                await websocket.send_bytes(res.audio_out.astype(np.float32).tobytes())
        except WebSocketDisconnect:
            live_engine.reset()

    @app.get("/api/train/plan")
    def preview_train_plan(reserve_vram_mb: float = 768.0) -> dict[str, Any]:
        reserve_vram_mb = min(max(0.0, reserve_vram_mb), 65536.0)
        return trainer.preview_strata_plan(reserve_vram_mb=reserve_vram_mb).to_dict()

    @app.post("/api/train/start")
    def start_training(payload: TrainStartPayload) -> dict[str, Any]:
        if trainer.is_training:
            raise HTTPException(status_code=409, detail="A training job is already running.")
        raw_dir = Path(payload.raw_audio_dir).expanduser()
        if not raw_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Raw audio directory not found: {raw_dir}")

        live_engine.reset()
        prep_dir = ws / "datasets" / payload.model_name
        try:
            stats = DatasetPreparer().prepare_directory(raw_dir, prep_dir)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Failed to read WAV data: {exc}") from exc
        if stats.segments_created == 0:
            raise HTTPException(status_code=400, detail="No valid speech segments found in raw_audio_dir.")

        status = trainer.start_subprocess(
            prepared_dir=prep_dir,
            config=TrainConfig(
                model_name=payload.model_name,
                raw_audio_dir=raw_dir,
                epochs=payload.epochs,
                reserve_vram_mb=payload.reserve_vram_mb,
                sample_rate=payload.sample_rate,
            ),
            registry_db=ws / "registry.db",
        )
        return {"dataset": asdict(stats), "job": status.to_dict()}

    @app.get("/api/train/status/{model_name}")
    def training_status(model_name: str) -> dict[str, Any]:
        try:
            validate_model_name(model_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return trainer.wait_or_status(model_name=model_name, wait=False).to_dict()

    @app.get("/api/models")
    def list_models() -> list[dict[str, Any]]:
        return [m.to_dict() for m in registry.list_models()]

    @app.post("/api/models")
    def register_model(payload: ModelCreatePayload) -> dict[str, Any]:
        try:
            rec = registry.add_model(
                ModelRecord(
                    id=None,
                    name=payload.name,
                    engine="rvc",
                    model_path=payload.model_path,
                    index_path=payload.index_path,
                    sample_rate=payload.sample_rate,
                    version=payload.version,
                    recommended_pitch=payload.recommended_pitch,
                    notes=payload.notes,
                )
            )
            return rec.to_dict()
        except sqlite3.IntegrityError as exc:
            raise HTTPException(status_code=409, detail=f"Model '{payload.name}' already exists.") from exc

    @app.delete("/api/models/{name}")
    def remove_model(name: str) -> dict[str, bool]:
        return {"deleted": registry.delete_model(name)}

    return app
