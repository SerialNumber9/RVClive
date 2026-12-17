"""Command-line interface for RVC-Workbench (Live Mode + Strata Low-VRAM Training)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import uvicorn

from rvc_workbench.api.server import create_app
from rvc_workbench.core.vram_scheduler import LiveVRAMScheduler, detect_live_vram_profile
from rvc_workbench.engines.base import LiveStreamConfig
from rvc_workbench.engines.faiss_compress import compress_faiss_index
from rvc_workbench.engines.rvc_live_engine import RVCLiveEngine
from rvc_workbench.security import validate_model_name
from rvc_workbench.training.dataset_prep import DatasetPreparer
from rvc_workbench.training.strata_memory import StrataVRAMPlanner
from rvc_workbench.training.trainer import OfflineTrainer, TrainConfig


def main() -> None:
    parser = argparse.ArgumentParser(prog="rvc-workbench", description="Live Streaming + Strata Low-VRAM Training Workbench")
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Start the local FastAPI + WebSocket server")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8765)
    serve_p.add_argument("--workspace", default=".workbench_live")
    serve_p.add_argument(
        "--allow-host", action="append", default=[], help="Extra Host/Origin hostname to trust (repeatable)"
    )
    vram_p = sub.add_parser("vram", help="Detect GPU VRAM and print live & Strata training profiles")
    vram_p.add_argument("--reserve-mb", type=float, default=768.0)

    bench_p = sub.add_parser("bench", help="Benchmark live streaming block latency")
    bench_p.add_argument("--block-ms", type=int, default=80)
    bench_p.add_argument("--blocks", type=int, default=50)

    train_p = sub.add_parser("train", help="Run isolated Strata low-VRAM offline training")
    train_p.add_argument("--name", required=True, help="Output voice model name")
    train_p.add_argument("--raw-dir", required=True, help="Directory of clean WAV recordings")
    train_p.add_argument("--epochs", type=int, default=20)
    train_p.add_argument("--reserve-mb", type=float, default=768.0, help="VRAM headroom reserved for OS/display")
    train_p.add_argument("--workspace", default=".workbench_live")

    comp_p = sub.add_parser("compress-index", help="Compress a FAISS .index file via SQ8 or IVF-PQ")
    comp_p.add_argument("--input", required=True)
    comp_p.add_argument("--output", required=True)
    comp_p.add_argument("--mode", default="sq8", choices=["sq8", "ivf_pq"])

    args = parser.parse_args()

    if args.command == "serve":
        if args.host not in ("127.0.0.1", "localhost", "::1"):
            print(f"WARNING: binding to {args.host} exposes an unauthenticated control API to the network.")
        app = create_app(workspace_dir=args.workspace, allowed_hosts=set(args.allow_host))
        uvicorn.run(app, host=args.host, port=args.port)
    elif args.command == "vram":
        live_p = detect_live_vram_profile()
        train_p = StrataVRAMPlanner(reserve_vram_mb=args.reserve_mb).plan(total_vram_mb=live_p.vram_gb * 1024.0)
        print(json.dumps({"live": live_p.to_dict(), "strata_train_plan": train_p.to_dict()}, ensure_ascii=False, indent=2))
    elif args.command == "bench":
        eng = RVCLiveEngine(LiveStreamConfig(block_ms=args.block_ms))
        sr = eng.config.sample_rate
        t = np.linspace(0.0, eng.block_samples / sr, eng.block_samples, endpoint=False, dtype=np.float32)
        blk = 0.2 * np.sin(2.0 * np.pi * 220.0 * t)
        lats = [eng.process_block(blk).latency_ms for _ in range(args.blocks)]
        print(
            json.dumps(
                {
                    "block_ms": args.block_ms,
                    "blocks": args.blocks,
                    "mean_latency_ms": round(float(np.mean(lats)), 3),
                    "p95_latency_ms": round(float(np.percentile(lats, 95)), 3),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "train":
        try:
            validate_model_name(args.name)
        except ValueError as exc:
            parser.error(str(exc))
        ws = Path(args.workspace).resolve()
        prep_dir = ws / "datasets" / args.name
        stats = DatasetPreparer().prepare_directory(args.raw_dir, prep_dir)
        trainer = OfflineTrainer(ws, LiveVRAMScheduler(detect_live_vram_profile()))
        trainer.start_subprocess(
            prepared_dir=prep_dir,
            config=TrainConfig(
                model_name=args.name,
                raw_audio_dir=Path(args.raw_dir),
                epochs=args.epochs,
                reserve_vram_mb=args.reserve_mb,
            ),
            registry_db=ws / "registry.db",
        )
        final_status = trainer.wait_or_status(args.name, wait=True)
        print(json.dumps({"dataset": stats.__dict__, "training": final_status.to_dict()}, ensure_ascii=False, indent=2))
    elif args.command == "compress-index":
        print(json.dumps(compress_faiss_index(args.input, args.output, mode=args.mode), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
