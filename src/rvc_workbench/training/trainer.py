"""Offline trainer coordinator using StrataVRAMPlanner & subprocess isolation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import IO, Any

import rvc_workbench
from rvc_workbench.core.vram_scheduler import LiveVRAMScheduler
from rvc_workbench.security import validate_model_name
from rvc_workbench.training.strata_memory import StrataTrainPlan, StrataVRAMPlanner


@dataclass
class TrainConfig:
    model_name: str
    raw_audio_dir: Path
    epochs: int = 20
    reserve_vram_mb: float = 768.0
    sample_rate: int = 40000


@dataclass
class TrainJobStatus:
    model_name: str
    state: str  # "idle" | "running" | "completed" | "failed"
    epoch: int = 0
    total_epochs: int = 0
    batch_size: int = 1
    grad_accum_steps: int = 8
    arena_tier: str = "pinned_ram_arena"
    strata_plan: dict[str, Any] | None = None
    model_path: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class OfflineTrainer:
    """Manages isolated low-VRAM offline training jobs separate from live streaming."""

    def __init__(self, workspace_dir: str | Path, scheduler: LiveVRAMScheduler) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.scheduler = scheduler
        self._active_proc: subprocess.Popen[bytes] | None = None
        self._active_model: str | None = None
        self._log_handle: IO[bytes] | None = None

    @property
    def is_training(self) -> bool:
        return self._active_proc is not None and self._active_proc.poll() is None

    def preview_strata_plan(self, reserve_vram_mb: float = 768.0) -> StrataTrainPlan:
        vram_mb = self.scheduler.profile.vram_gb * 1024.0
        return StrataVRAMPlanner(reserve_vram_mb=reserve_vram_mb).plan(total_vram_mb=vram_mb)

    def start_subprocess(self, prepared_dir: Path, config: TrainConfig, registry_db: Path) -> TrainJobStatus:
        if self.is_training:
            raise RuntimeError("An offline training job is already running.")
        validate_model_name(config.model_name)

        self.scheduler.release_vram()
        vram_mb = self.scheduler.profile.vram_gb * 1024.0
        plan = self.preview_strata_plan(reserve_vram_mb=config.reserve_vram_mb)

        out_dir = self.workspace_dir / "models" / config.model_name
        out_dir.mkdir(parents=True, exist_ok=True)

        if getattr(sys, "frozen", False):
            worker_entry = [sys.executable, "--internal-worker"]
        else:
            worker_entry = [sys.executable, "-m", "rvc_workbench.training.worker"]
        cmd = [
            *worker_entry,
            "--model-name",
            config.model_name,
            "--dataset-dir",
            str(prepared_dir),
            "--output-dir",
            str(out_dir),
            "--registry-db",
            str(registry_db),
            "--epochs",
            str(config.epochs),
            "--vram-mb",
            str(vram_mb),
            "--reserve-mb",
            str(config.reserve_vram_mb),
            "--sample-rate",
            str(config.sample_rate),
        ]
        self._active_model = config.model_name
        # Ensure the worker can import rvc_workbench even when not pip-installed.
        env = os.environ.copy()
        pkg_root = str(Path(rvc_workbench.__file__).resolve().parent.parent)
        env["PYTHONPATH"] = os.pathsep.join(p for p in (pkg_root, env.get("PYTHONPATH", "")) if p)
        # Redirect output to a log file: undrained PIPEs can deadlock the worker.
        if self._log_handle is not None:
            self._log_handle.close()
        (out_dir / "train_status.json").unlink(missing_ok=True)
        self._log_handle = open(out_dir / "worker.log", "wb")
        self._active_proc = subprocess.Popen(cmd, stdout=self._log_handle, stderr=subprocess.STDOUT, env=env)
        return TrainJobStatus(
            model_name=config.model_name,
            state="running",
            epoch=0,
            total_epochs=config.epochs,
            batch_size=plan.micro_batch_size,
            grad_accum_steps=plan.grad_accum_steps,
            strata_plan=plan.to_dict(),
        )

    def wait_or_status(self, model_name: str | None = None, wait: bool = False) -> TrainJobStatus:
        target = model_name or self._active_model
        if not target:
            return TrainJobStatus(model_name="", state="idle")
        validate_model_name(target)

        if wait and self._active_proc is not None:
            self._active_proc.wait()

        is_active = target == self._active_model and self._active_proc is not None
        if is_active and self._active_proc.poll() not in (None, 0):
            log_file = self.workspace_dir / "models" / target / "worker.log"
            err = log_file.read_text(encoding="utf-8", errors="replace")[-4000:] if log_file.exists() else ""
            return TrainJobStatus(model_name=target, state="failed", error=err or "Training failed")

        status_file = self.workspace_dir / "models" / target / "train_status.json"
        if status_file.exists():
            data = json.loads(status_file.read_text(encoding="utf-8"))
            return TrainJobStatus(
                model_name=target,
                state=data.get("state", "running"),
                epoch=int(data.get("epoch", 0)),
                total_epochs=int(data.get("total_epochs", 0)),
                batch_size=int(data.get("batch_size", 1)),
                grad_accum_steps=int(data.get("grad_accum_steps", 8)),
                arena_tier=str(data.get("arena_tier", "pinned_ram_arena")),
                strata_plan=data.get("strata_plan"),
                model_path=data.get("model_path"),
            )

        return TrainJobStatus(model_name=target, state="running" if (is_active and self.is_training) else "idle")
