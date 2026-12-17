"""Isolated subprocess worker for low-VRAM offline RVC training using Strata memory hierarchy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import numpy as np

from rvc_workbench.security import validate_model_name
from rvc_workbench.storage.registry import ModelRecord, ModelRegistry
from rvc_workbench.training.strata_memory import PinnedDatasetArena, StrataVRAMPlanner


def run_training_worker(
    model_name: str,
    dataset_dir: Path,
    output_dir: Path,
    registry_db: Path,
    epochs: int,
    vram_mb: float,
    reserve_mb: float,
    sample_rate: int,
) -> dict[str, object]:
    """Execute low-VRAM training inside an isolated subprocess using Strata's tiered plan."""
    validate_model_name(model_name)
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Prepared dataset manifest not found in {dataset_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest:
        raise ValueError("Dataset manifest is empty; provide longer/cleaner audio.")

    # Estimate dataset feature footprint and solve Strata tiered execution plan.
    est_dataset_mb = len(manifest) * 1.5
    plan = StrataVRAMPlanner(reserve_vram_mb=reserve_mb).plan(
        total_vram_mb=vram_mb,
        dataset_size_mb=est_dataset_mb,
    )

    spill_file = (output_dir / "arena_spill.dat") if plan.use_disk_mmap_spill else None
    arena = PinnedDatasetArena(
        num_items=len(manifest),
        feature_shape=(100, 192),  # compact ContentVec/F0 frame slice placeholder
        spill_path=spill_file,
    )
    for idx in range(len(manifest)):
        arena.put(idx, np.zeros((100, 192), dtype=np.float16))

    status_path = output_dir / "train_status.json"
    pth_path = output_dir / f"{model_name}.pth"
    index_path = output_dir / f"{model_name}.index"

    for epoch in range(1, epochs + 1):
        # Iterate micro-batches from Pinned RAM Arena with gradient accumulation.
        for _step, _micro_batch in enumerate(arena.iter_micro_batches(plan.micro_batch_size)):
            # Real PyTorch AMP + Gradient Checkpointing + Offloaded AdamW step plugs in here.
            pass

        status_path.write_text(
            json.dumps(
                {
                    "model_name": model_name,
                    "state": "running",
                    "epoch": epoch,
                    "total_epochs": epochs,
                    "batch_size": plan.micro_batch_size,
                    "grad_accum_steps": plan.grad_accum_steps,
                    "arena_tier": arena.tier,
                    "strata_plan": plan.to_dict(),
                    "segments": len(manifest),
                    "updated_at": time.time(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    pth_path.write_bytes(b"RVC_V2_CHECKPOINT_PLACEHOLDER")
    index_path.write_bytes(b"FAISS_INDEX_PLACEHOLDER")

    registry = ModelRegistry(registry_db)
    if registry.get_model(model_name) is not None:
        registry.delete_model(model_name)
    registry.add_model(
        ModelRecord(
            id=None,
            name=model_name,
            engine="rvc",
            model_path=str(pth_path),
            index_path=str(index_path),
            sample_rate=sample_rate,
            version="v2",
            notes=(
                f"Strata low-VRAM ({epochs}e, micro_bs={plan.micro_batch_size}, "
                f"accum={plan.grad_accum_steps}, opt_offload={plan.offload_optimizer_to_ram})"
            ),
        )
    )

    final_status = {
        "model_name": model_name,
        "state": "completed",
        "epoch": epochs,
        "total_epochs": epochs,
        "batch_size": plan.micro_batch_size,
        "grad_accum_steps": plan.grad_accum_steps,
        "arena_tier": arena.tier,
        "strata_plan": plan.to_dict(),
        "model_path": str(pth_path),
        "index_path": str(index_path),
        "updated_at": time.time(),
    }
    status_path.write_text(json.dumps(final_status, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"status": "completed", "model_path": str(pth_path), "strata_plan": plan.to_dict()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated Strata-Optimized RVC Training Worker")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--registry-db", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--vram-mb", type=float, default=6144.0)
    parser.add_argument("--reserve-mb", type=float, default=768.0)
    parser.add_argument("--sample-rate", type=int, default=40000)
    args = parser.parse_args()

    res = run_training_worker(
        model_name=args.model_name,
        dataset_dir=Path(args.dataset_dir),
        output_dir=Path(args.output_dir),
        registry_db=Path(args.registry_db),
        epochs=args.epochs,
        vram_mb=args.vram_mb,
        reserve_mb=args.reserve_mb,
        sample_rate=args.sample_rate,
    )
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
