"""Run against the extracted, isolated interpreter before enabling the runtime."""
import os
import sys
from pathlib import Path

root = Path(sys.executable).parent.resolve()
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HOME"] = str(root / "cache")
import torch
import torchaudio
import torchfcpe
import faiss
import numpy
import scipy.signal
from transformers import HubertModel

for mod in (torch, torchaudio, torchfcpe, faiss, numpy, scipy):
    if not Path(mod.__file__).resolve().is_relative_to(root):
        raise RuntimeError("Dependency outside runtime: " + mod.__name__)
encoder = HubertModel.from_pretrained(root / "contentvec", local_files_only=True, use_safetensors=True)
encoder.eval()
with torch.inference_mode():
    y = encoder(torch.zeros(1, 8000)).last_hidden_state
    assert y.shape[-1] == 768 and torch.isfinite(y).all()
pitch = torchfcpe.spawn_bundled_infer_model(device="cpu")
with torch.inference_mode():
    assert torch.isfinite(pitch.infer(torch.zeros(1, 8000, 1), sr=16000)).all()
(root / "verified.txt").write_text("RVClive 0.3.2\nPython " + sys.version.split()[0] + "\ntorch " + torch.__version__ + "\n")
