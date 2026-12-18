"""Build the private Windows runtime from a tested Python 3.12 environment."""
from pathlib import Path
import hashlib
import os
import sys
import zipfile

base = Path(sys.base_prefix)
site = Path(sys.prefix) / "Lib/site-packages"
if sys.version_info[:2] != (3, 12) or site.parent.parent == base:
    raise SystemExit("Run with a dedicated Windows Python 3.12 virtual environment")
hub = Path(os.getenv("HF_HUB_CACHE", Path.home()/".cache/huggingface/hub"))
snapshots = hub / "models--lengyue233--content-vec-best/snapshots"
out = Path("build/runtime.zip")
out.parent.mkdir(exist_ok=True)
skip = {"__pycache__", "tests", ".git", "pip", "idlelib", "ensurepip", "tkinter"}
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=3, allowZip64=True) as z:
    def tree(folder, target, exclude=()):
        for root, dirs, files in os.walk(folder):
            dirs[:] = sorted(d for d in dirs if d not in skip and d not in exclude and not d.startswith("pip-"))
            for name in sorted(files):
                p = Path(root)/name
                if p.suffix in {".pyc", ".pyo", ".pdb", ".lib"} or name.startswith("__editable__") or name == "direct_url.json":
                    continue
                if p.is_symlink() or not p.resolve().is_relative_to(folder.resolve()):
                    raise SystemExit(f"Unexpected external file: {p}")
                z.write(p, Path(target)/p.relative_to(folder))
    for name in ("python.exe", "python312.dll", "python3.dll", "LICENSE.txt", "vcruntime140.dll", "vcruntime140_1.dll"):
        z.write(base/name, name)
    tree(base/"DLLs", "DLLs")
    tree(base/"Lib", "Lib", {"site-packages", "test"})
    tree(site, "Lib/site-packages")
    for name in ("config.json", "model.safetensors"):
        path = next(snapshots.glob("*/"+name))
        if name.endswith("safetensors") and hashlib.sha256(path.read_bytes()).hexdigest() != "d15d183b6f32b23ea0e1403f3c88fc843a3c92f77e348d8316add80922e62864":
            raise ValueError("Unexpected ContentVec weights")
        z.write(path, "contentvec/"+name)
print(out.stat().st_size)
