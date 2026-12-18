"""Bootstrap a private runtime using only the standard library and pinned wheels."""
import concurrent.futures
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import unquote
from urllib.request import urlopen
import zipfile

root = Path(sys.executable).parent
temp = Path.cwd()
site = root / "Lib/site-packages"
hub = "https://huggingface.co/lengyue233/content-vec-best/resolve/"
cpu_hashes = {
    "torch": "1abeaa46fa7532ed35ed79146f4de5d7a9d4b30462c98052ea4ddfe781ea3eca",
    "torchaudio": "95d517bd1a0a28dacd1c37550ced95cab64f3a7a4ef9b8219b41049388a71163",
}


def cuda():
    try:
        driver = ctypes.WinDLL("nvcuda.dll", winmode=0x800)
        version = ctypes.c_int()
        return (driver.cuInit(0) == 0 and driver.cuDriverGetVersion(ctypes.byref(version)) == 0
                and version.value >= 12080)
    except OSError:
        return False


def download(item):
    url, digest, path = item
    for attempt in range(4):
        try:
            sha = hashlib.sha256()
            with urlopen(url, timeout=90) as response, path.open("wb") as out:
                while block := response.read(1024 * 1024):
                    out.write(block)
                    sha.update(block)
                    print(len(block), flush=True)
            if sha.hexdigest() != digest:
                raise ValueError("SHA256 mismatch for " + path.name)
            return path
        except Exception as exc:
            print("Retry", path.name, str(exc)[:120], file=sys.stderr)
            if attempt == 3:
                raise
            time.sleep(2**attempt)


gpu = cuda()
if "--reuse" in sys.argv:
    import torch
    if torch.__version__ != "2.11.0+" + ("cu128" if gpu else "cpu"):
        sys.exit(2)
    sys.exit(0)

model = root / "contentvec"
model.mkdir()
items = [
    (hub + "60a4eafc5775c9ff1f813fa544c0c8d3099898f2/model.safetensors",
     "d15d183b6f32b23ea0e1403f3c88fc843a3c92f77e348d8316add80922e62864", model / "model.safetensors"),
    (hub + "ab04aa7067b99ee05cc82499bc64916b980a1967/config.json",
     "2ddde063b795d38d9051a7215a092fecf4cfe148b54251e38de51d88d356898b", model / "config.json"),
]
for url, digest in json.loads((temp / "wheels.json").read_text()):
    if not gpu and "/cu128/" in url:
        url = url.replace("cu128", "cpu")
        digest = cpu_hashes[url.split("/")[-1].split("-")[0]]
    items.append((url, digest, temp / unquote(url.split("/")[-1])))
print("CUDA" if gpu else "CPU", flush=True)
with concurrent.futures.ThreadPoolExecutor(6) as pool:
    list(pool.map(download, sorted(items, key=lambda x: not x[2].name.startswith("torch-"))))
print("Install", flush=True)
with zipfile.ZipFile(items[2][2]) as archive:
    archive.extractall(temp / "installer")
sys.path.insert(0, str(temp / "installer"))
from pip._internal.cli.main import main
sys.exit(main(["--isolated", "--disable-pip-version-check", "install", "--no-index",
               "--no-cache-dir", "--no-compile", "--no-deps", "--no-warn-script-location",
               "--target", str(site), *[str(i[2]) for i in items[3:]]]))
