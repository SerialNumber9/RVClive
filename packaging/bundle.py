from pathlib import Path
import os
import subprocess
import shutil
import hashlib

base = Path("build")
base.mkdir(exist_ok=True)
dest = Path("dist/RVClive_0.1.0_x64-online-setup.exe")
dest.parent.mkdir(exist_ok=True)
nsis = shutil.which("makensis") or str(Path(os.environ["LOCALAPPDATA"])/"tauri/NSIS/Bin/makensis.exe")
subprocess.run([nsis, "/V2", "installer.nsi"], check=True)
csc = Path(os.environ["WINDIR"])/"Microsoft.NET/Framework64/v4.0.30319/csc.exe"
subprocess.run([str(csc),"/nologo","/target:winexe","/platform:x64","/optimize+","/out:"+str(dest),"/codepage:65001",
    r"/win32icon:desktop\src-tauri\icons\icon.ico",r"/resource:build\application.exe,application",
    r"/resource:packaging\verify_runtime.py,verify","/reference:System.IO.Compression.dll",
    "/reference:System.IO.Compression.FileSystem.dll","/resource:packaging\\online.py,online","/resource:packaging\\wheels.json,wheels","packaging\\Setup.cs"],check=True)
with dest.open("rb") as f:
    sha=hashlib.file_digest(f,"sha256").hexdigest()
(dest.parent/"SHA256SUMS.txt").write_text(f"{sha}  {dest.name}\n",encoding="ascii")
print(sha,dest)
