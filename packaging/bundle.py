from pathlib import Path
import os
import subprocess
import shutil
import hashlib

base = Path("build")
archive = base/"runtime.zip"
dest = Path("dist/RVClive_0.3.2_x64-offline-setup.exe")
dest.parent.mkdir(exist_ok=True)
nsis = shutil.which("makensis") or str(Path(os.environ["LOCALAPPDATA"])/"tauri/NSIS/Bin/makensis.exe")
subprocess.run([nsis, "/V2", "installer.nsi"], check=True)
csc = Path(os.environ["WINDIR"])/"Microsoft.NET/Framework64/v4.0.30319/csc.exe"
with archive.open("rb") as f:
    digest = hashlib.file_digest(f,"sha256").hexdigest().upper()
source = Path("packaging/Setup.cs").read_text(encoding="utf8")
(base/"Setup.cs").write_text(source.replace("RUNTIME_LENGTH",str(archive.stat().st_size)+"L").replace("RUNTIME_DIGEST",digest),encoding="utf-8-sig")
subprocess.run([str(csc),"/nologo","/target:winexe","/platform:x64","/optimize+",r"/out:build\Setup.exe",
    r"/win32icon:desktop\src-tauri\icons\icon.ico",r"/resource:build\application.exe,application",
    r"/resource:packaging\verify_runtime.py,verify","/reference:System.IO.Compression.dll",
    "/reference:System.IO.Compression.FileSystem.dll",str(base/"Setup.cs")],check=True)
with dest.open("wb") as out:
    for p in (base/"Setup.exe",archive):
        with p.open("rb") as src:
            shutil.copyfileobj(src,out,1024*1024)
with dest.open("rb") as f:
    sha=hashlib.file_digest(f,"sha256").hexdigest()
(dest.parent/"SHA256SUMS.txt").write_text(f"{sha}  {dest.name}\n",encoding="ascii")
print(sha,dest)
