#Requires -Version 5.1
[CmdletBinding()]
param([switch]$Cpu)
$ErrorActionPreference = "Stop"
$root = Join-Path $env:LOCALAPPDATA RVClive
$venv = Join-Path $root venv
$python = Join-Path $venv Scripts\python.exe
if (!(Test-Path -LiteralPath $python)) {
    if (Get-Command py.exe -ErrorAction SilentlyContinue) {
        & py.exe -3.12 -m venv $venv
    } else {
        & python.exe -m venv $venv
    }
    if ($LASTEXITCODE) {throw "Install Python 3.12 x64 and retry."}
}
function Invoke-RVCLivePython {
    & $python @args
    if ($LASTEXITCODE) {throw "RVClive runtime setup failed ($LASTEXITCODE)"}
}
$wheel = if ($Cpu) {"cpu"} else {"cu128"}
Invoke-RVCLivePython -m pip install --upgrade pip
Invoke-RVCLivePython -m pip install torch==2.11.0 torchaudio==2.11.0 --index-url "https://download.pytorch.org/whl/$wheel"
Invoke-RVCLivePython -m pip install "numpy>=1.26" "scipy>=1.11" "transformers>=4.48,<6" "faiss-cpu>=1.8" "safetensors>=0.5" torchfcpe==0.0.4
Invoke-RVCLivePython -c "from transformers import HubertModel; import torch,torchfcpe,faiss; HubertModel.from_pretrained('lengyue233/content-vec-best',use_safetensors=True); print('CUDA:',torch.cuda.is_available())"
Write-Host "RVClive is ready. Launch RVClive.exe and import your RVC v2 model."
