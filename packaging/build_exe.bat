@echo off
setlocal enabledelayedexpansion

echo === RVC-Workbench Windows EXE Builder ===
cd /d "%~dp0\.."

if not exist ".venv-build" (
    python -m venv .venv-build
)

call ".venv-build\Scripts\activate.bat"
python -m pip install --upgrade pip
pip install -e .
pip install pyinstaller

pyinstaller --noconfirm --clean packaging\rvc-workbench.spec

if exist "dist\RVC-Workbench.exe" (
    echo.
    echo [SUCCESS] Built standalone executable: dist\RVC-Workbench.exe
) else (
    echo [ERROR] Build failed.
    exit /b 1
)
