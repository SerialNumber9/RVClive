"""Standalone Windows/Desktop EXE launcher for RVC-Workbench."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import webbrowser

import uvicorn

from rvc_workbench.api.server import create_app


def _open_browser_when_ready(url: str, delay_s: float = 1.2) -> None:
    time.sleep(delay_s)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main() -> None:
    # Handle isolated Strata training subprocess when frozen as a single .exe
    if "--internal-worker" in sys.argv:
        sys.argv.remove("--internal-worker")
        from rvc_workbench.training.worker import main as worker_main

        worker_main()
        return

    parser = argparse.ArgumentParser(
        prog="RVC-Workbench",
        description="Standalone RVC-Workbench Live & Strata Low-VRAM Training Launcher",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--workspace", default=os.path.join(os.path.expanduser("~"), ".rvc_workbench"))
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the web UI in default browser")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    if not args.no_browser:
        threading.Thread(target=_open_browser_when_ready, args=(url,), daemon=True).start()

    print(f"Starting RVC-Workbench on {url} (workspace: {args.workspace})")
    app = create_app(workspace_dir=args.workspace)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
