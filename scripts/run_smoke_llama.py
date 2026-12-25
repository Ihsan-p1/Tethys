"""Extract llama.cpp CUDA binaries if needed, start llama-server, probe run_example.py, and stop."""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
DL = ROOT / "downloads"
BIN = ROOT / "bin"
MODELS = ROOT / "models"
UPSTREAM = Path(os.environ.get("GAMESCALING_ROOT") or ROOT / "upstream").resolve()


def ensure_extracted() -> Path:
    server_exe = BIN / "llama-server.exe"
    if server_exe.exists():
        return server_exe
    BIN.mkdir(parents=True, exist_ok=True)
    for zname in [
        "cudart-llama-bin-win-cuda-12.4-x64.zip",
        "llama-b13656-bin-win-cuda-12.4-x64.zip",
    ]:
        zpath = DL / zname
        if not zpath.exists():
            raise FileNotFoundError(f"Missing archive: {zpath}")
        print(f"Extracting {zname} -> {BIN} ...", flush=True)
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(BIN)
    # Handle nested folder if zip extracts into a subdirectory
    if not server_exe.exists():
        found = list(BIN.rglob("llama-server.exe"))
        if not found:
            raise FileNotFoundError("llama-server.exe not found after extraction")
        server_exe = found[0]
    return server_exe


def query_vram() -> str:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return "nvidia-smi unavailable"
    return r.stdout.strip()


def preflight(files: list[Path], port: int) -> None:
    """Fail before launch on a missing file or a port another process already serves."""
    for p in files:
        if not p.exists():
            raise FileNotFoundError(f"Missing server binary or model file: {p}")
    with socket.socket() as s:
        s.settimeout(1.0)
        if s.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"Port {port} is already in use; stop the server listening on it first")


def wait_for_health(url: str, proc: subprocess.Popen, timeout_s: float = 90.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return proc.poll() is None
        except Exception:
            pass
        time.sleep(1.0)
    return False


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    server_exe = ensure_extracted()
    model_path = MODELS / "GameScaling-0.8B-S3.Q4_K_M.gguf"
    mmproj_path = MODELS / "GameScaling-0.8B-S3.mmproj-f16.gguf"
    for p in (model_path, mmproj_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing model file: {p}")

    print("VRAM before server:", query_vram(), flush=True)
    log_path = ROOT / "llama_server.log"
    cmd = [
        str(server_exe),
        "-m",
        str(model_path),
        "--mmproj",
        str(mmproj_path),
        "--alias",
        "gamescaling",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "-ngl",
        "99",
        "-c",
        "12288",
        "--reasoning-format",
        "none",
        "--jinja",
    ]
    preflight([server_exe, model_path, mmproj_path], 8000)
    print("Starting:", " ".join(cmd), flush=True)
    log_f = log_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, cwd=str(server_exe.parent))
    try:
        if not wait_for_health("http://127.0.0.1:8000/health", proc, timeout_s=90.0):
            print("ERROR: llama-server exited or did not become healthy within 90s.", flush=True)
            log_f.flush()
            print(log_path.read_text(encoding="utf-8", errors="replace")[-3000:])
            return 1

        print("Server healthy! VRAM after load:", query_vram(), flush=True)

        example_py = str(UPSTREAM / "examples" / "run_example.py")
        failed = False
        for label, extra in [
            ("REASONING ON (default)", ["--trials", "3"]),
            ("REASONING OFF (--no-reasoning)", ["--no-reasoning", "--trials", "3"]),
        ]:
            print(f"\n=== {label} ===", flush=True)
            r = subprocess.run([sys.executable, example_py, *extra])
            print(f"Exit code: {r.returncode} | VRAM: {query_vram()}", flush=True)
            failed = failed or r.returncode != 0
        return 1 if failed else 0
    finally:
        print("\nStopping llama-server...", flush=True)
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_f.close()
        time.sleep(1.0)
        print("VRAM after stop:", query_vram(), flush=True)


if __name__ == "__main__":
    sys.exit(main())
