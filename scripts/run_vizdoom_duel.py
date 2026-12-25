"""Run a paired 50-step ViZDoom smoke duel: Random baseline vs GameScaling-0.8B-S3 (llama-server)."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
UPSTREAM = Path(os.environ.get("GAMESCALING_ROOT") or ROOT / "upstream").resolve()
BENCH_PY = UPSTREAM / "evaluation" / "bench_eval" / "vizdoom" / "scripts" / "run_benchmark.py"
OUT_ROOT = ROOT / "runs" / "smoke_50"
UNITS = ["battle1:0", "defend_the_center:0"]
MAX_STEPS = 50


def query_vram() -> str:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total", "--format=csv,noheader"],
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
        time.sleep(0.5)
    return False


def summarize_results(tag: str) -> list[dict]:
    rows = []
    for unit in UNITS:
        gname, ep = unit.split(":")
        matches = list((OUT_ROOT / tag).rglob("result.json"))
        for m in matches:
            data = json.loads(m.read_text(encoding="utf-8"))
            if data.get("game") == gname and int(data.get("episode", -1)) == int(ep):
                rows.append(
                    {
                        "agent": tag,
                        "game": gname,
                        "episode": ep,
                        "seed": data.get("seed"),
                        "score": data.get("score"),
                        "kills": data.get("kills"),
                        "steps": data.get("steps"),
                        "unparsed": data.get("n_unparsed", 0),
                        "errors": data.get("n_errors", 0),
                        "avg_ms": round(data.get("avg_predict_ms") or 0.0, 1),
                    }
                )
    return rows


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("=== 1. Running Random Baseline (CPU, no LLM) ===", flush=True)
    r_rand = subprocess.run(
        [
            str(VENV_PY),
            str(BENCH_PY),
            "--agent", "random",
            "--served-name", "random_baseline",
            "--output-root", str(OUT_ROOT),
            "--units", *UNITS,
            "--max-steps", str(MAX_STEPS),
            "--clock", "pdq",
            "--resize", "854x480",
            "--no-record-video",
        ]
    )
    print(f"Random exit code: {r_rand.returncode}", flush=True)

    print("\n=== 2. Starting llama-server (CUDA 12.4, GameScaling-0.8B-S3 Q4_K_M) ===", flush=True)
    server_exe = ROOT / "bin" / "llama-server.exe"
    log_path = ROOT / "llama_vizdoom.log"
    cmd = [
        str(server_exe),
        "-m", str(ROOT / "models" / "GameScaling-0.8B-S3.Q4_K_M.gguf"),
        "--mmproj", str(ROOT / "models" / "GameScaling-0.8B-S3.mmproj-f16.gguf"),
        "--alias", "gamescaling",
        "--host", "127.0.0.1",
        "--port", "8000",
        "-ngl", "99",
        "-c", "12288",
        "--image-min-tokens", "1024",
        "--reasoning-format", "none",
        "--jinja",
    ]
    preflight([server_exe, Path(cmd[2]), Path(cmd[4])], 8000)
    log_f = log_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, cwd=str(server_exe.parent))
    try:
        if not wait_for_health("http://127.0.0.1:8000/health", proc):
            print(f"ERROR: llama-server not healthy; inspect {log_path}", flush=True)
            return 1
        print("Server healthy! VRAM (used, free, total):", query_vram(), flush=True)

        print("\n=== 3. Running GameScaling-0.8B-S3 (50 steps x 2 maps, pdq) ===", flush=True)
        t0 = time.perf_counter()
        r_gs = subprocess.run(
            [
                str(VENV_PY),
                str(BENCH_PY),
                "--agent", "policy",
                "--served-name", "gamescaling_08b_q4",
                "--model-id", "gamescaling",
                "--base-url", "http://127.0.0.1:8000/v1",
                "--api-flavor", "openai",
                "--output-root", str(OUT_ROOT),
                "--units", *UNITS,
                "--max-steps", str(MAX_STEPS),
                "--history", "5",
                "--reasoning", "1",
                "--reasoning-style", "free",
                "--reasoning-max-tokens", "512",
                "--clock", "pdq",
                "--resize", "854x480",
                "--no-record-video",
                "--verbose",
            ]
        )
        dt = time.perf_counter() - t0
        print(f"GameScaling exit code: {r_gs.returncode} in {dt:.1f}s | Peak/end VRAM: {query_vram()}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_f.close()
        time.sleep(1.0)
        print("Server stopped. VRAM:", query_vram(), flush=True)

    print("\n=== SUMMARY TABLE ===", flush=True)
    all_rows = summarize_results("random_baseline") + summarize_results("gamescaling_08b_q4")
    print(json.dumps(all_rows, indent=2))
    return 1 if r_rand.returncode or r_gs.returncode else 0


if __name__ == "__main__":
    sys.exit(main())
