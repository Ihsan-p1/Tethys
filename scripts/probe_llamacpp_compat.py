"""Diagnose llama-server request compatibility with GameScaling-0.8B-S3."""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import requests
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = Path(os.environ.get("GAMESCALING_ROOT") or ROOT / "upstream").resolve()
sys.path.insert(0, str(UPSTREAM))

from gamescaling import PolicyConfig, encode_image, parse_action  # noqa: E402
from gamescaling.prompt import USER_TURN_TEXT  # noqa: E402


def preflight(files: list[Path], port: int) -> None:
    """Fail before launch on a missing file or a port another process already serves."""
    for p in files:
        if not p.exists():
            raise FileNotFoundError(f"Missing server binary or model file: {p}")
    with socket.socket() as s:
        s.settimeout(1.0)
        if s.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"Port {port} is already in use; stop the server listening on it first")


def wait_for_health(url: str, proc: subprocess.Popen, timeout_s: float = 60.0) -> bool:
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


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    server_exe = ROOT / "bin" / "llama-server.exe"
    model_path = ROOT / "models" / "GameScaling-0.8B-S3.Q4_K_M.gguf"
    mmproj_path = ROOT / "models" / "GameScaling-0.8B-S3.mmproj-f16.gguf"
    log_path = ROOT / "llama_probe.log"

    cmd = [
        str(server_exe),
        "-m", str(model_path),
        "--mmproj", str(mmproj_path),
        "--alias", "gamescaling",
        "--host", "127.0.0.1",
        "--port", "8000",
        "-ngl", "99",
        "-c", "12288",
        "--image-min-tokens", "1024",
        "--reasoning-format", "none",
        "--jinja",
    ]
    preflight([server_exe, model_path, mmproj_path], 8000)
    log_f = log_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, cwd=str(server_exe.parent))
    try:
        if not wait_for_health("http://127.0.0.1:8000/health", proc):
            print(f"Server failed to start; inspect {log_path}")
            return 1

        system = (UPSTREAM / "prompts" / "example_doom_battle1.txt").read_text(encoding="utf-8").rstrip("\n")
        img = Image.open(UPSTREAM / "examples" / "doom_battle1.jpg")
        img_url = encode_image(img, PolicyConfig())

        base_msgs = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": USER_TURN_TEXT},
                    {"type": "image_url", "image_url": {"url": img_url}},
                ],
            },
        ]

        modes = [
            (
                "A_openai_default_think",
                {
                    "model": "gamescaling",
                    "messages": base_msgs,
                    "temperature": 1.0,
                    "max_tokens": 512,
                    "stop": ["<|action_end|>"],
                },
            ),
            (
                "B_openai_enable_thinking_false",
                {
                    "model": "gamescaling",
                    "messages": base_msgs,
                    "temperature": 1.0,
                    "max_tokens": 128,
                    "stop": ["<|action_end|>"],
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            ),
            (
                "C_openai_temp06_no_think",
                {
                    "model": "gamescaling",
                    "messages": base_msgs,
                    "temperature": 0.6,
                    "max_tokens": 128,
                    "stop": ["<|action_end|>"],
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            ),
        ]

        sess = requests.Session()
        for name, body in modes:
            print(f"\n=== {name} ===", flush=True)
            ok = 0
            for i in range(5):
                t0 = time.perf_counter()
                r = sess.post("http://127.0.0.1:8000/v1/chat/completions", json=body, timeout=60)
                ms = (time.perf_counter() - t0) * 1000
                try:
                    data = r.json()
                    choice = data["choices"][0]
                    text = choice["message"].get("content") or ""
                except (ValueError, LookupError, TypeError, AttributeError):
                    data = None
                if r.status_code != 200 or data is None:
                    print(f"  trial {i+1}: HTTP {r.status_code} error: {r.text[:200]!r}", flush=True)
                    continue
                fin = choice.get("finish_reason")
                toks = data.get("usage", {}).get("completion_tokens")
                full = text + ("<|action_end|>" if fin == "stop" and "<|action_start|>" in text and "<|action_end|>" not in text else "")
                act = parse_action(full)
                fires = any("LB" in g for g in act.steps)
                ok += int(act.parsed and not act.truncated)
                print(
                    f"  trial {i+1}: {ms:.0f}ms tok={toks} fin={fin} parsed={act.parsed} fires={fires} mouse={act.mouse} | {text[:120]!r}",
                    flush=True,
                )
            print(f"  => {ok}/5 parsed", flush=True)
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_f.close()


if __name__ == "__main__":
    sys.exit(main())
