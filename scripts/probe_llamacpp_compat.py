"""Diagnose llama-server request compatibility with GameScaling-0.8B-S3."""

from __future__ import annotations

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import requests
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "upstream"))

from gamescaling import PolicyConfig, encode_image, parse_action  # noqa: E402
from gamescaling.prompt import USER_TURN_TEXT  # noqa: E402


def wait_for_health(url: str, timeout_s: float = 60.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def main() -> int:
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
        "-c", "8192",
        "--image-min-tokens", "1024",
        "--reasoning-format", "none",
        "--jinja",
    ]
    log_f = log_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, cwd=str(server_exe.parent))
    try:
        if not wait_for_health("http://127.0.0.1:8000/health"):
            print("Server failed to start")
            return 1

        system = (ROOT / "upstream" / "prompts" / "example_doom_battle1.txt").read_text(encoding="utf-8").rstrip("\n")
        img = Image.open(ROOT / "upstream" / "examples" / "doom_battle1.jpg")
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
                data = r.json()
                choice = data["choices"][0]
                text = choice["message"].get("content") or ""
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
