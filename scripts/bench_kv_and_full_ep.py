"""Benchmark KV-cache eviction modes and run full 350-step ViZDoom episodes on llama-server."""

from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = Path(os.environ.get("GAMESCALING_ROOT") or ROOT / "upstream").resolve()
UPSTREAM_VZD = UPSTREAM / "evaluation" / "bench_eval" / "vizdoom"
if str(UPSTREAM_VZD) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_VZD))

from vizdoom_arena.action import parse_chunk  # noqa: E402
from vizdoom_arena.agent import DoomPolicyAgent  # noqa: E402
from vizdoom_arena.env import VizDoomEnv  # noqa: E402
from vizdoom_arena.games import get_game  # noqa: E402
from vizdoom_arena.prompts import build_system_prompt  # noqa: E402
from vizdoom_arena.runner import episode_seed  # noqa: E402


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


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[idx]


def run_policy_episode(
    *,
    game: str,
    episode_index: int,
    served_name: str,
    output_root: Path,
    base_url: str,
    model_id: str,
    history_len: int,
    history_evict_chunk: int,
    max_steps: int,
    temperature: float,
    reasoning_max_tokens: int = 512,
    resize: tuple[int, int] = (854, 480),
) -> dict[str, Any]:
    spec = get_game(game)
    seed = episode_seed(game, episode_index)
    system_prompt = build_system_prompt(spec, "oga", reasoning=True, no_think=False)

    run_dir = output_root / game / f"{time.strftime('%Y%m%d_%H%M%S')}__{served_name}__ep{episode_index}"
    run_dir.mkdir(parents=True, exist_ok=True)

    agent = DoomPolicyAgent(
        model=model_id,
        system_prompt=system_prompt,
        base_url=base_url,
        api_flavor="openai",
        history_len=history_len,
        history_evict_chunk=history_evict_chunk,
        temperature=temperature,
        reasoning=True,
        reasoning_style="free",
        reasoning_max_tokens=reasoning_max_tokens,
        resize_to=resize,
    )
    if not agent.health_check():
        raise RuntimeError(f"model server unavailable at {base_url}")
    warmup_ms = agent.warmup()

    env = VizDoomEnv(
        spec,
        resolution=(1280, 720),
        render_hud=True,
        render_crosshair=True,
        clock_mode="pdq",
    )

    latencies: list[float] = []
    n_attack = 0
    termination = "max_steps"
    t0 = time.perf_counter()

    steps_path = run_dir / "steps.jsonl"
    try:
        obs = env.reset(seed=seed)
        with steps_path.open("w", encoding="utf-8") as trace:
            for step in range(max_steps):
                if env.done:
                    termination = "episode_finished"
                    break
                text = agent.act(obs)
                chunk = parse_chunk(text)
                tel = env.step(chunk)
                obs = env.observe()

                ms = float(agent.last_predict_ms or 0.0)
                latencies.append(ms)
                if tel["attack_tics"] > 0:
                    n_attack += 1

                trace.write(
                    json.dumps(
                        {
                            "step": step,
                            "ms": round(ms, 1),
                            "parsed": chunk.parsed,
                            "attack_tics": tel["attack_tics"],
                            "reward": tel["reward"],
                            "score": env.episode_score(),
                            "completion_tokens": agent.last_completion_tokens,
                            "done": tel["done"],
                        }
                    )
                    + "\n"
                )
                if (step + 1) % 25 == 0 or tel["done"]:
                    print(
                        f"  [{served_name} {game}:{episode_index}] step={step + 1}/{max_steps} "
                        f"score={env.episode_score():.1f} last_ms={ms:.0f} "
                        f"mean_ms={statistics.mean(latencies):.0f} unparsed={agent.n_unparsed}",
                        flush=True,
                    )
                if tel["done"]:
                    termination = "episode_finished"
                    break
        score = float(env.episode_score())
        kills = float(env.game_variables().get("KILLCOUNT", 0.0) or 0.0)
        tics_elapsed = int(env.tics_elapsed)
    finally:
        env.close()
        agent.close()

    wall_s = time.perf_counter() - t0
    steady = latencies[history_len:] if len(latencies) > history_len else latencies
    result = {
        "game": game,
        "episode": episode_index,
        "episode_index": episode_index,
        "seed": seed,
        "agent": {
            "model": served_name,
            "model_id": model_id,
            "history_len": history_len,
            "history_evict_chunk": history_evict_chunk,
            "temperature": temperature,
            "resize": list(resize),
        },
        "timing": {
            "wall_s": round(wall_s, 1),
        },
        "metrics": {
            "steps": len(latencies),
            "game": {
                "score": score,
                "kills": kills,
                "steps": len(latencies),
                "tics_elapsed": tics_elapsed,
                "termination": termination,
            },
            "action": {
                "attack_steps": n_attack,
            },
            "latency": {
                "warmup_ms": round(warmup_ms, 1),
                "mean_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
                "p50_ms": round(percentile(latencies, 0.50), 1),
                "p90_ms": round(percentile(latencies, 0.90), 1),
                "steady_mean_ms": round(statistics.mean(steady), 1) if steady else 0.0,
                "wall_s": round(wall_s, 1),
            },
            "validity": {
                "n_unparsed": agent.n_unparsed,
                "n_errors": agent.n_errors,
            },
        },
        "score": score,
        "kills": kills,
        "steps": len(latencies),
        "n_unparsed": agent.n_unparsed,
        "n_errors": agent.n_errors,
        "avg_predict_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def start_llama_server(log_path: Path, port: int = 8000) -> tuple[subprocess.Popen, Any]:
    server_exe = ROOT / "bin" / "llama-server.exe"
    cmd = [
        str(server_exe),
        "-m", str(ROOT / "models" / "GameScaling-0.8B-S3.Q4_K_M.gguf"),
        "--mmproj", str(ROOT / "models" / "GameScaling-0.8B-S3.mmproj-f16.gguf"),
        "--alias", "gamescaling",
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "99",
        "-c", "12288",
        "--image-min-tokens", "1024",
        "--reasoning-format", "none",
        "--jinja",
    ]
    preflight([server_exe, Path(cmd[2]), Path(cmd[4])], port)
    log_f = log_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, cwd=str(server_exe.parent))
    if not wait_for_health(f"http://127.0.0.1:{port}/health", proc):
        proc.terminate()
        log_f.close()
        raise RuntimeError(f"llama-server failed health check; inspect {log_path}")
    return proc, log_f


def stop_llama_server(proc: subprocess.Popen, log_f: Any) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    log_f.close()
    time.sleep(1.0)


def parse_unit(value: str) -> tuple[str, int]:
    game, sep, ep = value.partition(":")
    if not (game and sep and ep.isdecimal()):
        raise argparse.ArgumentTypeError(f"expected map:ep with an integer ep, got {value!r}")
    return game, int(ep)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ablation", "full"], required=True)
    ap.add_argument("--ablation-steps", type=int, default=25)
    ap.add_argument("--full-maps", nargs="+", default=["defend_the_center", "battle1"])
    ap.add_argument("--units", nargs="+", type=parse_unit, default=None, help="Explicit map:ep list, e.g. battle1:0 defend_the_center:1")
    ap.add_argument("--full-steps", type=int, default=350)
    ap.add_argument("--history-len", type=int, default=5)
    ap.add_argument("--evict-chunk", type=int, default=5)
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    print("Idle VRAM (used, free, total):", query_vram(), flush=True)
    log_path = ROOT / (f"llama_{args.mode}.log")
    proc, log_f = start_llama_server(log_path, port=args.port)
    base_url = f"http://127.0.0.1:{args.port}/v1"

    try:
        print("Server healthy! Loaded VRAM:", query_vram(), flush=True)
        if args.mode == "ablation":
            out_root = ROOT / "runs" / "kv_ablation"
            configs = [
                ("h5_evict1", 5, 1),
                ("h5_evict4", 5, 4),
                ("h5_evict5", 5, 5),
                ("h3_evict3", 3, 3),
            ]
            summary = []
            for label, h_len, evict in configs:
                print(f"\n=== Ablation: {label} (history={h_len}, evict={evict}, {args.ablation_steps} steps) ===", flush=True)
                res = run_policy_episode(
                    game="defend_the_center",
                    episode_index=0,
                    served_name=label,
                    output_root=out_root,
                    base_url=base_url,
                    model_id="gamescaling",
                    history_len=h_len,
                    history_evict_chunk=evict,
                    max_steps=args.ablation_steps,
                    temperature=0.0,
                )
                summary.append(
                    {
                        "label": label,
                        "history_len": h_len,
                        "evict_chunk": evict,
                        "score": res["score"],
                        "steps": res["steps"],
                        "unparsed": res["n_unparsed"],
                        "mean_ms": res["metrics"]["latency"]["mean_ms"],
                        "p50_ms": res["metrics"]["latency"]["p50_ms"],
                        "p90_ms": res["metrics"]["latency"]["p90_ms"],
                        "steady_mean_ms": res["metrics"]["latency"]["steady_mean_ms"],
                        "wall_s": res["metrics"]["latency"]["wall_s"],
                    }
                )
            out_root.mkdir(parents=True, exist_ok=True)
            (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print("\n=== KV-CACHE ABLATION SUMMARY ===", flush=True)
            print(json.dumps(summary, indent=2), flush=True)
            print("Peak/end VRAM:", query_vram(), flush=True)
        else:
            out_root = ROOT / "runs" / "full_350"
            tag = f"gamescaling_08b_q4_h{args.history_len}_e{args.evict_chunk}"
            if args.units:
                unit_pairs = args.units
            else:
                unit_pairs = [(g, 0) for g in args.full_maps]
            results = []
            for g, ep in unit_pairs:
                print(
                    f"\n=== Full episode: {g}:{ep} ({args.full_steps} steps, history={args.history_len}, evict={args.evict_chunk}) ===",
                    flush=True,
                )
                res = run_policy_episode(
                    game=g,
                    episode_index=ep,
                    served_name=tag,
                    output_root=out_root,
                    base_url=base_url,
                    model_id="gamescaling",
                    history_len=args.history_len,
                    history_evict_chunk=args.evict_chunk,
                    max_steps=args.full_steps,
                    temperature=1.0,
                )
                results.append(
                    {
                        "game": g,
                        "episode": ep,
                        "seed": res["seed"],
                        "score": res["score"],
                        "kills": res["kills"],
                        "steps": res["steps"],
                        "termination": res["metrics"]["game"]["termination"],
                        "attack_steps": res["metrics"]["action"]["attack_steps"],
                        "unparsed": res["n_unparsed"],
                        "errors": res["n_errors"],
                        "mean_ms": res["metrics"]["latency"]["mean_ms"],
                        "p50_ms": res["metrics"]["latency"]["p50_ms"],
                        "p90_ms": res["metrics"]["latency"]["p90_ms"],
                        "wall_s": res["metrics"]["latency"]["wall_s"],
                    }
                )
            print("\n=== FULL 350-STEP SUMMARY ===", flush=True)
            print(json.dumps(results, indent=2), flush=True)
            print("Peak/end VRAM:", query_vram(), flush=True)
    finally:
        stop_llama_server(proc, log_f)
        print("Server stopped. VRAM:", query_vram(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
