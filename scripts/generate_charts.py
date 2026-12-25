"""Generate reproducible SVG benchmark charts from measured JSON results."""

from __future__ import annotations

import json
from collections import defaultdict
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"


def _svg_header(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
        f"  <title>{escape(title)}</title>",
        f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12" '
        f'fill="#ffffff" stroke="#d0d7de"/>',
    ]


def build_kv_ablation_svg() -> str:
    rows = json.loads((RESULTS / "kv_ablation_summary.json").read_text(encoding="utf-8"))
    baseline = next(r["steady_mean_ms"] for r in rows if r["label"] == "h5_evict1")
    all_parsed = all(r["unparsed"] == 0 for r in rows)
    steps_n = rows[0]["steps"]
    headline = baseline / next(r["steady_mean_ms"] for r in rows if r["label"] == "h5_evict5")

    meta = {
        "h5_evict1": ("history=5, evict=1 (upstream default)", "#64748b", "32,225 tok / 5 steps (server log)"),
        "h5_evict4": ("history=5, evict=4", "#2563eb", None),
        "h5_evict5": ("history=5, evict=5 (open PR #10)", "#0d9488", "6,313 tok / 5 steps (5.1x less)"),
        "h3_evict3": ("history=3, evict=3", "#0284c7", "shorter 3-turn history window"),
    }

    w, h = 860, 340
    bar_x = 272
    max_bar_w = 355
    max_val = 2400.0
    parsed_note = f"0/{steps_n} unparsed" if all_parsed else "see summary.json"

    lines = _svg_header(w, h, "KV-cache chunked eviction latency ablation on RTX 3050 6 GB")
    lines += [
        f'  <text x="28" y="38" font-family="{FONT}" font-size="18" font-weight="700" fill="#0f172a">'
        f"Chunked KV-cache eviction cuts steady-state latency by {headline:.2f}x</text>",
        f'  <text x="28" y="60" font-family="{FONT}" font-size="12.5" fill="#475569">'
        f"Steady-state mean (steps &gt; history, 1 run of {steps_n} steps/config) | defend_the_center:0 | "
        f"RTX 3050 6 GB | GameScaling-0.8B-S3 Q4_K_M | {parsed_note}</text>",
    ]

    for tick in (0, 600, 1200, 1800, 2400):
        tx = bar_x + (tick / max_val) * max_bar_w
        lines.append(
            f'  <line x1="{tx:.1f}" y1="82" x2="{tx:.1f}" y2="278" '
            f'stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>'
        )
        lines.append(
            f'  <text x="{tx:.1f}" y="296" text-anchor="middle" font-family="{FONT}" '
            f'font-size="11" fill="#64748b">{tick:,} ms</text>'
        )

    y = 96
    row_h = 46
    for r in rows:
        label_text, color, note = meta[r["label"]]
        if note is None:
            note = f'p50 {r["p50_ms"]:,.1f} ms | p90 {r["p90_ms"]:,.1f} ms'
        val = r["steady_mean_ms"]
        bar_w = (val / max_val) * max_bar_w
        speedup = baseline / val
        speedup_txt = "1.00x" if r["label"] == "h5_evict1" else f"{speedup:.2f}x faster"

        lines += [
            f'  <text x="28" y="{y + 16}" font-family="{FONT}" font-size="13" font-weight="600" '
            f'fill="#1e293b">{escape(label_text)}</text>',
            f'  <text x="28" y="{y + 32}" font-family="{FONT}" font-size="11.5" fill="#64748b">'
            f"{escape(note)}</text>",
            f'  <rect x="{bar_x}" y="{y + 4}" width="{bar_w:.1f}" height="24" rx="5" fill="{color}"/>',
            f'  <text x="{bar_x + bar_w + 10:.1f}" y="{y + 21}" font-family="{FONT}" '
            f'font-size="13" font-weight="700" fill="#0f172a">{val:,.1f} ms '
            f'<tspan font-weight="500" fill="#475569">({speedup_txt})</tspan></text>',
        ]
        y += row_h

    lines.append(
        f'  <text x="28" y="324" font-family="{FONT}" font-size="11.5" fill="#64748b">'
        "Source: results/kv_ablation_summary.json | Peak VRAM (nvidia-smi): 1,428 / 6,144 MiB | llama.cpp CUDA 12.4 (--api-flavor openai)</text>"
    )
    lines.append("</svg>\n")
    return "\n".join(lines)


def _aggregate(records: list[dict], game: str) -> dict[str, dict]:
    by_agent: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        if rec["game"] == game:
            by_agent[rec["agent"]].append(rec)
    out = {}
    for agent, eps in by_agent.items():
        n = len(eps)
        out[agent] = {
            "score": sum(e["score"] for e in eps) / n,
            "scores": [int(round(e["score"])) for e in sorted(eps, key=lambda x: x["episode"])],
            "steps": sum(e["steps"] for e in eps) / n,
            "attack_steps": sum(e["attack_steps"] for e in eps) / n,
            "latency_ms": sum(e["mean_latency_ms"] for e in eps) / n,
        }
    return out


def build_paired_eval_svg() -> str:
    defend_recs = json.loads((RESULTS / "defend_4agents_paired_eval.json").read_text(encoding="utf-8"))
    battle_recs = json.loads((RESULTS / "battle1_4agents_paired_eval.json").read_text(encoding="utf-8"))
    ppo_log = (RESULTS / "ppo_battle1_8k_train_log.jsonl").read_text(encoding="utf-8")
    ppo_peak = max(json.loads(line)["mean_return_10"] or 0.0 for line in ppo_log.splitlines() if line)

    defend = _aggregate(defend_recs, "defend_the_center")
    battle1 = _aggregate(battle_recs, "battle1")
    full_recs = json.loads((RESULTS / "full_350_paired_eval.json").read_text(encoding="utf-8"))
    vlm_total_steps = sum(
        int(r["steps"]) for r in full_recs if r["agent"] == "gamescaling_08b_q4_h5_e5"
    )
    vlm_b1 = battle1["gamescaling_08b_q4_h5_e5"]

    ppo_b1 = battle1["ppo"]

    w, h = 860, 462
    # Shared x-axis scale across both panels (score 0..9 -> 171 px, 19.0 px/point)
    max_score = 9.0
    shared_bar_w = 171.0

    lines = _svg_header(
        w, h, "Paired ViZDoom evaluation comparing PPO, scripted floor, GameScaling-0.8B, and random"
    )
    lines += [
        f'  <text x="28" y="38" font-family="{FONT}" font-size="18" font-weight="700" fill="#0f172a">'
        "Paired ViZDoom evaluation on identical upstream seeds (shared 0-9 score scale)</text>",
        f'  <text x="28" y="60" font-family="{FONT}" font-size="12.5" fill="#475569">'
        "Time-paused pdq protocol (capped at 350 steps, 3 episodes/map) | RTX 3050 6 GB Laptop</text>",
    ]

    # Left panel: defend_the_center
    lx_panel, lw_panel = 24, 400
    l_bar_x = 188
    lines += [
        f'  <rect x="{lx_panel}" y="78" width="{lw_panel}" height="292" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>',
        f'  <text x="40" y="104" font-family="{FONT}" font-size="14" font-weight="700" fill="#0f172a">'
        "defend_the_center (4 agents)</text>",
        f'  <text x="40" y="122" font-family="{FONT}" font-size="11.5" fill="#64748b">'
        "Seeds: 20261730, 20269649, 20277568 (score = kills - 1 on death)</text>",
    ]
    for tick in (0, 3, 6, 9):
        tx = l_bar_x + (tick / max_score) * shared_bar_w
        lines.append(
            f'  <line x1="{tx:.1f}" y1="136" x2="{tx:.1f}" y2="338" '
            f'stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>'
        )
        lines.append(
            f'  <text x="{tx:.1f}" y="355" text-anchor="middle" font-family="{FONT}" '
            f'font-size="10.5" fill="#64748b">{tick}</text>'
        )

    defend_order = [
        ("ppo", "PPO CNN (1.69M)", "#0d9488"),
        ("spin_and_fire", "spin_and_fire", "#d97706"),
        ("gamescaling_08b_q4_h5_e5", "GameScaling-0.8B Q4", "#2563eb"),
        ("random_discrete", "random_discrete", "#64748b"),
    ]
    y = 144
    for key, label, color in defend_order:
        d = defend[key]
        bw = (d["score"] / max_score) * shared_bar_w
        lat_str = f'{d["latency_ms"]:.1f} ms/step' if d["latency_ms"] >= 0.05 else "<0.1 ms/step"
        seeds_str = "/".join(str(s) for s in d["scores"])
        lines += [
            f'  <text x="40" y="{y + 15}" font-family="{FONT}" font-size="12.5" font-weight="600" '
            f'fill="#1e293b">{escape(label)}</text>',
            f'  <text x="40" y="{y + 30}" font-family="{FONT}" font-size="11" fill="#64748b">'
            f"{escape(lat_str)} | eps: {seeds_str}</text>",
            f'  <rect x="{l_bar_x}" y="{y + 4}" width="{bw:.1f}" height="22" rx="4" fill="{color}"/>',
            f'  <text x="{l_bar_x + bw + 8:.1f}" y="{y + 19}" font-family="{FONT}" font-size="13" '
            f'font-weight="700" fill="#0f172a">{d["score"]:.2f}</text>',
        ]
        y += 49

    # Right panel: battle1 (same 0..9 scale as left panel)
    rx_panel, rw_panel = 436, 400
    r_bar_x = 600
    lines += [
        f'  <rect x="{rx_panel}" y="78" width="{rw_panel}" height="292" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>',
        f'  <text x="452" y="104" font-family="{FONT}" font-size="14" font-weight="700" fill="#0f172a">'
        "battle1 (4 agents)</text>",
        f'  <text x="452" y="122" font-family="{FONT}" font-size="11.5" fill="#64748b">'
        "Seeds: 20261052, 20268971, 20276890 (score = killcount)</text>",
    ]
    for tick in (0, 3, 6, 9):
        tx = r_bar_x + (tick / max_score) * shared_bar_w
        lines.append(
            f'  <line x1="{tx:.1f}" y1="136" x2="{tx:.1f}" y2="338" '
            f'stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>'
        )
        lines.append(
            f'  <text x="{tx:.1f}" y="355" text-anchor="middle" font-family="{FONT}" '
            f'font-size="10.5" fill="#64748b">{tick}</text>'
        )

    battle_order = [
        ("spin_and_fire", "spin_and_fire", "#d97706"),
        ("random_discrete", "random_discrete", "#64748b"),
        ("gamescaling_08b_q4_h5_e5", "GameScaling-0.8B Q4", "#2563eb"),
        ("ppo", "PPO CNN (1.69M)", "#0d9488"),
    ]
    y = 144
    for key, label, color in battle_order:
        d = battle1[key]
        bw = (d["score"] / max_score) * shared_bar_w
        seeds_str = "/".join(str(s) for s in d["scores"])
        lines += [
            f'  <text x="452" y="{y + 15}" font-family="{FONT}" font-size="12.5" font-weight="600" '
            f'fill="#1e293b">{escape(label)}</text>',
            f'  <text x="452" y="{y + 30}" font-family="{FONT}" font-size="11" fill="#64748b">'
            f'eps: {seeds_str} | {d["steps"]:.1f} steps</text>',
            f'  <rect x="{r_bar_x}" y="{y + 4}" width="{bw:.1f}" height="22" rx="4" fill="{color}"/>',
            f'  <text x="{r_bar_x + bw + 8:.1f}" y="{y + 19}" font-family="{FONT}" font-size="13" '
            f'font-weight="700" fill="#0f172a">{d["score"]:.2f}</text>',
        ]
        y += 49

    lines += [
        '  <rect x="24" y="380" width="812" height="46" rx="6" fill="#eff6ff" stroke="#bfdbfe"/>',
        f'  <text x="40" y="399" font-family="{FONT}" font-size="11.5" fill="#1e40af">'
        f'battle1, GameScaling-0.8B: survived {vlm_b1["steps"]:.1f} steps/ep, attacked '
        f'{vlm_b1["attack_steps"]:.1f} step/ep ({vlm_b1["score"]:.2f} kills).</text>',
        f'  <text x="40" y="416" font-family="{FONT}" font-size="11.5" fill="#1e40af">'
        "Greedy PPO argmax collapsed to 1 action on both maps: "
        f'turn_left_fire on defend ({defend["ppo"]["score"]:.2f}), '
        f'strafe_left_fire on battle1 ({ppo_b1["score"]:.2f}; {ppo_peak:.1f} sampled peak).</text>',
        f'  <text x="28" y="446" font-family="{FONT}" font-size="11.5" fill="#64748b">'
        f"Source: results/defend_4agents_paired_eval.json &amp; results/battle1_4agents_paired_eval.json | {vlm_total_steps:,} VLM steps (full_350 file)</text>",
        "</svg>\n",
    ]
    return "\n".join(lines)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    (ASSETS / "kv_cache_ablation.svg").write_text(build_kv_ablation_svg(), encoding="utf-8")
    (ASSETS / "paired_eval_4agents.svg").write_text(build_paired_eval_svg(), encoding="utf-8")
    print("Generated assets/kv_cache_ablation.svg and assets/paired_eval_4agents.svg")


if __name__ == "__main__":
    main()
