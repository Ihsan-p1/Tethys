# Tethys: GameScaling-0.8B on a 6 GB laptop GPU

Evicting chat history in chunks cut `llama.cpp` step latency from **2,238.2 ms to 707.8 ms (3.16x faster)** on a single RTX 3050 6 GB laptop GPU ([open PR #10](https://github.com/THUSI-Lab/GameScaling/pull/10) to miHoYo and Tsinghua's [GameScaling](https://github.com/THUSI-Lab/GameScaling)).

![Chunked KV-cache eviction latency ablation on RTX 3050 6 GB](assets/kv_cache_ablation.svg)

In paired ViZDoom runs, `GameScaling-0.8B-S3` (Q4_K_M) scored fewer kills than a scripted `spin_and_fire` bot on both maps tested. A small PPO CNN trained locally beat both on `defend_the_center` and got no kills on `battle1`.

## Chunked KV-cache eviction cuts step latency from 2,238.2 ms to 707.8 ms

With upstream's default sliding window (`history=5, evict=1`), every turn after step 5 drops the oldest turn from the front of the prompt. That shifts the prefix on every request and breaks KV-cache reuse (`f_keep`, the fraction of prompt tokens reused from cache, stays at 0.126, re-prefilling 6,445 tokens per step). Evicting all 5 turns at once (`history=5, evict=5`) keeps `f_keep=1.000` on 4 of every 5 steps and cuts prefill tokens by 5.1x (32,225 to 6,313 per 5 steady steps in local `llama-server` logs, at 1,428 of 6,144 MiB peak VRAM).

Measured on RTX 3050 6 GB (`defend_the_center:0`, 1 run of 25 steps per config, `temperature=0.0`, `0/25` unparsed for all four rows; server flags live in [scripts/bench_kv_and_full_ep.py](scripts/bench_kv_and_full_ep.py)):

| Config | Steady-state mean (steps 6-25) | p50 | p90 |
|---|---:|---:|---:|
| `h5_evict1` (upstream default) | 2,238.2 ms | 2,297.8 ms | 2,378.0 ms |
| `h5_evict4` | 818.2 ms (2.74x) | 669.6 ms | 1,287.9 ms |
| `h5_evict5` (open PR #10) | 707.8 ms (3.16x) | 654.2 ms | 936.2 ms |
| `h3_evict3` | 697.0 ms (3.21x) | 622.9 ms | 927.7 ms |

I kept `h5_evict5` over `h3_evict3` because it preserves upstream's full 5-turn history window for nearly the same latency. Two caveats apply: 707.8 ms is still slower than the 200 ms action chunk, so this works only in time-paused evaluation (`pdq`: pause the game, decide, execute one 6-tic chunk), and full-episode score under `evict=5` vs `evict=1` was not compared. Dropping vLLM-only assistant `<think>` prefill via `--api-flavor openai` raised smoke parse rate from 0/3 to 15/15 and held 1,123/1,123 parsed steps (0 errors) across 6 episodes capped at 350 steps ([results/kv_ablation_summary.json](results/kv_ablation_summary.json)).

## PPO scores 7.67 kills on `defend_the_center` and 0.00 on `battle1`

All four agents ran through upstream `VizDoomEnv` under the same time-paused `pdq` protocol and identical deterministic seeds.

![Paired ViZDoom evaluation comparing PPO, scripted floor, GameScaling-0.8B, and random](assets/paired_eval_4agents.svg)

`defend_the_center` (held-out seeds `20261730`, `20269649`, `20277568`):

| Agent | Parameters | Mean kills (per episode) | Mean steps | Attack steps | Mean latency |
|---|---:|---:|---:|---:|---:|
| `ppo` (8,192 steps, 13m 22s, seeds 42-108) | 1,689,258 | **7.67** (9 / 5 / 9) | 123.0 | 123.0 | 1.2 ms/step |
| `spin_and_fire` (scripted floor) | 0 | 3.33 (2 / 5 / 3) | 81.3 | 81.3 | <0.1 ms/step |
| `gamescaling_08b_q4_h5_e5` (`temp=1.0`) | ~800M (Q4_K_M) | 3.00 (3 / 1 / 5) | 99.7 | 44.7 | 748.6 ms/step |
| `random_discrete` (9 discrete actions) | 0 | 2.33 (3 / 0 / 4) | 111.0 | 60.7 | 0.1 ms/step |

On `battle1` (held-out seeds `20261052`, `20268971`, `20276890`), `spin_and_fire` averaged 4.00 kills (`5/1/6`), `random_discrete` 0.67 (`0/0/2`), `GameScaling-0.8B-S3` 0.33 (`1/0/0`, 758.3 ms/step) and PPO 0.00 (`0/0/0`, 3.6 ms/step). The VLM survived 274.7 steps per episode (reaching the 350-step cap on two of three seeds) but pressed attack on only 1.0 step per episode.

I expected 8,192 PPO steps to work on `battle1` as they did on `defend_the_center`. They did not. With sampled actions, the training 10-episode mean return peaked at 5.8 (update 37, entropy 1.39) and ended at 3.0, after 59 episodes in 990.8 s (16m 31s). The best checkpoint, evaluated with greedy `argmax`, attacked on every step (69.7 of 69.7 per episode) and killed nothing. I have not tested why.

Raw logs: [defend evaluation](results/defend_4agents_paired_eval.json), [battle1 evaluation](results/battle1_4agents_paired_eval.json), [350-step run](results/full_350_paired_eval.json), [defend PPO training](results/ppo_defend_8k_train_log.jsonl), [battle1 PPO training](results/ppo_battle1_8k_train_log.jsonl).

## Limits of this comparison

- `ActorCriticCNN` (1,689,258 parameters, 4 stacked 84x84 grayscale frames, 9 discrete actions) is trained separately per map. On `defend_the_center` it presses attack on every step (123.0/123.0), and its rolling 10-episode return rose from 1.0 to 6.9 over 8,192 steps (~10.3 steps/s, bounded by ViZDoom's CPU renderer). `GameScaling-0.8B-S3` was evaluated without map-specific fine-tuning from raw RGB frames and text prompts.
- `GameScaling-0.8B-S3` ran at Q4_K_M quantization with `temperature=1.0` over 3 seeds per map (individual `defend_the_center` episodes ranged from 1 to 5 kills), not BF16 vLLM over the full upstream suite.
- The VLM script rendered ViZDoom at 1280x720 (resized to 854x480 for the model), while `TethysDoomEnv` and `spin_and_fire` rendered at 640x480 before PPO's 84x84 grayscale downsampling.

## Run the tests and reproduce the numbers

Requirements: Python 3.12+ and a shallow clone of `THUSI-Lab/GameScaling` (or set `$env:GAMESCALING_ROOT` to an existing checkout).

```powershell
# 1. Clone upstream GameScaling (gitignored) and install CUDA PyTorch + package
git clone --depth 1 https://github.com/THUSI-Lab/GameScaling.git upstream
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -e .

# 2. Run the 30 offline unit tests (no GPU or live ViZDoom window needed)
.\.venv\Scripts\python.exe -W error -m unittest discover -s tests -v
```

Train PPO on each map, run the 3-agent local evaluation (add `--gamescaling-runs <dir>` to merge VLM runs), or run the KV-cache ablation (requires `bin/llama-server.exe` and GGUF weights under `models/`):

```powershell
.\.venv\Scripts\python.exe -m tethys.ppo --game defend_the_center --total-timesteps 8192 --output-dir runs/ppo_defend_8k --device cuda
.\.venv\Scripts\python.exe -m tethys.eval_all --games defend_the_center --episodes 3 --ppo-checkpoint runs/ppo_defend_8k/best_model.pt --out-json runs/paired_3agents.json
.\.venv\Scripts\python.exe -m tethys.ppo --game battle1 --total-timesteps 8192 --output-dir runs/ppo_battle1_8k --device cuda
.\.venv\Scripts\python.exe -m tethys.eval_all --games battle1 --episodes 3 --ppo-checkpoint runs/ppo_battle1_8k/best_model.pt --out-json runs/paired_battle1.json
.\.venv\Scripts\python.exe scripts/bench_kv_and_full_ep.py --mode ablation
.\.venv\Scripts\python.exe scripts/generate_charts.py  # regenerates assets/*.svg from committed results/*.json
```

Code lives in `src/tethys/` (`actions.py`, `env_ppo.py`, `ppo.py`, `eval_all.py`), experiment drivers in `scripts/`, and 30 unit tests in `tests/`.
