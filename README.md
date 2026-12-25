# Tethys: GameScaling-0.8B on a 6 GB laptop GPU

Upstream [GameScaling](https://github.com/THUSI-Lab/GameScaling)'s `DoomPolicyAgent` already implemented `history_evict_chunk`, but its ViZDoom benchmark runner did not expose it. Measured on `llama.cpp` with an RTX 3050 6 GB laptop GPU, evicting history in chunks cut step latency from **2,238.2 ms to 707.8 ms (3.16x faster)**. I exposed the flag in [open PR #10](https://github.com/THUSI-Lab/GameScaling/pull/10).

The speedup did not make the model play well: over 3 seeds per map, `GameScaling-0.8B-S3` (Q4_K_M) lost to a scripted bot on both maps and showed no clear edge over random actions.

![Chunked KV-cache eviction latency ablation on RTX 3050 6 GB](assets/kv_cache_ablation.svg)

## Chunked KV-cache eviction cuts step latency from 2,238.2 ms to 707.8 ms

With upstream's default sliding window (`history=5, evict=1`), every turn after step 5 drops the oldest turn from the front of the prompt. That shifts the prefix on every request and breaks KV-cache reuse. Evicting 5 turns whenever history exceeds 5 (`history=5, evict=5`, cycling 1-5 turns) keeps the cache on 4 of every 5 steps.

Measured on `defend_the_center:0`, 1 run of 25 steps per config, `temperature=0.0` ([raw table](results/kv_ablation_summary.json), server flags in [the benchmark script](scripts/bench_kv_and_full_ep.py)):

| Config | Steady-state mean (steps > history) | p50 | p90 |
|---|---:|---:|---:|
| `h5_evict1` (upstream default) | 2,238.2 ms | 2,297.8 ms | 2,378.0 ms |
| `h5_evict4` | 818.2 ms (2.74x) | 669.6 ms | 1,287.9 ms |
| `h5_evict5` (open PR #10) | 707.8 ms (3.16x) | 654.2 ms | 936.2 ms |
| `h3_evict3` | 697.0 ms (3.21x) | 622.9 ms | 927.7 ms |

I kept `h5_evict5` over `h3_evict3` because it keeps upstream's 5-turn history cap (cycling 1-5 turns vs 1-3) for nearly the same latency. 707.8 ms is still far slower than the 6-tic action chunk, which lasts 171.4 ms (6 / 35 s, loosely called 200 ms upstream). This works only in time-paused evaluation (`pdq`: pause, decide, execute one chunk). I did not compare full-episode score between `evict=5` and `evict=1`.

These further figures come from local `llama-server`, `nvidia-smi` and upstream `result.json` logs that are not committed to `results/`:

- `f_keep`, the fraction of cached KV tokens kept across steps, was 0.126 under `evict=1` (6,445 tokens re-prefilled per step) and 1.000 on 4 of 5 steps under `evict=5` (new-prompt prefix match `f_sim_best` = 0.747-0.858).
- Prefill tokens per 5 steady steps fell from 32,225 to 6,313 (5.1x), with 1,428 of 6,144 MiB peak VRAM.
- Dropping the vLLM-only assistant `<think>` prefill with `--api-flavor openai` raised the smoke parse rate from 0/3 to 15/15.
- Across 6 episodes capped at 350 steps, all 1,123 steps parsed, with 0 errors.

## The scripted bot outscores the 0.8B model on both maps

All four agents ran through upstream `VizDoomEnv` under the same `pdq` protocol and seeds. The two maps score differently. `defend_the_center` uses upstream's `total_reward`, which is kills minus 1 when the player dies, so the VLM's 3.00 score is 4.00 measured kills. `battle1` uses `killcount`.

![Paired ViZDoom evaluation comparing PPO, scripted floor, GameScaling-0.8B, and random](assets/paired_eval_4agents.svg)

`defend_the_center` (seeds `20261730`, `20269649`, `20277568`):

| Agent | Parameters | Mean score (per episode) | Mean steps | Attack steps | Mean latency |
|---|---:|---:|---:|---:|---:|
| `ppo` (8,192 steps, 13m 22s) | 1,689,258 | **7.67** (9 / 5 / 9) | 123.0 | 123.0 | 1.2 ms/step |
| `spin_and_fire` (scripted) | 0 | 3.33 (2 / 5 / 3) | 81.3 | 81.3 | <0.1 ms/step |
| `gamescaling_08b_q4_h5_e5` (`temp=1.0`) | ~800M (Q4_K_M) | 3.00 (3 / 1 / 5) | 99.7 | 44.7 | 748.6 ms/step |
| `random_discrete` (9 actions) | 0 | 2.33 (3 / 0 / 4) | 111.0 | 60.7 | 0.1 ms/step |

On `battle1` (seeds `20261052`, `20268971`, `20276890`), `spin_and_fire` averaged 4.00 kills (`5/1/6`), `random_discrete` 0.67 (`0/0/2`), the VLM 0.33 (`1/0/0`, 758.3 ms/step) and PPO 0.00 (`0/0/0`, 3.6 ms/step). The VLM survived 274.7 steps per episode, reaching the 350-step cap on two seeds, but attacked on only 1.0 step per episode.

## Greedy PPO collapsed to a single action on both maps

A local probe of both best checkpoints, on 64 random frames and 6 synthetic patterns, found that greedy `argmax` picked the same action every time (the probe output is not committed):

- `defend_the_center`: always `turn_left_fire` (`mouse=-120`). The 7.67 score (8.67 kills) is a constant spin that beat the scripted `spin_and_fire` (`mouse=+180`, 3.33 score) by turning more slowly. It is still below the 9.7 kills that upstream's `games.py` notes for a spin-and-fire script, so it is not evidence of learned aiming.
- `battle1`: always `strafe_left_fire`, with no turning, which scored 0.00.

With sampled actions, `battle1` training peaked at a 10-episode mean return of 5.8 (update 37, entropy 1.39) and ended at 3.0, after 59 episodes in 990.8 s. I have not tested why the policy collapsed.

Raw logs: [defend evaluation](results/defend_4agents_paired_eval.json), [battle1 evaluation](results/battle1_4agents_paired_eval.json), [350-step run](results/full_350_paired_eval.json), [defend PPO training](results/ppo_defend_8k_train_log.jsonl), [battle1 PPO training](results/ppo_battle1_8k_train_log.jsonl).

## The VLM run is not a reproduction of upstream's benchmark

- The `854x480` input with a 5-frame history matches upstream's `a5-480p` ViZDoom protocol (`evaluation/README.md`). This run differs by using Q4_K_M instead of BF16 on vLLM, `--api-flavor openai` (which drops the free-form `<think>` prefill) and 3 seeds instead of 10. I ran no vLLM BF16 comparison.
- PPO is a 1,689,258-parameter CNN (4 stacked 84x84 grayscale frames) trained separately per map. The VLM had no map-specific fine-tuning.
- The VLM script rendered ViZDoom at 1280x720, while the three agents in `eval_all.py` ran at 640x480.

## Run the tests and reproduce the numbers

Requirements: Python 3.12+ and a `THUSI-Lab/GameScaling` checkout at commit `32d1355` (set `$env:GAMESCALING_ROOT` to use one outside `upstream/`).

```powershell
git clone https://github.com/THUSI-Lab/GameScaling.git upstream
git -C upstream checkout 32d1355
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -W error -m unittest discover -s tests -v   # offline, no GPU
```

The VLM and KV-cache runs also need `llama.cpp` `b13656` (Windows CUDA 12.4) in `bin/`, plus the `Q4_K_M` GGUF and `mmproj-f16` from `mradermacher/GameScaling-0.8B-S3-GGUF` in `models/`.

```powershell
# PPO training and paired evaluation (repeat with battle1)
.\.venv\Scripts\python.exe -m tethys.ppo --game defend_the_center --total-timesteps 8192 --output-dir runs/ppo_defend_8k --device cuda
.\.venv\Scripts\python.exe -m tethys.eval_all --games defend_the_center --episodes 3 --ppo-checkpoint runs/ppo_defend_8k/best_model.pt --out-json runs/paired_3agents.json

# KV-cache ablation, then full VLM episodes
.\.venv\Scripts\python.exe scripts/bench_kv_and_full_ep.py --mode ablation
.\.venv\Scripts\python.exe scripts/bench_kv_and_full_ep.py --mode full --units defend_the_center:0 defend_the_center:1 defend_the_center:2 battle1:0 battle1:1 battle1:2

# To merge the VLM runs into the paired evaluation, add to eval_all:
#   --gamescaling-runs runs/full_350 --gamescaling-label gamescaling_08b_q4_h5_e5

.\.venv\Scripts\python.exe scripts/generate_charts.py   # renders assets/*.svg from committed results/*.json
```

Code is in `src/tethys/`, experiment drivers in `scripts/` and unit tests in `tests/`.

## License and citation

MIT, see [LICENSE](LICENSE). Built on [THUSI-Lab/GameScaling](https://github.com/THUSI-Lab/GameScaling) ([arXiv:2610.28698](https://arxiv.org/abs/2610.28698)).
