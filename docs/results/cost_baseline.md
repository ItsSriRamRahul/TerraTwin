# Cost baseline (Phase 3, C0)

Measured with `scripts/train.py --profile` (phase timers, accelerator synchronised around each phase, `cost.json` written to the run directory). Source fields are in `runs/<name>/cost.json`.

## Runs

| Run | Device | Steps | Wall-clock | Device-hours | Update | Env step | Policy act | Eval | GPU util | Commit |
|---|---|---|---|---|---|---|---|---|---|---|
| `c0_smoke` (`ppo_v1_mps.yaml`, `--scale 0.01`) | Apple M2, MPS | 2.88 M | 795 s | 0.221 | 518 s (65 %) | 236 s (30 %) | 26 s (3 %) | 3 s | n/a (no MPS sampler) | 3f856bb (uncommitted tree) |
| v1 GPU run (`ppo_v1_gpu.yaml`, 260 M steps) | RTX 5070 Ti | 260 M | to measure | to measure | | | | | to measure | |
| Phase 2 best (F0) | RTX 5070 Ti | | to measure | | | | | | | |

## Reading the smoke run

- The M2 is faster at env stepping than the update: 2.88 M env-steps in 236 s (about 12k steps/s including policy forward, so the env itself is far faster than that when measured alone; the per-step `synchronize` calls inflate these numbers).
- The gradient update takes about two thirds of wall-clock. This is the bottleneck on MPS, as already seen in the Mac benchmark.
- Shares are from profiled runs, which add a sync per phase. Unprofiled runs are slightly faster; use profiled runs only for attribution, not for headline speed.

## Open

- Fill the GPU rows on the RTX 5070 Ti. Set `gpu_rate_per_hour` in the config (or `--gpu-rate`) before reporting any cost in rupees; it is 0 until then, so `est_cost` reads 0.
- MPC cost is not measured yet; it needs `evaluate.py` profiling (Phase 3 §3.3).
