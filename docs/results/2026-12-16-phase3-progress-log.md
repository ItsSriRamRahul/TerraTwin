# Phase 3 progress log (2026-12-16)

Branch `phase2-realism`. Phase 3 plan: `docs/plans/rl-phase3-scale-cost.md`. Tests: 68 pass (`pytest -q`).

## Status by plan step

| Step | Items | Status |
|---|---|---|
| 1. Profiling | C0 | Done for training: `train.py --profile`, `cost.json` per run, nvidia-smi sampler (CUDA). Left: `evaluate.py` profiling; GPU baseline rows. |
| 2. Data | D1 mix audit, D6 cache and manifest | Done. `docs/results/mix_audit.md`, `configs/eval/test_manifest.yaml` (1,000 farm-seasons, drought tags). Weather bank and farm pool cached. |
| 3. Torch MPC | C7 | Done in code; cost matches numpy to ~1e-7. Speed: 8.6× vs numpy at 256 farms on MPS; target 10× not measured on CUDA. |
| 4. Efficiency | C1–C5 | Code done: bf16 autocast, `patience` early stop, `compile` flag, `stage_curves.py`. MPS: no bf16 gain; `torch.compile` fails on MPS. CUDA measurements pending. |
| 5. Cost check | F1 | Not run (needs GPU). |
| 6. GRPO | §1.4 | Implemented (`agents/grpo.py`, `configs/train/grpo_v1.yaml`), tested. Smoke run on MPS ran end to end. F2 comparison not run (needs GPU). |
| 7. Data expansion | D2, D3, D5, D7 | Not done. |
| 8. Economy | C8–C12 | Partly: warm start existed; sweep driver not built. |
| 9. Infrastructure | C14–C17 | C15 PPO resume implemented; a mid-run kill-and-resume test was started but not completed. C14 not done. |
| 10. Second crop | D4/F5 | Not started (plan says decide after Phase 2 results). |
| 11. Write-up | F7 | This log. No experiment results yet. |

## Measurements (Mac, MPS)

- PPO update, 32,768-sample batch, 4 epochs: about 4.5–5.0 s per update for minibatch counts 2, 4 and 8. bf16 gives no gain.
- Torch MPC replan: 0.18 s at 256 farms (NumPy 1.55 s).
- Profiled smoke run (2.9M steps): update 65% of wall-clock.

## Decisions and open items

- Defaults unchanged: `amp: off`, `compile: off`, `patience: 0`. Set after GPU measurements.
- RTX 3050 Ti (4 GB) config: `configs/train/ppo_3050ti.yaml` (2,048 envs, 8 minibatches). Not yet run on that hardware.
- GRPO smoke run: KL to the reference rose to about 0.5–0.7 with `kl_coef: 0.02`. The coefficient needs a sweep on GPU.
- Phase 2 is a prerequisite in the plan (workstreams B, C, D still open). GPU experiments F2–F5 should wait for it or be labelled as Phase-2-independent.

## Not verified

- Anything on CUDA. No GPU on this machine.
- Season-level equivalence of torch and numpy MPC (plans differ by random draws).
- Resume after a real interruption mid-run (the tested resume path ran from a finished run).
