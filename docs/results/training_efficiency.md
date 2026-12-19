# Training efficiency (Phase 3, step 4: C1–C5)

Measured on the Mac (Apple M2, MPS, torch 2.5.1). **None of these settings is a decision yet:** the GPU box (RTX 5070 Ti) is where they count, and the defaults stay as they were until those runs exist.

## Update cost (C1, C2, C3): `scripts/bench_update.py`

Only the PPO update is timed (epochs × minibatch forward/backward), batch 32,768 samples, 4 epochs, random observations of the real shapes.

| minibatches | fp32 s/update | bf16 s/update | compile |
|---:|---:|---:|---|
| 2 | 4.94 | 4.96 | (not run in this grid) |
| 4 | 5.00 | 5.01 | |
| 8 | 4.56 (4.50 in a second run) | 4.59 | |

- **C1 bf16 autocast:** no speed-up on MPS (within run-to-run noise). The autocast warning on MPS says only bf16 is supported, so it is on. The network is too small for bf16 to matter on this GPU. Needs a CUDA test. Off by default.
- **C2 `torch.compile`:** fails on MPS with an inductor `LoweringException` (torch 2.5.1). Not usable on the Mac. Off by default; measure on CUDA before any use.
- **C3 minibatch count:** flat from 2 to 8 minibatches on MPS. Per-sample work dominates and the GPU is not saturated at these sizes. The real tuning (`num_envs × num_steps` for utilisation) needs the GPU and `nvidia-smi` utilisation from `--profile`.

## Early stopping (C4)

Implemented in `terratwin/agents/ppo.py` as `patience` (number of validation evals without a new stage best before the stage stops; 0 = off, the default). A stage that stops early still saves `stage_<name>.pt`, and the stage summary goes into `cost.json` under `stages`.

Checked with a tiny run (256 envs, two 300k-step stages, eval every 2 updates, patience 2): both stages stopped after two evals without gain, and the summary records the steps each one ran. This tests the mechanism only. Choosing a real patience needs curves from the GPU run: a patience of 4 evals at 25-update spacing is about 13 M steps with no gain.

## Curriculum budget (C5)

`scripts/stage_curves.py <run>` reads the validation curve from a finished run and reports, per stage, the first step at which validation was within 1 % of that stage's best. A stage whose plateau comes early in its budget can be cut. Run this on the first GPU run before changing the 20 M / 120 M / 120 M split. No GPU curves exist locally yet, so the split is unchanged.

## What is left for the GPU box

1. `bench_update.py --device cuda`: C1, C2, C3 on real hardware.
2. A `train.py --profile` run: utilisation per stage (`gpu_util.csv`, `cost.json`).
3. `stage_curves.py` on that run: C5 decision; then choose `patience`.
