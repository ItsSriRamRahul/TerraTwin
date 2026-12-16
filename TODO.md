# TerraTwin: TODO

Ordered by priority. Irrigation comes first (see [CONCEPT.md § Roadmap](docs/CONCEPT.md#roadmap)).

## Now: RL v1 irrigation scheduler

The task list for v1 is kept in **[docs/plans/rl-v1-irrigation.md §6](docs/plans/rl-v1-irrigation.md#6-phases)**, so it isn't duplicated here:

0. Repo + skeleton + `fields.py`
1. Twin v1 (rabi maize, FAO-56, NASA POWER weather for Karimnagar)
2. `IrrigationScheduleEnv` (one pump per zone, drip)
3. Baselines + MPC + evaluation harness
4. PPO → **milestone: beat MPC on water productivity at equal yield**

**Next: [RL Phase 2](docs/plans/rl-phase2-realism.md):** realistic information (power/soil/forecasts), a strong MPC, shared borewell + valves, tighter constraints; then GPU runs E0–E5.

5. AquaCrop validation + robustness
6. v2: N fertigation

**Next after Phase 2: [RL Phase 3](docs/plans/rl-phase3-scale-cost.md):** more and more diverse data (soils, districts, crops, power), GRPO vs PPO, cheaper and better-utilised GPU runs.

## Working TODO (as of 2026-12-14)

**Done this round:** torch/numpy parity fixed (aliasing in `load_state_from`, 50/50 tests); device resolver `terratwin/device.py`; MPS smoke training works on torch 2.5.1; Mac benchmark in `docs/results/mac_device_benchmark.md`.

**Decide**
- [ ] Commit the working tree to `phase2-realism` (parity fix, device code, Mac config, plans, benchmark doc)
- [ ] Mac `device: auto` picks MPS, which is slower for the PPO update on the M2. Change the Mac default to CPU, or always pass `--device cpu` for smoke runs
- [ ] Colab A100 over SSH: confirm it's a stable host (not a tunnel that changes each session) and that checkpoint-and-resume exists before long runs

**Phase 2 (realism), still open**
- [ ] A1 done in code; A2 (MPC uses estimated soil state), A3 (persistent forecast errors) not started
- [ ] B1–B4 strong MPC, with the acceptance checks
- [ ] C1–C3 shared pump + priority-queue baseline; D tighter mix
- [ ] Configs `ppo_p2_e{0..5}.yaml`, then GPU runs E0–E5 with 3 seeds each
- [ ] Results doc `docs/results/<date>-phase2.md`

**Phase 3 (scale and cost), see [rl-phase3-scale-cost.md](docs/plans/rl-phase3-scale-cost.md)**
- [~] C0 profiling and `cost.json` per run (baseline first; nothing optimised before this). Done: `train.py --profile`, `cost.json` for every run, nvidia-smi sampler (CUDA), baseline in `docs/results/cost_baseline.md`. Left: `evaluate.py` profiling, GPU baseline rows, `gpu_rate_per_hour` value
- [ ] Profile the PPO update on MPS and CUDA; the gradient step is the bottleneck on the Mac (583 ms vs 371 ms CPU per 16k minibatch)
- [ ] Optional: hybrid Mac training (env on MPS, learner on CPU, ~10k steps/s estimated); build only if Mac training is needed
- [~] Batched torch MPC (plan B3 / C7): **done:** `baselines/mpc_torch.py`, cost parity to 1e-7 (`tests/test_mpc_torch.py`), 8.6× vs NumPy at 256 farms on MPS (`docs/results/mpc_torch_bench.md`). **Open:** F6 speed target (≥10×) on CUDA, season-level result check vs NumPy MPC
- [~] Mixed precision (bf16), early stopping, checkpoint-and-resume. **Done in code:** bf16 autocast (`amp: bf16`), `patience` early stop, stage summary in `cost.json`, `scripts/stage_curves.py` for C5, `scripts/bench_update.py`. **Measured on MPS:** no bf16 gain, `torch.compile` fails on MPS. **Open:** GPU measurements (C1–C3), choosing `patience`, the C5 budget cut (`docs/results/training_efficiency.md`)
- [ ] GRPO implementation (plan §1.4) and the PPO-vs-GRPO comparison (F2)
- [~] Data: **done:** mix audit (`docs/results/mix_audit.md`), cached weather bank and farm pools, frozen test manifest with 1,000 farm-seasons and drought tags (`configs/eval/test_manifest.yaml`, `evaluate.py --manifest`). **Open:** the site `soils` field is unused (fix in D2), new soils and districts, data checks (D7)

**Known limits to keep in mind**
- Mac MPS can't match CUDA throughput; use it for smoke runs only
- Mac memory: at 4,096 envs, use 8 minibatches; 2 ran out of memory on the 8 GB M2
- Torch must stay at 2.5.1 on macOS 14 (2.15 crashes in MPS linear)

## Later: real data + API

- [ ] Ingest: Sentinel-2 NDVI, Sentinel-1 soil moisture, IMD rainfall, NASA POWER ET₀, SoilGrids / Soil Health Card
- [ ] Find a pilot farm (ideally with a GSM pump starter) and log a season of probe + pump data
- [ ] Calibrate twin params on the pilot data
- [ ] Validate policies on AquaCrop
- [ ] Brain API v1 (FastAPI): `GET /state`, `GET /plans`, `PUT /settings`; autonomy L0–L1
- [ ] Safety filter v1 (irrigation rules)
- [ ] Hand the API spec to the app repo; minimal app: field map + today's plan

## Backlog

- [ ] L2 approve flow, plan lifecycle + audit log, MQTT device bridge
- [ ] `SpotTreatmentEnv` + pest spread model + spot policy
- [ ] Canal (warabandi) mode, groundwater coupling
- [ ] Paddy AWD scheduling + MRV for carbon credits
- [ ] What-if simulation endpoint
- [ ] Learning from overrides (preference / offline RL)
- [ ] Watershed multi-agent (MAPPO)

## Open questions to discuss

- [x] First crop and region: **rabi maize, AP/Telangana** (decided 2026-11-04)
- [ ] First district: Karimnagar is assumed; confirm
- [ ] Strictly one pump per zone, or can a pump serve several zones via valves?
- [ ] Verify current farm-power policy (TS 24 h free, AP 9 h daytime) and maize MSP
- [ ] Pump-starter / IoT hardware partner, or build our own controller?
- [ ] Business model: subscription, per-acre, FPO/B2B, or carbon-credit revenue share?
- [ ] App stack and who builds it?
- [ ] Verify the India statistics cited in CONCEPT.md against current sources before pitching
