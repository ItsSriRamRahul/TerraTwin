# Plan: RL Phase 3: bigger and more diverse data, lower cost, better GPU use

**Status:** proposed · **Written:** 2026-12-14 · **Owner:** Rahul
**Follows:** [rl-phase2-realism.md](rl-phase2-realism.md) (its steps 1–4 must be done first; this plan assumes realistic information, the strong MPC, and the shared-pump layout exist).
**Where things run:** code and unit tests on the Mac (CPU); all training and full evaluations on the GPU machine (RTX 5070 Ti).

---

## 0. Goals and what "done" means

| Goal | Measure | Target |
|---|---|---|
| More data diversity | Number of distinct (district × soil × power profile × layout × crop × weather year) cells covered by training and test | ≥ 5 districts, ≥ 4 soil groups, 3 power profiles, both pump layouts, 2 crops, 1991–2024 weather |
| More test evidence | Farm-seasons in the held-out test set | ≥ 1,000 (from 100 in v1) |
| Lower cost per experiment | GPU-hours per full E-row (3 seeds) and per sweep | ≥ 3× cheaper than the Phase 2 runs at equal result quality |
| Better resource use | GPU utilisation during training; env-steps/s and MPC evals/s | ≥ 80 % GPU busy during training; no CPU-bound stalls |
| Reproducible cost | Every run logs its wall-clock, GPU-hours and estimated cost | 100 % of runs in `runs/` have a `cost.json` |

Non-goals: new physics (AquaCrop is its own step in the v1 plan), N fertigation, app or API work.

---

## 1. Background: GRPO, and how it fits here

### 1.1 What GRPO is

**GRPO (Group Relative Policy Optimization)** is the policy-gradient method from DeepSeekMath (Shao et al., 2024). It is PPO without the critic:

- **PPO** learns a value network V(s) and uses GAE advantages `A_t = δ_t + (γλ)δ_{t+1} + …`, where `δ_t = r_t + γV(s_{t+1}) − V(s_t)`.
- **GRPO** samples a **group** of G trajectories for the same starting condition, scores each full trajectory with a return R_i, and uses the group's own statistics as the baseline:

  `A_i = (R_i − mean(R_1..G)) / (std(R_1..G) + ε)`

  Every step of trajectory i gets advantage A_i. The loss is PPO's clipped ratio objective, plus a KL penalty to a frozen reference policy: `L = E[min(ρ·A, clip(ρ)·A)] − β·KL(π || π_ref)`, where `ρ` is the importance ratio. There is no value loss and no GAE.

Why it's attractive: no critic to train (one fewer network and less variance from a bad V), a baseline that automatically adjusts to each condition's difficulty (a dry year and a wet year are normalised separately), and a natural fit for batched simulators.

### 1.2 What GRPO would change for us

| Issue in PPO v1/Phase 2 | What GRPO changes |
|---|---|
| The critic must learn a value over a huge spread of farm-seasons (2–6 zones, two power profiles, 35 years of weather). Its errors leak into the advantages. | No critic. Each farm-season is compared only with its own siblings. |
| Returns differ hugely across farms (a bad year can cost ₹100k/ha). Advantages are dominated by which farm you drew. | The group normalises away the farm, so the gradient asks "which schedule did better on *this* farm?" |
| Two networks to tune (policy and value), and a shared trunk that is hard to balance. | One network plus a reference copy for the KL term. |

Trade-offs to keep in mind:

- **Coarse credit assignment.** With whole-season returns, every day of a good schedule gets the same credit. GAE gives per-day credit; GRPO does not, unless we branch (see 1.3).
- **Needs common random numbers.** The siblings in a group must share the same weather, outages and forecast errors. Otherwise the group baseline measures noise, not the policy.
- **Costs more env steps per update** (G× rollouts of the same farm). This is only acceptable if the simulator is cheap, which it is on the GPU twin (≈2M env-steps/s).

### 1.3 Two ways to form a group

**(a) Whole-season groups (simplest; start here).**
Pick N farms. Replicate each farm G times with identical seeds (same weather window, same outage draws, same forecast-error draws, same soil and layout). Each replica samples its own actions from the stochastic policy. At the end of the season, compute R_i per replica, normalise within the group, and apply the clipped update to all steps.

**(b) Branch groups (day-level credit; later).**
At decision points t, copy the simulator state (`TorchIrrigationVecEnv.load_state_from` already exists) into G branches, sample one action per branch, and take the group's mean return-to-go as the baseline for day t. This gives per-day advantages at G× the cost of a single rollout per day. Only worth it if (a) under-performs.

### 1.4 Implementation sketch in this repo

1. **Config:** add `ppo.algo: ppo | grpo` and `grpo: {group_size: 8, kl_coef: 0.02, ref: bc | init, adv_norm: group}` to the YAML schema in `terratwin/agents/ppo.py` (`PPOConfig`). Default `ppo` so v1/Phase 2 reproduce.
2. **Env:** add `TorchIrrigationVecEnv.reset_groups(n_farms, G, seed)` that repeats each sampled farm G times and gives all replicas the same weather row, outage draws and forecast-error draws. Put the group index in a `group_id` tensor. Test: replicas in one group have identical `power`, `weather`, `forecast`; their actions differ.
3. **Rollout:** unchanged except the batch is laid out as (N groups × G). Store per-step log-probs (already done for PPO).
4. **Advantage:** per season, `R = Σ_t reward_t` (undiscounted over the season, or the same discounting as PPO if that matches the reward). Then `A = (R − mean_g) / (std_g + 1e-6)`, broadcast to all steps of the replica. If a group has zero variance, its advantages are zero (no update), and we log how often this happens.
5. **Loss:** PPO's clipped `pg` term with `A` above; no value loss; `entropy` as before; plus `kl_coef · KL(π||π_ref)`, estimated per step as `exp(ref−logp) − (ref−logp) − 1` (the unbiased k3 estimator used in the GRPO paper). The reference is the BC-initialised or stage-start policy, frozen.
6. **Curriculum:** GRPO runs the same stages as PPO (one zone → multi-zone → noisy forecast → realistic information → shared pump). Re-check the stage switch on validation, since the group baseline changes what "better" means.
7. **Tests:** (i) identical replicas in a group ⇒ identical env trajectories under the same actions; (ii) advantage sums to zero per group; (iii) `algo: ppo` output is bit-identical to the old code path on a short fixed-seed run; (iv) the KL estimator is ≥ 0 and zero when π = π_ref.

### 1.5 Decision rule

Run GRPO (a) and PPO side by side on the same Phase 2 stage-4 setup, 3 seeds each, same env-steps. Adopt GRPO only if it matches or beats PPO on net ₹/ha and water productivity at lower or equal GPU-hours, with the paired CI reported as in the Phase 2 plan. If it doesn't, keep PPO and record the result in the results doc, since "GRPO didn't help here" is a useful negative result.

---

## 2. Data diversification

### 2.1 Current state (what we're widening)

- Districts: 5 in `configs/site/sites.yaml` (Karimnagar primary; Nizamabad, Warangal, Anantapur, Kurnool). Check which are actually sampled in training; the plan assumes only some are.
- Soils: 2 groups (`red_loamy`, `black_clay`) with TAW ranges in `terratwin/twin/params.py`.
- Power: 2 profiles (`ts_24h`, `ap_9h`).
- Crop: rabi maize only.
- Weather: NASA POWER daily, 1991–2024; split train 1991–2014, val 2015–2019, test 2020–2024.
- Layout: per-zone pumps (v1); shared borewell from Phase 2 C.
- Test set: 100 farm-seasons.

### 2.2 Tasks

**D1. Audit the current mix** (½ day)
- [ ] Write `scripts/audit_mix.py`: count farm-seasons per (district, soil, power profile, layout, zones) cell in each split; export to `docs/results/mix_audit.md`.
- [ ] Confirm every site in `sites.yaml` is sampled in training. Fix any that aren't.

**D2. Soils: add sandy and shallow groups** (2–3 days)
- [ ] Add `sandy_loam` and `shallow_red` to `SOIL_TAW_PER_M` with source notes (FAO soil texture tables; SoilGrids where available).
- [ ] Add a soil-to-district mapping that uses SoilGrids/Soil Health Card where available, not a hand-picked list.
- [ ] Parameter-range tests: TAW, infiltration and rooting depth are within published bounds for each group.

**D3. More districts** (2 days + fetch time)
- [ ] Add 3–5 districts across AP/TS and one neighbouring state (e.g. Maharashtra's Marathwada or Karnataka's north) to test generalisation beyond the training region. Mark them "out-of-region" in the test set.
- [ ] Reuse the existing `fetch_weather.py` with a cache: fetch once, store per-site `.parquet` in `data/processed/` (see D6).

**D4. Second crop: kharif maize or paddy (AWD)** (1–2 weeks; decide after Phase 2 results)
- [ ] Choose the crop by market size and water-use story (paddy AWD is already on the backlog and has an MRV angle).
- [ ] Add a crop config file (`configs/crop/*.yaml`) with stages, Kc curves, Ky values and root depths. Keep `CropParams` as the only interface the env sees.
- [ ] Add a season calendar per crop (kharif: Jun–Oct sowing, rain-dependent).
- [ ] Validation: run the FAO-56 checkbook and the strong MPC on the new crop and check that rule baselines still tune sensibly.

**D5. Power profiles and borewell behaviour**
- [ ] Add a third profile (e.g. unreliable supply: more outages, shorter windows) and sample weights per profile (`power_profile_weights`, from Phase 2 D).
- [ ] Seasonal decline of `pump_max_hours` (Phase 2 D) becomes a sampled parameter with a documented range, not a fixed rule.

**D6. Scale the weather and farm pool**
- [ ] Store the weather bank as one processed file per site (`data/processed/weather_<site>.npz`) with the ET₀ already computed. Reload is then instant and no run repeats the NASA POWER fetch.
- [ ] Generate farm pools once per seed and cache them (`data/processed/farms_<seed>.npz`) rather than resampling inside every run.
- [ ] Increase the test set to ≥ 1,000 farm-seasons (e.g. 5 test years × 10 districts × 20 farms) and fix it in a manifest file (`configs/eval/test_manifest.yaml`) so every result uses the same farms.
- [ ] Add a drought subset: rank test-period and validation-period seasons by rainfall and tag the driest 20 % so results can be reported by weather class.

**D7. Data quality checks**
- [ ] Unit tests on every new source: no missing days, no negative radiation or rain, ET₀ within a plausible range (e.g. 2–9 mm/day in the season), farm and soil values inside `FarmRanges`.
- [ ] A `scripts/validate_data.py` that fails loudly and writes a summary to `docs/results/data_checks.md`.

**D8. Licensing and provenance**
- [ ] Record source, licence and fetch date for every dataset in `data/README.md`. NASA POWER and SoilGrids have usage terms; check before sharing processed files outside the repo.

---

## 3. Cost reduction

Costs fall into four buckets: GPU time for training, GPU time for MPC and evaluation, human re-runs, and storage/fetching. The biggest lever is usually MPC evaluation, not PPO.

### 3.1 Measure first (do this before optimising)

- [ ] **C0.** Add a `profile` option to `scripts/train.py` and `scripts/evaluate.py` that logs time per stage: env step, policy forward, backward, MPC search, evaluation, data loading.
- [ ] Log GPU utilisation (`nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -l 5`) alongside each run.
- [ ] Write `runs/<name>/cost.json`: wall-clock, GPU-hours, env-steps, MPC evaluations, and the estimated cost (`GPU-hours × rate`, with the rate set in one config value so it can be updated).
- [ ] Baseline table in `docs/results/cost_baseline.md` for the existing v1 GPU run (≈24 min for 260 M steps) and one Phase 2 run.

### 3.2 Training efficiency

- [ ] **C1. Mixed precision (bf16 autocast) for the policy and the GRPO/PPO update.** Keep env state in float32. Check the parity tests still pass and the learning curve matches.
- [ ] **C2. `torch.compile` on the policy forward and the update step.** Measure first; drop it if compile time exceeds the savings on short runs.
- [ ] **C3. Fewer, bigger minibatches or more envs per update** where GPU utilisation is below 80 % (the v1 config uses 2 minibatches of 64k). Tune `num_envs` × `num_steps` for utilisation, not for the old numbers.
- [ ] **C4. Early stopping on validation** using a patience rule, so runs that have plateaued stop instead of using the full step budget. Keep the final test evaluation on the best validation checkpoint only.
- [ ] **C5. Curriculum budget.** Re-check the 20 M / 120 M / 120 M step split: many stages may converge in a fraction of the budget. Log the step at which validation stops improving and cut stages to that point.
- [ ] **C6. GRPO group size tuning.** Start with G = 4 and check whether G = 8 earns its extra cost; GRPO's cost scales with G.

### 3.3 MPC and evaluation (likely the largest cost)

- [ ] **C7. Port `MPC._cost` to torch** (plan B3) and batch all farms and candidate plans on the GPU. This is the single biggest saving, because the numpy CEM runs on the CPU, one farm at a time.
- [ ] **C8. Reduce search cost where it doesn't change the result:** warm-start the CEM from the previous day's plan, shift it by one day, and stop early when the elite cost stops improving. Verify the plan is not worse than the full search on the validation set.
- [ ] **C9. Cache the deterministic parts** of the twin across candidate plans: ET₀, Kc curves, and the cumulative power-cap arrays are functions of the season, not the plan.
- [ ] **C10. Evaluate on a fixed farm manifest** (D6) and skip re-running unchanged baselines. Store baseline results with a content hash of the env config, and recompute only when the hash changes.

### 3.4 Experiment economy

- [ ] **C11. Sweep with fewer seeds, confirm with more.** Screen configs with 1 seed on 200 farm-seasons; run 3 seeds only for configs that pass the screen.
- [ ] **C12. Successive halving** over the hyperparameter grid (learning rate, entropy, GRPO G, KL coefficient): stop the weakest half at a fixed step count.
- [ ] **C13. Use the CPU-reference env** (`ppo_v1.yaml`) for unit-level debugging and the GPU twin for everything that is reported.

### 3.5 Infrastructure

- [ ] **C14.** Check whether a cloud GPU (spot or preemptible) is cheaper per finished run than the local card once power and time are counted. Run a single E-row on each and compare `cost.json`.
- [ ] **C15.** Add checkpoint-and-resume to `train.py` so a preempted or interrupted run restarts from the last checkpoint (the v1 run already writes `best.pt`; extend it to the optimiser and step count).
- [ ] **C16.** Keep raw data out of git and processed data cached (D6). Make `scripts/fetch_weather.py` idempotent so re-running it does not re-download.
- [ ] **C17.** Keep the Mac as the CI for unit tests and the GPU box as the only place that writes results. Put the run command, git commit, and config hash into every `runs/<name>/` directory so any result can be reproduced.

---

## 4. Experiments

| ID | Change | Compare against | Question | Cost target |
|---|---|---|---|---|
| F0 | Current Phase 2 best (PPO, stage 4) | — | Baseline cost and result, with the new `cost.json` | record |
| F1 | C1 + C2 + C4 on F0 | F0 | Same result for less GPU time? | ≥ 2× cheaper |
| F2 | GRPO (G=4, a) on F0 setup | F1 | Does GRPO match or beat PPO at equal cost? (§1.5) | ≤ 1.5× F1 cost |
| F3 | Expanded data (D2–D3, D5, D6) | F1 | Does the policy generalise to new soils and districts? | — |
| F4 | Out-of-region test (D3 test districts) | F3 | Drop on unseen districts, paired CI | — |
| F5 | Second crop (D4), if done | F3 | Does the scheduler transfer to a second crop with the same policy architecture? | — |
| F6 | C7 torch MPC | Numpy strong MPC (Phase 2 B) | Same plans and results, much faster? | ≥ 10× faster |
| F7 | Full cost table: all runs in `runs/` | — | Total cost per finished result, before vs after | report |

Report every row with paired 95 % CIs over the test manifest, and include the cost in the same table.

---

## 5. Order and checklist

1. [ ] **C0** profiling and `cost.json` (needed to judge everything below)
2. [ ] **D1** mix audit; **D6** cached weather bank, farm pool and test manifest
3. [ ] **C7** torch MPC (batched), with the parity test against numpy
4. [ ] **C1–C5** training efficiency, measured against F0
5. [ ] **F1** cost check; update `cost_baseline.md`
6. [ ] **GRPO** implementation (§1.4), tests, then **F2**
7. [ ] **D2–D3, D5** soils, districts, power; **D7** data checks; **F3–F4**
8. [ ] **C8–C12** search and experiment economy
9. [ ] **C14–C17** infrastructure
10. [ ] **D4 / F5** second crop, if the Phase 2 result supports the scope
11. [ ] **F7** cost and results write-up in `docs/results/<date>-phase3.md`; update ARCH and the TODO

Each step ends with `pytest` passing on the Mac, and with a GPU run only where a result is reported.

---

## 6. Milestone

> On a test manifest of ≥ 1,000 farm-seasons across ≥ 5 districts, ≥ 4 soil groups and 2 crops (or 1 crop if D4 is deferred), the chosen policy matches or beats the strong MPC on net ₹/ha and water productivity with relative yield within 1 point, using ≤ 1/3 of the Phase 2 GPU-hours per finished result.

---

## 7. Risks

| Risk | Mitigation |
|---|---|
| GRPO's group baseline is noisy when a group has few effective samples or zero variance | Common random numbers (§1.4 step 2); skip zero-variance groups and log how often; start with G = 4 and a KL anchor |
| Mixed precision changes the learning curve or breaks the parity tests | Keep env state in fp32; compare curves against F0; keep fp32 as a fallback flag |
| Torch MPC drifts from the numpy reference | Parity tests on every change; keep the numpy path for CPU tests |
| Expanding the mix makes results look worse because the task is harder | Report on v1 mix and expanded mix separately; the paired CI is the test, not the raw mean |
| New soils and districts come with unverified parameters | Source note per value; mark out-of-region results as lower-confidence; validate on a pilot farm later |
| NASA POWER or SoilGrids terms prevent sharing processed data | Store processed data locally and in the cache only; share code and the fetch script (D8) |
| Cost savings come at the expense of quality, which we only notice later | Every cost change must pass F1-style paired comparisons before it's adopted |
