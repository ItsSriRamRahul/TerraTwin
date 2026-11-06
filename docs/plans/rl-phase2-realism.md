# Plan: RL Phase 2: realistic information, shared pumps and a fair benchmark

**Status:** proposed · **Written:** 2026-11-06 · **Owner:** Rahul
**Follows:** [rl-v1-irrigation.md](rl-v1-irrigation.md) (v1 Phases 0–4) and [results 2026-11-04](../results/2026-11-04-ppo-v1.md).
"Phase 2" here means the second round of RL work. It is not Phase 2 (env) of the v1 plan, and not v2 (N fertigation, v1 plan Phase 6).

**Where things run:** all code and unit tests run on the Mac (CPU). **All training and full evaluations run on the GPU machine** (RTX 5070 Ti).

---

## 1. Why: what v1 actually showed

PPO v1 beat MPC by +₹2.3k/ha (~5 %) and +12 % water productivity at equal yield. A closer look shows that this margin is fragile:

| Finding | Effect on the v1 result |
|---|---|
| **Reward flaw:** establishment was its own FAO-33 stage. Its tiny ΣETc (~22 mm) made a 1 mm deficit cost 1.81 % of yield, more than at flowering (1.30 %). | PPO kept seedlings at field capacity for ~40 days, so it had the highest deep percolation (0.066). |
| **MPC terminal value** charges any deficit at pump-back cost until the last 7 days. | MPC can only dry down in the final week. PPO dries down ~3 weeks out, and **most of PPO's water saving comes from this gap**. |
| **MPC search is small** (7-day horizon, 64 × 5 CEM, continuous plans rounded afterwards). | MPC doesn't beat the tuned FAO-56 rule, and oracle MPC = forecast MPC. |
| **Information leaks:** MPC *and* PPO see the **true future power hours, including unplanned outages**. MPC also reads the **true per-cell soil water**. | All results are optimistic compared with a real deployment. |
| **Forecast errors are independent** across days and leads. | Real errors persist from day to day, which makes forecasts less useful than the twin suggests. |
| **Zones barely compete:** one borewell per zone, and on most farms every pump can run at once (median simultaneous-pump fraction = 1.0). | Each zone is close to an independent problem, so there's little for RL or attention to coordinate. Real smallholder drip uses **one borewell + valves**. |

Current land config (2,000 sampled farms): 2–6 zones, zone 0.48 ha (p10–p90: 0.29–0.76), **farm 2.0 ha (1.0–3.1)**, ~1.3 mm per pump-hour. This matches the target users (AP/TS holdings average ~1 ha), so **the land is not scaled up**. Instead, the coupling between zones is made realistic.

---

## 2. Already done (in the working tree, not yet trained)

- [x] **Reward stage fix:** establishment is merged into vegetative. Ky stages are now `(0.4, 1.5, 0.5, 0.2)` with ends `(0.44, 0.60, 0.80, 1.00)` (`twin/crop.py`). `CropParams` checks the stage counts. Test: flowering has the largest penalty per mm.
- [x] **Attention policy:** `AttnSchedulerNet` (`agents/scheduler_net.py`). It has a farm token + zone tokens, 2 pre-LN blocks, configurable MHA/GQA/MQA (`n_kv_heads`) and padding masks, and is permutation-equivariant. It's selected with `arch: attn` (`configs/train/ppo_v2_attn_gpu.yaml`). Old checkpoints still load. Tests check it against a reference attention, under zone permutation and padding, for zone interaction, and for gradients.
- [x] v1 plan §5 reward formula corrected to match the code (terminal correction, ΣETc denominator).

MHA is the default. GQA is supported, but it saves nothing here (≤ 17 tokens and nothing is generated step by step, so there's no KV cache).

### Progress log: 2026-11-06 (code only; nothing trained, no GPU runs yet)

**Done in code**
- **Reward stage fix** (`twin/crop.py`): 4 Ky stages, `FLOWERING` looked up by name, stage counts checked in `CropParams`.
- **Attention policy** (`agents/scheduler_net.py`): `GroupedQueryAttention` (MHA / GQA / MQA), `AttnBlock`, `AttnSchedulerNet`, `build_net`. `PPOConfig` gained `arch`, `n_layers`, `n_heads`, `n_kv_heads`. Checkpoints store `arch`, and v1 checkpoints still load. Config: `configs/train/ppo_v2_attn_gpu.yaml`.
- **A1, power information** (`EnvConfig.power_info: "oracle" | "schedule"`, default `oracle` = v1): `POWER_PROFILES` + `expected_power_hours` now live only in `twin/params.py`. Both envs have `power_ahead(k)`, used by the farm features for days t+1..t+3. MPC's horizon uses the schedule unless `oracle=True`.
- **History features** (`EnvConfig.history_days`, default 0 = v1): per zone, the last k days of (observed depletion at the start of the day, pump hours / 8), most recent first, appended to the zone features in both envs (`n_zone_features(cfg)`).
- Tests: `tests/test_policy_net.py` (attention against a reference, permutation, padding, zone interaction, gradients); stage-penalty and stage-count tests in `tests/test_twin_env.py`.

**Test status (Mac, CPU, with weather downloaded):** 46 passed, **4 failed**: `tests/test_torch_env.py::test_matches_numpy_reference[*]`.
- **This failure predates this work.** The same 4 tests fail on commit `1432889` (checked with `git stash`).
- Symptom: on day 0 the torch env's pump-hour projection differs from numpy on some farms. Some are trimmed when under the cap (cap 13.8, request 6+4 → 4+4), others not trimmed when over (cap 25.4, request 28 kept). The farms' `max_hours_today` and caps match.
- Running torch `_project` alone on those rows gives the *correct* answer, so the bug is in how `step` builds `hours` before `_project` (snapping to the best valid level) or in state copied by `load_state_from`. **Fix this before any GPU run**: the GPU twin is what PPO trains on.
- No tests yet for `power_info="schedule"` or `history_days > 0`.

**Not started**
- **PPO-(MHA + SSM + Hist)**, the target policy:
  - a pure-PyTorch Mamba-style selective SSM (no `mamba-ssm` CUDA dependency, so it also runs on the Mac), applied per token over time;
  - a hybrid net: attention across zones → SSM over days → attention → heads, with the zone features including `history_days`;
  - **recurrent PPO** in `agents/ppo.py`: carry the SSM state across rollout steps, zero it at season start, minibatch by env sequences, store the state at the start of each chunk;
  - an eval wrapper that keeps the state across days (`TorchPolicy.reset`).
  - Memory note: SSM state = envs × tokens × d_inner × d_state. Start with d_state = 8 and num_minibatches = 4.
- A2 (MPC uses the estimated soil state), A3 (persistent forecast errors), all of B, C and D.

**Setup notes for the Mac:** the python.org Python can't verify NASA POWER's certificate. Run `pip install certifi` and fetch with `SSL_CERT_FILE=$(python -c "import certifi;print(certifi.where())") python scripts/fetch_weather.py`.

---

## 3. Workstreams

### A. Information realism (do first: it changes every result)

**A1. Power forecasts come from the schedule, not the realised hours**
- `EnvConfig.power_info: "oracle" | "schedule"` (Phase 2 default: `schedule`).
- `schedule`: the forecast for days t+1..t+3 is `base_hours − p_cut · E[cut]` for the farm's profile (TS 24 h, AP 9 h), taken from `sample_power_hours`'s parameters. Today's realised hours still set the cap in `_project`, because pumps stop when the power goes.
- Applies to the PPO farm features (`irrigation.py` `_obs`: `_row(pw, k)` for k = 1..3) **and** to `MPC._horizon_inputs` (`power=` currently reads `env.power`).
- Mirror the change in `irrigation_torch.py`.
- Tests: with `schedule`, the observation and the MPC inputs don't depend on future outage draws (perturb `env.power[:, t+1:]` and check they stay the same). The numpy and torch envs still match.

**A2. MPC uses the same soil estimate as PPO**
- `MPC(state="true" | "estimated")`. With `estimated`, it starts each plan from the observed zone depletion (`dep_mean`, with `obs_noise`), spread over cells using the zone's TAW. Phase 2 default: `estimated`.
- Keep `state="true"` as a labelled upper bound in the results tables.

**A3. Forecast errors that persist from day to day**
- Replace the independent per-(day, lead) draws in `irrigation.py:146-149` with AR(1) errors over issue days (ρ_issue ≈ 0.7) and across lead days (ρ_lead ≈ 0.8). Keep each lead's marginal spread the same as now, so `forecast_noise = 1` still means "realistic".
- `EnvConfig.forecast_corr: float = 0.0` (0 = current behaviour) to keep v1 reproducible.
- Tests: the empirical std per lead is unchanged, and the lag-1 correlation ≈ ρ.

**A4. (stretch) Expected-value features instead of point forecasts**
- Add the forecast uncertainty per lead (std of ET₀ and rain probability) to the farm features, so the policy can learn how much to trust the forecast.

### B. A fair benchmark: stronger MPC

**B1. A terminal value that knows the stage and the season end** (the most important fix)
- Price leftover deficit only where it must be refilled before harvest: `term = c_pump/mm × max(0, Dr_H − D_free(t+H))`.
- `D_free` is the deficit the crop can carry to harvest without stress, given the remaining-season ETc. It's ≈ 0 early in the season and rises towards (TAW − RAW) plus the remaining ETc through ripening.
- Add a premium for deficit carried into flowering (Ky-weighted expected loss when the end of the horizon falls before or inside flowering).
- Unit test: in ripening with a full profile, the terminal cost → 0. Before flowering, a deficit costs more than pumping.

**B2. Shrinking horizon near harvest**
- When `season_len − t ≤ H_max`, plan to harvest with no terminal value. This lets MPC find the dry-down itself.

**B3. More search, run on the GPU**
- Horizon 14–21 days, pop 256, 8–10 CEM iterations, about 10–20× the current compute.
- Port `_cost` to torch, reusing `irrigation_torch.py`'s water balance, and run it on the GPU machine. Keep the numpy version for CPU tests.
- Round inside the cost evaluation (snap samples to `hours_levels` before simulating) so the plan that's scored is the one that's executed.

**B4. Acceptance checks for the benchmark**
- Strong MPC (true state, oracle weather) ≥ tuned FAO-56 rule on net ₹/ha. If not, it isn't strong enough yet.
- Oracle MPC > forecast MPC by a measurable margin under the AP 9 h profile.

### C. Shared borewell + valves (where coordination actually matters)

**C1. `FarmRanges.pump_layout: "per_zone" | "shared"`** (default `per_zone`, so v1 stays reproducible)
- `shared`: 1–2 borewells per farm, and each zone is assigned to one pump (`pump_of_zone`, shape (Z,)).
- New `FarmRanges` fields: `valves_open_max` (1–2 zones per pump at a time) and the pump flow split between open zones.
- Daily constraint per pump `p`: `Σ_{z ∈ p} hours_z ≤ min(pump_max_h_p, power_today)`, with flow and pressure limiting how many zones can share a pump at once. Zone area comes from the **shared** pump capacity, so farm size stays about 1–3 ha.
- Generalise `_project` (numpy and torch) from one farm-wide cap to per-pump caps. It keeps trimming the largest request first, and infeasible-hour penalties are counted per pump.
- The action space is unchanged (hours per zone). New zone features: pump id embedding (one-hot ≤ 2), pump hours remaining today, and the share of the pump's capacity this zone needs.
- Tests: projection never exceeds any pump's cap, the per-zone layout reproduces v1 exactly (a regression test using a stored v1 rollout), and numpy and torch match.

**C2. More zones per pump**
- Allow up to 12–16 zones with `pump_layout: shared` (`z_max: 16`). This is the scaling that actually tests attention, because zones compete for one pump.

**C3. Baselines that can share a pump**
- FAO-56 checkbook + **priority queue**: when a pump can't cover every zone that's due, serve them by depletion × Ky of the coming days. Without this, the rule baseline is a straw man.
- MPC: per-pump caps in the CEM projection.

### D. Tighter constraints in the training mix

- Weight the AP 9 h profile 50 → 70 % in `power_profiles` sampling (add `power_profile_weights`).
- Lower the floor of `design_capacity_mm_day` to 4.5, so some borewells can't keep up at peak demand.
- **Borewell yield decline over the season:** `pump_max_hours` falls by 0–30 % linearly from January to March as the water table drops. This is common in hard-rock aquifers, so plan for it.
- Evaluate on **two test mixes**: the *v1 mix* (comparable to old results) and a *stress mix* (AP 9 h, shared pump, declining yield, capacity < 7 mm/day).

---

## 4. Experiments (GPU machine)

The weather split and test years are the same as v1. **3 seeds per PPO run.** Report paired 95 % confidence intervals against the strong MPC over 100 farm-seasons.

| ID | Twin | Information | Policy | Question |
|---|---|---|---|---|
| E0 | v1 layout, new reward | oracle (v1) | MLP | What does the reward fix alone change? (compare with v1 results) |
| E1 | v1 layout, new reward | realistic (A1–A3) | MLP | How much of v1's margin came from the information leaks? |
| E2 | v1 layout, new reward | realistic | Attn (MHA) | Does attention help when zones are nearly independent? (expected: no) |
| E3 | shared pump (C) + tight (D) | realistic | MLP | Coordination problem, pooled context |
| E4 | shared pump (C) + tight (D) | realistic | Attn (MHA) | **Does attention help when zones compete?** |
| E5 | as E4 | realistic | Attn (GQA, `n_kv_heads: 2`) | Optional; expected ≈ E4 |

Baselines for every row: farmer, tuned FAO-56 (+ priority queue in C), strong MPC (B), oracle MPC with the true state (upper bound).
Curriculum: v1 stages 1–3 + **stage 4: realistic information and `obs_noise`** + **stage 5 (E3–E5): shared pump + tight mix**.

---

## 5. Order and checklist

1. [ ] **A1–A3** information realism (numpy + torch + tests) → re-run v1 baselines under realistic information on the GPU machine
2. [ ] **B1–B4** strong MPC → check the acceptance criteria in B4
3. [ ] **D** tighter mix (small change, done together with C)
4. [ ] **C1–C3** shared pump layout + priority-queue baseline
5. [ ] Configs: `ppo_p2_e{0..5}.yaml`; `scripts/evaluate.py --mix {v1,stress} --info {oracle,realistic}`
6. [ ] GPU runs E0–E5, 3 seeds each
7. [ ] Results doc `docs/results/<date>-phase2.md`; update ARCH §6.1 and the v1 plan checkboxes
8. [ ] Then: v1 plan Phase 5 (AquaCrop validation) on the best Phase 2 policy

Each step ends with `pytest` passing on the Mac. Every new option defaults to v1 behaviour until step 5, so old checkpoints and results stay reproducible.

---

## 6. Milestone for Phase 2

> Under **realistic information**, on the **stress mix** and the test years, PPO ≥ **strong MPC** on net ₹/ha **and** water productivity, with relative yield no more than 1 point lower (3 seeds, paired 95 % CI excludes 0).
> Secondary: Attn > MLP on the stress mix (E4 vs E3); Attn ≈ MLP on the v1 layout (E2 vs E1).

If PPO doesn't beat the strong MPC, that's a valid result too: ship MPC as the scheduler and use RL where MPC is too slow or the twin isn't differentiable enough to plan with (v2 fertigation, partial observability with a GRU).

---

## 7. Risks

| Risk | Mitigation |
|---|---|
| The strong MPC is too slow even on the GPU (many farms × 21 days × pop 256 × 10 iterations) | Batch farms on the GPU; evaluate on 100 farm-seasons, not thousands; cut pop to 128 if needed |
| The shared-pump twin parameters (valves, flow split) are guesses | Keep them in `FarmRanges` with a source note; confirm with a pilot farm visit |
| The numpy and torch twins drift apart as features are added | Parity tests in `tests/test_torch_env.py` for every new option |
| The dry-down still depends on Ky = 0.2 in ripening | Phase 5 AquaCrop check; stress test Ky_ripening = 0.4 |
| Attention destabilises PPO | Pre-LN + a small policy-head init are already in place; fall back to lr 1e-4 for `arch: attn` |
