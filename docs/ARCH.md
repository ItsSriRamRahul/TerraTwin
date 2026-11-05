# TerraTwin: Architecture

This document is the technical design of the TerraTwin brain: the digital twin, the two RL environments (**Irrigation Scheduler** and **Spot-Treatment**), their PPO networks, training, evaluation and deployment interfaces. For motivation and scope, see [CONCEPT.md](CONCEPT.md).

> **Status:** design document. The active build plan for v1 (rabi maize, AP/Telangana, drip with one pump per zone) is [plans/rl-v1-irrigation.md](plans/rl-v1-irrigation.md); where they differ, the plan takes precedence for v1. The current prototype (`DigitalTwin.ipynb`) covers synthetic soil-moisture map generation and a draft water-only environment. Everything else is planned. Irrigation is built first (see the roadmap in CONCEPT.md).

---

## 1. System overview

```
 Data sources ──► Fusion ──► FieldState ──────────────────────────────────────┐
 (Sentinel-1/2, probes,      (grid layers + zones + scalars)                  │
  IMD weather, soil cards)                                                    │
                                    ┌─────────────────────────────────────────┤
                                    ▼                                         │
                          Twin dynamics backend                               │
                  (FAO-56 water balance │ AquaCrop/DSSAT adapter)             │
                  + nutrient, pest, crop-growth modules                       │
                                    ▲                                         │
              step(applications)    │                                         ▼
          ┌─────────────────────────┴──────────────┐            ┌───────────────────────┐
          ▼                                        ▼            │ Calibration (fit twin │
 IrrigationScheduleEnv                    SpotTreatmentEnv      │ params to real data)  │
 (zones × days, power/pump/canal)        (cells, tank, flight)  └───────────────────────┘
          │                                        │
          ▼                                        ▼
 Scheduler policy (PPO)                   Spot policy (PPO)
          │                                        │
          ▼                                        ▼
     Safety filter ◄──── manual commands ────► Safety filter
          │                                        │
          ▼                                        ▼
   Autonomy gate (L0–L4, per farm × resource): advise │ await approval │ execute
          │                                        │
          ▼                                        ▼
 Irrigation schedule JSON                    Spray-job JSON
 → pump starter / valves / advisory          → drone / ground robot
          │                                        │
          └──────── telemetry (what actually ran) ─┴──► Fusion (closes the loop)

                    ▲  Brain API (REST + WebSocket / MQTT events)  ▲
                    └──────────────── TerraTwin App ───────────────┘
```

The parts are layered and each depends only on the one below it:

- The **twin** owns the agronomy and physics.
- Each **env** turns twin state into observations, decodes actions into applications, enforces constraints and computes rewards.
- The **policies** see only the env interface.
- The **safety filter** is deterministic and sits between every policy and the real world. Manual commands from the app pass through it too.
- The **autonomy gate** decides whether a filtered action is only shown as advice, held for farmer approval, or executed directly.
- The **Brain API** is the only interface the app and device gateways use.

---

## 2. Field representation

### Grid

The field is discretised into an `H × W` grid at a configurable resolution:

| Use | Typical cell | Example |
|---|---|---|
| Irrigation (satellite-driven) | 10 m (Sentinel-2 pixel) | 1 ha → 10 × 10 |
| Spot treatment (drone) | 1–2 m (drone footprint) | 1 ha → 100 × 100 |

The prototype uses 100 × 100 cells.

### Zones

A `zone_id` map (`H × W`, integer) assigns each cell to an **irrigation management unit**: a plot, a drip sub-main, a flood basin, or a canal outlet's command area. The irrigation policy acts on zones and the spot policy acts on cells. Cells outside the field get `zone_id = −1` and are masked out.

### Spatial layers (`C` channels)

| Channel | Meaning | Source (real) | Phase |
|---|---|---|---|
| `depletion` | Root-zone depletion `Dr / TAW` (0 = field capacity, 1 = wilting point) | probes + SAR + water balance | prototype (as moisture %) |
| `taw` | Total available water (mm), from soil texture and root depth | Soil Health Card, SoilGrids | v1 |
| `kc` | Crop coefficient for the current growth stage | crop calendar | v1 |
| `ndvi` | Crop vigour | Sentinel-2 | v1 |
| `app_uniformity` | How evenly irrigation reaches each cell (flood: high near the inlet, low at the tail) | survey / learned | v1 |
| `nitrogen` | Plant-available N (normalised) | soil card + NDVI-based estimate | v2 |
| `pest` | Pest/disease pressure | traps, scouting, imagery | v2 |
| `obs_conf` | Confidence of the estimate (measured vs interpolated) | fusion | v1 |
| `applied_*` | Water/chemicals applied this episode | env | v1 |

### Scalar features

- **Power:** today's available power hours, plus a forecast for the next few days (the supply schedule and its reliability)
- **Weather:** rain forecast (probability and amount) and ET₀ forecast for the next 7 days
- **Water supply:** canal turn schedule and volume, groundwater level or pump-yield estimate, farm-pond storage
- **Budgets:** spray-tank volume, drone battery/flight time, chemical stock
- **Season:** day of season `t / T`, crop growth stage

### Synthetic field generation

`generate_soil_moisture_map()` in the notebook builds realistic-looking fields from:

1. A uniform base moisture level
2. Rotated anisotropic Gaussian "wet regions"
3. Spatially smoothed Gaussian noise
4. Clipping to [0, 100]

Moisture % is mapped onto the soil-water range `[θ_WP, θ_FC]` to initialise `depletion`. The same blobs-plus-noise generator produces the `taw`, `nitrogen` and `pest` layers. With real data, it is used for **domain randomisation** around a calibrated field.

---

## 3. Twin dynamics

Dynamics sit behind a `TwinBackend` interface, so the simple model and full crop simulators are interchangeable:

```python
class TwinBackend(Protocol):
    def reset(self, field: FieldState, params: TwinParams, rng) -> None: ...
    def step(self, irrigation_mm: np.ndarray,   # H×W, water reaching each cell
             sprays: list[SprayEvent],
             weather: DailyWeather) -> StepOutcome: ...
```

### 3.1 Water: FAO-56 daily soil-water balance (v1 default)

FAO-56 is the international standard method for irrigation scheduling. It is simple, fast and vectorises well. It runs per cell, once per day:

```
ETc      = Kc · ET₀                                  # crop water demand (mm)
TAW      = 1000 · (θ_FC − θ_WP) · Z_r                # total available water (mm)
RAW      = p · TAW                                   # readily available water
Ks       = 1                          if Dr ≤ RAW    # water-stress coefficient
         = (TAW − Dr) / ((1 − p)·TAW) otherwise
ETa      = Ks · ETc                                  # actual evapotranspiration
Dr'      = Dr − (P − RO) − I_eff + ETa               # update root-zone depletion
DP       = max(0, −Dr')                              # excess drains below the roots (waste)
Dr       = clip(Dr', 0, TAW)
```

- `I_eff = I · efficiency · app_uniformity`. Flood irrigation has low efficiency and uneven coverage, while drip is high on both. This is how the twin captures the waste in flood irrigation.
- `RO` (runoff) and optional lateral redistribution (a Gaussian blur on `Dr`) are added on sloped or heavy soils.
- Rainfall comes from a stochastic weather generator fitted to IMD gridded data per district: monsoon onset, dry spells and extreme events. Forecasts are generated by adding calibrated noise to the true future weather, so the agent learns how far to trust them.

### 3.2 Yield response: FAO-33 (`Ky`)

```
1 − Ya/Ym = Ky_stage · (1 − ETa/ETc)
```

`Ky` depends on the growth stage. Stress at flowering or grain fill costs far more yield than stress in early growth, and that gives the policy a reason to prioritise.

### 3.3 Other modules (v2)

| Process | First-pass model |
|---|---|
| N uptake & leaching | Uptake ∝ growth stage × Ks; leaching ∝ DP × soil N |
| Pest/disease spread | Reaction–diffusion on the grid; growth rate driven by humidity and temperature; spray reduces local pressure by an efficacy factor |
| Crop health / NDVI | Driven by cumulative Ks, N sufficiency and pest damage |
| Paddy ponding | Standing-water depth state for AWD scheduling (irrigate when ponded water falls a set depth below the surface) |

### 3.4 High-fidelity backends (v2+)

Adapters for **AquaCrop** (FAO, water-focused, well validated for Indian crops) and **DSSAT** (via `gym-DSSAT`) are used to validate policies trained on the fast FAO-56 backend. The rule is: **train fast, evaluate on high fidelity**. A policy that beats baselines only on the simple model doesn't ship.

### 3.5 Domain randomisation

These are sampled per episode, within ranges fitted to real data: soil `θ_FC`/`θ_WP`, root depth, `p`, `Kc` curve shifts, irrigation efficiency and uniformity, pump flow, power-supply reliability, monsoon regime (deficit, normal or excess), forecast skill, and sensor noise.

---

## 4. Environment A: `IrrigationScheduleEnv`

### Decision

Every day (or every power window), decide **how long to run water to each zone**. Zones compete for the same limited power hours and pump flow.

### Spaces

```python
observation_space = spaces.Dict({
    "grid":    spaces.Box(0, 1, shape=(C, H, W), dtype=np.float32),
    "zone_id": spaces.Box(-1, Z_max - 1, shape=(H, W), dtype=np.int16),
    "scalars": spaces.Box(-np.inf, np.inf, shape=(S,), dtype=np.float32),
})

action_space = spaces.MultiDiscrete([K] * Z_max)
# K duration levels per zone, e.g. {0, 0.5, 1, 2, 3, 4} pump-hours; level 0 = don't irrigate
```

### Constraints and how they are enforced

| Constraint | Enforcement |
|---|---|
| Per-zone duration > today's power hours | **Masked** (those levels are invalid) |
| Padding zones (`z ≥ Z`) | **Masked** to level 0 |
| `Σ_z hours_z > power_hours_t` (total over budget) | **Projected:** the env keeps the zones with the highest logit-ranked priority and trims the rest. The executed action is reported in `info`, and there is a small penalty for requesting an infeasible total. |
| Canal mode: no water except on turn days | Masked to 0 on non-turn days. On turn days the volume is fixed, and the action splits it across zones (and optionally a farm pond). |
| Groundwater | Pump flow `Q` falls as cumulative extraction lowers the water table (optional). Extraction is tracked for reward and metrics. |

Water reaching zone `z`: `I_z = Q · hours_z / area_z`, distributed over the zone's cells by `app_uniformity`.

### Episode

| Item | Setting |
|---|---|
| Reset | Sample field, soil, crop, sowing date, monsoon regime, power profile and twin params |
| Step | One day |
| `truncated` | End of season (`T` ≈ 100–150 days) |
| `terminated` | Crop failure (cumulative stress past a threshold) |

### Reward

```
r_t = − w_y · Σ_cells area · Ky_stage · (1 − ETa/ETc)   # yield loss from stress today
      − w_q · water_m3_t                                # water pumped / drawn
      − w_e · energy_kWh_t                              # pump energy
      − w_p · DP_m3_t                                   # deep percolation (waste)
      − w_v · infeasible_request_t                      # asked for more than power allows
r_T += w_Y · relative_yield                             # terminal season outcome
```

- The daily stress term is a shaped, per-step version of the FAO-33 yield-response equation, so step rewards are consistent with the terminal objective.
- Weights express trade-offs, not truths. They are set per deployment: in an over-exploited district `w_q` is high, and with diesel pumps `w_e` is high. **Policies are conditioned on the weight vector** (it is part of the scalars), so a single policy can serve different farm profiles.
- Rewards are normalised with running statistics during training.

### Partial observability

The agent never sees the true `Dr`. It sees estimates (`depletion` channel) built from sparse probes, Sentinel-1 SAR (which works through monsoon clouds) and the running water balance, with noise and confidence (`obs_conf`). The policy has recurrent memory (§6.1) so it can integrate this evidence over time.

---

## 5. Environment B: `SpotTreatmentEnv`

### Decision

On each step of a drone or robot pass, pick **one target cell, one resource and one dose**, or skip.

### Spaces

```python
observation_space = spaces.Dict({
    "grid":    spaces.Box(0, 1, shape=(C, H, W), dtype=np.float32),
    "scalars": spaces.Box(-np.inf, np.inf, shape=(S,), dtype=np.float32),
})

action_space = spaces.MultiDiscrete([H * W,   # target cell
                                     R,       # 0 = pesticide/fungicide, 1 = foliar / nano-fertilizer
                                     L])      # dose level; 0 = skip
```

Discrete actions match the hardware (a few nozzle flow rates or pulse lengths). A categorical over cells handles multimodality ("this hotspot *or* that one"). Masking removes out-of-field cells, resources with an empty tank, doses above the remaining volume and cells in buffer zones.

### Episode and reward

- **Episode:** one pass. It ends when the tank is empty, the battery/flight time runs out, or the step limit is reached. Between passes the twin advances (the pest spreads), so long-horizon variants can cover a whole season.
- **Reward:**

```
r_t =  w_h · Δ(field_health)          # pest pressure reduced / nutrient deficit closed
     − w_c · cost(resource, dose)
     − w_w · waste_t                  # dose on cells that didn't need it
     − w_m · travel_t                 # drone/robot travel distance
```

---

## 6. Policy networks

Both policies share the same **convolutional field encoder** design. The heads differ.

```
grid (C×H×W) ─► Conv3×3(C→32)─ReLU ─► Conv3×3(32→64)─ReLU ─► Conv3×3(64→64)─ReLU ─► F (64×H×W)
scalars (S)  ─► MLP(S→64) ─► z_s ─► FiLM(F, z_s) ─► F'
```

For large grids, the encoder becomes a small U-Net (stride-2 downsample and upsample) to widen the receptive field.

### 6.1 Scheduler policy: zones as tokens

```
F' ──► zone pooling: for each zone z, masked avg+max over its cells ──► e_z (128)
e_z ⊕ zone scalars (area, efficiency, method) ⊕ z_s ──► MLP ──► token_z
tokens ──► 2-layer self-attention across zones  (zones compete for pump hours)
       ──► per-zone head: MLP → K logits (+ mask)            → action
mean(tokens) ⊕ z_s ──► GRU (memory across days) ──► value head → V(s)
                                         └──────► fed back into tokens (FiLM)
```

- **Permutation-equivariant and size-agnostic:** the same policy works for 2 zones or 16, in any order.
- **Self-attention lets zones coordinate:** a zone can "decide" to wait because another zone is more stressed and at a more sensitive growth stage.
- **The GRU provides memory** under partial observability: recent irrigation, observed drying rates and forecast reliability.

### 6.2 Spot policy: per-cell logits, autoregressive

```
F' ──► Conv1×1(64→1) ──► location logits over H·W (+ mask)    → cell
F'[:, y, x] ⊕ z_s ──► MLP ──► resource logits (+ mask)        → resource
F'[:, y, x] ⊕ z_s ⊕ emb(resource) ──► MLP ──► dose logits     → dose
global pool(F') ⊕ z_s ──► MLP ──► V(s)

log π(a|s) = log π(cell) + log π(resource | cell) + log π(dose | cell, resource)
```

The fully convolutional location head is translation-equivariant (a hotspot is a hotspot wherever it appears) and has the same number of parameters at any field size. The first baseline uses independent heads; the autoregressive version comes after.

---

## 7. Training

**Algorithm:** PPO (clipped surrogate objective) with GAE and recurrent rollouts for the scheduler.

```
L = −E[min(ρ·Â, clip(ρ, 1−ε, 1+ε)·Â)] + c_v · L_value − c_e · H[π]
```

### Starting hyperparameters

| Param | Scheduler | Spot | Notes |
|---|---|---|---|
| Parallel envs | 64–256 | 16–64 | FAO-56 is cheap; vectorise the twin in NumPy/JAX |
| Rollout length | 1 season (~120 steps) | 256 | |
| γ | 0.995 | 0.99 | season-long credit assignment |
| GAE λ | 0.95 | 0.95 | |
| Clip ε | 0.2 | 0.2 | |
| Epochs / minibatches | 4 / 8 | 4 / 8 | |
| LR | 3e-4 → 0 | 3e-4 → 0 | Adam, linear decay |
| Entropy c_e | 0.005 | 0.01 | spot needs more (H·W-way categorical) |
| Value c_v | 0.5 | 0.5 | value clipping on |
| Max grad norm | 0.5 | 0.5 | |
| Obs / reward norm | running mean/std | running mean/std | |

### Curriculum (scheduler)

1. 1 zone, deterministic weather, unlimited power
2. Several zones, with a power-hour constraint
3. Stochastic monsoon, then noisy forecasts
4. Partial observability (noisy depletion estimates)
5. Canal mode, groundwater coupling, full domain randomisation

### Implementation

- **PyTorch**, with a CleanRL-style single-file PPO for each policy. sb3-contrib `MaskablePPO` / `RecurrentPPO` serves as a quick sanity baseline.
- The twin is vectorised over environments, so one NumPy/JAX call steps all environments at once.
- Logging (TensorBoard / W&B) records every reward component separately, along with water, energy, deep percolation and yield metrics.
- Everything is seeded, and each checkpoint is saved with its YAML config.

---

## 8. Data sources

| Data | Source | Used for |
|---|---|---|
| Optical imagery (10 m, ~5-day revisit) | Sentinel-2 | NDVI, crop stage, field/zone boundaries |
| Radar (cloud-penetrating) | Sentinel-1 SAR | Surface soil moisture during monsoon |
| Rainfall (gridded, historical) | IMD | Weather generator fitting |
| Forecasts | IMD / GFS | Rain and ET₀ forecasts |
| ET₀ inputs | NASA POWER / IMD stations | FAO-56 Penman–Monteith |
| Soil properties | Soil Health Card, ISRIC SoilGrids | `θ_FC`, `θ_WP`, TAW, N/P/K |
| In-field | Low-cost capacitive probes, pump-starter logs | Calibration, ground truth |
| Pests | Pheromone traps, scouting, farmer reports | Pest layer, spread calibration |

---

## 9. Evaluation

### Baselines

| Baseline | Scheduler | Spot |
|---|---|---|
| **Farmer practice** | Flood each zone on a fixed interval / whenever power is on | Uniform blanket spray |
| **FAO-56 checkbook** | Irrigate when `Dr ≥ RAW`, refill to field capacity | – |
| **Threshold** | Sensor-threshold rule | Spray cells above a pressure threshold |
| **MPC** | 7-day receding-horizon optimisation (CEM or MILP) on the forecast | Greedy worst-cell |
| **Oracle** | MPC with perfect weather (upper bound) | – |
| **Random** | Random valid actions | Random valid actions |

The RL policy is only worth deploying if it beats **MPC**, not just farmer practice.

### Metrics

- **Water productivity:** kg yield per m³ water (the headline number)
- Total m³ water, pump-hours and kWh, plus groundwater extracted
- **Deep-percolation fraction:** share of applied water lost below the root zone
- Relative yield (`Ya/Ym`), and stress-days at sensitive growth stages
- Chemical use per ha and waste ratio (spot)
- **Robustness:** results reported separately for deficit, normal and excess monsoon years, and under shifted soil/pump params and sensor noise
- **Validation:** final results reported on the AquaCrop/DSSAT backend, not only FAO-56

---

## 10. Deployment interface

### Irrigation schedule

```json
{
  "farm_id": "farm-0142",
  "date": "2026-10-16",
  "power_window": {"start": "22:00", "end": "04:00"},
  "schedule": [
    {"zone": "Z2", "start": "22:00", "duration_h": 2.0, "reason": "flowering, depletion 68% of TAW"},
    {"zone": "Z1", "start": "00:00", "duration_h": 1.0, "reason": "vegetative, depletion 55%"},
    {"zone": "Z3", "start": null,    "duration_h": 0.0, "reason": "18 mm rain forecast (70%)"}
  ],
  "advisory_text": {"lang": "hi", "text": "..."}
}
```

The same schedule goes to whatever executes it:
- a **GSM / IoT pump starter** or solar pump controller (closed loop)
- **drip/sprinkler valve controllers**
- a **voice/SMS/WhatsApp advisory** in the farmer's language (the farmer acts on it)

The `reason` field supports explainability: farmers adopt advice they understand.

### Spray job

```json
{
  "farm_id": "farm-0142",
  "timestamp": "2026-10-16T06:00:00+05:30",
  "jobs": [
    {"cell": [42, 17], "resource": "pesticide", "product": "<approved product id>", "dose_ml": 40, "priority": 0.93}
  ]
}
```

### Safety filter

The safety filter is deterministic and runs after the policy. The policy cannot override it.

- **Irrigation:** pump runtime limits, never outside the power window, maximum depth per day, waterlogging guard, farmer manual override always wins.
- **Spraying:** only registered products (CIB&RC), label dose limits, buffer zones near water bodies and homes, re-entry and pre-harvest intervals, drone-operation rules (no-fly areas, wind limits).

---

## 11. Brain API & autonomy

The brain runs as a service. The **TerraTwin app** and the **device gateways** (pump starters, valve controllers, drone docks) talk to it only through this API.

### 11.1 Autonomy gate

Each `(farm, resource)` pair has an autonomy level, set from the app:

| Level | Gate behaviour |
|---|---|
| L0 Monitor | Policy not invoked; state and alerts only |
| L1 Advise | Plan published as advice (app + voice/SMS); nothing dispatched |
| L2 Approve | Plan held as `pending`; dispatched only after farmer approval; expires at the end of the power window |
| L3 Autonomous | Plan dispatched automatically; farmer notified and can pause/override until execution |
| L4 Fleet | L3 plus autonomous dispatch, routing and refill of drones/robots |

Defaults: irrigation starts at L1, and pesticide is **capped at L2** unless that cap is explicitly unlocked per farm.

### 11.2 Plan lifecycle

```
proposed ─► safety-filtered ─► [L1] advised
                             ─► [L2] pending ──approve──► dispatched ─► executing ─► done
                             │                └─reject/expire─► cancelled
                             ─► [L3+] dispatched ──override/pause──► cancelled / modified
```

Every transition is stored with its timestamp, actor (policy or farmer) and reason. This audit trail powers the "why" view in the app, the savings report and debugging.

### 11.3 Endpoints (v1 sketch)

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/farms/{id}/state` | Current fused field state: layers as tiles or arrays, zone summaries, device status |
| `GET` | `/farms/{id}/plans?date=` | Irrigation schedule and spray jobs, with status and reasons |
| `POST` | `/plans/{id}/approve` · `/reject` | L2 approval |
| `POST` | `/farms/{id}/override` | Modify or pause a plan (e.g. "skip Z1 today") |
| `POST` | `/farms/{id}/commands` | Manual control: `start_pump`, `stop_pump`, `open_valve`, `request_spray`. Passes through the safety filter. |
| `POST` | `/farms/{id}/simulate` | What-if: roll the twin and policy forward under a hypothetical (skip N days, change crop, different weights) |
| `GET/PUT` | `/farms/{id}/settings` | Autonomy level per resource, objective preference, power-window profile, zones |
| `GET` | `/farms/{id}/reports?season=` | Water, kWh, chemicals and ₹ compared with the baseline practice |
| `WS` | `/farms/{id}/events` | Live alerts, plan status changes, telemetry for the app |

**Device side:** gateways speak **MQTT**. They subscribe to `farm/{id}/device/{dev}/cmd` and publish to `.../telemetry` (actual pump run-time, flow, power on/off, tank level, drone position). Actual execution, not planned execution, is what goes back into the twin.

### 11.4 Preferences map to policy conditioning

The app's "save water ↔ maximise yield" slider sets the reward weight vector `w` (§4). Because the scheduler is trained **conditioned on `w`**, changing the preference changes the policy's behaviour immediately, with no retraining.

### 11.5 Robustness for rural deployment

- **Edge execution:** the field controller caches the last approved schedule and runs it without connectivity. It enforces its own hard limits, such as pump max runtime and dry-run cut-off, in firmware.
- **Fail-safe:** if a device stops responding or its telemetry contradicts the plan (for example, the pump is on outside the window), the system raises an alert and sends a stop command. It never assumes the plan executed.
- **Low-bandwidth fallbacks:** SMS/IVR for advice and approvals ("Reply 1 to approve"), and compact state summaries instead of full map layers.

### 11.6 Learning from the farmer

Overrides and rejections are logged as `(state, proposed_action, farmer_action)` tuples. They feed into:
1. Evaluation: which kinds of situations farmers disagree with.
2. Twin calibration, since farmers often know something the sensors don't.
3. Later, preference learning / offline RL fine-tuning, so the policy aligns with each farmer's practice.

---

## 12. Future: watershed-scale multi-agent

Neighbouring farms share an aquifer and a canal. The planned extension is:

- A **village/command-area twin** with a shared groundwater state (a simple bucket or MODFLOW-lite model), where each farm's extraction lowers the water table for everyone.
- **Multi-agent PPO (MAPPO):** one scheduler per farm with a centralised critic. The reward combines each farm's own yield with an aquifer-sustainability term.
- **Canal allocation:** a planner that divides turn volumes across outlets, accounting for equity for tail-end farms.

---

## 13. Prototype gaps (from `DigitalTwin.ipynb`)

To fix when the notebook environment is moved into the package:

- `action_space = Box(low=[0,0,0], high=[99,999,100], dtype=int32)`: the `999` is likely a typo for `99`, and the bounds should be NumPy arrays. The spaces in §4 and §5 replace this.
- `observation_space` covers only the moisture grid. The water budget returned by `reset`/`step` is not part of it. Use a `Dict` space.
- `reset()` should accept `seed`/`options` and return `(obs, info)`. `step()` should return `(obs, reward, terminated, truncated, info)`.
- `reward` is used before assignment (`reward -= ...`) and returned inside a set (`{reward}`).
- There is no budget check: water can go negative, and moisture can exceed 100.
- There are no termination or truncation conditions.
- `np.random` and `default_rng()` are both used. Use one seeded `self.np_random`.
- `−std(moisture)` rewards making a field uniform, even uniformly dry. Replace it with the stress-based reward in §4.

---

## 14. Planned repository layout

```
terratwin/
├── twin/
│   ├── fields.py          # synthetic field/zone generators (from notebook)
│   ├── water_balance.py   # FAO-56 backend (vectorised)
│   ├── yield_response.py  # FAO-33 Ky
│   ├── weather.py         # monsoon-aware stochastic weather + forecast noise
│   ├── pests.py           # spread model
│   ├── backends/          # AquaCrop, DSSAT adapters
│   └── ingest/            # Sentinel, IMD, soil card, probe loaders → FieldState
├── envs/
│   ├── irrigation.py      # IrrigationScheduleEnv
│   ├── spot_spray.py      # SpotTreatmentEnv
│   └── wrappers.py        # normalisation, masking
├── agents/
│   ├── encoders.py        # conv / U-Net field encoder
│   ├── scheduler_net.py   # zone tokens + attention + GRU
│   ├── spot_net.py        # per-cell autoregressive heads
│   ├── ppo.py             # training loop
│   └── baselines/         # farmer, fao56, threshold, mpc, oracle
├── safety/
│   └── filter.py
├── autonomy/
│   ├── gate.py            # L0–L4 per farm × resource
│   └── plans.py           # plan lifecycle + audit log
├── api/
│   ├── server.py          # REST + WebSocket (FastAPI) for the app
│   ├── mqtt.py            # device gateway bridge (commands / telemetry)
│   └── schemas.py         # state, plan, command, report models
└── export/
    ├── schedule.py        # → irrigation schedule JSON / advisory text
    └── jobs.py            # → spray-job JSON
configs/                   # YAML experiment configs
scripts/                   # train.py, evaluate.py, visualise.py
notebooks/                 # DigitalTwin.ipynb and experiments
tests/
```
