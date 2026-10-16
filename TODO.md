# TerraTwin: TODO

Ordered by priority. Irrigation comes first (see [CONCEPT.md § Roadmap](CONCEPT.md#roadmap)).

## Now: foundations

- [ ] `git init`, `.gitignore` (venv, checkpoints, data), first commit
- [ ] `pyproject.toml` with deps: numpy, gymnasium, matplotlib, seaborn, torch, pytest
- [ ] Create the package skeleton from [ARCH.md §14](ARCH.md#14-planned-repository-layout) and move `DigitalTwin.ipynb` → `notebooks/`
- [ ] Move `generate_soil_moisture_map()` into `terratwin/twin/fields.py`
  - [ ] Pass in a seeded `rng` instead of calling `default_rng()` inside
  - [ ] Generalise to any layer (TAW, N, pest) plus a `zone_id` map generator
  - [ ] Unit tests: shape, value range, determinism with a seed

## Next: twin v1 (water)

- [ ] `twin/water_balance.py`: vectorised FAO-56 daily balance (ETc, TAW, RAW, Ks, ETa, depletion, deep percolation)
  - [ ] Test against a worked FAO-56 example by hand
- [ ] `twin/yield_response.py`: FAO-33 `Ky` by growth stage
- [ ] `twin/weather.py`: stochastic monsoon generator (onset, dry spells, rain events) + noisy forecasts
- [ ] Crop parameter presets: start with one crop (wheat, or paddy with AWD later): Kc curve, root depth, `p`, Ky
- [ ] `TwinParams` + domain-randomisation ranges

## Then: `IrrigationScheduleEnv`

- [ ] Gymnasium env per [ARCH.md §4](ARCH.md#4-environment-a-irrigationscheduleenv): `Dict` obs, `MultiDiscrete` per-zone durations
- [ ] Power-window constraint: masking + projection + infeasible-request penalty
- [ ] Reward: stress-based yield loss, water, energy, deep percolation; weight vector `w` included in the obs
- [ ] `gymnasium.utils.env_checker` passes; random-rollout smoke test
- [ ] Plot helpers: depletion heatmap per day, per-zone schedule timeline
- [ ] Fix the prototype gaps listed in [ARCH.md §13](ARCH.md#13-prototype-gaps-from-digitaltwinipynb)

## Then: baselines + first PPO

- [ ] Baselines: farmer practice (fixed interval / irrigate whenever power is on), FAO-56 checkbook, threshold, random
- [ ] MPC baseline (7-day horizon, CEM) and perfect-weather oracle
- [ ] Evaluation script: water productivity, m³, kWh, deep-percolation fraction, relative yield, split by monsoon regime
- [ ] Sanity check with sb3-contrib `MaskablePPO` on 1 zone
- [ ] Custom PPO with the zone-token + attention + GRU scheduler net ([ARCH.md §6.1](ARCH.md#61-scheduler-policy-zones-as-tokens))
- [ ] Run the curriculum stages 1→5 ([ARCH.md §7](ARCH.md#7-training))
- [ ] **Milestone: PPO beats FAO-56 checkbook and MPC on water productivity at equal yield**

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

- [ ] First crop and region for the pilot?
- [ ] Pump-starter / IoT hardware partner, or build our own controller?
- [ ] Business model: subscription, per-acre, FPO/B2B, or carbon-credit revenue share?
- [ ] App stack and who builds it?
- [ ] Verify the India statistics cited in CONCEPT.md against current sources before pitching
