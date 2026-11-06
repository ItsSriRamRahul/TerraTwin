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
