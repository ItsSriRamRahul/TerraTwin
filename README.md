# TerraTwin

**The brain for highly automated farms: a digital twin plus reinforcement learning that monitors, decides and acts, while the farmer controls it all from an app. Starting with irrigation in India.**

TerraTwin builds a digital twin of each field from satellite imagery, soil sensors, weather forecasts and soil-health data. It then trains PPO policies inside that twin to decide:

- **when and how much to irrigate each zone**, within real constraints such as limited power hours, pump capacity, canal turns and groundwater; and
- **where, what and how much to spot-spray**: pesticide and foliar or nano-fertilizer, delivered by drones and ground robots.

The goal is more crop per drop, fewer pump-hours, and fewer chemicals applied where they aren't needed.

Farmers **monitor and control the farm from the TerraTwin app**. They see live field maps, review the day's plan and the reasons behind it, approve or override any decision, run pumps manually, and choose how autonomous each part of the farm is. The levels run from *monitor only* (L0) to *fully autonomous fleet* (L4).

This repository is the **brain** and its **API**. The app UI, pump controllers, drones and robots are separate, and they all talk to the brain through the Brain API.

```
satellite · probes · weather · soil cards
                  │
                  ▼
            Digital Twin  ◄──── millions of simulated seasons ────┐
                  │                                               │
        ┌─────────┴──────────┐                                    │
        ▼                    ▼                                    │
 Irrigation Scheduler   Spot-Treatment Policy  ──── PPO training ─┘
        │                    │
        ▼                    ▼
 pumps · valves ·       drones · robots
 farmer advisory
```

## Documentation

| Doc | What's in it |
|---|---|
| [CONCEPT.md](docs/CONCEPT.md) | The problem (with India's water crisis as the focus), the idea, why RL and a digital twin, what else the platform enables, scope, roadmap |
| [ARCH.md](docs/ARCH.md) | Technical design: FAO-56 twin, both RL environments, reward, PPO networks, training, data sources, evaluation, deployment, safety, Brain API & autonomy levels |
| [plans/rl-v1-irrigation.md](docs/plans/rl-v1-irrigation.md) | **Active plan:** RL v1 irrigation scheduler for rabi maize in AP/Telangana (drip, one pump per zone) |
| [TODO.md](TODO.md) | Prioritised task list and open questions |

## Status

Early prototype. Current work is in [`DigitalTwin.ipynb`](notebooks/DigitalTwin.ipynb):

- **Synthetic field generation:** `generate_soil_moisture_map()` creates realistic soil-moisture grids from rotated Gaussian wet regions plus smoothed noise.
- **Draft environment:** a first water-only `IrrigationEnv` (Gymnasium). Known issues are listed in [ARCH.md §13](docs/ARCH.md#13-prototype-gaps-from-digitaltwinipynb).

**Next:** see the [RL v1 plan](docs/plans/rl-v1-irrigation.md): FAO-56 twin for rabi maize, then `IrrigationScheduleEnv` (one pump per zone, drip), then baselines and MPC, then PPO.

## Getting started

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"          # core + pytest
pip install -e ".[dev,rl,viz]"   # + torch, tensorboard, plotting, notebooks
pytest
```

## Repository layout

```
TerraTwin/
├── README.md, TODO.md, pyproject.toml
├── docs/
│   ├── CONCEPT.md            # why / what
│   ├── ARCH.md               # long-term technical design
│   └── plans/                # active build plans (start here)
├── terratwin/
│   ├── twin/                 # digital twin: fields, crop, ET0, water balance, yield, weather
│   ├── envs/                 # Gymnasium environments
│   ├── agents/               # PPO + policy networks
│   ├── baselines/            # farmer, FAO-56 checkbook, threshold, MPC, random
│   └── eval/                 # metrics + evaluation harness
├── configs/                  # YAML: crop, site, reward, train
├── scripts/                  # fetch_weather, train, evaluate
├── notebooks/                # DigitalTwin.ipynb + experiments
├── data/                     # raw/ + processed/ (gitignored, re-creatable)
└── tests/
```

The long-term package layout (API, safety, autonomy) is in [ARCH.md §14](docs/ARCH.md#14-planned-repository-layout).

## Key ideas

- **Irrigation first:** it's the biggest resource problem, and it needs little or no new hardware (pump starters and phone advisories).
- **Agronomy-grounded twin:** FAO-56 water balance and FAO-33 yield response for fast training, with AquaCrop/DSSAT for validation.
- **Constraint-aware decisions:** power windows, pump flow, canal rotations and groundwater are part of the environment, not afterthoughts.
- **Zones as tokens:** an attention-based scheduler that works for any number of zones and coordinates between them.
- **Per-cell spot policy:** fully convolutional, with masked factorised actions `(cell, resource, dose)`.
- **Farmer in control:** per-resource autonomy levels (L0–L4), one-tap approve or override from the app, and a "why" shown for every decision.
- **App preferences drive the policy:** the "save water ↔ maximise yield" slider sets the policy's objective weights directly, with no retraining.
- **Built for rural connectivity:** edge controllers keep running the last approved plan offline, with SMS/IVR fallback.
- **Benchmarked honestly:** RL has to beat MPC, not just farmer practice.
- **A safety filter always runs between the policy and the real world.**
