# TerraTwin: Concept

> A self-running farm: it monitors itself, decides for itself and acts for itself, while the farmer stays in control from a phone.

TerraTwin aims at **highly automated farming**. Sensors observe the field, a digital twin understands it, RL policies decide what to do, and pumps, valves, drones and robots carry it out. The farmer **monitors and controls everything from an app**. They choose how much the system does on its own, they can see why it made each decision, and they can override it at any time.

## The problem

Farms apply water, fertilizer and pesticide **uniformly and by habit**: the same dose everywhere, on a fixed schedule, whether the crop needs it or not. Fields are not uniform. Moisture, nutrients and pest pressure all vary across a field and change through the season. Uniform application overdoses some areas, which wastes inputs and causes runoff, leaching and pesticide resistance. It underdoses others, which costs yield.

### Why India first

The problem is most acute in India, and water is the biggest part of it:

- **Agriculture uses around 80% of India's freshwater**, and India is the **world's largest user of groundwater**. Most irrigated land is watered by tube wells, and aquifers in many districts (Punjab, Haryana, Rajasthan, parts of the Deccan) are being drawn down faster than they recharge.
- **Flood irrigation is still dominant.** It typically uses water at roughly 30–50% efficiency, against 80–90% for drip.
- **Farmers don't decide *when* to irrigate; constraints decide for them:**
  - *Power windows:* farm electricity is often available only a few hours a day, sometimes at night, so pumps run whenever there's power rather than when the crop needs water.
  - *Flat or free electricity tariffs* give farmers no incentive to pump less.
  - *Canal rotations (warabandi):* in canal-irrigated areas, water arrives on a fixed turn, and tail-end farms get less.
- **Monsoon dependence:** roughly half of the cropped area is rainfed, and erratic monsoons make every decision a gamble on the weather.
- **Smallholdings:** about 86% of farmers are small or marginal, with an average holding of around 1 hectare. Expensive per-farm hardware doesn't pay back, so delivery has to be cheap, shared or offered as a service.
- **Fertilizer imbalance:** subsidised urea encourages heavy nitrogen use and skews the N:P:K ratio away from what the soil needs.

India has also been building much of the infrastructure this kind of system needs: micro-irrigation subsidies (PMKSY, *Per Drop More Crop*), solar pumps (PM-KUSUM), Soil Health Cards, drone-spraying programmes (Kisan Drones, Namo Drone Didi), free satellite imagery (Sentinel, ISRO Bhuvan) and IMD weather forecasts. What's missing is the **brain** that turns all this data into decisions.

## The idea

TerraTwin is the **decision-making brain** for farm resource management:

1. **Sense:** fuse whatever data is available: satellite imagery (optical and radar), low-cost soil probes, weather forecasts, Soil Health Card data, pest traps and farmer reports.
2. **Twin:** maintain a **digital twin** of each field. This is a spatial model of the field's soil water, nutrients, pest pressure and crop growth, built on validated crop models, that can simulate the days ahead.
3. **Decide:** **reinforcement learning (PPO)** policies, trained on millions of simulated seasons in the twin, decide *when, where, what and how much* to apply, within the constraints the farmer actually faces (power hours, pump capacity, canal turns, tank size, budget).
4. **Act:** decisions go to whatever actuator the farm has, from a voice message to a farmer up to a fully autonomous drone.
5. **Monitor & control:** the farmer sees the field, the plan and the results in the **TerraTwin app**. They approve or override decisions and set how autonomous the farm is.

New observations, including what the actuators actually did and what the farmer overrode, feed back into the twin, and the loop repeats.

```
  satellite · soil probes · weather · soil cards · traps · farmer reports
                                  │
                                  ▼
                 ┌─────────────────────────────────┐
                 │   Data fusion → Digital Twin    │◄────── simulated seasons ──┐
                 └────────────────┬────────────────┘                            │
                                  │ field state                                 │
                ┌─────────────────┴──────────────────┐                          │
                ▼                                    ▼                          │
     ┌─────────────────────┐             ┌──────────────────────┐               │
     │ Irrigation Scheduler│             │ Spot-Treatment Policy│───── training ┘
     │  (when · how much · │             │ (where · what · dose)│
     │   which zone)       │             └──────────┬───────────┘
     └──────────┬──────────┘                        │
                │ schedules                         │ spray jobs
                ▼                                   ▼
   pump starters · solar pumps ·         spraying drones · ground robots
   drip/sprinkler valves · farmer        (pesticide, foliar / nano-fertilizer)
   voice/SMS advisory
                │                                   │
                └──────── telemetry ────┬───────────┘
                                        ▼
                         ┌──────────────────────────────┐
                         │        TerraTwin App         │
                         │ monitor · approve · override │
                         │ · set autonomy · get alerts  │
                         └──────────────────────────────┘
        (actuators, robots and the app live outside this repo;
         the brain exposes the API they all talk to)
```

### Two decision problems, one twin

| | **Irrigation Scheduler** | **Spot-Treatment Policy** |
|---|---|---|
| Decides | When, and how much, to irrigate each zone | Where, what and how much to spray |
| Resolution | Irrigation zones (a plot, a drip line, a canal outlet) | Individual cells (~1 m² to 10 m²) |
| Timescale | Daily / per power window | Per pass or per day |
| Key constraints | Power hours, pump flow, canal turn, groundwater, rain forecast | Tank volume, flight/battery time, dose limits, buffer zones |
| Executed by | Smart pump starters, solar pump controllers, valves, farmer advisory | Drones, ground robots |
| Hardware needed | Often none beyond a phone, or a GSM starter many farms already have | Drone or robot (owned, shared or hired) |

Spraying water from robots doesn't scale: a summer crop uses on the order of 50,000 litres per hectare per day. So **water is applied through pumps and valves, and robots and drones carry the low-volume, high-value inputs**: pesticides, fungicides and foliar or nano-fertilizers.

## Autonomy, with the farmer in control

Full automation is the goal, but trust has to be earned. Each farm, and **each resource separately**, runs at the autonomy level the farmer chooses:

| Level | Name | What happens | Typical use |
|---|---|---|---|
| **L0** | Monitor | Live field map, alerts, history. No decisions. | Onboarding, first weeks |
| **L1** | Advise | The system recommends ("run Z2 for 2 h tonight"), with reasons. The farmer acts. | Farms without connected actuators |
| **L2** | Approve | The system plans; the farmer taps **Approve** and it executes automatically. | Default once actuators are connected |
| **L3** | Autonomous | The system executes and notifies; the farmer can pause or override at any time. | Irrigation, after a season of trust |
| **L4** | Fleet autonomy | Drones and robots are dispatched, routed and refilled without a person in the loop, within the safety envelope. | Mature, large or FPO-managed deployments |

For example, a farm might run irrigation at L3 and pesticide at L2. **Pesticide defaults to L2 or below**: a person approves every chemical application. Manual commands from the app (such as "start pump now") always pass through the same safety filter as the policy's own decisions.

## The TerraTwin app

The app is the farmer's window into, and remote control for, the farm:

- **Field map:** live heatmaps of soil moisture, crop health, pest risk and nutrients for each zone, from the twin.
- **Today's plan:** what will be irrigated or sprayed, when and why ("Z3 skipped: 18 mm rain expected, 70% chance").
- **Approve / override / pause:** one tap. Overrides are logged and used to improve the policies.
- **Manual control:** start or stop pumps, open valves, call a drone, all checked by the safety filter.
- **Alerts:** pest outbreak risk, crop stress, pump failure or dry run, power-cut impact, falling groundwater.
- **What-if:** "what if I skip irrigation for 3 days?" or "paddy or millets this season?", simulated in the twin before acting.
- **Savings report:** water, electricity and chemicals saved, and ₹ saved compared with the farmer's usual practice.
- **Preferences:** a simple slider from "save water" to "maximise yield", which maps directly onto the policy's objective weights.
- **Built for rural India:** works in local languages with voice-first design, supports SMS/IVR when there's no data, and keeps working offline. The field controller keeps running the last approved plan if connectivity drops.

## Why reinforcement learning?

Threshold rules ("irrigate when moisture < 30%") make each decision on its own. Resource decisions involve trade-offs that play out over time:

- **Shared, limited capacity.** Six power hours and one pump to water four zones means choosing which zone goes first and which waits.
- **Weather uncertainty.** Should you irrigate tonight, or gamble on tomorrow's 60% chance of rain?
- **Delayed effects.** Water stress at flowering costs far more yield than at early growth. A pest hotspot left alone today is ten times larger next week.
- **Competing goals:** yield against water, energy, groundwater and chemical load.

RL optimises the **cumulative season outcome** under uncertainty and hard constraints. It can learn strategies such as irrigating before a forecast power cut, protecting the crop at its most sensitive growth stages, or treating a pest hotspot early before it spreads. Rule-based systems can't easily express these.

We test this claim rather than assume it: every policy is benchmarked against current farmer practice, FAO-56 scheduling and model-predictive control (see [ARCH.md §9](ARCH.md#9-evaluation)).

## Why a digital twin?

- **Safe exploration:** policies make their mistakes in simulation, not on a farmer's only crop of the season.
- **Speed:** thousands of simulated seasons per hour, including droughts, floods and late monsoons.
- **Grounded in agronomy:** dynamics are based on validated crop models (FAO-56 water balance, AquaCrop, DSSAT) rather than invented physics, so the policy can't exploit simulator quirks.
- **Calibrated to reality:** satellite and sensor data initialise and tune the twin for each field.
- **Proof for farmers and funders:** "this schedule would have saved X litres last season at the same yield."

## Beyond a single field: what else this platform enables

The twin, the policy and the actuators can be reused for much more than single-field optimisation:

1. **Watershed / village-scale twin.** Groundwater is shared: one farmer's pumping lowers a neighbour's well. Modelling a whole village or canal command area allows **multi-agent** allocation, such as staggering pumping, sharing canal water fairly with tail-end farms, and planning aquifer recharge. This is where the largest water savings are.
2. **Crop and sowing planning.** Before the season starts, the twin can simulate whether there will be enough water for paddy or whether to switch to millets or pulses, and the best sowing date given the monsoon forecast.
3. **Water-saving practices with measurable proof.** Alternate wetting and drying (AWD) in paddy saves an estimated 20–30% of water and cuts methane emissions. The twin can **schedule** AWD and **verify** that it happened, which opens up **carbon-credit and water-credit revenue** for farmers.
4. **Pest and disease early warning.** Spread models for pests such as fall armyworm, pink bollworm and blast can trigger drone spot treatment *before* an outbreak, instead of blanket spraying.
5. **Site-specific nutrients.** Soil Health Card data combined with satellite crop vigour can produce zone-level fertilizer prescriptions applied by drone, correcting the over-use of urea.
6. **Insurance and credit.** Field-level twin data can support crop-insurance assessment (PMFBY) and give lenders a risk signal.
7. **Robots as a service.** Drones and robots owned by farmer producer organisations (FPOs), custom hiring centres or Drone Didis, with the brain routing jobs across many small farms. This is how smallholders can afford precision agriculture.

## Resources managed

| Resource | Applied via | Over-application harm |
|---|---|---|
| Water | Pumps, valves, drip, flood (scheduled) | Groundwater depletion, waterlogging, nutrient leaching, wasted energy |
| Fertilizer | Drone / robot (foliar, nano), fertigation | Nitrate leaching, soil degradation, wasted subsidy |
| Pesticide | Drone / robot spot spray | Resistance, beneficial-insect loss, residue, farmer health |

## What success looks like

- **Water productivity:** more kg of crop per cubic metre of water than current practice.
- **Groundwater and energy:** fewer pump-hours and kWh per season.
- **Less waste:** a lower share of applied water lost to deep percolation or runoff, and a lower share of chemicals applied to cells that didn't need them.
- **Yield maintained or improved**, including in bad monsoon years.
- **Usable by a smallholder:** advice delivered in their language, on their phone, within their power and water constraints.

## Scope of this repository

| In scope (the brain) | Out of scope (other repos) |
|---|---|
| Data ingestion & field-state fusion | Drone / robot hardware, firmware, nozzles |
| Digital twin (crop & water models) | Navigation, path planning, flight control |
| RL environments (Gymnasium) | Pump/valve controller firmware |
| PPO policies, training, evaluation | Farmer app UI, voice/SMS delivery |
| Safety filter & action export (schedules, spray jobs) | Fleet management & logistics |
| **Brain API**: field state, plans, approvals, overrides, what-if, alerts | Device gateways (MQTT broker, edge controllers) |
| Autonomy-level enforcement | |

The rest of the system talks to the brain through the **Brain API** (see [ARCH.md §11](ARCH.md#11-brain-api--autonomy)). The app reads field state and plans and sends approvals and commands. Actuators receive **irrigation schedules** `(zone, start, duration)` and **spray jobs** `(location, resource, dose)`, and send back telemetry.

## Roadmap

Irrigation comes first: it addresses the biggest problem and needs little or no new hardware.

1. **Synthetic fields:** procedurally generated moisture maps *(prototype in `DigitalTwin.ipynb`)*.
2. **FAO-56 water-balance twin:** daily soil-water depletion, crop coefficients, rainfall, deep percolation.
3. **Irrigation Scheduler v1:** PPO policy over zones with power-window and pump constraints, benchmarked against farmer practice and FAO-56 scheduling.
4. **Real-data calibration + Brain API v1:** Sentinel-1/2 imagery, IMD weather and a pilot field's soil probes. A minimal app with the field map and daily plan. *First pilot runs at L0–L1 (monitor and advise).*
5. **Actuation (L2–L3):** integrate with GSM pump starters and solar pump controllers. Approve-to-execute from the app, then autonomous irrigation with override.
6. **Spot-Treatment Policy:** pest spread and nutrient layers, drone spray jobs, safety filter, with approval in the app.
7. **Fleet autonomy (L4) and watershed scale:** autonomous drone/robot dispatch; multi-farm, shared-aquifer, multi-agent allocation.

See [ARCH.md](ARCH.md) for the technical design.
