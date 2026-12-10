# Ride-Hailing-Aware Graph Reinforcement Learning for Coordinated Traffic Signal Control

CS224W project. We simulate a small part of Lower Manhattan (the Financial District, below Fulton St) in
[SUMO](https://sumo.dlr.de), drive it with traffic built from public NYC data, and later train a graph
neural network controller for its traffic lights. This README explains **how the simulator and its traffic
are built**, what comes from data and what is assumed, with the equations and a worked example.

> Status (measured 2 Dec 2026, weekday, current network + demand): the network and background traffic are
> built. **At 50% demand the full day runs cleanly (0 teleports). At 100%, 00:00–12:00 is usable
> (33 teleports) but the afternoon gridlocks from ~15:00.** The morning scenario supports Webster,
> max-pressure, and a TLC-based ride-hailing and taxi fleet. See [Current status](#7-current-status-known-problems-and-history).

---

## 1. Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install eclipse-sumo traci sumolib pandas pyarrow requests pyproj scipy shapely pyshp matplotlib
source .venv/bin/activate

bash scripts/download_tlc.sh                 # 2026 Jan-Jun yellow + HVFHV trips, taxi zones   (~3.5 GB)
# The next three are already in the repo (data/raw/dot, data/raw/mta, data/raw/tlc_history); rerun only to refresh.
python scripts/download_tlc_history.py 2025 1 6   # 2025 Jan-Jun HVFHV, only trips touching our zones (~120 MB kept)
python scripts/download_dot.py               # NYC DOT speeds (10 links) + volume counts (Manhattan 2022-26)
python scripts/download_mta.py               # MTA congestion-zone entries + tunnel crossings, hourly, 2026 H1

bash scripts/build_sumo_net.sh               # data/map.osm -> data/sumo/lower_manhattan.net.xml
python -m sim.build_demand --day weekday     # background traffic -> data/sumo/background_weekday.sumocfg
python tools/diagnose.py --routes data/sumo/demand/local.rou.xml data/sumo/demand/through.rou.xml \
    --additional data/sumo/demand/vtypes.add.xml data/sumo/demand/parking.add.xml --begin 0 --end 43200
(cd data/sumo && sumo -c background_weekday.sumocfg --end 23410 --save-state.times 23400 \
    --save-state.files demand/state_weekday_0630.xml.gz)   # 06:30 snapshot for the morning view
sumo-gui -c data/sumo/weekday_morning.sumocfg      # watch 06:30-10:00 at 100% demand (needs XQuartz on macOS)
```

Only the 2026 TLC monthly trip files (55–513 MB each) are git-ignored; everything else in `data/raw/` is
committed. Generated files in `data/sumo/demand/` are ignored: run `python -m sim.build_demand` first.

In `sumo-gui`: scroll = zoom, drag = pan, right-click a traffic light for its phases, the *Delay* box sets speed.
Colours: **grey = through traffic, blue = cars that park, green = internal trips.**

| Path | What it is |
|---|---|
| `data/map.osm` | OpenStreetMap export, bbox 40.70036–40.70986 N, 74.02099–74.00236 W |
| `data/raw/` | downloaded DOT / MTA / TLC data (2026 TLC monthly files are git-ignored) |
| `data/sumo/` | network, configs, hand fixes; `data/sumo/demand/` = generated demand and scenarios (git-ignored) |
| `scripts/` | data download + network build; `scripts/sherlock/` = Slurm jobs for Stanford Sherlock (section 4c) |
| `data/splits/` | train / validation / test weekdays for step 4 (Jan–Apr / May / Jun 2026, holidays removed) |
| `sim/build_demand.py`, `sim/demand/` | background-demand pipeline (`targets`, `parking`, `internal`, `through`, `common`) |
| `sim/control.py` | common TraCI episode, Webster and max-pressure runs, and metrics |
| `sim/signals.py` | legal signal transitions and the max-pressure policy |
| `sim/rides/` | TLC request generation, fleet dispatch, and background traffic replacement |
| `rl/` | GNN controller: interface, SUMO adapter, fake env, model, PPO, training, evaluation (section 4b) |
| `tests/` | `pytest` checks for `rl/` |
| `tools/` | debugging helpers used while fixing the network: `diagnose.py` (ranks junctions where traffic breaks down), `timeline.py` (first edges to jam, per 15 min), `zoom_requests.py` / `plot_area.py` (draw parts of the network to compare with maps), `traci_inject_reroute.py` (TraCI insert + reroute check) |
| `docs/img/` | figures used in this README |
| `archive/` | local only (git-ignored): old diagnosis logs, zoom screenshots, notes |

### Step 2 — Signal controller baselines

Generate the weekday demand with `python -m sim.build_demand --day weekday` first. Run these commands
from the repository root with the SUMO environment active:

```bash
python -m sim.control --policy webster --output data/sumo/demand/runs/webster
python -m sim.control --policy max-pressure --output data/sumo/demand/runs/max-pressure
```

Both runs warm up from midnight under Webster at 50% demand with seed 1. They measure 06:30–10:00
using 1 s SUMO steps and a 5 s decision interval. The background configuration applies the same demand
scale during warm-up and control. The CLI exposes `--start`, `--end`, `--scale`, `--seed` and `--interval`.

Max-pressure compares the current and next greens using upstream minus downstream queues by movement.
It assumes uniform turning shares across the connected outgoing lanes of each incoming lane. It uses a
7 s minimum green and a 60 s maximum green for eligible signals, configurable with `--min-green` and
`--max-green`. An advance enters the original clearance sequence. SUMO runs its yellow and any
all-red phases. Signals without an eligible cyclic program continue on their fixed schedule.
Use `--signals` followed by signal IDs to restrict max-pressure to a subset.

Each run writes `summary.json`, `phases.jsonl` and `signals.json`. The summary includes departures,
arrivals, teleports, active vehicles and stopped vehicle-seconds by class. Stopped vehicle-seconds
count one second per active vehicle below 0.1 m/s, excluding scheduled parking and service stops.
The summary also reports approach queues and vehicles still waiting to enter. The phase log records
phase changes, including policy commands and programmed transitions.

Validation on SUMO 1.28.0, 06:30–10:00, at 50% background demand and seed 1:

| Metric | Webster | Max-pressure |
|---|---:|---:|
| Stopped vehicle-seconds | 393,281 | 350,030 |
| Vehicles arrived | 14,667 | 14,666 |
| Teleports | 0 | 1 (collision) |
| Vehicles waiting to enter at 10:00 | 0 | 0 |

Both runs started from the same state. Max-pressure controlled 45 of the 55 signals. The phase logs
confirmed that policy advances followed the programmed clearance sequence and green bounds. Stopped
vehicle-seconds fell by 11% in this episode.

For another policy, construct `sim.control.Episode` with the scenario and seed, call `reset()`, and
pass a dictionary of signal IDs to actions to `step(actions)`. Actions use `0` for hold
and `1` for advance. The action mask marks each legal action, and omission means hold until
the next decision or the programmed green limit. `signals.json` gives stable signal IDs,
ordered incoming and outgoing lane IDs, and the movement indices linking those arrays to phases.
Observations provide phase and elapsed time, lane queues, incoming lane entries over the previous
decision interval, and outgoing occupancy as a fraction. Lane entries include lane changes.
`step` returns the observation, class-specific stopped vehicle-seconds accrued during the interval,
and the end-of-episode flag. Call `close()` when finished.

### Step 3 — Ride-hailing and yellow taxis

The example uses Wednesday 18 March 2026 at 50% demand. Generate the weekday background once
with `python -m sim.build_demand --day weekday`, then prepare, calibrate and run the scenario:

```bash
source .venv/bin/activate
bash scripts/download_tlc.sh data/raw/tlc 2026-03  # if the March files are missing
scenario=data/sumo/demand/scenarios/2026-03-18
python -m sim.rides prepare --date 2026-03-18 --output "$scenario"
python -m sim.rides calibrate "$scenario"
python -m sim.control --fleet "$scenario" --policy webster --output data/sumo/demand/runs/fleet-webster
python -m sim.control --fleet "$scenario" --policy max-pressure --output data/sumo/demand/runs/fleet-max-pressure
```

The two policies share requests, fleet sizes, background routes and a Webster warm-up through 06:30.
The full date and requested scale apply at preparation. The run uses the already scaled input at
SUMO scale 1. Add `--edge-output PATH` to a run to record SUMO link counts from midnight.
For a background-only comparison at the same scale, use `--config "$scenario/baseline.sumocfg" --scale 1`.

- **Requests.** HVFHV uses TLC request time. Yellow taxi uses recorded pickup time as a street-hail
  proxy. Endpoints in partially covered zones are sampled using their area share inside the map.
  Local pickups and drop-offs use passenger-accessible curb lanes. An external end is routed through
  a reachable gate sampled by proximity to the zone and hourly background through flow. Inbound
  passengers enter the map after an assumed five minutes. Pickup wait is measured only for pickups
  inside the map. The timestamps for yellow taxis support simulated comparisons across policies.
- **Dispatch.** The default pools have 110 HVFHV drivers and 35 yellow taxis. Every five seconds,
  the dispatcher assigns available drivers by estimated free-flow time to the pickup. A driver
  enters the road network when assigned, drives to the pickup, stops for five seconds, then continues
  with the passenger. Between jobs, drivers wait off-road at the last drop-off. Drivers who leave the
  map become available at a sampled entry after ten minutes. Fleet sizes and off-map delays are
  configurable on `prepare`. Use `--surge 27000,27900,2` to add a synthetic second set of requests
  from 07:30–07:45 while retaining the underlying dated sample. Prepare and calibrate in a new directory.
- **Traffic replacement.** A fixed Webster reference run records inserted fleet vehicles and their
  assigned routes, including deadhead travel. For each departure hour, calibration removes one
  background vehicle per reference insertion where capacity permits and minimizes the differences
  at boundary gates and calibrated interior links. Existing parking itineraries retain their schedules.
  `balance.json` records the remaining differences by point and hour. The matched values describe
  assigned routes grouped by departure hour. The optional SUMO edge output measures realized counts.
- **Results.** `ride_requests.csv` records each request's assignment, insertion, pickup, completion and
  final status. `summary.json` reports waits by service, including the 95th percentile and accrued
  wait through the end of the episode for pending requests, alongside road traffic metrics by class.

The 18 March scenario generated 3,028 requests through 10:00. Both policy runs used the same 1,986
requests in the 06:30–10:00 measurement window and the same initial state. The wait averages use
requests picked up inside the study area.

| Metric | Webster | Max-pressure |
|---|---:|---:|
| HVFHV pickups in the map | 619 / 625 | 623 / 625 |
| Mean HVFHV pickup wait | 186.6 s | 177.3 s |
| Yellow taxi pickups in the map | 119 / 121 | 119 / 121 |
| Mean yellow taxi pickup wait | 139.6 s | 139.5 s |

The Webster calibration run inserted 2,993 fleet vehicles from midnight through 10:00. Calibration
then removed the same number of background vehicles. In the subsequent Webster run with balanced
demand, recorded counts at the tracked points changed by +0.4% at entries, +0.1% across the calibrated
interior links and −6.8% at exits relative to the background-only run. The aggregate exit gap remains
a calibration limitation. The pickup results describe a single simulated date.

For the GNN, use `Fleet.open(scenario)` and `fleet.bind(episode)` before `episode.reset()`.
Configure the episode with `balanced.sumocfg` and scale 1. The fleet resets with SUMO.
`fleet.assigned_vehicle_ids()` returns inserted, currently assigned vehicles. Read their current
route and route index through TraCI at decision time for the taxi-route variant. Use the fleet
request manifest to drive the simulation and keep the policy observation restricted to live data.

### Two SUMO terms used below

* **Rerouting** (`device.rerouting`): each car periodically (e.g. every 120 s) recomputes its fastest
  remaining route using current travel times, like a navigation app. Without it, a car keeps the route it
  was given at departure. Here it is **off**: it sent many cars onto the same detours at once and spread jams.
* **Teleport**: if a car cannot move for `time-to-teleport` seconds (300 s here), SUMO removes it from its
  lane and puts it further along its route, so that one deadlock does not freeze the whole simulation. The
  reason is logged: *jam* (blocked by the car in front), *yield* (waited too long for a gap at a junction),
  *wrong lane* (could not change into the lane its route needs). Teleports are not real behaviour: many
  teleports mean the network or demand is wrong somewhere, and `tools/diagnose.py` counts them per junction.
  "Waiting to enter" counts cars that should already have departed but could not, because their entry
  road is full.

---

## 2. Data: what each source is used for

| Source | Years | Role | Observed or assumed |
|---|---|---|---|
| OpenStreetMap | 2026 | roads, lanes, one-ways, signals | observed (OSM quality) |
| **MTA** Hugh L. Carey Tunnel hourly crossings (`ebfx-2m7v`) | Jan–Jun 2026 | inflow and outflow of the tunnel, which enters our map directly | **observed** |
| **MTA** Congestion Relief Zone (CRZ) entries (`t6yz-b64h`) | Jan–Jun 2026 | how many cars enter Manhattan below 60 St each hour → net parking build-up | **observed** (entries only) |
| MTA Queens Midtown Tunnel crossings | Jan–Jun 2026 | shape of *outbound* traffic from the CRZ (outflow is not published) | observed, used as a proxy |
| NYC DOT Automated Traffic Volume Counts | Manhattan 2022–26 (+ older streets in the map) | hour-of-day profile; per-lane rates by road class | observed profile; **rates assumed** from counts |
| NYC DOT Traffic Speeds | Jan–Jun 2026 | held out for validation (tunnel / West St travel times) | observed, not used to build demand |
| NYC TLC HVFHV trips (Uber/Lyft) | **2025** Jan–Jun | timing of arrivals vs departures, internal trips, where cars go | observed (ride-hailing behaviour as a proxy) |
| NYC TLC HVFHV + yellow | 2026 Jan–Jun | reserved for the ride-hailing layer / evaluation | not used for background traffic |

**MTA** = Metropolitan Transportation Authority, the New York State agency that runs the subway, buses,
commuter rail and MTA Bridges & Tunnels (including the Hugh L. Carey Tunnel, a.k.a. Brooklyn–Battery Tunnel).
Since 5 Jan 2025 it tolls vehicles entering the **Congestion Relief Zone** (Manhattan south of 60 St) and
publishes the entry counts per crossing.

2025 ride-hailing data is used as a template so that the 2026 trips (the ride-hailing layer) never leak into
the background traffic. 2025 rather than 2024 because congestion pricing started in January 2025.

---

## 3. The network (`scripts/build_sumo_net.sh`)

`netconvert` converts `data/map.osm` with OSM's road-type map, keeps only car roads inside the bbox, guesses
roundabouts and ramps, joins junction clusters, uses OSM `traffic_signals` tags for lights
(`--tls.guess-signals --tls.discard-simple --tls.join`, fixed-time 90 s programs), imports turn lanes, and:

* `--junctions.right-before-left.speed-threshold 0`: no right-before-left junctions (not a NYC rule, and a
  frequent cause of SUMO deadlocks); unsignalised junctions become priority junctions.
* `--no-turnarounds.except-deadend`: no U-turns at intersections (illegal in business districts).

* `scripts/fix_tls.py` (run last): netconvert gives two streams that **merge** separate green phases, as if
  they crossed. Where one of them is a highway/ramp/West St trunk (side-by-side roadways meeting at a
  crosswalk signal, e.g. the FDR underpass exit and West St surface lanes at Morris St, checked against Apple
  Maps), the phases are combined and the merging stream gets `g` (green, yield at the merge). Changes 4
  signals: Morris St / West St, tunnel ramp / West St, West Thames St / West St, Old Slip / South St.

* `--osm.lane-access`: OSM bus lanes are imported (Battery Pl curb lanes, confirmed by the red "BUS ONLY"
  lanes in the Apple Maps screenshots; peak-hour bus lanes on Trinity Pl / Greenwich St are treated as
  all-day, since SUMO has no time-dependent lane permissions).
* `scripts/extend_boundary.py`: 22 roads were cut by the bbox exactly at a junction (e.g. West St at Albany
  St), so their through lanes connected to nothing and leaving cars had to end their trip in a 28 m stub
  behind the signal. Each gets a 60 m straight stub beyond the map edge; the stubs are the new entry/exit edges.
* `data/sumo/fixes/connections.con.xml`: hand lane corrections from imagery, each commented:
  West St NB at Morris St (surface lanes on the right feed the tunnel-ramp lanes, underpass lanes in the
  middle go straight, no right turn from the underpass onto Morris St), and the FDR eastbound weave after the
  underpass (right lane may continue into the ramp lane).
* `fix_tls.py` also combines phases with **no** conflict at all, again only at junctions with a highway
  approach (so West St surface + underpass get green together at Morris St: 53 s of 66 s).
* Signal **timing**: `sim/build_demand.py` runs SUMO's `tlsCycleAdaptation.py` (Webster's method) on the
  07:00–08:00 demand → `data/sumo/demand/tls_webster.add.xml` (cycles 60–120 s). This replaces netconvert's
  equal-split 90 s plans and is the fixed-time baseline for the controllers.

Result: 386 edges, 55 traffic lights (some are mid-block crosswalk signals). Signal plans are Webster
fixed-time plans computed by SUMO, **not** NYC DOT timing plans.

---

## 4. Background traffic: how cars and their paths are created

### 4.1 Four kinds of trips

| Type | From | To | Example | How the path is chosen |
|---|---|---|---|---|
| **OO** through | entry edge | exit edge | West St → tunnel | routeSampler fits hourly counts |
| **OI → IO** parking | entry edge | parking spot, then exit | commuter drives in, parks 6 h, drives out | fastest path (randomised) |
| **II** internal | street inside | street inside | 0.5 mi local trip | fastest path (randomised) |

An "OI" arrival and its later "IO" departure are **the same car**: it enters, parks in a SUMO
`parkingArea` (off the road, occupying a space), waits, and leaves. Routes are **fixed at departure** (no
rerouting): with rerouting on, cars detoured through side streets into the next jam and made gridlock much
worse (see the isolation results in section 7). `tools/diagnose.py --rerouting` turns it back on for tests.

### 4.2 The map boundary

The bbox's west and south sides are water. An **entry edge** is a car road that starts within 40 m of a bbox
side and points inward (its end is ≥ 5 m farther from the side); an **exit edge** is the reverse. After
removing duplicates (4.3) that gives **19 entries and 18 exits**: West St, the tunnel portal, FDR Drive and
ramps, Broadway, Pearl, South St and side streets. Through and parking cars appear only on entry edges, at full speed in the best lane.

### 4.3 How many cars enter at each boundary edge: C_in(h)

* **Tunnel**: the observed MTA northbound count for that hour (median over Jan–Jun 2026 weekdays).
* **Every other entry**: `peak rate per lane[road class] × lanes × DOT profile(h)`.
  * DOT profile(h) = mean 15-min DOT count in hour h over all Manhattan stations 2022–26, divided by the
    busiest hour (weekday: 03h = 0.21, 08h = 1.00, 15h ≈ 1.0).
  * Rates per lane (veh/h at peak, **assumed**, rounded from DOT counts on streets in the map): motorway 600,
    trunk 500, motorway link 400, primary/secondary 350, tertiary 250, unclassified 180, residential 150.

* **West St southbound and FDR southbound** (the two big highway entries) are calibrated to DOT count
  stations **inside the map** (`data/raw/dot/dot_counts_battery_stations.csv`):

  | Entry | Formula | Data |
  |---|---|---|
  | West St SB (north edge) | viaduct_SB(h) + tunnel_out(h) + 0.5 × BatteryPl_EB(h) | Battery Park Viaduct SB (West St → underpass → FDR), 27 weekdays 2012–13, peak 1,524/h at 9h; MTA tunnel southbound 2026; Battery Pl EB at Washington St 2009 (0.5 = assumed share coming from West St) |
  | FDR SB (east edge) | mean(underpass_NB) × profile(h)/mean(profile) | Battery Park Underpass NB (FDR → West St), 2011, ~1 day of counts, so only its daily mean (652/h) is used |

  Result at 08h: West St SB **3,539 veh/h** (was 2,500 assumed), FDR SB **764 veh/h** (was 1,200).
  These counts are from 2009–2013, before congestion pricing; treat them as the best available, not exact.
* **Duplicate entries removed.** An edge directly behind another entry edge (the next segment of the same
  street, ≤ 40 m in) used to count as a second entry with its own inflow. West St southbound was counted
  three times (2,500 + 1,500 + 800 veh/h). Now an entry fed by an entry that starts ≥ 10 m closer to the
  boundary is dropped (same for exits): 27 → 19 entries, 27 → 18 exits.

`C_in(h) = Σ_b in_b(h)`.

### 4.4 How many trips of each type (`sim/demand/targets.py`)

The idea: the CRZ cordon tells us how many more cars **enter** Manhattan below 60 St than **leave** it each
hour, i.e. how fast cars accumulate (people driving to work and parking). A share σ of that accumulation
happens in our map. Ride-hailing data tells us the **shape** over the day of arrivals into vs departures from
our map. Combining them:

| # | Equation | Source |
|---|---|---|
| 1 | `I_CRZ(h)` = cars entering the CRZ in hour h | MTA CRZ entries |
| 2 | `O_CRZ(h) = Σ_k I_CRZ(k) × s_out(h)` | outflow not published: same daily total as inflow, hourly shape `s_out` of the two tunnels' outbound traffic |
| 3 | `N(h) = σ × (I_CRZ(h) − O_CRZ(h))` | net parking change in **our** map |
| 4 | `σ = Σ_z q_z·drop-offs_z / drop-offs in all CRZ zones` | 2025 ride-hailing; `q_z` = share of zone z's area inside the map |
| 5 | `OI(h) = α·oi(h)`, `IO(h) = β·io(h)` | `oi`, `io` = 2025 ride-hailing drop-offs into / pick-ups out of the map per weekday hour (q-weighted) |
| 6 | `Σ_h OI = Σ_h IO` ⇒ `β = α·Σoi/Σio` | every car that parks also leaves (daily closure) |
| 7 | `α = argmin Σ_h (N(h) − (OI(h) − IO(h)))²` = `(N·u)/(u·u)` with `u = oi − (Σoi/Σio)·io` | one-parameter least squares over the whole day |
| 8 | `II(h) = ρ(h)·(OI(h) + IO(h))`, `ρ(h) = ii(h)/(oi(h)+io(h))` | 2025 ride-hailing internal share |
| 9 | `OO(h) = C_in(h) − OI(h)`, `C_out(h) = OO(h) + IO(h)` | through traffic is what is left |

Fitting α over the whole day (not hour by hour) matters: hour by hour, `OI − IO = N` and `OI/IO = oi/io` would
divide by `oi/io − 1`, which is ≈ 0 around noon.

Zone shares used (`q_z`, area inside the bbox): Battery Park 1.00, Financial District South 0.99,
Financial District North 0.96, World Trade Center 0.57, Battery Park City 0.33, Seaport 0.32.

#### Worked example (weekday, Jan–Jun 2026 MTA, 2025 ride-hailing; `data/sumo/demand/targets_weekday.csv`)

Fitted once for the whole day: **σ = 0.0505** (5% of CRZ drop-offs are in our map), **α = 1.458**,
**β = 1.348**, R² of the net-flow fit = 0.42.

At **08:00–09:00**:

1. Boundary inflow: tunnel observed 2,177 + the other 18 entries (calibrated West St / FDR, class rates
   elsewhere) → **C_in = 10,030**.
2. CRZ: I = 30,969 entering, O = 25,607 leaving → net +5,362 cars accumulating below 60 St.
3. Our map: N = 0.0505 × 5,362 = **+271** more arrivals than departures.
4. Ride-hailing 2025 at 8h: oi = 502 drop-offs into the map, io = 356 pick-ups out.
5. OI = 1.458 × 502 = **733** cars arrive and park; IO = 1.348 × 356 = **480** parked cars leave
   (OI − IO = 252, close to N = 271).
6. II = ρ × (733 + 480) with ρ = 0.034 → **42** internal trips.
7. OO = 10,030 − 733 = **9,297** through cars; C_out = 9,297 + 480 = **9,778** cars leave the map.
8. Per entry edge, each type is split in proportion to that edge's inflow. E.g. the tunnel (2,177 in):
   2,177 × 733/10,030 = 159 of its cars park in the map and 2,018 drive through.

| hour | C_in | OO | OI | IO | II | C_out | N (CRZ-scaled) |
|---|---|---|---|---|---|---|---|
| 03h | 1,296 | 1,223 | 73 | 79 | 4 | 1,302 | +58 |
| 08h | 10,030 | 9,297 | 733 | 480 | 42 | 9,778 | +271 |
| 13h | 9,231 | 8,785 | 445 | 468 | 23 | 9,253 | −208 |
| 18h | 9,744 | 9,153 | 592 | 745 | 35 | 9,898 | −123 |
| **day** | **172,274** | **161,596** | **10,678** | **10,678** | **523** | | |

So about **94% of the cars crossing the boundary are through traffic**, and about 10,700 cars per weekday park
in the map.

![demand](docs/img/demand_weekday.png)

### 4.5 How long cars stay parked (`sim/demand/parking.py`)

Each car arriving in hour k is a **commuter** with probability w(k) (log-normal dwell, median μ_c) or a
**visitor** (log-normal, median μ_v). Departures are the arrivals spread out by dwell time, wrapping around
midnight:

```
IO_model(h) = Σ_k OI(k) · [ w(k)·P_c((h−k) mod 24) + (1 − w(k))·P_v((h−k) mod 24) ]
P_x(j) = P( floor(U + D_x) = j ),  U ~ Uniform(0,1) (arrival minute), D_x = dwell in hours
```

w(k) takes one value per block (night 0–4h, morning 5–10h, midday 11–15h, evening 16–23h). For every
(μ_c, μ_v) on a grid, the four w values are fitted by bounded least squares to the IO(h) target from 4.4;
the best grid point is kept.

Result: **μ_c = 6 h**, **μ_v = 15 min**, w = night 0.77, morning 0.48, midday 0.48, evening 0.13,
R² = 0.97. Over the day 10,677 parking cars are generated; at most 1,797 background cars are parked at the
same time.

The **wrap-around** handles overnight parking: a car that arrives at 20:00 and stays 11 h is written as two
SUMO vehicles: one that drives in at 20:00 and stays parked until the end, and one already parked at
00:00 that leaves at 07:00. That makes "everyone who parks also leaves" hold exactly. 664 cars are
overnight parkers.

Caveats: μ_c is only loosely identified (it moved from 10 h to 6 h as more 2025 months were added), and the
ride-hailing pick-up curve peaks in the evening (leisure), which pulls commuter dwell down.

### 4.6 Where they park and where internal trips go

* **Parking spots**: one `parkingArea` per interior street edge (282 edges, primary to residential, ≥ 25 m),
  off the road, capacity = max(kerb length / 6.5 m, 1.2 × the peak occupancy the schedule puts there).
  Each edge belongs to the taxi zone containing its midpoint.
* **Which spot** a car arriving in hour k parks at: `P(edge e) ∝ drop-offs_z(k) · q_z · length_e / L_z`
  (z = zone of e, L_z = street length of z inside the map). Busy ride-hailing zones at that hour attract more
  parking, spread along their streets by length.
* **Which entry / exit**: entry ∝ that edge's inflow at arrival hour; exit ∝ exit weight at departure hour
  (MTA southbound count for the tunnel, class rate otherwise). Entry and exit are independent.
* **Internal trips**: drawn from 2025 ride-hailing trips with both ends in the study zones at that hour
  (keeping the minute); each end is accepted with probability q_z, then placed on a street of its zone with
  probability ∝ length. The car pulls out from the kerb (speed 0) and disappears on arrival.

Example vehicles from `data/sumo/demand/local.rou.xml`:

```xml
<!-- enters West St 08:00:02, parks 6 h 18 min near Rector St / Trinity Pl, then leaves via Cedar St -->
<vehicle id="park2180" type="bg_park" depart="28801.60">
    <route edges="… West St … Albany St … Greenwich St … Rector St … Trinity Pl … Cedar St"/>
    <stop parkingArea="pa_-226193905#1" duration="22694"/>
</vehicle>
<!-- overnight parker on South St, leaves at 00:11 onto the FDR -->
<vehicle id="park10295n" type="bg_park" depart="1.50" departPos="0" departSpeed="0">
    <stop parkingArea="pa_-1334230709" until="675"/>
</vehicle>
```

### 4.7 Through traffic (`sim/demand/through.py`)

For every (entry, exit) pair except immediate U-turns, `duarouter` makes 3 candidate paths with edge travel
times randomly scaled by 1–2. SUMO's `routeSampler.py` then picks how many cars use each candidate so that,
per hour, entry edge b sees `in_b(h) × OO(h)/C_in(h)` cars and exit edge b' sees `OO(h) × w_b'(h)/Σw`.
It places **140,452 through vehicles per day vs the 161,596 target (87%)**: many paths pass several counted
edges (e.g. along West St), so one car fills more than one target. The OO numbers in 4.4 are therefore an
upper bound on what is simulated. In total a weekday has ~151k vehicles: 140,452 through, 10,281 parking
(including overnight halves) and 477 internal.

### 4.8 What changed from the first version

| First version | Now |
|---|---|
| Every car drove entry → exit | Through, parking (same car in and out, with a dwell time) and internal trips |
| Tunnel volume assumed (2 lanes × 600) | Tunnel observed hourly from MTA, both directions (≈ 2× higher at peak) |
| Exits got their own assumed rates | Exit volumes derived: `C_out = OO + IO` |
| No morning-in / evening-out difference | Parking arrivals peak 8–9h, departures 17–21h, from CRZ net flow + ride-hailing shapes |
| Fixed routes | Fixed routes (rerouting was tried and removed: it amplified jams) |

---

## 4b. Signal controller (step 4, `rl/`)

The GNN controller works through an interface, `rl/contract.py`. `rl/sumo_env.py` presents the shared
TraCI loop (`sim.control.Episode`, with `sim.rides.Fleet` bound for fleet scenarios) through it without
changing the loop; `rl/fake_env.py` (2×3 grid, point queues) implements the same interface for fast tests.

| File | Role |
|---|---|
| `rl/contract.py` | **Shared interface**: graph (lights, upstream→downstream edges, approaches, phases), observation, action mask, `reset(scenario_id, seed)` / `step(actions)`, variants, reward |
| `rl/fake_env.py` | synthetic env implementing the contract |
| `rl/sumo_env.py` | adapter for `sim.control.Episode`: 45 controlled signals as nodes, 114 signal-to-signal edges found by walking ≤ 4 road edges downstream, incoming lanes as approaches (≤ 11), cycle greens as phases (≤ 3); route channels from each vehicle's remaining route at free-flow speed (fleet = `fleet.assigned_vehicle_ids()`) |
| `rl/baselines.py` | fixed cycle and max-pressure, acting only on the Observation |
| `rl/model.py` | approach encoder → 2 edge-aware attention layers (separate forward / reverse relations) → per-phase actor scores + centralised critic; `use_graph=False` = no exchange between lights |
| `rl/ppo.py` | shared-parameter PPO (joint log-prob = sum over lights), GAE, route-noise option |
| `rl/train.py`, `rl/evaluate.py` | training (`runs/<name>/`) and evaluation on fixed seeds 0–9 (training uses seeds ≥ 1000) |
| `tests/test_rl.py` | messages follow edge direction, mask applied before sampling, padding ignored, variants hide route channels, PPO update runs |

Key conventions: action 0 = keep green / wait, action k = request green phase k−1; the environment runs
yellow + all-red and minimum green, and during a transition only action 0 is legal. On SUMO, `Episode` only
allows advancing to the next green of the cycle, so the mask unmasks just that phase and the adapter sends
`ADVANCE`. Route channels are
vehicles expected at each approach in 0–30, 30–60, 60–120 s, split fleet / background; `traffic` sees
none, `fleet_routes` the fleet's, `all_routes` both. All variants have identical input sizes. Reward =
−(fleet waiting + λ · background waiting) per interval.

```bash
.venv/bin/python -m pytest tests/test_rl.py -q
.venv/bin/python -m rl.train --env fake --variant fleet_routes --iters 300
.venv/bin/python -m rl.evaluate --policies fixed maxpressure runs/fake_fleet_routes_s0

# SUMO (activate .venv so `sumo` is on PATH); training uses random 30-min windows in [--start, --end]
# (default 06:30-10:00). Whole-day training needs scenarios prepared with --end 86400.
S=data/sumo/demand/scenarios/2026-03-18          # from python -m sim.rides prepare --end 86400 / calibrate
python -m rl.train --env sumo --variant fleet_routes --scenarios $S --window-s 1800 --start 0 --end 86400 \
    --demand-range 0.4 0.6 --iters 200 --ckpt-every 50 --resume
python -m rl.evaluate --env sumo --policies webster maxpressure runs/sumo_fleet_routes_s0 \
    runs/sumo_fleet_routes_s0/ckpt/policy_00100.pt --scenarios $S --seeds 1 --window-s 1800 --start 0 --end 86400
```

Training options added for the multi-day runs:

* `--start/--end` (both `rl.train` and `rl.evaluate`): range the 30-min windows are drawn from, in seconds
  after midnight (quarter-hour starts). The adapter refuses a fleet scenario prepared to an earlier `--end`
  than the episode needs (it would have no fleet requests after that time).
* `--demand-range LO HI`: background demand fraction drawn uniformly per episode from the episode seed
  (window choice unchanged). For fleet scenarios it is relative to the prepared scale (0.5) and only scales
  the background routes through SUMO `--scale`; the TLC fleet requests are inserted through TraCI and stay as
  sampled. The drawn value is logged as `demand` in `log.csv`. Evaluation keeps the fixed prepared scale.
* `--ckpt-every N` keeps `runs/<name>/ckpt/policy_<iter>.pt` for checkpoint selection on validation days;
  `rl.evaluate` accepts these `.pt` files as policies.
* `--resume`: `policy.pt` now also stores the optimiser, iteration and sampler state, so a run that hit a
  time limit continues where it stopped (appending to `log.csv`).

**Days.** `data/splits/` holds 83 training weekdays (Jan–Apr 2026), 20 validation (May: λ, checkpoints)
and 21 test (June: final table only); 1 Jan, 19 Jan, 16 Feb, 25 May and 19 Jun are removed. More days cost
nothing in training time (it depends on iterations, not days) but add little variety on their own: the
background is one median weekday, so only the ~10k TLC requests per day differ. The per-episode demand draw
adds background variety; per-day background volumes from MTA hourly counts are the next step if test
results look too good, and `--surge` scenarios can serve as unseen conditions.

**Memory fix.** `Roads.path` used a class-level `@lru_cache`, which keys on `self` and kept every `Roads`
(with its whole sumolib network) alive, and `load_zones` never closed its shapefile. Because the adapter
calls `Fleet.open` at every reset, a training process grew by ~7.5 MB per episode and was OOM-killed at
8 GB after ~240 iterations. The cache is now per instance and the shapefile is closed (route results unchanged).

Adapter check: through `rl.evaluate --env sumo`, Webster and Olivier's max-pressure reproduce the step-2
table exactly (393,281 and 350,030 stopped vehicle-seconds; 14,667 and 14,666 arrivals). Cost on SUMO:
~7 s warm-up per episode, ~0.03 s per decision (traffic) to ~0.1 s (all routes, fleet scenario); a 5-min
training episode takes ~20 s. Whole-day 30-min episodes take 1–3 min (the Webster warm-up from midnight
grows with the window start). No SUMO policy has been trained to convergence yet; the first multi-day runs
are described in section 4c.

First fake-env result (300 iterations ≈ 4 min each, **one training seed**, 10 eval seeds, mid demand,
waiting in vehicle-hours): fixed cycle 10.3, max-pressure 4.7, GNN `traffic` 5.2, `fleet_routes` 5.1,
`all_routes` 4.7, `fleet_routes` without graph 5.0. This only shows that the pipeline learns (fixed cycle →
max-pressure level); differences between variants are within noise on a toy env and say nothing yet.

### 4c. Running on Stanford Sherlock (`scripts/sherlock/`)

Login nodes are only for editing and submitting; everything below runs as Slurm jobs, submitted **from the
repository root**. Generated data (`data/sumo/demand`, `runs`) live on `$GROUP_SCRATCH/$USER/traffic` and are
symlinked into the repo (scratch is purged after 90 days without modification: everything there is
regenerable, and `train.sbatch` copies finished runs to `$GROUP_HOME/$USER/results`).

```bash
bash scripts/sherlock/setup_dirs.sh                 # scratch dirs + symlinks (login node, once)
a=$(sbatch --parsable scripts/sherlock/install_env.sbatch)              # conda env in $GROUP_HOME/$USER/envs/traffic
b=$(sbatch --parsable --dependency=afterok:$a scripts/sherlock/smoke_test.sbatch)   # one day end to end, ~11 min
c=$(sbatch --parsable --dependency=afterok:$b scripts/sherlock/prep_month.sbatch)   # 124 whole-day scenarios, ~1.5 h
ITERS=1000 sbatch --dependency=afterok:$c scripts/sherlock/train.sbatch            # 4 variants; resubmit to continue
```

* **Environment.** Sherlock has glibc 2.17 and no SUMO module. `install_env.sbatch` takes the scientific
  stack from conda-forge (pip would build pyarrow from source), torch 2.5.1 CPU (the last manylinux2014
  wheel) and `eclipse-sumo` 1.28.0 (manylinux2014 wheel, the version the tables above were measured with),
  plus `xorg-libxrender` and `libgl`, which the `sumo` binary links. `env.sh` puts the env's `lib/` on
  `LD_LIBRARY_PATH`; that shadows the system libcurl, so downloads run under `env -u LD_LIBRARY_PATH`.
* **Smoke test (3 Dec 2026, 2026-03-18).** 9/9 tests; background build 53 s; whole-day prepare 7 s +
  calibrate 2 min 11 s (10,689 requests, 10,647 fleet insertions, all matched); 2 PPO iterations 52–116 s
  each. A whole day at **60%** background (`--scale 1.2` on `balanced.sumocfg`) inserted 77,963 vehicles,
  0 waiting to enter at the end, mean waiting time 27 s, so the top of the demand range does not gridlock.
* **Training runs** (`train.sbatch`, one array task per variant, 2 CPUs / 8 GB each): `big_traffic`,
  `big_fleet_routes`, `big_all_routes`, `big_fleet_routes_nograph`; 83 training days, whole-day windows,
  demand 0.4–0.6, 2 episodes per iteration, checkpoints every 50 iterations. On Sherlock an iteration takes
  ~4–5 min, so 1,000 iterations need about two 48 h jobs (`--resume`). The first submission was restarted at
  iterations 203–238 after the memory fix (4b).

### 4d. Cruise fleet (~50% ride-hailing), parallel training, validation and June test (Dec 2026)

The `big_*` runs had only ~12–17% ride-hailing on the road and took 48 h+ for 1,000 iterations. This round
changes the scenario and the training loop.

**Scenario (`sim/rides/cruise.py`, `sim/rides/venues.py`).**
* **Persistent drivers that cruise.** Ride-hailing (`fleet_hvfhv`) and yellow (`fleet_yellow`) drivers are
  vehicles that stay online for hourly shift targets: idle drivers drive to a curb spot (weighted by where
  pickups happen at that hour), wait parked, and move on; they are dispatched to the nearest request, drive
  the passenger, and cruise again. Targets are restricted to the strongly connected core of the network.
* **~50% of on-road vehicles are ride-hailing** at the same total load as the 50% background reference:
  the background is thinned per hour (`background_keep`, ~0.25 of full demand) and the hourly driver
  counts are fitted by `calibrate` (`data/sumo/cruise_calibration.json`). Check on 2026-05-13: share 0.43–0.55
  over the day (0.48–0.53 from 05:00), total 0.85–1.08 of the reference.
* **Hourly snapshots** at background levels 0.8 / 1.0 / 1.2 (`snapshot`): an episode loads the SUMO + fleet
  state of the last full hour instead of warming up from midnight (reset 7 s instead of 48 s, same metrics).
  `repair` adds embedded routes that SUMO leaves out of saved states with `--scale > 1` (copies like
  `park6170.1` whose original already left); without it ~1 in 16 training episodes failed to load.
* **Venue events** are generated at runtime: 200–1,000 requests over 15–30 min at a venue (Beta-shaped
  timing, destinations from that zone's TLC trips). Training venues: Whitehall ferry, Battery Park City;
  held out for the test: Pier 11 / Wall St.

**Training (`rl/parallel.py`, `rl/train.py`).** 16 SUMO worker processes collect 16 episodes per iteration
(30-min windows anywhere in the day, level drawn from 0.8/1.0/1.2, an event in 25% of episodes); 60–120 s per
iteration depending on the node, ~4–6 h for 175–300 iterations instead of days. New options:
`--workers`, `--demand-levels`, `--event-prob`, `--no-snapshots`, `--optimizer {adam,adamw}`,
`--weight-decay`. Reward per 5-s step: −(ride-hailing stopped time + λ · background stopped time) /
(lights × 5 s), λ = `--lambda-bg`.

```bash
sbatch scripts/sherlock/prep_cruise.sbatch                  # 124 days: prepare + snapshots (62-task array)
ITERS=300 sbatch scripts/sherlock/train_cruise.sbatch       # 4 variants, Adam, λ = 1
ITERS=200 sbatch scripts/sherlock/train_lambda.sbatch       # fleet_routes, AdamW, λ = 0.5 / 1 / 2
ITERS=175 sbatch scripts/sherlock/train_final.sbatch        # other variants with the chosen setting
POLICIES=list.txt sbatch --array=0-N scripts/sherlock/validate.sbatch   # May validation, one policy per task
POLICIES=list.txt sbatch --array=0-23 scripts/sherlock/test.sbatch     # June test, policy x condition
```

**Validation (May, `rl/validate.py`).** 20 days × 4 windows (08:00, 12:30, 17:30, 22:00) × {no event,
600-request event at a training venue}, background level 1.0, fixed seeds: 160 identical episodes per policy.
Metric: total stopped vehicle-hours (ride-hailing + background). Used to choose the optimizer, λ and the
checkpoint on `fleet_routes` (learning rate not tuned, 3e-4):

| fleet_routes, May | Total stopped veh-h | vs Webster |
|---|---|---|
| AdamW λ = 2, iter 175 (**chosen**) | 17.1 | −31% |
| AdamW λ = 0.5, iter 200 | 17.4 | −30% |
| AdamW λ = 1, iter 200 | 17.5 | −29% |
| Adam λ = 1 (`cruise_fleet_routes`), best iter 150 | 19.3 | −22% |
| Webster / max-pressure | 24.7 / 30.9 | 0 / +25% |

AdamW vs Adam at λ = 1: −1.75 ± 0.14 veh-h (paired); λ = 2 vs 1: −0.43 ± 0.11 (one seed each, so the λ
ranking is weak). The other variants were then trained once with AdamW, λ = 2, 175 iterations (seed 0).

**June test (21 days × 4 windows = 84 episodes per condition, run once).** Total stopped vehicle-hours,
paired change vs Webster:

| Policy | Normal | Event, training venue | Event, Pier 11 (unseen) | Surge 6× |
|---|---|---|---|---|
| fleet_routes | **17.7** (−30%) | **17.7** (−32%) | 14.7 (−48%) | 143.6 (+20%) |
| fleet_routes, no graph | **17.7** (−30%) | **17.7** (−32%) | **14.3** (−50%) | 155.6 (+30%) |
| all_routes | 19.4 (−23%) | 19.2 (−27%) | 15.9 (−44%) | 147.1 (+23%) |
| traffic | 24.6 (−2%) | 26.0 (−1%) | 18.7 (−34%) | **107.3** (−11%) |
| Webster | 25.1 | 26.1 | 28.4 | 120.0 |
| max-pressure | 29.7 (+18%) | 33.0 (+27%) | 23.8 (−16%) | 111.7 (−7%) |

Paired standard errors are 1–5 percentage points. Surge = every ride request in the window copied to 6×
over the whole map (far outside training); an event = 600 extra requests at one venue over 20 min.
* Ride-hailing routes are what helps: `fleet_routes` −30% vs `traffic` −2% on normal days, better than
  Webster in 84/84 episodes; both ride-hailing (16.9 → 11.3 h) and background (8.3 → 6.4 h) gain.
* It carries over to the unseen venue (−48%). The graph adds nothing measurable (`fleet_routes` = no graph);
  routes of all cars are worse than ride-hailing routes alone.
* Route-aware models fail under the 6× surge (worse than Webster in 80–90% of episodes); `traffic` and
  max-pressure are robust there. Adding surges to training is the obvious next step.
* Pickup waits barely depend on the signals (~250 s normal, ~600 s with events): drivers are the limit.

**Results and reproduction (`results/cruise/`).**
* `val/`, `test/<condition>/`: one row per episode and policy; the tables above come from
  `python tools/val_summary.py results/cruise/val` and `python tools/test_summary.py results/cruise/test`.
* `runs/<name>/`: `config.json` (all training arguments) and `log.csv` (one row per iteration) for the 10
  runs (`cruise_*` Adam λ = 1; `lam_adamw_*` λ study; `final_*` other variants), and `policy_00175.pt` for the
  four tested models (`lam_adamw_2` is `fleet_routes`).
* `policies/`: the exact policy lists given to `validate.sbatch` / `test.sbatch`.

To re-run the test from the committed models (after `prep_cruise.sbatch` has built the days):

```bash
for r in lam_adamw_2 final_traffic final_all_routes final_fleet_routes_nograph; do
  mkdir -p runs/$r/ckpt && cp results/cruise/runs/$r/policy_00175.pt runs/$r/ckpt/; done
POLICIES=results/cruise/policies/test.txt sbatch --array=0-23 scripts/sherlock/test.sbatch
```

Retraining uses the scripts above with seed 0 (episode seeds, SUMO and PPO are seeded). Results are not
guaranteed bit for bit (multithreaded PyTorch updates), and the `cruise_*` runs were trained before the
snapshot `repair`, when ~1 in 16 episodes failed to load and was skipped, so retraining them today gives a
slightly different run.

---

## 5. Validation data held out

* **Pearl St at Beekman St** (the only DOT count station in the map, 2024): compare simulated hourly counts.
* **DOT speed links** on the tunnel and West St: compare simulated travel times.

Neither is used to build demand, so they are honest checks. Not run yet: they only make sense once the
network stops gridlocking.

---

## 6. Assumptions to keep in mind

1. Ride-hailing data describes when **passengers** travel, not when cars park; it supplies shapes, scaled to
   CRZ counts. The net-flow fit is only R² = 0.42 (ride-hailing has a late-evening leisure peak).
2. CRZ **outflow** is not observed; it is the two tunnels' outbound shape with daily total = inflow.
3. σ assumes cars park where ride-hailing riders are dropped off.
4. Through traffic = C_in − OI inherits the error of the **assumed per-lane rates** on the 26 non-tunnel
   entries. This is now the largest uncertainty and probably too high on West St / FDR.
5. Signal timings are Webster fixed-time plans, not NYC DOT plans. Parked cars do not block lanes (no
   double parking). No pedestrians, buses or trucks yet.
6. **VTC/taxi share.** The explicit service fleet follows the sampled TLC demand, with simulated
   deadheading before pickups. In the default episode, 50% is the scale applied to both underlying
   road demand and TLC requests. A separate assumption that 50% of vehicles are taxis or ride-hailing
   vehicles would also require estimating cruising and through traffic. That share can be tested as
   a future sensitivity scenario.

---

## 7. Current status, known problems and history

### Current status (measured 2 Dec 2026)

Weekday, current network and demand, rerouting off, `time-to-teleport` 300 s, `sumo -c
data/sumo/background_weekday.sumocfg --scale S --end E --duration-log.statistics`:

| Demand | Window | Cars inserted | Waiting to enter at end | Teleports | Mean waiting time per trip | Mean time lost per trip |
|---|---|---|---|---|---|---|
| **50%** | 00:00–12:00 | 30,442 | **0** | **0** | 27 s | 45 s |
| **50%** | full day | 75,605 | **0** | **0** | 29 s | 48 s |
| 100% | 00:00–12:00 | 60,884 | 0 | 33 (28 yield, 4 jam, 1 collision) | 60 s | 100 s |
| 100% | full day | 123,342 | 27,868 | 7,854 (4,520 jam, 2,863 yield, 468 wrong lane) | 325 s | 369 s |

* **50% is clean for the whole day** and is the scenario to use for controller experiments now. With the TLC
  fleet balanced in, 60% background is also clean for the whole day (section 4c), so RL training draws 40–60%.
* **100% works until ~15:00**, then West St southbound collapses (below). The 100% morning view
  (`weekday_morning.sumocfg`, 06:30–10:00) is fine.
* Every table further down is **history**: each is from the round it describes, on an older network or
  demand, and is superseded by this one. Full `tools/diagnose.py` / `tools/timeline.py` logs from those rounds are kept locally in `archive/logs/` (not in git).

### History (newest first)

**Afternoon at 100%.** Isolation 00:00–18:00: through traffic alone 6 teleports, parking + internal
alone 0, both together 634, so it is an interaction / total-load effect. First edge to fill and stay full
(occupancy > 50% for the rest of the run): **15:00, the 1-lane U-turn loop around the underpass portal**
(`46116170#0`, West St SB → NB), then at 15:15 West St southbound all the way north, West Thames St, then
Battery Park City and Broadway. Tried, none fixed it:

| Change | Full day, waiting at midnight |
|---|---|
| baseline | 27,868 |
| p_local 0.5 → 0.3 | 38,659 (reverted) |
| time-of-day signal plans am/md/pm | 38,640 (kept as `--tod-plans`, off) |
| no kerb parking on primary/secondary roads | 28,708 (reverted) |
| interior targets minus parking-layer traffic | 27,868 (kept: more correct, neutral) |
| drop through routes > 2.5× straight-line + 300 m | 72,348 (reverted, `drop_detours` kept unused) |

Observed DOT speeds (weekday medians, `dot_speeds_2026H1_study_links.parquet`) show the real corridor **is**
congested at these times but keeps moving: West St SB → tunnel portal 19 mph at 07h, **9–10 mph at 16–17h**;
tunnel inbound 27–34 mph, **12–16 mph at 16–18h**. The simulation gets where and when right but turns heavy
traffic into gridlock. Until that is fixed, use **00:00–15:00** windows (0 waiting at 100% by noon) for experiments.

**80% → 100% (morning).** Timeline at 80% showed the east side failing first at the South St ↔ FDR ramps:

1. **U-turn trips removed.** ~270 veh/h at 07–08h came down the FDR, left at South St and got straight back on
   the FDR the other way (routeSampler allowed every entry/exit pair except an immediate U-turn). Candidate
   routes now skip pairs on the same named road whose entry and exit are < 150 m apart (`through.uturn_pair`).
   Daily demand drops from ~65k to ~61k vehicles by noon; count match 85% (was ~89%).
2. Two more 0 m ramp merges (FDR SB off-ramp onto South St; South St on-ramp into the FDR weave) → `zipper`.

| Demand (00:00–12:00) | Waiting at noon | Teleports | Time lost per trip |
|---|---|---|---|
| 60% | 0 | 0 | 48 s |
| 80% | 0 | 2 | 55 s |
| 90% | 0 | 9 | 64 s |
| **100%** | **0** | **45** | **104 s** |

**The full day at 100% still fails in the afternoon** (27,863 waiting at midnight, 8,171 teleports). Afternoon
timeline: from 12:00 the 1-lane tunnel → Edgar St ramp (p_local = 0.5, ~650–780 veh/h) runs at 60–67%
occupancy, Whitehall St / Broadway around Bowling Green fill from ~14:00, and West St southbound collapses at
~15:45 (outbound peak, tunnel southbound 2,411 veh/h at 15h). Tried and reverted: p_local = 0.3 (38.7k waiting:
pushes more tunnel traffic onto West St north) and time-of-day signal plans am/md/pm (38.6k; kept as
`--tod-plans`). `weekday_morning.sumocfg` now runs at 100% from a 06:30 snapshot.

**West St at Albany St (zoom request 12).** The screenshot shows West St northbound with 3 straight
lanes + a right-turn lane and **no left-turn arrow**; the network allowed a left turn into Albany St from the
inner lane, which blocked it while waiting for gaps in 5 southbound lanes. Removed (`connections.con.xml`).

| Demand (00:00–12:00) | Waiting to enter at noon | Teleports | Time lost per trip |
|---|---|---|---|
| 50% | **0** | **1** | **46 s** |
| 60% | **0** | **1** | **50 s** |
| 80% | 14,293 | 3,517 | 462 s |
| 100% | 25,852 | 4,926 | 689 s |

**Tunnel destination split.** Nothing in the data said where tunnel cars go after the tunnel, and
routeSampler sent 59% of them left across West St towards the FDR. Now the three tunnel ramps (each fed only by
the tunnel) get hourly targets in `sim/demand/targets.py` + `through.py`:

| Ramp | Target (veh/h, all tunnel traffic T(h) = MTA northbound count) |
|---|---|
| left at Ward St → underpass → FDR (`1230733695#0`) | T · f(h) · p_fdr |
| onto West St northbound (`22927903`) | T · [f(h)(1 − p_fdr) + (1 − f(h))(1 − p_local)] |
| Edgar St → Trinity Pl / Greenwich St (`46166213`) | T · (1 − f(h)) · p_local |

f(h) = MTA "excluded roadway" share for the Hugh L. Carey Tunnel (trips that stayed on West St / FDR only,
17–39% by hour, observed). **p_fdr = 0.2 and p_local = 0.5 are assumptions** (`--tunnel-fdr-share`,
`--tunnel-local-grid-share`): Brooklyn → East Side traffic mostly uses the bridges; half of the grid-bound
traffic is assumed to enter the grid inside the map. At 08h: 124 → FDR, 1,274 → West St north, 779 → grid
(was 1,288 → FDR).

| Demand (00:00–12:00) | Waiting to enter at noon | Teleports | Time lost per trip |
|---|---|---|---|
| 50% | **0** | **0** | **48 s** |
| 60% | 3,488 | 1,026 | 177 s |
| 80% | 20,386 | 3,877 | 766 s |
| 100% | 30,847 | 4,800 | 938 s |

Next bottleneck (timeline at 60%): West St **northbound at Albany St**, the last signal before the map edge,
now carrying most tunnel traffic. Its inner lane shares through traffic with a permissive left turn into Albany
St that waits for gaps in 5 southbound lanes (most "yield" teleports of any junction). Needs imagery: zoom
request `archive/zoom_requests/12_west_st_albany.png`.

**Round "what still breaks at 100%" (`tools/timeline.py`: slowest busy edges per 15 min).** Fixes, in order:

1. FDR on-ramp from South St (0 m, no acceleration lane) and the U-turn loop around the underpass portal joining
   West St NB were plain merges stuck behind yields / a joined signal (West St NB had 17 s of a 127 s cycle):
   both are now SUMO `zipper` junctions (`data/sumo/fixes/nodes.nod.xml`, `--tls.unset 42451375`).
2. West St at Joseph P. Ward St: the 2 tunnel left-turn lanes cross West St **northbound** to reach southbound.
   It was unsignalised (tunnel traffic waited for gaps in ~3,000 veh/h): now a signal (crosswalks + turn-only
   lanes in the screenshot), timed by Webster.
3. Interior DOT counts added as routeSampler targets for through traffic (underpass West St → FDR; Battery Pl
   eastbound at Washington St), so through cars no longer overload the Battery Pl surface route
   (~2,000 veh/h at full demand vs the ~640 veh/h count).
4. Driver behaviour calibrated (`sigma` 0.2, `minGap` 2.0 m, `tau` 1.0 s) in `sim/build_demand.py`.
5. Tried and reverted: 250 m entry stubs (more cars got in and jammed inside).

| Demand (00:00–12:00) | Waiting to enter at noon | Teleports | Time lost per trip |
|---|---|---|---|
| 50% | 1,048 | 23 | 100 s |
| 60% | 2,765 | 8 | 106 s |
| 80% | 22,889 | 3,442 | 789 s |
| 100% | 35,789 | 4,340 | 891 s |

Up to 60% the network itself flows (single-digit teleports); the cars "waiting" are all at the West St SB
entry. **What still breaks above ~65% is a demand assumption, not the network:** at 07–08h routeSampler sends
1,288 veh/h (59% of tunnel traffic) left across West St northbound at Ward St towards the underpass/FDR, which
together with 1,888 veh/h of West St NB through traffic saturates that signal; its queue spreads to Morris St,
the underpass and the tunnel. Nothing in the data fixes where tunnel cars go after the tunnel (exits are filled
by assumed weights). Next step: constrain the tunnel's destination split (e.g. MTA "excluded roadway" share =
trips that stay on West St/FDR; the rest into the grid or north on West St).

**Previous (zoom requests 10 + 11 applied, rerouting off), midnight → noon:**

| Demand | Waiting to enter at noon | Teleports | Mean time lost per trip |
|---|---|---|---|
| 50% | **0** | **1** | **90 s** |
| 100% | 35,580 | 5,439 | 1,013 s |

Fixes from the screenshots (`data/sumo/fixes/edges.edg.xml` + `connections.con.xml`, each commented):
West St northbound just north of Battery Pl has 2 lanes, not 1 (Battery Pl westbound right-turn-only lane
feeds its right lane, Battery Pl eastbound left turn its left lane); the tunnel exit joins West St southbound
at Joseph P. Ward St with 2 lanes that get their own lanes (West St SB becomes 3 + 2 = 5 lanes, the tunnel
lanes lead into the underpass). At 100% the network still saturates, starting at the tunnel / West St at
Morris St; 50% is now a clean, data-shaped scenario for watching and for first controller experiments.

**Isolation.** Runs from 00:00 to 09:00 (`data/sumo/demand/isolate/`), splitting the demand into
through traffic and parking + internal trips, with and without rerouting, then following the first edge to
slow down in a 15-min timeline. Findings, in order:

1. Parking + internal trips alone at 100%: no problem (0 waiting). Through traffic alone breaks the network.
2. Rerouting makes jams much worse (50% everything: 510 teleports without, 5,991 with).
3. First seed: the tunnel ramp onto West St southbound overlapped West St's lanes and had to yield to
   ~2,700 veh/h → own lane added (`connections.con.xml`). Small effect on its own.
4. **Main seed: `--tls.join` merged the three Battery Pl / West St signals into one 125 s, 6-phase program**,
   giving the West St surface lanes 8 s of green (~230 veh/h). They jammed from 04:15. Your screenshots show
   separate signals, so they are now excluded from joining (`--tls.join-exclude`): that approach gets 114 s.

| Run (00:00–09:00) | Before the Battery Pl split | After |
|---|---|---|
| Through only, 50% | 2,919 waiting, 1,012 teleports | **180 waiting, 89 teleports** |
| Everything, 50% | 3,797 waiting, 1,571 teleports | **0 waiting, 44 teleports**, 112 s lost per trip |
| Everything, 100% | 22,331 waiting, 7,237 teleports, 2,262 s lost | 16,102 waiting, 3,290 teleports, 350 s lost |

At 100% the next seeds are (a) the tunnel → West St SB ramp, whose 3 lanes squeeze into the one added lane,
and (b) a 1-lane connector on West St northbound just north of Battery Pl (OSM way 413203693), through which
all northbound surface traffic funnels. Both need lane counts from imagery (zoom request 03 / 01).

**Earlier round (bus lanes, Webster timing, lane fixes, boundary stubs, weave fix):**

| Demand | Still waiting to enter at noon | Teleports | Mean time lost per trip |
|---|---|---|---|
| 50% | 11,682 | 5,991 | 1,244 s |
| 100% | 38,459 | 10,680 | 1,536 s |

The boundary stubs made 50% **worse** (it was flowing before): with real exits, routeSampler now places
152k instead of 127k through vehicles, and West St traffic now passes the Albany St signal. Demand through
the Battery Park Underpass matches the DOT count (1,455 vs ~1,450 veh/h at 07–08h), so the volume there is
right; the collapse starts at about 06:15 on the FDR eastbound leaving the underpass and on West St
northbound near Albany St. `weekday_morning.sumocfg` (50%) therefore no longer runs cleanly.

Previous round, midnight → noon, weekday, with rerouting (signal fix + calibrated entries + no duplicate entries):

| Demand | Still waiting to enter at noon | Teleports | Mean time lost per trip |
|---|---|---|---|
| 50% | 0 | 147 (134 "yield") | 117 s |
| 100% | **25,934** | **6,828** | 945 s |

Calibration lowered daily boundary inflow from 235,598 to 169,549 and routeSampler now reaches 92% of
the counts and ~127k of the 159k through vehicles (was 61%). The full-demand gridlock is unchanged: the
observed tunnel traffic (2,177 veh/h) backs up from the West St junctions just north of the tunnel exit
(lane connections inside the tunnel are fine), so the remaining problem is junction geometry / lane use, which
needs ground truth: see `archive/zoom_requests/` (one PNG per junction with the questions to answer).

History:

| Demand | Network | Still waiting to enter at noon | Teleports | Mean time lost per trip |
|---|---|---|---|---|
| 50% | before signal fix | 0 | 204 (174 "yield") | 108 s |
| 50% | after `fix_tls.py` | 0 | 174 (154 "yield") | 97 s |
| 100% | before signal fix | **26,538** | **6,613** | 911 s |
| 100% | after `fix_tls.py` | **27,360** | **7,173** | 937 s |

The signal fix helps a little at 50% and not at 100%: at full demand the West St corridor simply gets more
cars than it can carry, so the queue backs into the tunnel (#1) whatever the signals do.

At 50% the network flows; at 100% it gridlocks from about 06:30. Where it breaks:

| # | Location (lat, lon) | What happens | Picture |
|---|---|---|---|
| 1 | Tunnel portal → West St, 40.70525, −74.01506 | 2,177 veh/h out of the tunnel (observed) queue behind the next junction; 2,588 veh-h of waiting at 100% | `docs/img/tunnel_portal.png` |
| 2 | FDR / Morris St / West St signal, 40.70667, −74.01594 | FDR (via the Battery Park Underpass), West St and Morris St all meet at **one signalised junction**, including a turn FDR → Morris St | `docs/img/sw_corner_west_st.png` |
| 3 | FDR merges near Whitehall / South St, 40.70175, −74.01059 and 40.70206, −74.00976 | queue from #2 backs up the FDR; 3→2 lane drop + on-ramp merge | `docs/img/fdr_south_merges.png` |
| 4 | Battery Pl / West St signals, 40.70482, −74.01651 and 40.70483, −74.01692 | left-turners never find a gap in oncoming traffic ("yield" teleports); the main problem even at 50% | `docs/img/sw_corner_west_st.png` |
| 5 | Water St signals (Hanover Sq/Old Slip, Broad St, John St) | local spillback once the grid fills | — |

What would fix it (needs ground truth, e.g. Apple Maps satellite/Look Around screenshots of #1–#4):

1. **Is there a traffic light where the Battery Park Underpass / tunnel traffic meets West St near Morris St?**
   If the underpass merges into West St without a signal (or is grade-separated), junction #2 is wrong and
   should become a free merge; that alone probably removes #1 and #3.
2. **Lanes and allowed turns** at the tunnel exit and at Battery Pl / West St: how many lanes, which lanes
   turn left/right, is the left turn onto Battery Pl protected (green arrow)?
3. **Which roads the tunnel connects to directly** (West St northbound, FDR via the underpass, Trinity Pl /
   Greenwich St?) — this changes where tunnel traffic can go.
4. **Real signal timings** (NYC DOT does not publish them, but cycle length / phase order can be observed).
5. ~~Lower per-lane rates on West St / FDR~~ Done, and the earlier guess was wrong: the DOT stations at the
   Battery Park underpass show West St southbound is *higher* than assumed (3,539 vs 2,500 veh/h); the
   overload came from counting the same entry three times.
6. Unclear from the screenshots: whether the FDR underpass exit may turn right onto Morris St (the network
   allows it), and lane-level turn arrows. Apple Maps' vector view does not show traffic lights or lane
   arrows; Look Around / satellite views would.

Two configs:

* `data/sumo/background_weekday.sumocfg`: full day from 00:00, 100% demand (gridlocks from ~15:00; add `--scale 0.5` for a clean full day).
* `data/sumo/weekday_morning.sumocfg`: 06:30–10:00 at 100% demand, started from a saved 06:30 state so
  overnight-parked cars are in place. Good for watching. Add `--scale 0.5` for the clean 50% scenario
  (the 06:30 state was saved at 100%, so the first minutes still hold the 100% traffic).

Route and demand files in `data/sumo/demand/` are generated (git-ignored): run `python -m sim.build_demand`.
