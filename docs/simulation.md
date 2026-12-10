# Simulation: network, demand and ride-hailing fleets

This file documents how the Lower Manhattan SUMO scenario is built: data sources, the road network, the
background traffic model with its equations and a worked example, the two ride-hailing fleet models, the
data held out for validation, and the modelling assumptions. Back to the [README](../README.md).

Contents: [SUMO terms](#two-sumo-terms-used-below) ·
[Data](#1-data-what-each-source-is-used-for) · [Network](#2-the-network-scriptsbuild_sumo_netsh) ·
[Background traffic](#3-background-traffic-how-cars-and-their-paths-are-created) ·
[Cruise fleet (final experiments)](#4-cruise-fleet-50-ride-hailing-used-for-the-final-experiments) ·
[Per-trip TLC fleet](#5-per-trip-tlc-fleet-simrides-earlier-scenario) ·
[Held-out data](#6-validation-data-held-out) · [Assumptions](#7-assumptions-to-keep-in-mind) ·
[Network status](#8-network-status-background-only)

### Two SUMO terms used below

* **Rerouting** (`device.rerouting`): each car periodically (e.g. every 120 s) recomputes its fastest
  remaining route using current travel times, like a navigation app. Without it, a car keeps the route it
  was given at departure. Here it is **off**: it sent many cars onto the same detours at once and spread jams.
* **Teleport**: if a car cannot move for `time-to-teleport` seconds (300 s here), SUMO removes it from its
  lane and puts it further along its route, so that one deadlock does not freeze the whole simulation. The
  reason is logged: *jam* (blocked by the car in front), *yield* (waited too long for a gap at a junction),
  *wrong lane* (could not change into the lane its route needs). Teleports are not real behaviour: many
  teleports mean the network or demand is wrong somewhere.
  "Waiting to enter" counts cars that should already have departed but could not, because their entry
  road is full.

---

## 1. Data: what each source is used for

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

## 2. The network (`scripts/build_sumo_net.sh`)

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

## 3. Background traffic: how cars and their paths are created

### 3.1 Four kinds of trips

| Type | From | To | Example | How the path is chosen |
|---|---|---|---|---|
| **OO** through | entry edge | exit edge | West St → tunnel | routeSampler fits hourly counts |
| **OI → IO** parking | entry edge | parking spot, then exit | commuter drives in, parks 6 h, drives out | fastest path (randomised) |
| **II** internal | street inside | street inside | 0.5 mi local trip | fastest path (randomised) |

An "OI" arrival and its later "IO" departure are **the same car**: it enters, parks in a SUMO
`parkingArea` (off the road, occupying a space), waits, and leaves. Routes are **fixed at departure** (no
rerouting): with rerouting on, cars detoured through side streets into the next jam and made gridlock much
worse (see the isolation round in [development_log.md](development_log.md)).

### 3.2 The map boundary

The bbox's west and south sides are water. An **entry edge** is a car road that starts within 40 m of a bbox
side and points inward (its end is ≥ 5 m farther from the side); an **exit edge** is the reverse. After
removing duplicates (4.3) that gives **19 entries and 18 exits**: West St, the tunnel portal, FDR Drive and
ramps, Broadway, Pearl, South St and side streets. Through and parking cars appear only on entry edges, at full speed in the best lane.

### 3.3 How many cars enter at each boundary edge: C_in(h)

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

### 3.4 How many trips of each type (`sim/demand/targets.py`)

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

![demand](img/demand_weekday.png)

### 3.5 How long cars stay parked (`sim/demand/parking.py`)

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

### 3.6 Where they park and where internal trips go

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

### 3.7 Through traffic (`sim/demand/through.py`)

For every (entry, exit) pair except immediate U-turns, `duarouter` makes 3 candidate paths with edge travel
times randomly scaled by 1–2. SUMO's `routeSampler.py` then picks how many cars use each candidate so that,
per hour, entry edge b sees `in_b(h) × OO(h)/C_in(h)` cars and exit edge b' sees `OO(h) × w_b'(h)/Σw`.
It places **140,452 through vehicles per day vs the 161,596 target (87%)**: many paths pass several counted
edges (e.g. along West St), so one car fills more than one target. The OO numbers in 4.4 are therefore an
upper bound on what is simulated. In total a weekday has ~151k vehicles: 140,452 through, 10,281 parking
(including overnight halves) and 477 internal.

### 3.8 What changed from the first version

| First version | Now |
|---|---|
| Every car drove entry → exit | Through, parking (same car in and out, with a dwell time) and internal trips |
| Tunnel volume assumed (2 lanes × 600) | Tunnel observed hourly from MTA, both directions (≈ 2× higher at peak) |
| Exits got their own assumed rates | Exit volumes derived: `C_out = OO + IO` |
| No morning-in / evening-out difference | Parking arrivals peak 8–9h, departures 17–21h, from CRZ net flow + ride-hailing shapes |
| Fixed routes | Fixed routes (rerouting was tried and removed: it amplified jams) |

---

## 4. Cruise fleet (~50% ride-hailing), used for the final experiments

The final training, validation and test episodes (results in `results/cruise/`) use this scenario
(`python -m sim.rides.cruise prepare | snapshot | calibrate | measure | repair`). Earlier rounds used the per-trip
fleet of section 5, which only had ~12–17% ride-hailing vehicles on the road.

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

The hourly fleet sizes and background thinning in `data/sumo/cruise_calibration.json` are committed, so
`calibrate` does not have to be rerun to reproduce the results.

---

## 5. Per-trip TLC fleet (`sim/rides`, earlier scenario)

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

---

## 6. Validation data held out

* **Pearl St at Beekman St** (the only DOT count station in the map, 2024): compare simulated hourly counts.
* **DOT speed links** on the tunnel and West St: compare simulated travel times.

Neither is used to build demand, so they are honest checks. Not run yet: they only make sense once the
network stops gridlocking.

---

## 7. Assumptions to keep in mind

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

7. **Cruise fleet.** In the final scenario (section 4) about half of the on-road vehicles are ride-hailing or
   yellow taxis by construction. This share is a design choice for the experiment (to make route information
   matter), not an estimate of the real share in Lower Manhattan.

---

## 8. Network status (background only)

Weekday, current network and demand, rerouting off, `time-to-teleport` 300 s, `sumo -c
data/sumo/background_weekday.sumocfg --scale S --end E --duration-log.statistics`:

| Demand | Window | Cars inserted | Waiting to enter at end | Teleports | Mean waiting time per trip | Mean time lost per trip |
|---|---|---|---|---|---|---|
| **50%** | 00:00–12:00 | 30,442 | **0** | **0** | 27 s | 45 s |
| **50%** | full day | 75,605 | **0** | **0** | 29 s | 48 s |
| 100% | 00:00–12:00 | 60,884 | 0 | 33 (28 yield, 4 jam, 1 collision) | 60 s | 100 s |
| 100% | full day | 123,342 | 27,868 | 7,854 (4,520 jam, 2,863 yield, 468 wrong lane) | 325 s | 369 s |

* **50% is clean for the whole day** and was the scenario used for the first controller experiments; the final experiments use the cruise fleet (section 4) at the same total load. With the TLC
  fleet balanced in, 60% background is also clean for the whole day (Sherlock smoke test, [development_log.md](development_log.md)), so the first RL runs drew 40–60%.
* **100% works until ~15:00**, then West St southbound collapses (see [development_log.md](development_log.md)). The 100% morning view
  (`weekday_morning.sumocfg`, 06:30–10:00) is fine.

The rounds of network and demand fixes that led here are in [development_log.md](development_log.md).
