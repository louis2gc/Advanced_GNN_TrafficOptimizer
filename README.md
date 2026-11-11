# Ride-Hailing-Aware Graph Reinforcement Learning for Coordinated Traffic Signal Control

CS224W project. We simulate a small part of Lower Manhattan (the Financial District, below Fulton St) in
[SUMO](https://sumo.dlr.de), drive it with traffic built from public NYC data, and later train a graph
neural network controller for its traffic lights. This README explains **how the simulator and its traffic
are built**, what comes from data and what is assumed, with the equations and a worked example.

> Status: network + background (non-ride-hailing) traffic are built. The ride-hailing layer and the
> controllers are not built yet. At full data-derived demand the network **gridlocks at the morning peak**;
> see [Known problems](#7-known-problems-and-what-would-fix-them).

---

## 1. Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install eclipse-sumo traci sumolib pandas pyarrow requests pyproj scipy shapely pyshp matplotlib
source .venv/bin/activate

bash scripts/download_tlc.sh                 # 2026 Jan-Jun yellow + HVFHV trips, taxi zones   (~3.5 GB)
python scripts/download_tlc_history.py 2025 1 6   # 2025 Jan-Jun HVFHV, only trips touching our zones (~125 MB kept)
python scripts/download_dot.py               # NYC DOT speeds (10 links) + volume counts (Manhattan 2022-26)
python scripts/download_mta.py               # MTA congestion-zone entries + tunnel crossings, hourly, 2026 H1

bash scripts/build_sumo_net.sh               # data/map.osm -> data/sumo/lower_manhattan.net.xml
python -m sim.build_demand --day weekday     # background traffic -> data/sumo/background_weekday.sumocfg
python sim/diagnose.py --routes data/sumo/demand/local.rou.xml data/sumo/demand/through.rou.xml \
    --additional data/sumo/demand/vtypes.add.xml data/sumo/demand/parking.add.xml --begin 0 --end 43200
(cd data/sumo && sumo -c background_weekday.sumocfg --scale 0.5 --end 23410 --save-state.times 23400 \
    --save-state.files demand/state_weekday_0630_scale0.5.xml.gz)   # 06:30 snapshot for the morning view
sumo-gui -c data/sumo/weekday_morning.sumocfg      # watch 06:30-10:00 at 50% demand (needs XQuartz on macOS)
```

In `sumo-gui`: scroll = zoom, drag = pan, right-click a traffic light for its phases, the *Delay* box sets speed.
Colours: **grey = through traffic, blue = cars that park, green = internal trips.**

| Path | What it is |
|---|---|
| `data/map.osm` | OpenStreetMap export, bbox 40.70036–40.70986 N, 74.02099–74.00236 W |
| `scripts/` | data download + network build |
| `sim/demand/` | background-demand modules (`targets`, `parking`, `internal`, `through`, `common`) |
| `sim/build_demand.py` | runs the whole demand pipeline |
| `sim/diagnose.py` | runs SUMO and ranks the junctions where traffic breaks down |
| `sim/plot_area.py` | draws part of the network (to compare with Apple/Google Maps) |
| `sim/traci_inject_reroute.py` | check that TraCI can insert a car and change its destination mid-trip |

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

Result: 363 edges, 53 traffic lights (some are mid-block crosswalk signals). Signal plans are SUMO defaults,
**not** NYC DOT timing plans.

---

## 4. Background traffic: how cars and their paths are created

### 4.1 Four kinds of trips

| Type | From | To | Example | How the path is chosen |
|---|---|---|---|---|
| **OO** through | entry edge | exit edge | West St → tunnel | routeSampler fits hourly counts |
| **OI → IO** parking | entry edge | parking spot, then exit | commuter drives in, parks 6 h, drives out | fastest path (randomised) |
| **II** internal | street inside | street inside | 0.5 mi local trip | fastest path (randomised) |

An "OI" arrival and its later "IO" departure are **the same car**: it enters, parks in a SUMO
`parkingArea` (off the road, occupying a space), waits, and leaves. All cars reroute around jams
(`device.rerouting.probability = 1`, every 120 s, using travel times smoothed over the last 18 updates).

### 4.2 The map boundary

The bbox's west and south sides are water. An **entry edge** is a car road that starts within 40 m of a bbox
side and points inward (its end is ≥ 5 m farther from the side); an **exit edge** is the reverse. That gives
27 entries and 27 exits: West St, the tunnel portal, FDR Drive and ramps, Broadway, Pearl, South St and side
streets. Through and parking cars appear only on entry edges, at full speed in the best lane.

### 4.3 How many cars enter at each boundary edge: C_in(h)

* **Tunnel**: the observed MTA northbound count for that hour (median over Jan–Jun 2026 weekdays).
* **Every other entry**: `peak rate per lane[road class] × lanes × DOT profile(h)`.
  * DOT profile(h) = mean 15-min DOT count in hour h over all Manhattan stations 2022–26, divided by the
    busiest hour (weekday: 03h = 0.21, 08h = 1.00, 15h ≈ 1.0).
  * Rates per lane (veh/h at peak, **assumed**, rounded from DOT counts on streets in the map): motorway 600,
    trunk 500, motorway link 400, primary/secondary 350, tertiary 250, unclassified 180, residential 150.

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

1. Boundary inflow: tunnel observed 2,177 + other 26 entries 10,641 (rates × profile 1.00) → **C_in = 12,818**.
2. CRZ: I = 30,969 entering, O = 25,607 leaving → net +5,362 cars accumulating below 60 St.
3. Our map: N = 0.0505 × 5,362 = **+271** more arrivals than departures.
4. Ride-hailing 2025 at 8h: oi = 502 drop-offs into the map, io = 356 pick-ups out.
5. OI = 1.458 × 502 = **733** cars arrive and park; IO = 1.348 × 356 = **480** parked cars leave
   (OI − IO = 252, close to N = 271).
6. II = ρ × (733 + 480) with ρ = 0.034 → **42** internal trips.
7. OO = 12,818 − 733 = **12,086** through cars; C_out = 12,086 + 480 = **12,566** cars leave the map.
8. Per entry edge, each type is split in proportion to that edge's inflow. E.g. the tunnel (2,177 in):
   2,177 × 733/12,818 = 124 of its cars park in the map and 2,053 drive through.

| hour | C_in | OO | OI | IO | II | C_out | N (CRZ-scaled) |
|---|---|---|---|---|---|---|---|
| 03h | 2,433 | 2,360 | 73 | 79 | 4 | 2,439 | +58 |
| 08h | 12,818 | 12,086 | 733 | 480 | 42 | 12,566 | +271 |
| 13h | 11,832 | 11,386 | 446 | 468 | 23 | 11,854 | −208 |
| 18h | 12,832 | 12,240 | 592 | 745 | 35 | 12,985 | −123 |
| **day** | **235,598** | **224,920** | **10,678** | **10,678** | **523** | | |

So about **95% of the cars crossing the boundary are through traffic**, and about 10,700 cars per weekday park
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
It reaches about 86% of the target *counts* (0 overflow), but only about **137k through vehicles per day vs the
225k target (61%)**: many paths pass several counted boundary edges (e.g. along West St), so one car fills
more than one target. The OO numbers in 4.4 are therefore an upper bound on what is simulated.

### 4.8 What changed from the first version

| First version | Now |
|---|---|
| Every car drove entry → exit | Through, parking (same car in and out, with a dwell time) and internal trips |
| Tunnel volume assumed (2 lanes × 600) | Tunnel observed hourly from MTA, both directions (≈ 2× higher at peak) |
| Exits got their own assumed rates | Exit volumes derived: `C_out = OO + IO` |
| No morning-in / evening-out difference | Parking arrivals peak 8–9h, departures 17–21h, from CRZ net flow + ride-hailing shapes |
| Fixed routes | All cars reroute around jams every 120 s |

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
5. Signal timings are SUMO defaults. Parked cars do not block lanes (no double parking). No pedestrians,
   buses or trucks yet. Ride-hailing vehicles are still counted inside the background volumes; they must be
   subtracted once the ride-hailing layer exists.

---

## 7. Known problems and what would fix them

See `data/sumo/demand/diagnose_*.txt` for the full output of `sim/diagnose.py`.

Midnight → noon, weekday, with rerouting:

| Demand | Cars inserted | Still waiting to enter at noon | Teleports | Mean time lost per trip |
|---|---|---|---|---|
| 50% | 30,396 | 0 | 204 (174 "yield") | 108 s |
| 100% | 34,254 | **26,538** | **6,613** | 911 s |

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
5. **Lower per-lane rates** on West St / FDR if the junction fixes are not enough: through traffic is
   currently probably over-estimated (section 6, item 4).

Two configs:

* `data/sumo/background_weekday.sumocfg`: full day from 00:00, 100% demand (gridlocks at the peak).
* `data/sumo/weekday_morning.sumocfg`: 06:30–10:00 at 50% demand, started from a saved 06:30 state so
  overnight-parked cars are in place. Good for watching.

Route and demand files in `data/sumo/demand/` are generated (git-ignored): run `python -m sim.build_demand`.
