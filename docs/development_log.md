# Development log

Lab-notebook history of the project, kept for reference: earlier experiment rounds, network and demand
fixes, and measurements on older versions of the scenario. **Every table here is superseded** by the final
setup in [simulation.md](simulation.md) and [training.md](training.md); numbers are from the round they
describe. Back to the [README](../README.md).

Some rounds mention debugging scripts (`tools/diagnose.py`, `tools/timeline.py`, `tools/zoom_requests.py`,
`tools/plot_area.py`, `tools/traci_inject_reroute.py`) and a local `archive/` folder. The scripts were removed
from the submission branch because nothing in the final pipeline uses them; they remain in the git history
(e.g. `git show 61b4094:tools/diagnose.py`). `archive/` was never committed.

## Early controller rounds

### Step 2: Webster vs max-pressure (background only, 50% demand)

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

### Step 3: per-trip TLC fleet, Webster vs max-pressure (18 March 2026)

The scenario is described in [simulation.md, section 5](simulation.md#5-per-trip-tlc-fleet-simrides-earlier-scenario).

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

### Step 4: first GNN results and the `big_*` runs

First fake-env result (300 iterations ≈ 4 min each, **one training seed**, 10 eval seeds, mid demand,
waiting in vehicle-hours): fixed cycle 10.3, max-pressure 4.7, GNN `traffic` 5.2, `fleet_routes` 5.1,
`all_routes` 4.7, `fleet_routes` without graph 5.0. This only shows that the pipeline learns (fixed cycle →
max-pressure level); differences between variants are within noise on a toy env and say nothing yet.

* **Smoke test (3 Dec 2026, 2026-03-18).** 9/9 tests; background build 53 s; whole-day prepare 7 s +
  calibrate 2 min 11 s (10,689 requests, 10,647 fleet insertions, all matched); 2 PPO iterations 52–116 s
  each. A whole day at **60%** background (`--scale 1.2` on `balanced.sumocfg`) inserted 77,963 vehicles,
  0 waiting to enter at the end, mean waiting time 27 s, so the top of the demand range does not gridlock.
* **Training runs** (`train.sbatch`, one array task per variant, 2 CPUs / 8 GB each): `big_traffic`,
  `big_fleet_routes`, `big_all_routes`, `big_fleet_routes_nograph`; 83 training days, whole-day windows,
  demand 0.4–0.6, 2 episodes per iteration, checkpoints every 50 iterations. On the cluster an iteration takes
  ~4–5 min, so 1,000 iterations need about two 48 h jobs (`--resume`). The first submission was restarted at
  iterations 203–238 after the memory fix ([training.md](training.md#2-gnn-controller-rl)).

The `big_*` runs had only ~12–17% ride-hailing on the road and took 48 h+ for 1,000 iterations; they were
replaced by the cruise fleet and parallel training ([training.md, section 3](training.md#3-final-experiment-cruise-fleet-parallel-ppo-validation-and-test)).

## Network and demand history (newest first)

### Status before the controller work (measured 2 Dec 2026)

Weekday, current network and demand, rerouting off, `time-to-teleport` 300 s, `sumo -c
data/sumo/background_weekday.sumocfg --scale S --end E --duration-log.statistics`:

| Demand | Window | Cars inserted | Waiting to enter at end | Teleports | Mean waiting time per trip | Mean time lost per trip |
|---|---|---|---|---|---|---|
| **50%** | 00:00–12:00 | 30,442 | **0** | **0** | 27 s | 45 s |
| **50%** | full day | 75,605 | **0** | **0** | 29 s | 48 s |
| 100% | 00:00–12:00 | 60,884 | 0 | 33 (28 yield, 4 jam, 1 collision) | 60 s | 100 s |
| 100% | full day | 123,342 | 27,868 | 7,854 (4,520 jam, 2,863 yield, 468 wrong lane) | 325 s | 369 s |

* **50% is clean for the whole day** and is the scenario to use for controller experiments now. With the TLC
  fleet balanced in, 60% background is also clean for the whole day (smoke test above), so the `big_*` runs drew 40–60%.
* **100% works until ~15:00**, then West St southbound collapses (below). The 100% morning view
  (`weekday_morning.sumocfg`, 06:30–10:00) is fine.
* Every table further down is **history**: each is from the round it describes, on an older network or
  demand, and is superseded by this one. Full `tools/diagnose.py` / `tools/timeline.py` logs from those rounds are were kept locally in `archive/logs/` (not in git).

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
| 1 | Tunnel portal → West St, 40.70525, −74.01506 | 2,177 veh/h out of the tunnel (observed) queue behind the next junction; 2,588 veh-h of waiting at 100% | `img/tunnel_portal.png` |
| 2 | FDR / Morris St / West St signal, 40.70667, −74.01594 | FDR (via the Battery Park Underpass), West St and Morris St all meet at **one signalised junction**, including a turn FDR → Morris St | `img/sw_corner_west_st.png` |
| 3 | FDR merges near Whitehall / South St, 40.70175, −74.01059 and 40.70206, −74.00976 | queue from #2 backs up the FDR; 3→2 lane drop + on-ramp merge | `img/fdr_south_merges.png` |
| 4 | Battery Pl / West St signals, 40.70482, −74.01651 and 40.70483, −74.01692 | left-turners never find a gap in oncoming traffic ("yield" teleports); the main problem even at 50% | `img/sw_corner_west_st.png` |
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

