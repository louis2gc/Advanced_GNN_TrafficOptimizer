# Signal controller, training and evaluation

The GNN controller (`rl/`), the baselines, PPO training, the Stanford Sherlock jobs, May validation and the
June test. Back to the [README](../README.md); the scenario itself is described in [simulation.md](simulation.md).

## 1. Shared TraCI loop and baselines (`sim/control.py`, `sim/signals.py`)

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

For another policy, construct `sim.control.Episode` with the scenario and seed, call `reset()`, and
pass a dictionary of signal IDs to actions to `step(actions)`. Actions use `0` for hold
and `1` for advance. The action mask marks each legal action, and omission means hold until
the next decision or the programmed green limit. `signals.json` gives stable signal IDs,
ordered incoming and outgoing lane IDs, and the movement indices linking those arrays to phases.
Observations provide phase and elapsed time, lane queues, incoming lane entries over the previous
decision interval, and outgoing occupancy as a fraction. Lane entries include lane changes.
`step` returns the observation, class-specific stopped vehicle-seconds accrued during the interval,
and the end-of-episode flag. Call `close()` when finished.

## 2. GNN controller (`rl/`)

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

Adapter check: through `rl.evaluate --env sumo`, Webster and Olivier's max-pressure reproduce the step-2 table in [development_log.md](development_log.md)
exactly (393,281 and 350,030 stopped vehicle-seconds; 14,667 and 14,666 arrivals). Cost on SUMO:
~7 s warm-up per episode, ~0.03 s per decision (traffic) to ~0.1 s (all routes, fleet scenario); a 5-min
training episode takes ~20 s. Whole-day 30-min episodes take 1–3 min (the Webster warm-up from midnight
grows with the window start). With hourly snapshots (section 3) the reset takes ~7 s instead.

## 3. Final experiment: cruise fleet, parallel PPO, validation and test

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
* `val/`, `test/<condition>/`: one row per episode and policy; the tables below and in the README come from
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

## 4. Running on Stanford Sherlock (`scripts/sherlock/`)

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
  wheel) and `eclipse-sumo` 1.28.0 (manylinux2014 wheel, the version all results were measured with),
  plus `xorg-libxrender` and `libgl`, which the `sumo` binary links. `env.sh` puts the env's `lib/` on
  `LD_LIBRARY_PATH`; that shadows the system libcurl, so downloads run under `env -u LD_LIBRARY_PATH`.

### Which job produced what

| Job | Used for `results/cruise/` | Notes |
|---|---|---|
| `setup_dirs.sh`, `env.sh`, `install_env.sbatch` | yes | environment and scratch layout |
| `prep_cruise.sbatch` | yes | 124 cruise days (prepare + snapshots); needs the background demand and the 2026 TLC monthly files in `$TLC` |
| `train_cruise.sbatch` | yes | `cruise_*` runs (Adam, λ = 1) |
| `train_lambda.sbatch` | yes | `lam_adamw_*` runs (λ study); `lam_adamw_2` is the tested `fleet_routes` model |
| `train_final.sbatch` | yes | `final_*` runs (other variants, AdamW, λ = 2) |
| `validate.sbatch`, `test.sbatch` | yes | May validation, June test |
| `smoke_test.sbatch` | no | one-day end-to-end check on the per-trip fleet scenario |
| `prep_month.sbatch` | partly | **historical**: per-trip fleet scenarios for the `big_*` runs; still a convenient way to download the 2026 TLC monthly files on Sherlock |
| `train.sbatch` | no | **historical**: the earlier `big_*` runs (per-trip fleet, ~12–17% ride-hailing), superseded by the cruise runs; their results are not in the repo |
