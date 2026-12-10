# Morning fleet experiment (run-54564464)

Copied unchanged from `main` commit 803e586 (`results_olivier/run-54564464/`), the morning fleet PPO
experiment. Used by `blog/scripts/fig09_surge_robustness.py` for the moderate-surge comparison.

- `main-episodes.csv`: June test, normal demand (load 50), 22 morning windows (07:15 or 07:30 start, 30 min),
  one row per (window, policy). Policies: `webster`, `maxpressure`, and PPO variants `traffic`,
  `fleet_routes`, `all_routes` with 3 training seeds each (`training_seed` 0-2; empty for baselines).
- `surge-episodes.csv`: the same 22 windows with a moderate surge: fleet requests doubled during
  07:30-07:45 (`surge` column `[27000, 27900, 2.0]`).
- `selected.json`: the checkpoint chosen per (variant, seed) on May validation (iteration, lambda_bg,
  May stopped vehicle-hours).

Pair rows on `date`. Total stopped time = `wait_fleet_h + wait_bg_h` (vehicle-hours per episode).
