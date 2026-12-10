# Blog figures

Regenerate with `python blog/scripts/make_all.py` from the repo root (pandas + matplotlib). All PNGs are
200 dpi. "Stopped time" = `wait_fleet_h + wait_bg_h`, vehicle-hours per 30-min episode. "Fleet" = every
non-background vehicle class (the ride-hailing fleet). "% vs Webster" = mean over episodes of the per-episode
change `100 * (policy / Webster - 1)`, paired on (day, start); +/- values are 1 standard error of the
paired quantity. Note that the ratio of means gives slightly different percentages (e.g. fleet_routes,
normal: -29.7% instead of -30.8%); the figures use the per-episode mean throughout.

- `fig00_feature_vectors.png`: diagram of the model inputs, coloured by controller (rl/contract.py CHANNELS,
  EDGE_FEATURES, apply_variant). Per approach (up to 11 per signal, pooled into the node vector): queue, recent
  arrivals, downstream occupancy, ETA 0-30 / 30-60 / 60-120 s. Per signal: current phase, time in green, in
  transition. traffic: ETA channels set to 0; fleet_routes: ETA counts ride-hailing + taxis only; all_routes:
  ETA counts fleet + background summed in the same 3 channels. Edge features (all controllers): length (m),
  lanes, free-flow time (s). The no-graph variant has the same inputs as fleet_routes.
- `fig02_ppo_losses.png`: policy loss, value loss and entropy per iteration for the training run (AdamW,
  lambda=2), iterations 1-175 only (lam_adamw_2 continued to 200; cut at the selected checkpoint):
  final_traffic, lam_adamw_2 (= fleet_routes), final_all_routes, final_fleet_routes_nograph, with checkpoint
  lines every 25 iterations and 175 highlighted. Mean value loss over iterations 151-175: traffic
  7.33, fleet_routes 2.86, all_routes 2.21, no graph 2.67. Entropy over the same span: 19.62 / 18.79 / 18.71 /
  18.66. Caveat: traffic's returns are larger (it waits more), which inflates its squared value error, so the
  gap is not purely "harder to predict".
- `fig03_may_selection.png`: lambda / checkpoint selection for fleet_routes (AdamW) on May validation, 160
  identical episodes, checkpoints 100-200. Means 100/125/150/175/200: lambda=0.5 21.26 / 22.74 / 19.15 / 17.56 /
  17.41; lambda=1 18.17 / 18.18 / 18.89 / 18.04 / 17.54; lambda=2 21.85 / 18.58 / 17.84 / **17.10** / 17.27. Chosen:
  lambda=2 @175, 17.10 veh-h (Webster on the same episodes: 24.71, not drawn).
- `fig04_june_test.png`: June test, % change vs Webster per policy, 4 panels (84 paired episodes each),
  error bars +/- 1 paired SE (drawn with caps).
  Normal: max-pressure +17.7 +/- 2.0, traffic -4.9 +/- 2.4, fleet_routes -30.8 +/- 0.8, all_routes -24.0 +/- 0.8,
  no graph -30.7 +/- 0.8. Training-venue event: +27.1 +/- 3.6, -1.2 +/- 4.3, -32.0 +/- 0.9, -26.1 +/- 1.3,
  -32.0 +/- 1.2. Held-out venue event: -10.0 +/- 3.0, -31.6 +/- 1.2, -45.2 +/- 1.0, -40.6 +/- 1.1, -46.2 +/- 1.1.
  Surge (6x): -3.8 +/- 2.7, -11.4 +/- 2.1, +18.2 +/- 2.7, +23.8 +/- 2.5, +31.1 +/- 2.9 (same policy order).
- `fig04b_june_table.png`: absolute mean veh-h per episode (normal / training-venue event / held-out event / surge):
  Webster 25.12 / 26.07 / 28.37 / 119.99; max-pressure 29.70 / 32.98 / 23.77 / 111.70; traffic 24.62 / 25.95 /
  18.70 / 107.26; fleet_routes 17.66 / 17.71 / 14.66 / 143.63; all_routes 19.37 / 19.17 / 15.86 / 147.14;
  no graph 17.67 / 17.71 / 14.33 / 155.61. (Table shows 1 decimal.)
- `fig06_who_gains.png`: fleet vs background stopped time, normal June days (means, veh-h). Webster 16.87 + 8.25;
  max-pressure 19.95 (+18.3%) + 9.75 (+18.3%); traffic 16.16 (-4.2%) + 8.46 (+2.6%); fleet_routes 11.29 (-33.1%) +
  6.37 (-22.7%); all_routes 12.50 (-25.9%) + 6.88 (-16.6%); no graph 11.38 (-32.5%) + 6.28 (-23.8%). Percentages are
  ratios of means vs Webster; the figure shows only the veh-h values and totals (and fleet_routes' % in the title).
  Not shown in the figure but true: fleet_routes beats Webster in 84 of 84 normal episodes (median ratio 0.68).
- `fig07_time_of_day.png`: % vs Webster by window start, normal June days (21 episodes per window). Webster
  means 28.31 (08:00), 25.25 (12:30), 30.58 (17:30), 16.32 (22:00). fleet_routes -23.0 +/- 1.5, -32.3 +/- 0.7,
  -30.0 +/- 0.9, -38.0 +/- 0.6; traffic -6.7 +/- 3.2, -13.3 +/- 2.3, **+22.3 +/- 4.6**, -21.7 +/- 0.9; all_routes
  -15.4, -24.4, -23.9, -32.3; no graph -22.1, -33.1, -31.1, -36.5; max-pressure +22.8, +14.9, +18.7, +14.3.
- `fig08_graph_vs_nograph.png`: per-episode paired difference fleet_routes minus fleet_routes no graph (veh-h):
  normal **0.00 +/- 0.12** (-0.003), training-venue event 0.00 +/- 0.28 (-0.001), held-out event +0.33 +/- 0.11
  (no graph slightly better), surge **-11.98 +/- 1.42** (graph better, though both lose to Webster).
- `fig09_surge_robustness.png`: % vs Webster without -> with surge. Left, morning run (results/morning_run,
  22 windows, 3 seeds averaged per window, 2x fleet requests 07:30-07:45): max-pressure -10.8 -> -14.3 +/- 1.3;
  traffic -36.2 -> -35.3 +/- 0.4 (seeds -36.3, -36.3, -33.3); fleet_routes -27.8 -> -25.8 +/- 0.7 (seeds -26.2,
  -24.8, -26.4); all_routes -33.2 -> -31.7 +/- 0.4 (seeds -35.8, -31.5, -27.6). Right, cruise June test (6x
  requests): max-pressure +17.7 -> -3.8; traffic -4.9 -> -11.4; fleet_routes -30.8 -> +18.2; all_routes -24.0 -> +23.8.
  Webster in the morning run: 17.42 (normal) and 18.59 veh-h (surge).
- `fig10_pickup_waits.png`: mean pickup wait (s), order Webster / max-pressure / traffic / fleet_routes /
  all_routes / no graph. Normal 256 / 262 / 253 / 252 / 254 / 251 (range 251-262, mean 255); training-venue
  event 610 / 600 / 597 / 599 / 609 / 603; held-out event 601 / 614 / 604 / 594 / 597 / 600 (events mean 602);
  surge 686 / 712 / 691 / 640 / 663 / 638.
- `fig11_signal_graph.png`: the GNN's graph over the SUMO road network, with a legend (node / edge / road
  network), a north arrow and the "Lower Manhattan" label. 45 signals, 114 directed edges (35 two-way pairs + 44
  one-way links), 1 signal with no signal neighbour, mean degree (in + out) 5.07, max 9 (no longer printed on the
  figure).
  Data in `blog/data/signal_graph.json`, built by `blog/scripts/build_graph_cache.py` from
  `SumoSignalEnv(...).graph` (needs SUMO and the gitignored `data/sumo/demand/tls_webster.add.xml`).

- `figA1_preliminary_run.png` (appendix): preliminary-run training curves (Adam, lambda=1, seed 0, 300 iterations, identical
  episode sequence for all four runs), total stopped time with a 15-iteration rolling mean, plus the paired
  difference from traffic. Mean of the last 50 iterations: traffic 22.35, fleet_routes 16.24, all_routes 16.25,
  fleet_routes no graph 16.55 veh-h (title: "routes cut 22 to ~16.4 veh-h"). Paired difference from traffic over the last
  100 iterations: fleet_routes -5.55, all_routes -5.92, no graph -5.31 veh-h.

Colours: fleet_routes blue, traffic orange, all_routes aqua, fleet_routes no graph yellow, Webster dark gray,
max-pressure gray (validated categorical order from the dataviz reference palette).

Context for the surge failure (cruise test, 6x): route-aware policies leave more vehicles unfinished
(fleet_routes 1524, all_routes 1533, no graph 1596 vs Webster 1297, traffic 1268) and lower throughput
(1980 / 1975 / 1920 vs 2128 / 2149).
