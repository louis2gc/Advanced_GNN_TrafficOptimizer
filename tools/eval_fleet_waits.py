"""Evaluate one policy on one fleet scenario: road waiting (rl metrics) + passenger pickup waits.
  python tools/eval_fleet_waits.py POLICY SCENARIO --seeds 1 2 3 --start 75600 --end 81000 --out file.csv
POLICY: webster | maxpressure | run directory with policy.pt (greedy actions)."""
import argparse, pathlib, statistics
import numpy as np, pandas as pd, torch
from rl.envs import make_env
from rl.evaluate import run_baseline
from rl.model import SignalPolicy
from rl.ppo import rollout

ap = argparse.ArgumentParser()
ap.add_argument("policy"); ap.add_argument("scenario")
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
ap.add_argument("--start", type=int, required=True); ap.add_argument("--end", type=int, required=True)
ap.add_argument("--surge-start", type=int, default=None); ap.add_argument("--surge-end", type=int, default=None)
ap.add_argument("--out", required=True)
a = ap.parse_args()
kw = dict(start=a.start, end=a.end)
if a.policy == "webster":
    env = make_env("sumo", control_signals=False, **kw)
    run = lambda sd: run_baseline(env, lambda o, g: np.zeros(g.n_nodes, np.int64), a.scenario, sd, 1.0)
elif a.policy == "maxpressure":
    env = make_env("sumo", **kw)
    run = lambda sd: run_baseline(env, lambda o, g: env.sim_max_pressure(o), a.scenario, sd, 1.0)
else:
    ck = torch.load(pathlib.Path(a.policy) / "policy.pt", weights_only=False); args = ck["args"]
    env = make_env("sumo", args["variant"], **kw)
    pol = SignalPolicy(env.graph, d=args["hidden"], layers=args["layers"], use_graph=not args["no_graph"])
    pol.load_state_dict(ck["state"]); pol.eval()
    run = lambda sd: rollout(env, pol, args["variant"], a.scenario, sd, 1.0, greedy=True)[1]
rows = []
for sd in a.seeds:
    m = run(sd)
    req = [r for r in env.fleet.request_rows(a.start, a.end) if r["pickup_in_map"]]
    def stats(rs, tag):
        w = [r["pickup_wait_s"] for r in rs if r["pickup_wait_s"] is not None]
        acc = [r["wait_accrued_s"] for r in rs]          # includes requests still waiting at the end
        return {f"{tag}requests": len(rs), f"{tag}picked_up": len(w),
                f"{tag}pickup_wait_mean_s": statistics.fmean(w) if w else np.nan,
                f"{tag}pickup_wait_p95_s": float(np.percentile(w, 95)) if w else np.nan,
                f"{tag}wait_accrued_mean_s": statistics.fmean(acc) if acc else np.nan}
    row = dict(policy=pathlib.Path(a.policy).name, scenario=pathlib.Path(a.scenario).name, seed=sd,
               wait_fleet_h=m["wait_fleet_h"], wait_bg_h=m["wait_bg_h"], throughput=m["throughput"],
               unfinished=m["unfinished"], teleports=m["teleports"], **stats(req, ""))
    if a.surge_start is not None:                       # requests made during the event
        row.update(stats([r for r in req if a.surge_start <= r["request_s"] < a.surge_end], "event_"))
    rows.append(row); print(row, flush=True)
env.close()
pd.DataFrame(rows).to_csv(a.out, index=False)
