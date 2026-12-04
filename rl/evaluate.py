"""Evaluate policies on fixed scenarios and seeds (same demand for every policy).

  python -m rl.evaluate --policies fixed maxpressure runs/fake_traffic_s0 runs/fake_fleet_routes_s0
  python -m rl.evaluate --policies runs/fake_fleet_routes_s0 --eta-noise 0.5     # noisy arrival estimates
  python -m rl.evaluate --env sumo --policies webster maxpressure runs/sumo_fleet_routes_s0 \
      --scenarios data/sumo/demand/scenarios/2026-03-18 --seeds 1
A policy is a baseline name, a run directory from rl/train.py, or a checkpoint .pt file (greedy actions). Baselines: fake env
`fixed`, `maxpressure` (rl/baselines.py); sumo `webster` (Episode without control) and `maxpressure`
(Olivier's sim.signals.max_pressure).
Writes one row per (policy, scenario, seed) to --out and prints means.
"""
import argparse, pathlib
import numpy as np
import pandas as pd
import torch
from rl.baselines import BASELINES
from rl.contract import reward
from rl.envs import make_env
from rl.model import SignalPolicy
from rl.ppo import rollout

EVAL_SEEDS = list(range(10))   # training uses seeds >= 1000


def run_baseline(env, fn, scenario, seed, lambda_bg):
    obs = env.reset(scenario, seed); wf = wb = ret = 0.0
    while True:
        res = env.step(fn(obs, env.graph)); obs = res.obs
        wf += res.wait_fleet; wb += res.wait_bg; ret += reward(res, lambda_bg, env.graph.n_nodes)
        if res.done:
            return dict(scenario=scenario, seed=seed, ret=ret, wait_fleet_h=wf / 3600, wait_bg_h=wb / 3600, **res.info)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", default="fake")
    ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--scenarios", nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: fake 0-9, sumo 1")
    ap.add_argument("--window-s", type=int, default=None, help="sumo: shorter evaluation windows")
    ap.add_argument("--start", type=int, default=23400, help="sumo: control start, s after midnight")
    ap.add_argument("--end", type=int, default=36000, help="sumo: control end")
    ap.add_argument("--lambda-bg", type=float, default=1.0)
    ap.add_argument("--eta-noise", type=float, default=0.0, help="lognormal sigma on route channels")
    ap.add_argument("--out", default="runs/eval.csv")
    a = ap.parse_args()

    sumo = a.env == "sumo"
    a.scenarios = a.scenarios or (["background"] if sumo else ["low", "mid", "high"])
    a.seeds = a.seeds or ([1] if sumo else EVAL_SEEDS)
    kw = {"window_s": a.window_s, "start": a.start, "end": a.end} if sumo else {}
    rows = []
    for p in a.policies:
        if sumo and p == "webster":
            env = make_env("sumo", control_signals=False, **kw)
            run = lambda sc, sd, env=env: run_baseline(env, lambda o, g: np.zeros(g.n_nodes, np.int64), sc, sd, a.lambda_bg)
        elif sumo and p == "maxpressure":
            env = make_env("sumo", **kw)
            run = lambda sc, sd, env=env: run_baseline(env, lambda o, g: env.sim_max_pressure(o), sc, sd, a.lambda_bg)
        elif not sumo and p in BASELINES:
            env = make_env("fake")
            run = lambda sc, sd, env=env, fn=BASELINES[p]: run_baseline(env, fn, sc, sd, a.lambda_bg)
        else:
            path = pathlib.Path(p); path = path if path.suffix == ".pt" else path / "policy.pt"
            ck = torch.load(path, weights_only=False); args = ck["args"]
            env = make_env(a.env, args["variant"], **kw)
            pol = SignalPolicy(env.graph, d=args["hidden"], layers=args["layers"], use_graph=not args["no_graph"])
            pol.load_state_dict(ck["state"]); pol.eval()
            rng = np.random.default_rng(0)
            run = lambda sc, sd, env=env, pol=pol, v=args["variant"]: rollout(env, pol, v, sc, sd, a.lambda_bg, greedy=True,
                                                                     eta_noise=a.eta_noise, rng=rng)[1]
        for sc in a.scenarios:
            for sd in a.seeds:
                name = pathlib.Path(p).name if not p.endswith(".pt") else f"{pathlib.Path(p).parents[1].name}/{pathlib.Path(p).stem}"
                rows.append(dict(policy=name, **run(sc, sd)))
        if hasattr(env, "close"):
            env.close()
    df = pd.DataFrame(rows)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True); df.to_csv(a.out, index=False)
    cols = ["ret", "wait_fleet_h", "wait_bg_h", "throughput", "unfinished"]
    print(df.groupby(["scenario", "policy"], sort=False)[cols].mean().round(2).to_string())
    print("wrote", a.out)


if __name__ == "__main__":
    main()
