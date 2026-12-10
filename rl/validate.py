"""Validation on the May cruise days: the same fixed episodes for every policy (checkpoint / lambda selection).

  python -m rl.validate --policy webster --workers 16 --out runs/val/webster.csv
  python -m rl.validate --policy runs/lam_adamw_1/ckpt/policy_00200.pt --workers 16 --out runs/val/lam_adamw_1_200.csv

Episodes: every day of --days x four 30-min windows (08:00 morning peak, 12:30 midday, 17:30 evening peak,
22:00 night) x {no event, venue event}, background level 1.0. The event is at a training venue (alternating
whitehall_ferry / battery_park_city), 600 requests over 20 min starting 5 min into the window; the held-out
venue (pier11) is kept for the June test. Seeds are fixed per (day, window) and < 1000 (training uses >= 1000),
so every policy sees identical demand. Policies: webster, maxpressure, a run directory or a checkpoint .pt
(greedy actions). Selection metric: total stopped vehicle-hours (wait_fleet_h + wait_bg_h).

Test (June, --days data/splits/test.txt) uses --condition, one episode per (day, window):
  normal         no event
  train_event    the validation event at a training venue
  heldout_event  the same event at the held-out venue pier11_wall_st
  surge          every ride request in the window copied to 6x (as the --surge robustness scenario)
"""
import argparse, multiprocessing as mp, pathlib, traceback
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
WINDOWS = (28800, 45000, 63000, 79200)          # 08:00, 12:30, 17:30, 22:00
WINDOW_S = 1800
EVENT = dict(n=600, duration_s=1200, offset_s=300)
VENUES = ("whitehall_ferry", "battery_park_city")
HELDOUT_VENUE = "pier11_wall_st"
SURGE_MULT = 6
CONDITIONS = ("validation", "normal", "train_event", "heldout_event", "surge")

_env = _act = _variant = _policy = None


def episodes(days, condition="validation"):
    jobs = []
    for d, day in enumerate(days):
        for w, start in enumerate(WINDOWS):
            flags = {"validation": (False, True), "normal": (False,), "surge": (False,)}.get(condition, (True,))
            for event in flags:
                spec = None
                if event:
                    venue = HELDOUT_VENUE if condition == "heldout_event" else VENUES[(d + w) % 2]
                    spec = dict(venue=venue, start_s=start + EVENT["offset_s"], n=EVENT["n"],
                                duration_s=EVENT["duration_s"])
                surge = (start, start + WINDOW_S, SURGE_MULT) if condition == "surge" else None
                jobs.append(dict(day=str(day), start=start, event=spec, surge=surge, seed=1 + w))
    return jobs


def _init(policy):
    global _env, _act, _variant, _policy
    import torch
    torch.set_num_threads(1)
    from rl.envs import make_env
    kw = dict(window_s=None, start=WINDOWS[0], end=WINDOWS[0] + WINDOW_S, demand_levels=[1.0])
    if policy == "webster":
        _env = make_env("sumo", control_signals=False, **kw)
        _act = lambda obs: np.zeros(_env.graph.n_nodes, np.int64)
    elif policy == "maxpressure":
        _env = make_env("sumo", **kw)
        _act = lambda obs: _env.sim_max_pressure(obs)
    else:
        from rl.model import SignalPolicy
        path = pathlib.Path(policy); path = path if path.suffix == ".pt" else path / "policy.pt"
        ck = torch.load(path, weights_only=False); args = ck["args"]
        _variant = args["variant"]
        _env = make_env("sumo", _variant, **kw)
        _policy = SignalPolicy(_env.graph, d=args["hidden"], layers=args["layers"], use_graph=not args["no_graph"])
        _policy.load_state_dict(ck["state"]); _policy.eval()
    import atexit
    atexit.register(_env.close)


def _run(job):
    from rl.contract import reward
    from rl.ppo import rollout
    _env.start, _env.end = job["start"], job["start"] + WINDOW_S
    _env.events = [job["event"]] if job["event"] else None
    _env.surge = job.get("surge")
    scen = str(pathlib.Path(job["scenario_root"]) / job["day"])
    try:
        if _policy is not None:
            m = rollout(_env, _policy, _variant, scen, job["seed"], 1.0, greedy=True)[1]
        else:
            obs = _env.reset(scen, job["seed"]); wf = wb = 0.0
            while True:
                res = _env.step(_act(obs)); obs = res.obs
                wf += res.wait_fleet; wb += res.wait_bg
                if res.done:
                    break
            m = dict(wait_fleet_h=wf / 3600, wait_bg_h=wb / 3600, **res.info)
    except Exception:
        print(f"episode {job['day']} {job['start']} event={bool(job['event'])} failed:\n{traceback.format_exc()}",
              flush=True)
        try:
            _env.close()
        except Exception:
            pass
        return None
    keep = ("wait_fleet_h", "wait_bg_h", "pickup_wait_s", "throughput", "unfinished", "teleports")
    return dict(day=job["day"], start=job["start"], event=int(bool(job["event"])), seed=job["seed"],
                **{k: float(m[k]) for k in keep if k in m})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--days", default=str(ROOT / "data/splits/val.txt"), help="file with one date per line")
    ap.add_argument("--scenario-root", required=True, help="directory with the prepared cruise days")
    ap.add_argument("--condition", choices=CONDITIONS, default="validation")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    days = [l.strip() for l in open(a.days) if l.strip()]
    jobs = [dict(j, scenario_root=a.scenario_root) for j in episodes(days, a.condition)]
    with mp.get_context("spawn").Pool(a.workers, _init, (a.policy,)) as pool:
        rows = [r for r in pool.map(_run, jobs, chunksize=1) if r is not None]
    df = pd.DataFrame(rows)
    df.insert(0, "policy", a.policy)
    df.insert(1, "condition", a.condition)
    df["wait_total_h"] = df["wait_fleet_h"] + df["wait_bg_h"]
    out = pathlib.Path(a.out); out.parent.mkdir(parents=True, exist_ok=True); df.to_csv(out, index=False)
    print(f"{a.policy}: {len(df)}/{len(jobs)} episodes, total stopped {df.wait_total_h.mean():.2f} veh-h "
          f"(fleet {df.wait_fleet_h.mean():.2f}, bg {df.wait_bg_h.mean():.2f}), pickup {df.pickup_wait_s.mean():.0f} s")
    print("wrote", out)


if __name__ == "__main__":
    main()
