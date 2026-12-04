"""Train a GNN signal policy with shared-parameter PPO.

  python -m rl.train --env fake --variant fleet_routes --iters 100 --name fleet_s0
  python -m rl.train --env sumo --variant fleet_routes --scenarios data/sumo/demand/scenarios/2026-03-18 --window-s 1800
  python -m rl.train --env sumo --variant fleet_routes --scenarios $(cat train_days.txt) --demand-range 0.4 0.6 \
      --iters 1000 --ckpt-every 50 --resume
Writes runs/<name>/{config.json, log.csv, policy.pt, ckpt/policy_<iter>.pt}. --resume continues from policy.pt
(weights, optimiser, iteration, sampler state) after a time limit or preemption. Training scenarios/seeds never overlap the
evaluation seeds used in rl/evaluate.py (train seeds >= 1000).
"""
import argparse, csv, json, pathlib, time
from dataclasses import asdict
import numpy as np
import torch
from rl.contract import VARIANTS
from rl.envs import make_env
from rl.model import SignalPolicy
from rl.ppo import PPOConfig, rollout, update

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", default="fake")
    ap.add_argument("--variant", choices=VARIANTS, default="traffic")
    ap.add_argument("--scenarios", nargs="+", default=None,
                    help="fake: low mid high; sumo: 'background' and/or fleet scenario directories")
    ap.add_argument("--window-s", type=int, default=1800, help="sumo: length of each training episode")
    ap.add_argument("--start", type=int, default=23400, help="sumo: earliest window start, s after midnight (06:30)")
    ap.add_argument("--end", type=int, default=36000, help="sumo: latest window end (10:00); 0 86400 = whole day")
    ap.add_argument("--demand-range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="sumo: background demand fraction drawn per episode, e.g. 0.4 0.6 (default: fixed)")
    ap.add_argument("--ckpt-every", type=int, default=0, help="also keep ckpt/policy_<iter>.pt every N iterations")
    ap.add_argument("--resume", action="store_true", help="continue runs/<name>/policy.pt if it exists")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--episodes-per-iter", type=int, default=2)
    ap.add_argument("--lambda-bg", type=float, default=1.0, help="weight of background waiting in the reward")
    ap.add_argument("--no-graph", action="store_true", help="no message passing between lights (ablation)")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    if a.scenarios is None:
        a.scenarios = ["low", "mid", "high"] if a.env == "fake" else ["background"]
    env = make_env(a.env, a.variant, **({"window_s": a.window_s, "demand_range": a.demand_range, "start": a.start, "end": a.end}
                                        if a.env == "sumo" else {}))
    policy = SignalPolicy(env.graph, d=a.hidden, layers=a.layers, use_graph=not a.no_graph)
    cfg = PPOConfig(lr=a.lr)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    name = a.name or f"{a.env}_{a.variant}{'_nograph' if a.no_graph else ''}_s{a.seed}"
    out = ROOT / "runs" / name; out.mkdir(parents=True, exist_ok=True)
    start = 0
    if a.resume and (out / "policy.pt").exists():
        ck = torch.load(out / "policy.pt", weights_only=False)
        policy.load_state_dict(ck["state"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"]); start = ck["iter"] + 1
            rng.bit_generator.state = ck["rng"]; torch.set_rng_state(ck["torch_rng"])
        print(f"resumed {out.name} at iteration {start}", flush=True)
    else:
        (out / "config.json").write_text(json.dumps(dict(args=vars(a), ppo=asdict(cfg), nodes=env.graph.node_ids), indent=2))
    fields = ["iter", "ret", "wait_fleet_h", "wait_bg_h", "throughput", "unfinished", "demand",
              "policy_loss", "value_loss", "entropy", "sec"]
    resuming = start > 0 and (out / "log.csv").exists()
    with open(out / "log.csv", "a" if resuming else "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        if not resuming:
            w.writeheader()
        for it in range(start, a.iters):
            t0 = time.time(); bufs, ms = [], []
            for _ in range(a.episodes_per_iter):
                sc = rng.choice(a.scenarios); sd = int(rng.integers(1000, 10**6))
                b, m = rollout(env, policy, a.variant, sc, sd, a.lambda_bg)
                bufs.append(b); ms.append(m)
            st = update(policy, opt, bufs, cfg)
            row = {k: float(np.mean([m.get(k, np.nan) for m in ms]))
                   for k in ["ret", "wait_fleet_h", "wait_bg_h", "throughput", "unfinished", "demand"]}
            row.update(st, iter=it, sec=time.time() - t0)
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}); f.flush()
            if it % 10 == 0 or it == a.iters - 1:
                print(f"it {it:4d} ret {row['ret']:8.1f} wait f/bg {row['wait_fleet_h']:.2f}/{row['wait_bg_h']:.2f} h "
                      f"ent {st['entropy']:.2f} vl {st['value_loss']:.3f} {row['sec']:.1f}s", flush=True)
            ck = dict(state=policy.state_dict(), args=vars(a), opt=opt.state_dict(), iter=it,
                      rng=rng.bit_generator.state, torch_rng=torch.get_rng_state())
            torch.save(ck, out / "policy.tmp"); (out / "policy.tmp").replace(out / "policy.pt")
            if a.ckpt_every and (it + 1) % a.ckpt_every == 0:
                (out / "ckpt").mkdir(exist_ok=True)
                torch.save(dict(state=policy.state_dict(), args=vars(a), iter=it), out / "ckpt" / f"policy_{it + 1:05d}.pt")
    if hasattr(env, "close"):
        env.close()
    print("saved", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
