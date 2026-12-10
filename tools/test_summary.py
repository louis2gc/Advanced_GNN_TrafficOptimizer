"""June test summary per condition, paired vs Webster: python tools/test_summary.py results/cruise/test."""
import glob, sys, numpy as np, pandas as pd
root = sys.argv[1]
names = {"lam_adamw_2/ckpt/policy_00175.pt": "fleet_routes", "final_traffic/ckpt/policy_00175.pt": "traffic",
         "final_all_routes/ckpt/policy_00175.pt": "all_routes",
         "final_fleet_routes_nograph/ckpt/policy_00175.pt": "fleet_routes_nograph"}
key = ["day", "start"]
for cond in ("normal", "train_event", "heldout_event", "surge"):
    df = pd.concat(pd.read_csv(f) for f in glob.glob(f"{root}/{cond}/*.csv"))
    df["policy"] = df.policy.str.replace("runs/", "").map(lambda p: names.get(p, p))
    counts = df.groupby("policy").size().to_dict()
    n_pol = df.policy.nunique()
    common = df.groupby(key).policy.nunique().loc[lambda s: s == n_pol].index
    df = df.set_index(key).loc[common].reset_index()
    ref = df[df.policy == "webster"].set_index(key)
    rows = []
    for p, g in df.groupby("policy"):
        g = g.set_index(key)
        d = g.wait_total_h - ref.wait_total_h
        win = (d < 0).mean() * 100
        rows.append(dict(policy=p, n=counts[p], total=g.wait_total_h.mean(), fleet=g.wait_fleet_h.mean(),
                         bg=g.wait_bg_h.mean(), pickup_s=g.pickup_wait_s.mean(), unfinished=g.unfinished.mean(),
                         vs_webster=f"{100 * d.mean() / ref.wait_total_h.mean():+.1f}% +- {100 * d.std() / np.sqrt(len(d)) / ref.wait_total_h.mean():.1f}",
                         better_than_webster_pct=win))
    print(f"\n== {cond}: {len(common)} common episodes")
    print(pd.DataFrame(rows).sort_values("total").round(2).to_string(index=False))
    if cond == "surge":
        print(df.pivot_table(index="policy", columns="start", values="wait_total_h").round(1).to_string())
