"""Paired summary of validation CSVs (rl/validate.py) vs Webster: python tools/val_summary.py results/cruise/val [A B]."""
import glob, sys, numpy as np, pandas as pd
df = pd.concat(pd.read_csv(f) for f in glob.glob(sys.argv[1] + "/*.csv"))
key = ["day", "start", "event"]
n_pol = df.policy.nunique()
common = df.groupby(key).policy.nunique().loc[lambda s: s == n_pol].index
df = df.set_index(key).loc[common].reset_index()
df["policy"] = df.policy.str.replace("runs/", "").str.replace("/ckpt/policy_00", "@").str.replace(".pt", "")
ref = df[df.policy == "webster"].set_index(key).wait_total_h
rows = []
for p, g in df.groupby("policy"):
    d = g.set_index(key).wait_total_h - ref
    rows.append(dict(policy=p, total=g.wait_total_h.mean(), fleet=g.wait_fleet_h.mean(), bg=g.wait_bg_h.mean(),
                     pickup=g.pickup_wait_s.mean(), vs_webster_pct=100 * d.mean() / ref.mean(),
                     se_pct=100 * d.std() / np.sqrt(len(d)) / ref.mean(),
                     ev0=g[g.event == 0].wait_total_h.mean(), ev1=g[g.event == 1].wait_total_h.mean()))
print(f"{len(common)} common episodes")
print(pd.DataFrame(rows).sort_values("total").round(2).to_string(index=False))
if len(sys.argv) > 3:
    a, b = sys.argv[2], sys.argv[3]
    d = df[df.policy == a].set_index(key).wait_total_h - df[df.policy == b].set_index(key).wait_total_h
    print(f"{a} - {b}: {d.mean():.2f} +- {d.std() / np.sqrt(len(d)):.2f} veh-h (paired SE)")
