"""Fig A1 (appendix): preliminary run, all four controllers with Adam, lambda=1, seed 0, identical episode sequence."""
import matplotlib.pyplot as plt
from common import COLOR, INK2, LABEL, MUTED, load_log, save, style, titles

RUNS = {"traffic": "cruise_traffic", "fleet_routes": "cruise_fleet_routes",
        "all_routes": "cruise_all_routes", "fleet_routes_nograph": "cruise_fleet_routes_nograph"}
WIN = 15
LAST = 50


def main():
    style()
    logs = {v: load_log(r) for v, r in RUNS.items()}
    base = logs["traffic"]
    for v, d in logs.items():   # paired: identical demand / event sequence
        assert (d.demand.values == base.demand.values).all() and (d.event.values == base.event.values).all()
    last = {v: d.total_h.iloc[-LAST:].mean() for v, d in logs.items()}
    lo = min(last[v] for v in RUNS if v != "traffic")
    hi = max(last[v] for v in RUNS if v != "traffic")

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(8, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
    top = titles(fig, f"Preliminary run (Adam, \u03bb=1): routes cut {last['traffic']:.0f} to ~{(lo + hi) / 2:.1f} veh-h",
                 f"Total stopped time per 30-min training episode (vehicle-hours). Bold: {WIN}-iteration\n"
                 "rolling mean; faint: mean of the 16 episodes per iteration. All runs saw the same episodes.")
    fig.subplots_adjust(top=top, bottom=0.08, left=0.1, right=0.97, hspace=0.12)
    for v, d in logs.items():
        ax.plot(d.it, d.total_h, color=COLOR[v], lw=0.8, alpha=0.18)
    for v, d in logs.items():
        ax.plot(d.it, d.total_h.rolling(WIN, min_periods=WIN).mean(), color=COLOR[v], lw=2.2, label=LABEL[v])
    ax.set_ylabel("Stopped time (veh-h)")
    ax.set_ylim(10, 34)
    ax.legend(loc="upper right", ncol=2, handlelength=1.5)
    end = base.it.iloc[-1]
    ax.annotate(f"traffic: {last['traffic']:.1f}", (end, last["traffic"]), xytext=(-4, 22), textcoords="offset points",
                ha="right", color=INK2, fontsize=13)
    ax.annotate(f"route-aware: {lo:.1f}-{hi:.1f}",
                (end, last["fleet_routes"]), xytext=(-4, -36), textcoords="offset points", ha="right", color=INK2, fontsize=13)
    ax.text(0.01, 0.03, f"labels: mean of the last {LAST} iterations", transform=ax.transAxes, color=MUTED, fontsize=12)

    bx.axhline(0, color=COLOR["traffic"], lw=1.5)
    for v, d in logs.items():
        if v == "traffic":
            continue
        diff = d.total_h - base.total_h
        bx.plot(d.it, diff.rolling(WIN, min_periods=WIN).mean(), color=COLOR[v], lw=2.2, label=LABEL[v])
    bx.set_ylabel("vs traffic (veh-h)")
    bx.set_xlabel("PPO iteration (16 episodes each)")
    bx.text(0.99, 0.80, "paired difference from traffic, same episodes", transform=bx.transAxes, color=MUTED,
            fontsize=12, ha="right")
    bx.set_xlim(0, end + 2)
    save(fig, "figA1_preliminary_run.png")


if __name__ == "__main__":
    main()
