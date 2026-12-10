"""Fig 8: paired per-episode difference fleet_routes (GNN) minus fleet_routes, no graph (per-node MLP)."""
import matplotlib.pyplot as plt
import numpy as np
from common import COLOR, COND_LABEL, CONDITIONS, INK, INK2, MUTED, SURFACE, load_test, paired, save, style, titles


def fmt(m, se):
    s = f"{m:+.2f}"
    return ("0.00" if s in ("+0.00", "-0.00") else s) + f" +/- {se:.2f}"


def main():
    style()
    diffs, stat = {}, {}
    for c in CONDITIONS:
        t = load_test(c)
        diffs[c] = (t["fleet_routes"].wait_total_h - t["fleet_routes_nograph"].wait_total_h).values
        stat[c] = paired(t["fleet_routes"].wait_total_h, t["fleet_routes_nograph"].wait_total_h)
    fig, axes = plt.subplots(4, 1, figsize=(8.5, 7.6), gridspec_kw={"height_ratios": [1, 1, 1, 1]})
    top = titles(fig, f"Message passing: no gain on normal days, {stat['surge'][0]:.0f} veh-h in the surge",
                 "Per-episode paired difference in total stopped time: fleet_routes (GNN) minus the same inputs\n"
                 "with per-node MLPs. Left of 0 = the graph helps. Black: mean +/- 1 SE, 84 episodes each.")
    fig.subplots_adjust(top=top - 0.02, bottom=0.08, left=0.04, right=0.97, hspace=0.75)
    rng = np.random.default_rng(0)
    for ax, c in zip(axes, CONDITIONS):
        surge = c == "surge"
        lim = 75 if surge else 5
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-1, 1)
        ax.axvline(0, color=INK2, lw=1.2)
        ax.grid(axis="y", visible=False)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.scatter(diffs[c], rng.uniform(-0.25, 0.75, len(diffs[c])), s=28, color=COLOR["fleet_routes"], alpha=0.5,
                   edgecolor="none", zorder=2)
        m, se = stat[c]
        ax.errorbar([m], [-0.62], xerr=[se], fmt="o", ms=8, color=INK, mec=SURFACE, mew=1.5, elinewidth=2.2,
                    capsize=0, zorder=3)
        ax.set_title(COND_LABEL[c] + ("   (note the wider scale)" if surge else ""), loc="left", fontsize=14,
                     color=INK, pad=4)
        ax.text(1.0, 1.04, fmt(m, se) + " veh-h", transform=ax.transAxes, ha="right", va="bottom", fontsize=13,
                color=INK2)
    axes[-1].set_xlabel("fleet_routes minus fleet_routes, no graph (veh-h)")
    _ = MUTED
    save(fig, "fig08_graph_vs_nograph.png")
    print("  " + "  ".join(f"{c}: {m:+.3f}+/-{se:.3f}" for c, (m, se) in stat.items()))


if __name__ == "__main__":
    main()
