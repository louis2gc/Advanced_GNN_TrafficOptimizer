"""Fig 9: moderate surge (morning run, 2x fleet requests for 15 min, 3 seeds) vs extreme surge (cruise test, 6x)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import COLOR, INK, INK2, LABEL, MORNING, SURFACE, load_test, pct_change, save, style, titles

POLS = ["maxpressure", "traffic", "fleet_routes", "all_routes"]


def morning(kind):
    """{policy: (mean %, SE %, [per-seed mean %])} vs Webster, paired on date (22 windows)."""
    d = pd.read_csv(MORNING / f"{kind}-episodes.csv")
    d["tot"] = d.wait_fleet_h + d.wait_bg_h
    web = d[d.variant == "webster"].set_index("date").tot.sort_index()
    out = {}
    for p in POLS:
        s = d[d.variant == p]
        per_seed = []
        pct = []
        for _, g in s.groupby("training_seed", dropna=False):
            g = g.set_index("date").tot.loc[web.index]
            pc = 100 * (g / web - 1)
            per_seed.append(pc.mean())
            pct.append(pc.values)
        pct = np.mean(pct, axis=0)          # seed-averaged per-window % change
        out[p] = (pct.mean(), pct.std(ddof=1) / np.sqrt(len(pct)), per_seed, len(web))
    return out


def cruise(cond):
    t = load_test(cond)
    out = {}
    for p in POLS:
        m, se, pc = pct_change(t[p].wait_total_h, t["webster"].wait_total_h)
        out[p] = (m, se, [], len(pc))
    return out


def main():
    style()
    panels = [("Moderate surge: 2x requests for 15 min\n(morning run, 3 seeds per variant, 22 windows)",
               morning("main"), morning("surge")),
              ("Extreme surge: every request copied 6x\n(final models, 84 windows)", cruise("normal"), cruise("surge"))]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 5.6), sharex=True, sharey=True)
    fr_m, fr_x = panels[0][2]["fleet_routes"][0], panels[1][2]["fleet_routes"][0]
    top = titles(fig, f"Route-aware policies survive a moderate surge ({fr_m:+.0f}%) but not a 6x one ({fr_x:+.0f}%)",
                 "Change in total stopped time vs Webster on the same windows (mean per-episode %, +/- 1 SE).\n"
                 "Hollow: same windows without the surge; filled: with it. Small dots: individual seeds.")
    fig.subplots_adjust(top=top - 0.07, bottom=0.12, left=0.15, right=0.98, wspace=0.08)
    y = np.arange(len(POLS))[::-1]
    for ax, (name, base, surge) in zip(axes, panels):
        ax.axvline(0, color=INK2, lw=1.2)
        ax.grid(axis="y", visible=False)
        ax.set_title(name, loc="left", fontsize=13.5, color=INK, pad=8)
        for yi, p in zip(y, POLS):
            b, s = base[p][0], surge[p][0]
            ax.annotate("", xy=(s, yi), xytext=(b, yi),
                        arrowprops=dict(arrowstyle="-|>", color=COLOR[p], lw=1.8, shrinkA=6, shrinkB=6,
                                        mutation_scale=14))
            ax.plot([b], [yi], "o", ms=10, mfc=SURFACE, mec=COLOR[p], mew=2, zorder=3)
            ax.errorbar([s], [yi], xerr=[surge[p][1]], fmt="o", ms=10, color=COLOR[p], mec=SURFACE, mew=1.5,
                        elinewidth=1.6, capsize=0, zorder=4)
            for v in (surge[p][2] if len(surge[p][2]) > 1 else []):
                ax.plot([v], [yi - 0.22], "o", ms=5, color=COLOR[p], alpha=0.8, mec="none")
            ax.text(s, yi + 0.2, f"{s:+.0f}%", ha="center", va="bottom", fontsize=12.5, color=INK)
        ax.set_yticks(y, [LABEL[p] for p in POLS])
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("vs Webster (%)")
    axes[0].set_xlim(-45, 35)
    axes[0].set_ylim(-0.6, len(POLS) - 0.4)
    save(fig, "fig09_surge_robustness.png")
    for (name, base, surge) in panels:
        print("  " + name.split(":")[0] + ": " + "  ".join(
            f"{p} {base[p][0]:+.1f}->{surge[p][0]:+.1f}+/-{surge[p][1]:.1f} seeds={np.round(surge[p][2], 1).tolist()}"
            for p in POLS))


if __name__ == "__main__":
    main()
