"""Fig 7: change vs Webster by window start, normal June days (21 episodes per window)."""
import matplotlib.pyplot as plt
import numpy as np
from common import COLOR, INK2, LABEL, ORDER, SURFACE, WINDOW_LABEL, load_test, pct_change, save, style, titles

POLS = [p for p in ORDER if p != "webster"]


def main():
    style()
    t = load_test("normal")
    starts = sorted(WINDOW_LABEL)
    res = {}
    for s in starts:
        m = t["webster"].index.get_level_values("start") == s
        ref = t["webster"].wait_total_h[m]
        for p in POLS:
            mu, se, _ = pct_change(t[p].wait_total_h[m], ref)
            res[s, p] = (mu, se, m.sum())
    web = {s: t["webster"].wait_total_h[t["webster"].index.get_level_values("start") == s].mean() for s in starts}
    fr = [res[s, "fleet_routes"][0] for s in starts]
    fig, ax = plt.subplots(figsize=(8.5, 6))
    top = titles(fig, f"fleet_routes gains in every window ({max(fr):.0f}% to {min(fr):.0f}%); traffic is erratic",
                 "Normal June days: change in total stopped time vs Webster by window start\n"
                 "(mean per-episode %, +/- 1 paired SE, 21 episodes per window).")
    fig.subplots_adjust(top=top, bottom=0.15, left=0.11, right=0.97)
    x = np.arange(len(starts))
    off = np.linspace(-0.28, 0.28, len(POLS))
    ax.axhline(0, color=INK2, lw=1.2)
    for o, p in zip(off, POLS):
        mu = [res[s, p][0] for s in starts]
        se = [res[s, p][1] for s in starts]
        ax.errorbar(x + o, mu, yerr=se, fmt="o", ms=9, color=COLOR[p], mec=SURFACE, mew=1.8, elinewidth=1.6,
                    capsize=0, label=LABEL[p], zorder=3)
    ax.set_xticks(x, [f"{WINDOW_LABEL[s]}\nWebster {web[s]:.1f} veh-h" for s in starts])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("vs Webster (%)")
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=1.0)
    ax.set_ylim(-60, 55)
    save(fig, "fig07_time_of_day.png")
    for s in starts:
        print(f"  {WINDOW_LABEL[s]} web={web[s]:.2f} " + " ".join(f"{p}={res[s, p][0]:+.1f}+/-{res[s, p][1]:.1f}" for p in POLS))


if __name__ == "__main__":
    main()
