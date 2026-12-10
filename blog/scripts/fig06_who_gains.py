"""Fig 6: fleet (ride-hailing) vs background stopped time per policy, normal June days."""
import matplotlib.pyplot as plt
import numpy as np
from common import INK, INK2, LABEL, ORDER, SURFACE, load_test, save, style, titles

FLEET = "#6250d6"   # violet: component colour, kept apart from the policy hues
BG = "#c3c2b7"      # neutral: background traffic


def main():
    style()
    t = load_test("normal")
    f = {p: t[p].wait_fleet_h.mean() for p in ORDER}
    b = {p: t[p].wait_bg_h.mean() for p in ORDER}
    ch = {p: (100 * (f[p] / f["webster"] - 1), 100 * (b[p] / b["webster"] - 1)) for p in ORDER}
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    fr = ch["fleet_routes"]
    top = titles(fig, f"Both groups gain: fleet_routes cuts fleet waits {-fr[0]:.0f}%, background {-fr[1]:.0f}%",
                 "Normal June days, mean stopped time per 30-min episode (veh-h), 84 episodes.\n"
                 "Right of each bar: total, then (fleet / background) change vs Webster's means.")
    fig.subplots_adjust(top=top - 0.07, bottom=0.11, left=0.27, right=0.97)
    y = np.arange(len(ORDER))[::-1]
    for yi, p in zip(y, ORDER):
        ax.barh(yi, f[p], height=0.6, color=FLEET, label="fleet (ride-hailing)" if p == "webster" else None)
        ax.barh(yi, b[p], left=f[p], height=0.6, color=BG, edgecolor=SURFACE, linewidth=2.5,
                label="background" if p == "webster" else None)
        ax.text(f[p] / 2, yi, f"{f[p]:.1f}", ha="center", va="center", color="white", fontsize=12.5)
        ax.text(f[p] + b[p] / 2, yi, f"{b[p]:.1f}", ha="center", va="center", color=INK, fontsize=12.5)
        lab = f"{f[p] + b[p]:.1f}" if p == "webster" else f"{f[p] + b[p]:.1f}   ({ch[p][0]:+.0f}% / {ch[p][1]:+.0f}%)"
        ax.text(f[p] + b[p] + 0.4, yi, lab, ha="left", va="center", color=INK2, fontsize=12.5)
    ax.set_yticks(y, [LABEL[p] for p in ORDER])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 42)
    ax.set_xlabel("Stopped time (veh-h)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 0.99), ncol=2, handlelength=1.2, borderaxespad=0)
    save(fig, "fig06_who_gains.png")
    print("  " + "  ".join(f"{p}: fleet {f[p]:.2f} ({ch[p][0]:+.1f}%) bg {b[p]:.2f} ({ch[p][1]:+.1f}%)" for p in ORDER))


if __name__ == "__main__":
    main()
