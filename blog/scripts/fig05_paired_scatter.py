"""Fig 5: per-episode fleet_routes vs Webster on normal June days, with the diagonal."""
import matplotlib.pyplot as plt
from common import COLOR, INK2, MUTED, SURFACE, load_test, save, style, titles


def main():
    style()
    t = load_test("normal")
    x, y = t["webster"].wait_total_h, t["fleet_routes"].wait_total_h
    below = int((y < x).sum())
    n = len(x)
    fig, ax = plt.subplots(figsize=(7, 7.2))
    top = titles(fig, f"fleet_routes beats Webster in {below} of {n} normal June episodes",
                 "Total stopped time per 30-min episode (veh-h), same day, window and demand.\n"
                 "Points below the diagonal: fleet_routes waited less.")
    fig.subplots_adjust(top=top, bottom=0.1, left=0.12, right=0.96)
    lo, hi = 0, max(x.max(), y.max()) * 1.05
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1.2)
    ax.text(hi * 0.97, hi * 0.97 - 1.2, "equal", ha="right", va="top", color=MUTED, fontsize=12, rotation=45,
            rotation_mode="anchor")
    ax.scatter(x, y, s=62, color=COLOR["fleet_routes"], edgecolor=SURFACE, linewidth=1.5, zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("Webster (veh-h)")
    ax.set_ylabel("fleet_routes (veh-h)")
    r = (y / x).median()
    ax.text(0.04, 0.95, f"median ratio {r:.2f}\n(fleet_routes / Webster)", transform=ax.transAxes, va="top",
            color=INK2, fontsize=13)
    save(fig, "fig05_paired_scatter.png")
    print(f"  below diagonal {below}/{n}; median ratio {r:.3f}; range web {x.min():.1f}-{x.max():.1f}")


if __name__ == "__main__":
    main()
