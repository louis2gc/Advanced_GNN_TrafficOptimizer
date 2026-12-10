"""Fig 10: mean ride-hailing pickup wait per policy and condition (June test)."""
import matplotlib.pyplot as plt
import numpy as np
from common import COLOR, COND_LABEL, CONDITIONS, INK2, LABEL, ORDER, SURFACE, load_test, save, style, titles


def main():
    style()
    pw = {(c, p): d.pickup_wait_s.mean() for c in CONDITIONS for p, d in load_test(c).items()}
    rng = {c: (min(pw[c, p] for p in ORDER), max(pw[c, p] for p in ORDER)) for c in CONDITIONS}
    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    top = titles(fig, f"Signals barely move pickup waits: ~{np.mean([pw['normal', p] for p in ORDER]):.0f} s normal, "
                      f"~{np.mean([pw[c, p] for c in CONDITIONS[1:3] for p in ORDER]):.0f} s with events",
                 "Mean wait from ride request to pickup (s), June test, 84 episodes per condition.\n"
                 "Range across the six policies printed above each group.")
    fig.subplots_adjust(top=top, bottom=0.17, left=0.11, right=0.97)
    x = np.arange(len(CONDITIONS))
    w = 0.13
    for k, p in enumerate(ORDER):
        ax.bar(x + (k - 2.5) * w, [pw[c, p] for c in CONDITIONS], width=w - 0.02, color=COLOR[p], label=LABEL[p])
    ax.set_xticks(x, [COND_LABEL[c].replace(", ", ",\n").replace(" (", "\n(") for c in CONDITIONS])
    for xi, c in zip(x, CONDITIONS):
        lo, hi = rng[c]
        ax.text(xi, hi + 15, f"{lo:.0f}-{hi:.0f} s", ha="center", va="bottom", color=INK2, fontsize=12.5)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Pickup wait (s)")
    ax.set_ylim(0, 1000)
    ax.legend(loc="upper left", ncol=3, handlelength=1.0, columnspacing=1.0, fontsize=12)
    _ = SURFACE
    save(fig, "fig10_pickup_waits.png")
    for c in CONDITIONS:
        print(f"  {c}: " + " ".join(f"{p}={pw[c, p]:.0f}" for p in ORDER))


if __name__ == "__main__":
    main()
