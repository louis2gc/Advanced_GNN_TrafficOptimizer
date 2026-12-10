"""Fig 3: lambda / checkpoint selection for fleet_routes on May validation (160 paired episodes, AdamW)."""
import matplotlib.pyplot as plt
from common import INK, SURFACE, load_val, save, style, titles

CKPTS = [100, 125, 150, 175, 200]
CONFIGS = {  # file prefix: (label, colour) -- blue ordinal ramp, lambda 0.5 -> 2
    "lam_adamw_0.5": ("λ = 0.5", "#86b6ef"),
    "lam_adamw_1": ("λ = 1", "#3987e5"),
    "lam_adamw_2": ("λ = 2", "#184f95"),
}
CHOSEN = ("lam_adamw_2", 175)


def main():
    style()
    web = load_val("webster")                                   # only used to align episodes
    val = {c: {k: load_val(f"{c}_{k}").loc[web.index].wait_total_h for k in CKPTS} for c in CONFIGS}
    means = {c: [val[c][k].mean() for k in CKPTS] for c in CONFIGS}
    best = min(((c, k) for c in CONFIGS for k in CKPTS), key=lambda ck: val[ck[0]][ck[1]].mean())
    assert best == CHOSEN, best
    chosen = val[CHOSEN[0]][CHOSEN[1]].mean()

    fig, ax = plt.subplots(figsize=(8, 5.6))
    top = titles(fig, f"λ = 2 at iteration 175 wins May validation: {chosen:.1f} veh-h",
                 "fleet_routes, mean total stopped time over 160 May validation episodes")
    fig.subplots_adjust(top=top, bottom=0.12, left=0.11, right=0.97)
    for c, (lab, col) in CONFIGS.items():
        ax.plot(CKPTS, means[c], color=col, lw=2.2, marker="o", ms=8, mec=SURFACE, mew=2, label=lab)
    ax.plot([CHOSEN[1]], [chosen], marker="o", ms=17, mfc="none", mec=INK, mew=1.6)
    ax.annotate(f"chosen: {chosen:.1f}", (CHOSEN[1], chosen), xytext=(0, -34), textcoords="offset points",
                ha="center", color=INK, fontsize=13)
    ax.set_xticks(CKPTS)
    ax.set_xlim(92, 208)
    ax.set_ylim(15.5, 23.5)
    ax.set_xlabel("Checkpoint (PPO iteration)")
    ax.set_ylabel("Stopped time (veh-h / episode)")
    ax.legend(loc="upper right", handlelength=1.6)
    save(fig, "fig03_may_selection.png")
    print("  means", {c: [round(m, 2) for m in v] for c, v in means.items()})


if __name__ == "__main__":
    main()
