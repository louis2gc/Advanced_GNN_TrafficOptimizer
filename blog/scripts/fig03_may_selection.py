"""Fig 3: optimizer / lambda / checkpoint selection for fleet_routes on May validation (160 paired episodes)."""
import matplotlib.pyplot as plt
from common import INK, INK2, MUTED, SURFACE, load_val, paired, save, style, titles

CKPTS = [100, 125, 150, 175, 200]
CONFIGS = {  # file prefix: (label, colour, marker)
    "cruise_fleet_routes": ("Adam, lambda=1", INK2, "s"),
    "lam_adamw_0.5": ("AdamW, lambda=0.5", "#86b6ef", "o"),   # blue ordinal ramp: lambda 0.5 -> 2
    "lam_adamw_1": ("AdamW, lambda=1", "#3987e5", "o"),
    "lam_adamw_2": ("AdamW, lambda=2", "#184f95", "o"),
}
CHOSEN = ("lam_adamw_2", 175)


def best(vals):
    return min(vals, key=lambda c: vals[c].mean())


def main():
    style()
    web, mp = load_val("webster"), load_val("maxpressure", n=159)
    val = {c: {k: load_val(f"{c}_{k}").loc[web.index].wait_total_h for k in CKPTS} for c in CONFIGS}
    means = {c: [val[c][k].mean() for k in CKPTS] for c in CONFIGS}
    b = {c: best(val[c]) for c in CONFIGS}
    assert (CHOSEN[0], b[CHOSEN[0]]) == CHOSEN
    opt = paired(val["lam_adamw_1"][b["lam_adamw_1"]], val["cruise_fleet_routes"][b["cruise_fleet_routes"]])
    lam = paired(val["lam_adamw_2"][b["lam_adamw_2"]], val["lam_adamw_1"][b["lam_adamw_1"]])
    chosen = val[CHOSEN[0]][CHOSEN[1]]
    vs_web = paired(chosen, web.wait_total_h)

    fig, ax = plt.subplots(figsize=(8, 6.4))
    top = titles(fig, f"AdamW, lambda=2 at iteration 175 wins May validation: {chosen.mean():.1f} veh-h",
                 "fleet_routes configs, mean total stopped time over 160 identical May episodes\n"
                 "(20 days x 4 windows x with/without event). Lower is better. *Max-pressure: 159 episodes.")
    fig.subplots_adjust(top=top, bottom=0.11, left=0.11, right=0.97)
    for ref, name in [(web, "Webster"), (mp, "Max-pressure")]:
        m = ref.wait_total_h.mean()
        ax.axhline(m, color=MUTED, lw=1.5)
        ax.text(CKPTS[0] - 6, m + 0.15, f"{name}: {m:.1f}" + ("*" if len(ref) < len(web) else ""), va="bottom",
                ha="left", color=INK2, fontsize=13)
    for c, (lab, col, mk) in CONFIGS.items():
        ax.plot(CKPTS, means[c], color=col, lw=2, marker=mk, ms=8, mec=SURFACE, mew=2, label=lab)
    ax.plot([CHOSEN[1]], [chosen.mean()], marker="o", ms=17, mfc="none", mec=INK, mew=1.6)
    ax.annotate(f"chosen: {chosen.mean():.1f}\n{vs_web[0]:+.1f} vs Webster", (CHOSEN[1], chosen.mean()),
                xytext=(0, -52), textcoords="offset points", ha="center", color=INK, fontsize=13)
    ax.set_xticks(CKPTS)
    ax.set_xlim(92, 208)
    ax.set_ylim(13.5, 32)
    ax.set_xlabel("Checkpoint (PPO iteration)")
    ax.set_ylabel("May stopped time (veh-h / episode)")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.915), handlelength=1.6, borderaxespad=0.3)
    ax.text(0.02, 0.89, "Paired difference, best checkpoint\nof each config (veh-h, +/- SE):\n"
            f"AdamW - Adam at lambda=1: {opt[0]:+.2f} +/- {opt[1]:.2f}\n"
            f"AdamW lambda=2 - lambda=1: {lam[0]:+.2f} +/- {lam[1]:.2f}",
            transform=ax.transAxes, va="top", ha="left", color=INK2, fontsize=12.5, linespacing=1.4)
    save(fig, "fig03_may_selection.png")
    print(f"  opt {opt[0]:.3f}+/-{opt[1]:.3f} ({b['lam_adamw_1']} vs {b['cruise_fleet_routes']}); "
          f"lam {lam[0]:.3f}+/-{lam[1]:.3f} ({b['lam_adamw_2']} vs {b['lam_adamw_1']}); vs web {vs_web}")


if __name__ == "__main__":
    main()
