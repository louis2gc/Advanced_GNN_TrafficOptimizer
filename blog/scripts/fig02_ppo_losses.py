"""Fig 2: PPO diagnostics for the training run (AdamW, lambda=2) up to the selected checkpoint (175)."""
import matplotlib.pyplot as plt
from common import COLOR, INK, INK2, LABEL, MUTED, load_log, save, style, titles

RUNS = {"traffic": "final_traffic", "fleet_routes": "lam_adamw_2", "all_routes": "final_all_routes",
        "fleet_routes_nograph": "final_fleet_routes_nograph"}
WIN = 10
SELECTED = 175
PANELS = [("policy_loss", "Policy loss"), ("value_loss", "Value loss"), ("entropy", "Entropy")]


def main():
    style()
    logs = {v: load_log(r) for v, r in RUNS.items()}
    logs = {v: d[d.it <= SELECTED] for v, d in logs.items()}      # lam_adamw_2 ran to 200; stop at 175
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    vl = {v: d.value_loss[(d.it > 150) & (d.it <= SELECTED)].mean() for v, d in logs.items()}
    route = [vl[v] for v in RUNS if v != "traffic"]
    top = titles(fig, f"PPO is stable; traffic keeps a higher value loss ({vl['traffic']:.1f} vs {min(route):.1f}-{max(route):.1f})",
                 f"Training run (AdamW, \u03bb=2). Bold: {WIN}-iteration rolling mean; faint: per iteration.\n"
                 "Grey lines: checkpoints every 25 iterations; black: the selected one (175).")
    fig.subplots_adjust(top=top, bottom=0.075, left=0.13, right=0.97, hspace=0.14)
    for ax, (col, name) in zip(axes, PANELS):
        for c in range(25, SELECTED + 1, 25):
            ax.axvline(c, color=INK if c == SELECTED else "#e1e0d9", lw=1.6 if c == SELECTED else 1.0, zorder=0)
        for v, d in logs.items():
            ax.plot(d.it, d[col], color=COLOR[v], lw=0.8, alpha=0.2)
        for v, d in logs.items():
            ax.plot(d.it, d[col].rolling(WIN, min_periods=WIN).mean(), color=COLOR[v], lw=2.0, label=LABEL[v])
        ax.set_ylabel(name)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(-0.006, 0.003)
    axes[0].axhline(0, color=MUTED, lw=0.8)
    axes[2].legend(loc="lower left", ncol=2, handlelength=1.5)
    axes[0].text(SELECTED - 2, 0.0027, "selected checkpoint", color=INK, fontsize=13, va="top", ha="right")
    axes[2].set_xlabel("PPO iteration (16 episodes each)")
    axes[2].set_xlim(0, SELECTED + 3)
    axes[2].set_xticks(range(0, SELECTED + 1, 25))
    for t in axes[2].get_xticklabels():
        t.set_color(INK2)
    save(fig, "fig02_ppo_losses.png")


if __name__ == "__main__":
    main()
