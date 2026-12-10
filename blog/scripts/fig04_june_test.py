"""Fig 4: June test, change vs Webster (%) per policy and condition, plus a table of absolute veh-h."""
import matplotlib.pyplot as plt
import numpy as np
from common import (COLOR, COND_LABEL, CONDITIONS, INK, INK2, LABEL, MUTED, ORDER, SURFACE, GRID, load_test,
                    paired, pct_change, save, style, titles)

POLS = [p for p in ORDER if p != "webster"]


def stats():
    rows = {}
    for c in CONDITIONS:
        t = load_test(c)
        ref = t["webster"].wait_total_h
        for p in ORDER:
            m, se, _ = pct_change(t[p].wait_total_h, ref)
            d, dse = paired(t[p].wait_total_h, ref)
            rows[c, p] = dict(n=len(ref), abs=t[p].wait_total_h.mean(), pct=m, pct_se=se, diff=d, diff_se=dse)
    return rows


def bars(rows):
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.6), sharex=True, sharey=True)
    fp = {c: rows[c, "fleet_routes"]["pct"] for c in CONDITIONS}
    top = titles(fig, f"Route-aware control cuts stopped time ~{-fp['normal']:.0f}%, but fails in a 6x surge",
                 "June test, change in total stopped time vs Webster (mean per-episode %).\n"
                 "84 paired episodes per condition. Error bars: \u00b11 paired SE. Negative = less waiting.")
    fig.subplots_adjust(top=top - 0.045, bottom=0.09, left=0.22, right=0.98, hspace=0.3, wspace=0.08)
    y = np.arange(len(POLS))[::-1]
    for ax, c in zip(axes.flat, CONDITIONS):
        ax.axvline(0, color=INK2, lw=1.2)
        for yi, p in zip(y, POLS):
            r = rows[c, p]
            ax.barh(yi, r["pct"], height=0.62, color=COLOR[p], zorder=2)
            ax.errorbar(r["pct"], yi, xerr=r["pct_se"], fmt="none", ecolor=INK, elinewidth=1.8, capsize=6,
                        capthick=1.8, zorder=4)
            x = r["pct"] + np.sign(r["pct"]) * (r["pct_se"] + 3.0)
            ax.text(x, yi, f"{r['pct']:+.0f}%", va="center", ha="left" if r["pct"] > 0 else "right",
                    fontsize=12.5, color=INK)
        ax.set_title(COND_LABEL[c], loc="left", fontsize=14.5, color=INK, pad=6)
        ax.grid(axis="y", visible=False)
        ax.set_yticks(y, [LABEL[p] for p in POLS])
        ax.tick_params(axis="y", length=0)
    for ax in axes[1]:
        ax.set_xlabel("vs Webster (%)")
    axes[0, 0].set_xlim(-72, 50)
    save(fig, "fig04_june_test.png")


def table(rows):
    fig, ax = plt.subplots(figsize=(9, 3.75))
    top = titles(fig, "June test: mean total stopped time per 30-min episode (veh-h)",
                 "84 paired episodes per condition. In brackets: change vs Webster (mean per-episode %).")
    fig.subplots_adjust(top=top, bottom=0.02, left=0.01, right=0.99)
    ax.axis("off")
    cols = ["Policy"] + [COND_LABEL[c].replace(", ", ",\n").replace(" (", "\n(") for c in CONDITIONS]
    body = []
    for p in ORDER:
        row = [LABEL[p]]
        for c in CONDITIONS:
            r = rows[c, p]
            row.append(f"{r['abs']:.1f}" if p == "webster" else f"{r['abs']:.1f}  ({r['pct']:+.0f}%)")
        body.append(row)
    tb = ax.table(cellText=body, colLabels=cols, loc="upper center", cellLoc="center", colLoc="center",
                  colWidths=[0.28, 0.18, 0.18, 0.18, 0.18])
    tb.auto_set_font_size(False)
    tb.set_fontsize(13)
    tb.scale(1, 2.0)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_facecolor(SURFACE)
        cell.set_linewidth(0.8)
        if r == 0:
            cell.set_height(cell.get_height() * 1.6)
            cell.get_text().set_color(INK2)
        if c == 0:
            cell.get_text().set_ha("left")
            cell._loc = "left"
        if r > 0 and ORDER[r - 1] == "fleet_routes":
            cell.get_text().set_fontweight("bold")
    save(fig, "fig04b_june_table.png")


def main():
    style()
    rows = stats()
    for c in CONDITIONS:
        print(" ", c, "  ".join(f"{p}={rows[c, p]['abs']:.2f} ({rows[c, p]['pct']:+.1f}+/-{rows[c, p]['pct_se']:.1f}%)"
                               for p in ORDER))
    bars(rows)
    table(rows)


if __name__ == "__main__":
    main()
