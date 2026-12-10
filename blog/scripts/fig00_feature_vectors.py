"""Fig 0: what each controller sees. Node inputs (per approach + per signal) and edge features, coloured by
controller. Mirrors rl/contract.py (CHANNELS, EDGE_FEATURES, apply_variant) and rl/model.py (node init)."""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import AXIS, COLOR, INK, INK2, MUTED, SURFACE, save, style, titles

APPROACH = ["queue", "recent\narrivals", "downstream\noccupancy", "ETA\n0-30 s", "ETA\n30-60 s", "ETA\n60-120 s"]
SIGNAL = ["current\nphase", "time in\ngreen", "in\ntransition"]
EDGE = ["length\n(m)", "lanes", "free-flow\ntime (s)"]
ROWS = ["traffic", "fleet_routes", "all_routes"]
ETA_TEXT = {"traffic": "zeroed", "fleet_routes": "fleet", "all_routes": "fleet+bg"}
W, H, GAP = 1.0, 0.62, 0.08          # cell width / height / spacing (data units)
EDGE_FILL = "#d9d8d1"
ZERO = "#eeede8"                     # channel set to zero


def cell(ax, x, y, fill, text="", hatch=None, tcolor="white"):
    ax.add_patch(Rectangle((x, y), W - GAP, H - GAP, facecolor=fill, edgecolor=SURFACE if not hatch else AXIS,
                           hatch=hatch, linewidth=1.2 if hatch else 0))
    if text:
        ax.text(x + (W - GAP) / 2, y + (H - GAP) / 2, text, ha="center", va="center", fontsize=11.5, color=tcolor)


def header(ax, x, y, labels):
    for k, lab in enumerate(labels):
        ax.text(x + k * W + (W - GAP) / 2, y, lab, ha="center", va="bottom", fontsize=11.5, color=INK2,
                linespacing=1.1)


def bracket(ax, x0, x1, y, text):
    ax.plot([x0, x0, x1 - GAP, x1 - GAP], [y - 0.08, y, y, y - 0.08], color=MUTED, lw=1.2)
    ax.text((x0 + x1 - GAP) / 2, y + 0.06, text, ha="center", va="bottom", fontsize=12.5, color=INK)


def main():
    style()
    fig, ax = plt.subplots(figsize=(9, 6.0))
    top = titles(fig, "What each controller sees",
                 "Same model and input size for every controller: only the route (ETA) channels differ.")
    fig.subplots_adjust(top=top, bottom=0.02, left=0.02, right=0.98)
    ax.axis("off")
    ax.grid(False)
    x0 = 2.0                                     # first cell column, leaves room for row labels
    xs = x0 + len(APPROACH) * W + 0.35           # signal-level block start

    # ---- node vector
    y_top = 4.2
    bracket(ax, x0, x0 + len(APPROACH) * W, y_top + 1.02, "per incoming approach (× up to 11, pooled)")
    bracket(ax, xs, xs + len(SIGNAL) * W, y_top + 1.02, "per signal")
    header(ax, x0, y_top + 0.12, APPROACH)
    header(ax, xs, y_top + 0.12, SIGNAL)
    ax.text(0.05, y_top + 1.1, "Node features", fontsize=14.5, fontweight="bold", color=INK, va="bottom")
    for r, v in enumerate(ROWS):
        y = y_top - (r + 1) * H
        ax.text(x0 - 0.15, y + (H - GAP) / 2, v, ha="right", va="center", fontsize=13, color=COLOR[v],
                fontweight="bold")
        for k in range(len(APPROACH)):
            if k < 3:
                cell(ax, x0 + k * W, y, COLOR[v])
            elif v == "traffic":
                cell(ax, x0 + k * W, y, ZERO, "0", tcolor=MUTED)
            else:
                cell(ax, x0 + k * W, y, COLOR[v], ETA_TEXT[v])
        for k in range(len(SIGNAL)):
            cell(ax, xs + k * W, y, COLOR[v])
    ax.text(0.05, y_top - 3 * H - 0.12,
            "ETA = vehicles expected at the approach within that horizon (current position + assigned route).\n"
            "fleet = ride-hailing + taxis.  fleet+bg = all vehicles, summed into the same 3 channels.\n"
            "0 = channel set to zero.  The no-graph variant sees the same inputs as fleet_routes.",
            ha="left", va="top", fontsize=11.5, color=INK2, linespacing=1.4)

    # ---- edge vector
    y_e = -0.25
    ax.text(0.05, y_e + H + 0.62, "Edge features", fontsize=14.5, fontweight="bold", color=INK, va="bottom")
    header(ax, x0, y_e + H + 0.04, EDGE)
    ax.text(x0 - 0.15, y_e + (H - GAP) / 2, "all", ha="right", va="center", fontsize=13, color=INK2,
            fontweight="bold")
    for k in range(len(EDGE)):
        cell(ax, x0 + k * W, y_e, EDGE_FILL)
    ax.text(x0 + len(EDGE) * W + 0.2, y_e + (H - GAP) / 2,
            "one vector per signal-to-signal link,\nused in attention keys and values",
            ha="left", va="center", fontsize=11.5, color=INK2)

    ax.set_xlim(0, xs + len(SIGNAL) * W + 0.1)
    ax.set_ylim(y_e - 0.1, y_top + 1.55)
    ax.set_aspect("equal")
    save(fig, "fig00_feature_vectors.png")


if __name__ == "__main__":
    main()
