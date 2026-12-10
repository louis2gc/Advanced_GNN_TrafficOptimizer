"""Fig 11: the graph the GNN sees, drawn over the SUMO road network.

Nodes / edges come from blog/data/signal_graph.json (built by build_graph_cache.py from
rl.sumo_env.SumoSignalEnv(...).graph); road shapes are parsed straight from the SUMO net XML.
"""
import json
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch
from common import AXIS, COLOR, INK, INK2, ROOT, SURFACE, save, style, titles

NET = ROOT / "data/sumo/lower_manhattan.net.xml"
GRAPH = ROOT / "blog/data/signal_graph.json"
NODE = COLOR["fleet_routes"]


def road_shapes():
    """One polyline per non-internal edge that allows passenger cars (first lane's shape)."""
    lines = []
    for e in ET.parse(NET).getroot().iter("edge"):
        if e.get("function"):
            continue
        lanes = e.findall("lane")
        car = [ln for ln in lanes if "passenger" in ln.get("allow", "passenger")
               and "passenger" not in ln.get("disallow", "").split()]
        if not car:
            continue
        pts = [tuple(map(float, p.split(","))) for p in car[0].get("shape").split()]
        lines.append(pts)
    return lines


def main():
    style()
    g = json.loads(GRAPH.read_text())
    nodes, edges = g["nodes"], g["edges"]
    xy = np.array([[n["x"], n["y"]] for n in nodes])
    pairs = {(e["src"], e["dst"]) for e in edges}
    n_bidir = sum((j, i) in pairs for i, j in pairs) // 2
    deg = np.zeros(len(nodes), int)
    for e in edges:
        deg[e["src"]] += 1
        deg[e["dst"]] += 1
    isolated = int((deg == 0).sum())

    fig, ax = plt.subplots(figsize=(9, 8.6))
    top = titles(fig, f"The GNN's graph: {len(nodes)} signals, {len(edges)} directed links",
                 "Node = a controlled signal. Arrow i -> j: traffic leaving i reaches an approach of j\n"
                 "within 4 road segments without crossing another signal. Gray: SUMO road network.")
    fig.subplots_adjust(top=top, bottom=0.01, left=0.01, right=0.99)
    ax.add_collection(LineCollection(road_shapes(), colors=AXIS, linewidths=0.7, zorder=1))
    for e in edges:
        i, j = e["src"], e["dst"]
        rad = 0.18 if (j, i) in pairs else 0.0      # bend two-way links so both arrows show
        ax.add_patch(FancyArrowPatch(xy[i], xy[j], connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
                                     mutation_scale=11, lw=1.3, color=INK2, shrinkA=6, shrinkB=6, zorder=2))
    ax.scatter(xy[:, 0], xy[:, 1], s=90, color=NODE, edgecolor=SURFACE, linewidth=2, zorder=3)
    ax.set_aspect("equal")
    pad = 60
    ax.set_xlim(xy[:, 0].min() - pad, xy[:, 0].max() + pad)
    ax.set_ylim(xy[:, 1].min() - pad - 170, xy[:, 1].max() + pad)
    ax.axis("off")
    ax.text(0.02, 0.02, f"{n_bidir} two-way pairs, {len(edges) - 2 * n_bidir} one-way links"
            + (f"\n{isolated} signal has no signal neighbour" if isolated == 1 else
               f"\n{isolated} signals have no signal neighbour" if isolated else "")
            + "\nMean degree (in + out): " + f"{deg.mean():.1f}",
            transform=ax.transAxes, color=INK2, fontsize=12.5, va="bottom",
            bbox=dict(facecolor=SURFACE, edgecolor="none", pad=3))
    ax.text(0.98, 0.02, "Lower Manhattan\n(north is up)", transform=ax.transAxes, ha="right", va="bottom",
            color=INK, fontsize=12.5)
    save(fig, "fig11_signal_graph.png")
    print(f"  nodes {len(nodes)} edges {len(edges)} two-way pairs {n_bidir} isolated {isolated} "
          f"mean deg {deg.mean():.2f} max deg {deg.max()}")


if __name__ == "__main__":
    main()
