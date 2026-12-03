"""Draw part of the SUMO network (edges by road class, lane count as width, arrows for direction,
traffic lights as red dots) to compare against Apple/Google Maps.
Usage: python tools/plot_area.py LAT LON RADIUS_M out.png [--labels]
"""
import sys, math, sumolib, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

lat, lon, rad, out = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
net = sumolib.net.readNet("data/sumo/lower_manhattan.net.xml", withPrograms=True)
cx, cy = net.convertLonLat2XY(lon, lat)
col = {"motorway": "tab:purple", "motorway_link": "violet", "trunk": "tab:red", "primary": "tab:orange",
       "secondary": "gold", "tertiary": "yellowgreen", "residential": "tab:gray", "unclassified": "silver"}
fig, ax = plt.subplots(figsize=(11, 11))
for e in net.getEdges():
    shp = e.getShape()
    if not any(math.hypot(x - cx, y - cy) < rad * 1.3 for x, y in shp):
        continue
    t = e.getType().replace("highway.", "")
    xs, ys = zip(*shp)
    ax.plot(xs, ys, color=col.get(t, "k"), lw=1.2 + 1.3 * e.getLaneNumber(), alpha=0.75, solid_capstyle="butt")
    (x0, y0), (x1, y1) = shp[-2], shp[-1]
    ax.annotate("", xy=(x1, y1), xytext=(x0 + 0.6 * (x1 - x0), y0 + 0.6 * (y1 - y0)),
                arrowprops=dict(arrowstyle="-|>", color="k", lw=0.8))
    if len(sys.argv) > 5:
        mx, my = shp[len(shp) // 2]
        ax.text(mx, my, f"{e.getName()[:14]} {e.getLaneNumber()}L", fontsize=6, clip_on=True)
for n in net.getNodes():
    x, y = n.getCoord()
    if math.hypot(x - cx, y - cy) < rad * 1.3:
        ax.plot(x, y, "o", ms=7 if n.getType() == "traffic_light" else 3,
                color="red" if n.getType() == "traffic_light" else "k")
ax.set_xlim(cx - rad, cx + rad); ax.set_ylim(cy - rad, cy + rad); ax.set_aspect("equal")
ax.set_title(f"SUMO net around {lat:.5f},{lon:.5f} (r={rad:.0f} m). Red dots = traffic lights; width = lanes")
for t, c in col.items(): ax.plot([], [], color=c, lw=4, label=t)
ax.legend(loc="lower left", fontsize=8); fig.savefig(out, dpi=130, bbox_inches="tight")
print("wrote", out)
