"""Make one PNG per junction where we need lane / turn / signal ground truth, plus an overview map.

Each PNG shows the SUMO network as it is now (colour = road class, width = lanes, labels = lane counts,
red dots = traffic lights), a dashed circle around the area to capture, the Apple Maps satellite link and
the questions to answer. Output: archive/zoom_requests/*.png
Usage: python tools/zoom_requests.py
"""
import math, pathlib, sys, textwrap, sumolib, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "archive/zoom_requests"; OUT.mkdir(parents=True, exist_ok=True)
net = sumolib.net.readNet(str(ROOT / "data/sumo/lower_manhattan.net.xml"), withPrograms=True)
COL = {"motorway": "tab:purple", "motorway_link": "violet", "trunk": "tab:red", "primary": "tab:orange",
       "secondary": "gold", "tertiary": "yellowgreen", "residential": "tab:gray", "unclassified": "silver"}

REQ = [
    ("01_tunnel_exit_ramps", 40.7065, -74.0148, 130, "Hugh L. Carey Tunnel exit/entry ramps (between Washington & Greenwich St)",
     ["How many lanes come out of the tunnel, and where do they split (West St northbound / Edgar St->Trinity Pl / West St southbound to FDR)?",
      "Lane arrows on each ramp where it meets West St; is there a traffic light where the ramp joins West St?",
      "How many lanes go INTO the tunnel from West St southbound, and from which lanes of West St?"]),
    ("02_west_st_morris_ward", 40.70667, -74.01594, 90, "West St at Morris St / Joseph P. Ward St (FDR underpass exit)",
     ["Where exactly do the underpass lanes (centre) and the West St surface lanes (side) join: before or after the Ward St crossing?",
      "Can cars from the underpass turn right onto Morris/Ward St? Can West St southbound turn left into it?",
      "Lane arrows on West St in both directions at this crossing."]),
    ("03_battery_pl_west_st", 40.70483, -74.01672, 100, "Battery Pl / West St / Little West St (two signals) + underpass portal",
     ["Lane arrows on every approach: West St northbound surface, West St southbound surface, Battery Pl both ways.",
      "Is the left turn from Battery Pl / West St protected (green arrow) or do cars wait for a gap?",
      "Which lanes of West St southbound dive into the underpass and which stay on the surface?"]),
    ("04_west_st_rector_thames", 40.7085, -74.0153, 120, "West St at West Thames St, Rector St, Carlisle St",
     ["Number of lanes per direction on West St here and any turn bays.",
      "Which of West Thames / Rector / Carlisle St have a traffic light on West St, and which turns are allowed?"]),
    ("05_battery_pl_broadway_state", 40.70454, -74.01426, 90, "Battery Pl / Broadway / State St / Whitehall St (Bowling Green)",
     ["Lane arrows on Battery Pl (both directions), State St, Broadway southbound and Whitehall St.",
      "Which movements are allowed onto State St and Whitehall St?"]),
    ("06_fdr_south_whitehall", 40.7019, -74.0102, 130, "FDR Drive / South St / Whitehall St near the Staten Island Ferry",
     ["Where do the FDR on/off ramps to South St and the Battery Park Underpass start and end, and how many lanes each?",
      "How many lanes does the FDR have on the viaduct here in each direction?"]),
    ("07_water_broad_pearl", 40.7032, -74.0115, 100, "Water St / Broad St / Bridge St / Pearl St",
     ["Lane arrows on Water St (both directions) and Broad St; is Broad St two-way here?",
      "Are Broad/Water and Broad/Pearl/Bridge two separate signals or one?"]),
    ("08_water_old_slip_hanover", 40.70418, -74.00886, 90, "Water St / Old Slip / Hanover Sq",
     ["Lane arrows on Water St; directions of Old Slip and Hanover Sq; any left-turn bays?"]),
    ("09_trinity_cedar_rector", 40.7085, -74.0125, 110, "Trinity Pl / Greenwich St / Rector St / Cedar St",
     ["Lanes on Trinity Pl and Greenwich St and which turns are allowed at Rector and Cedar St."]),
    ("10_tunnel_ramp_to_west_st_sb", 40.70722, -74.01581, 70, "Tunnel exit ramp joining West St SOUTHBOUND (towards the underpass/FDR)",
     ["How many lanes does the ramp from the tunnel have where it joins West St southbound (network: 3)?",
      "How many lanes does West St southbound have just before and just after the ramp joins (network: 3 before, 4 after)?",
      "Does the ramp get its own lane(s) after joining, or must it merge into West St's lanes? Any lane arrows / 'merge' markings?"]),
    ("11_west_st_nb_north_of_battery_pl", 40.70495, -74.01645, 60, "West St NORTHBOUND surface lanes just north of Battery Pl",
     ["How many lanes does West St northbound (the surface roadway east of the underpass portal) have between Battery Pl and the first 30 m north of it? OSM / the network say 1 lane here.",
      "Which Battery Pl movements feed it (left from Battery Pl westbound? right from eastbound?) and with how many lanes?"]),
    ("12_west_st_albany", 40.70988, -74.01487, 70, "West St at Albany St (north edge of the map), both directions",
     ["Lane arrows on West St NORTHBOUND approaching Albany St: is there a left turn into Albany St, and is it a separate left-only lane or shared with through traffic? Is there a green left-turn arrow?",
      "Lane arrows on West St SOUTHBOUND at Albany St (network: 5 lanes) and on both Albany St approaches.",
      "Which way does Albany St run on each side of West St (one-way / two-way)?"]),
]


def draw(ax, lat, lon, rad, labels=True):
    cx, cy = net.convertLonLat2XY(lon, lat)
    for e in net.getEdges():
        shp = e.getShape()
        if not any(math.hypot(x - cx, y - cy) < rad * 1.4 for x, y in shp):
            continue
        xs, ys = zip(*shp)
        ax.plot(xs, ys, color=COL.get(e.getType().replace("highway.", ""), "k"), lw=1 + 1.4 * e.getLaneNumber(),
                alpha=0.75, solid_capstyle="butt")
        (x0, y0), (x1, y1) = shp[-2], shp[-1]
        ax.annotate("", xy=(x1, y1), xytext=(x0 + 0.6 * (x1 - x0), y0 + 0.6 * (y1 - y0)),
                    arrowprops=dict(arrowstyle="-|>", color="k", lw=0.8), annotation_clip=True)
        if labels and e.getLength() > 15:
            mx, my = shp[len(shp) // 2]
            ax.text(mx, my, f"{(e.getName() or e.getType()[8:])[:16]} {e.getLaneNumber()}L", fontsize=6, clip_on=True)
    for n in net.getNodes():
        x, y = n.getCoord()
        if math.hypot(x - cx, y - cy) < rad * 1.4 and n.getType() == "traffic_light":
            ax.plot(x, y, "o", ms=8, color="red", zorder=5)
    ax.set_xlim(cx - rad * 1.25, cx + rad * 1.25); ax.set_ylim(cy - rad * 1.25, cy + rad * 1.25)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    return cx, cy


only = set(sys.argv[1:])  # optional: numbers to (re)draw, e.g. `python tools/zoom_requests.py 10 11`
for name, lat, lon, rad, title, qs in REQ:
    if only and name[:2] not in only:
        continue
    fig = plt.figure(figsize=(10, 13))
    ax = fig.add_axes([0.03, 0.27, 0.94, 0.66])
    cx, cy = draw(ax, lat, lon, rad)
    ax.add_patch(plt.Circle((cx, cy), rad, fill=False, ls="--", lw=2.5, color="blue"))
    ax.plot([cx - rad, cx - rad + 50], [cy - rad * 1.18] * 2, "k-", lw=3); ax.text(cx - rad, cy - rad * 1.15, "50 m")
    fig.text(0.03, 0.965, f"#{name[:2]}  {title}", fontsize=13, weight="bold")
    fig.text(0.03, 0.945, f"Centre {lat:.5f}, {lon:.5f}   Apple Maps: https://maps.apple.com/?ll={lat},{lon}&z=19&t=k",
             fontsize=9, color="navy")
    txt = "Please capture the area inside the blue circle (satellite + a map that shows lane arrows / signals).\n"
    txt += "Questions:\n" + "\n".join("  • " + "\n    ".join(textwrap.wrap(q, 105)) for q in qs)
    txt += "\n\nThis is the SUMO network NOW: colour = road class, line width / label = lanes, arrow = direction,\nred dot = traffic light."
    fig.text(0.03, 0.02, txt, fontsize=9.5, va="bottom", family="monospace")
    for t, c in COL.items():
        ax.plot([], [], color=c, lw=4, label=t)
    ax.legend(loc="upper right", fontsize=7)
    fig.savefig(OUT / f"{name}.png", dpi=110); plt.close(fig)
    print("wrote", OUT / f"{name}.png")

# overview with numbered locations
fig, ax = plt.subplots(figsize=(10, 12))
xmin, ymin, xmax, ymax = net.getBoundary()
for e in net.getEdges():
    xs, ys = zip(*e.getShape())
    ax.plot(xs, ys, color=COL.get(e.getType().replace("highway.", ""), "k"), lw=0.6 + 0.6 * e.getLaneNumber(), alpha=0.6)
for name, lat, lon, rad, title, _ in REQ:
    x, y = net.convertLonLat2XY(lon, lat)
    ax.add_patch(plt.Circle((x, y), rad, fill=False, lw=2, color="blue"))
    ax.text(x + rad * 0.75, y + rad * 0.75, name[:2], fontsize=14, weight="bold", color="blue")
ax.set_xlim(xmin, xmax); ax.set_ylim(ymin + 1900, ymax); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
ax.set_title("Zoom requests (numbers = PNG files in docs/zoom_requests/)")
fig.savefig(OUT / "00_overview.png", dpi=110, bbox_inches="tight"); print("wrote overview")
