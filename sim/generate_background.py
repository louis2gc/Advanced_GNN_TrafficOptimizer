"""Generate DOT-informed background (non-ride-hailing) car traffic for the Lower Manhattan SUMO net.

What is data-driven and what is assumed
---------------------------------------
* Time-of-day profile (OBSERVED): mean 15-min volume by hour from all NYC DOT Automated Traffic
  Volume Counts in Manhattan 2022-2026, normalised to peak = 1, separately for weekdays/weekends.
* Boundary volumes (ASSUMED, DOT-ANCHORED): cars enter only on edges that cross the map boundary.
  Each entry edge gets a peak hourly rate = RATE_PER_LANE[road class] x lanes. The per-lane rates are
  hand-set from DOT counts on/near the map (West St ~290 veh/15min, Broadway ~150-180, Water St ~136,
  Pearl St ~107, Liberty St ~43, Broad St ~40; see README notes). Main roads therefore get more cars.
* Anchor (OBSERVED): the one DOT count station inside the map (Pearl St at Beekman St, 2024) is used
  as an extra hourly target on the matching SUMO edges.
* Routes (MODELLED): candidate entry->exit routes come from duarouter with randomised edge weights;
  SUMO's routeSampler.py then picks routes so per-hour counts on entry/exit/anchor edges are matched.
  Flows on interior streets are an outcome of routing, not observed.

Usage
-----
  python sim/generate_background.py --day weekday --begin 0 --end 24 --scale 1.0 --seed 1
Output: data/sumo/background_<day>.rou.xml (+ intermediate files in data/sumo/demand/).
"""
import argparse, os, pathlib, random, subprocess, sys
import pandas as pd, sumolib

ROOT = pathlib.Path(__file__).resolve().parents[1]
NET = ROOT / "data/sumo/lower_manhattan.net.xml"
COUNTS = ROOT / "data/raw/dot/dot_volume_counts_manhattan_2022_2026.parquet"
BBOX = (-74.0209900, 40.7003600, -74.0023600, 40.7098600)  # minlon, minlat, maxlon, maxlat of data/map.osm
BOUNDARY_M = 40  # an edge starting/ending within this distance of the bbox side is a boundary edge

# Peak-hour vehicles / hour / lane entering the map, by OSM road class (assumption, see docstring).
RATE_PER_LANE = {"motorway": 600, "trunk": 500, "motorway_link": 400, "trunk_link": 400,
                 "primary": 350, "secondary": 350, "primary_link": 250, "tertiary": 250,
                 "unclassified": 180, "residential": 150, "living_street": 50}
PEARL_ANCHOR = dict(lat=40.70851, lon=-74.002898, street="Pearl Street", radius_m=60)


def hourly_profile(day):
    vc = pd.read_parquet(COUNTS, columns=["yr", "m", "d", "hh", "vol"])
    vc = vc.astype({"yr": int, "m": int, "d": int, "hh": int, "vol": float})
    date = pd.to_datetime(dict(year=vc.yr, month=vc.m, day=vc.d))
    vc = vc[(date.dt.day_of_week >= 5) == (day == "weekend")]
    prof = vc.groupby("hh").vol.mean()
    return (prof / prof.max()).reindex(range(24)).fillna(0.0)


def pearl_profile(day):
    """Hourly veh/h per direction at the Pearl St station (sum of the four 15-min bins, averaged over days)."""
    bb = pd.read_parquet(ROOT / "data/raw/dot/dot_volume_counts_study_bbox.parquet")
    bb = bb.astype({"yr": int, "m": int, "d": int, "hh": int, "vol": float})
    date = pd.to_datetime(dict(year=bb.yr, month=bb.m, day=bb.d))
    bb = bb[(date.dt.day_of_week >= 5) == (day == "weekend")]
    if bb.empty:
        return {}
    per_day = bb.groupby(["direction", "yr", "m", "d", "hh"]).vol.sum().reset_index()
    return per_day.groupby(["direction", "hh"]).vol.mean().to_dict()


def boundary_edges(net):
    def dist(node):
        lon, lat = net.convertXY2LonLat(*node.getCoord())
        return min((lon - BBOX[0]) * 84300, (BBOX[2] - lon) * 84300, (lat - BBOX[1]) * 111000, (BBOX[3] - lat) * 111000)
    car = [e for e in net.getEdges() if e.allows("passenger") and not e.isSpecial()]
    ent = [e for e in car if dist(e.getFromNode()) < BOUNDARY_M and dist(e.getToNode()) > dist(e.getFromNode()) + 5]
    ext = [e for e in car if dist(e.getToNode()) < BOUNDARY_M and dist(e.getFromNode()) > dist(e.getToNode()) + 5]
    return ent, ext


def peak_rate(edge):
    cls = edge.getType().replace("highway.", "")
    return RATE_PER_LANE.get(cls, 150) * edge.getLaneNumber()


def run(cmd):
    print("+", " ".join(map(str, cmd))[:200], flush=True)
    subprocess.run(list(map(str, cmd)), check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", choices=["weekday", "weekend"], default="weekday")
    ap.add_argument("--begin", type=int, default=0, help="first hour (0-23)")
    ap.add_argument("--end", type=int, default=24, help="last hour, exclusive (1-24)")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="multiply all volumes; use <1 to leave room for ride-hailing/taxi vehicles added separately")
    ap.add_argument("--alternatives", type=int, default=3, help="randomised candidate routes per entry/exit pair")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    sumo_home = os.environ.get("SUMO_HOME") or __import__("sumo").SUMO_HOME
    tools = pathlib.Path(sumo_home) / "tools"
    out_dir = ROOT / "data/sumo/demand"; out_dir.mkdir(parents=True, exist_ok=True)
    net = sumolib.net.readNet(str(NET))
    rng = random.Random(a.seed)

    entries, exits = boundary_edges(net)
    print(f"{len(entries)} entry edges, {len(exits)} exit edges")

    # 1) candidate routes: every entry -> every exit (no immediate U-turn), randomised alternatives
    trips = out_dir / "candidates.trips.xml"
    with open(trips, "w") as f:
        f.write('<routes>\n  <vType id="bg" vClass="passenger"/>\n')
        k = 0
        for e in entries:
            for x in exits:
                if x.getToNode() == e.getFromNode():
                    continue
                for _ in range(a.alternatives):
                    f.write(f'  <trip id="c{k}" type="bg" depart="0" from="{e.getID()}" to="{x.getID()}"/>\n'); k += 1
        f.write("</routes>\n")
    cand = out_dir / "candidates.rou.xml"
    run(["duarouter", "-n", NET, "--route-files", trips, "-o", cand, "--ignore-errors", "--no-step-log",
         "--weights.random-factor", "2.0", "--seed", a.seed, "--no-warnings", "--routing-threads", "4"])

    # 2) hourly count targets on entry, exit and anchor edges
    prof = hourly_profile(a.day)
    pearl = pearl_profile(a.day)
    anchor_edges = []
    ax, ay = net.convertLonLat2XY(PEARL_ANCHOR["lon"], PEARL_ANCHOR["lat"])
    for e, _ in net.getNeighboringEdges(ax, ay, PEARL_ANCHOR["radius_m"]):
        if e.getName() == PEARL_ANCHOR["street"] and e.allows("passenger"):
            anchor_edges.append(e)
    print("hourly profile:", " ".join(f"{h}:{prof[h]:.2f}" for h in range(24)))
    print("Pearl St anchor edges:", [e.getID() for e in anchor_edges], "| observed:", bool(pearl))

    tot_in = sum(peak_rate(e) for e in entries)
    tot_out = sum(peak_rate(x) for x in exits)
    out_balance = tot_in / tot_out  # make exits absorb what enters
    counts = out_dir / f"targets_{a.day}.edgedata.xml"
    with open(counts, "w") as f:
        f.write("<data>\n")
        for h in range(a.begin, a.end):
            f.write(f'  <interval id="h{h}" begin="{(h - a.begin) * 3600}" end="{(h - a.begin + 1) * 3600}">\n')
            for e in entries:
                f.write(f'    <edge id="{e.getID()}" entered="{round(peak_rate(e) * prof[h] * a.scale)}"/>\n')
            for x in exits:
                if x in entries:
                    continue
                f.write(f'    <edge id="{x.getID()}" entered="{round(peak_rate(x) * out_balance * prof[h] * a.scale)}"/>\n')
            if pearl:
                for e in anchor_edges:
                    if e in entries or e in exits:
                        continue
                    # direction of the edge -> EB/WB at this location (Pearl runs roughly SW-NE here)
                    (x0, _), (x1, _) = e.getFromNode().getCoord(), e.getToNode().getCoord()
                    v = pearl.get(("EB" if x1 > x0 else "WB", h))
                    if v is not None:
                        f.write(f'    <edge id="{e.getID()}" entered="{round(v * a.scale)}"/>\n')
            f.write("  </interval>\n")
        f.write("</data>\n")
    print(f"peak-hour entering volume ~{tot_in * prof.max() * a.scale:.0f} veh/h; "
          f"daily total ~{tot_in * prof[a.begin:a.end].sum() * a.scale:.0f} veh")

    # 3) routeSampler: choose routes to match the hourly targets
    out = ROOT / f"data/sumo/background_{a.day}.rou.xml"
    sampled = out_dir / f"sampled_{a.day}.rou.xml"
    run([sys.executable, tools / "routeSampler.py", "-r", cand, "--edgedata-files", counts,
         "--edgedata-attribute", "entered", "-o", sampled, "--seed", a.seed, "--prefix", "bg",
         "--attributes", 'type="bg" departLane="best" departSpeed="max"',
         "--mismatch-output", out_dir / f"mismatch_{a.day}.xml"])
    # insert the vType right after the opening <routes ...> tag so the file is self-contained
    body = sampled.read_text()
    j = body.index(">", body.index("<routes")) + 1
    out.write_text(body[:j] + '\n    <vType id="bg" vClass="passenger" color="200,200,200"/>' + body[j:])
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
