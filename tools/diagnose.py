"""Run a SUMO simulation and rank the junctions where traffic breaks down.

For every teleport ("vehicle waited too long") SUMO logs the lane where it happened. We map that lane to
the junction it feeds, and also collect per-edge waiting time from an edgeData output. The report lists
the worst junctions with street names, control type, lane counts and lat/lon, so they can be checked
against Apple/Google Maps.

Usage:
  python tools/diagnose.py --routes data/sumo/background_weekday.rou.xml --begin 25200 --end 32400 [--scale 1]
"""
import argparse, collections, pathlib, re, subprocess, tempfile, xml.etree.ElementTree as ET
import sumolib

ROOT = pathlib.Path(__file__).resolve().parents[1]
NET = ROOT / "data/sumo/lower_manhattan.net.xml"


def junction_label(net, node):
    names = sorted({e.getName() for e in node.getIncoming() + node.getOutgoing() if e.getName()})
    lon, lat = net.convertXY2LonLat(*node.getCoord())
    return " / ".join(names) or "(unnamed)", lat, lon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", required=True, nargs="+")
    ap.add_argument("--additional", nargs="*", default=[])
    ap.add_argument("--begin", type=int, default=25200)
    ap.add_argument("--end", type=int, default=32400)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--net", default=str(NET))
    ap.add_argument("--rerouting", action="store_true", help="let cars re-plan routes around jams (off by default)")
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()

    net = sumolib.net.readNet(a.net, withPrograms=True)
    tmp = pathlib.Path(tempfile.mkdtemp())
    (tmp / "ed.add.xml").write_text(f'<additional><edgeData id="ed" file="{tmp}/edgedata.xml" period="{a.end - a.begin}" '
                                    f'excludeEmpty="true"/></additional>')
    cmd = ["sumo", "-n", a.net, "-r", ",".join(a.routes), "--begin", a.begin, "--end", a.end, "--scale", a.scale,
           "-a", ",".join([str(tmp / "ed.add.xml")] + a.additional), "--no-step-log", "--time-to-teleport", "300",
           "--duration-log.statistics", "--summary-output", tmp / "summary.xml", "--ignore-route-errors"]
    if a.rerouting:
        cmd += ["--device.rerouting.probability", "1", "--device.rerouting.period", "120"]
    p = subprocess.run(list(map(str, cmd)), capture_output=True, text=True)
    log = p.stdout + p.stderr

    stats = {k: v for k, v in re.findall(r"^\s*(Inserted|Running|Waiting|Teleports|TimeLoss|Duration|Speed): ([^\n]+)", log, re.M)}
    print("simulation:", " | ".join(f"{k} {v}" for k, v in stats.items()))
    steps = list(ET.parse(tmp / "summary.xml").getroot()) if (tmp / "summary.xml").exists() else []
    if not steps:
        raise SystemExit("SUMO failed:\n" + "\n".join(l for l in log.splitlines() if not l.startswith("Warning"))[-2000:])
    last = steps[-1].attrib
    print(f"at end: running={last['running']} waiting-to-enter={last['waiting']} halting={last['halting']}")

    tele = collections.Counter()
    kinds = collections.defaultdict(collections.Counter)
    for kind, lane in re.findall(r"waited too long \(([a-z]+)\), lane='([^']+)'", log):
        if lane.startswith(":"):  # internal lane of a junction
            node = net.getNode(lane[1:].rsplit("_", 2)[0]) if net.hasNode(lane[1:].rsplit("_", 2)[0]) else None
        else:
            node = net.getEdge(lane.rsplit("_", 1)[0]).getToNode()
        if node is None:
            continue
        tele[node.getID()] += 1; kinds[node.getID()][kind] += 1

    wait = collections.Counter()
    for e in ET.parse(tmp / "edgedata.xml").getroot().iter("edge"):
        if net.hasEdge(e.get("id")):
            wait[net.getEdge(e.get("id")).getToNode().getID()] += float(e.get("waitingTime", 0))

    print(f"\nTop {a.top} junctions by waiting time (vehicle-hours) and teleports:")
    print(f"{'veh-h':>6} {'tele':>4}  {'type':18s} {'lat,lon':20s} streets / incoming lanes")
    for nid, w in wait.most_common(a.top):
        node = net.getNode(nid)
        name, lat, lon = junction_label(net, node)
        ins = ", ".join(f"{e.getName() or e.getType()[8:]}:{e.getLaneNumber()}" for e in node.getIncoming())
        k = "/".join(f"{x}{c}" for x, c in kinds[nid].items())
        print(f"{w / 3600:6.1f} {tele[nid]:4d}  {node.getType():18s} {lat:.5f},{lon:.5f}  {name}  [in: {ins}] {k}")


if __name__ == "__main__":
    main()
