"""Find where a SUMO run first breaks down: for each 15-min interval, list the busiest edges that are
slowest relative to their speed limit (speed / limit, occupancy, cars entered).

Usage: python tools/timeline.py --scale 1.0 --begin 14400 --end 27000 [--routes ...] [--top 4]
"""
import argparse, pathlib, subprocess, tempfile, xml.etree.ElementTree as ET, sumolib

ROOT = pathlib.Path(__file__).resolve().parents[1]; D = ROOT / "data/sumo/demand"
ap = argparse.ArgumentParser()
ap.add_argument("--scale", type=float, default=1.0)
ap.add_argument("--begin", type=int, default=14400)
ap.add_argument("--end", type=int, default=27000)
ap.add_argument("--routes", nargs="+", default=[str(D / "local.rou.xml"), str(D / "through.rou.xml")])
ap.add_argument("--top", type=int, default=4)
ap.add_argument("--min-entered", type=int, default=20)
a = ap.parse_args()
net_file = ROOT / "data/sumo/lower_manhattan.net.xml"
tmp = pathlib.Path(tempfile.mkdtemp())
(tmp / "ed.add.xml").write_text(f'<additional><edgeData id="ed" file="{tmp}/ed.xml" begin="{a.begin}" end="{a.end}" '
                                f'period="900" excludeEmpty="true"/></additional>')
adds = [D / "vtypes.add.xml", D / "parking.add.xml", D / "tls_webster.add.xml", tmp / "ed.add.xml"]
subprocess.run(["sumo", "-n", str(net_file), "-r", ",".join(a.routes), "-a", ",".join(map(str, adds)),
                "--scale", str(a.scale), "--end", str(a.end), "--time-to-teleport", "300", "--ignore-route-errors",
                "--no-step-log", "--no-warnings"], check=True)
net = sumolib.net.readNet(str(net_file))
for iv in ET.parse(tmp / "ed.xml").getroot():
    rows = []
    for e in iv:
        if not net.hasEdge(e.get("id")) or e.get("speed") is None or float(e.get("entered", 0)) < a.min_entered:
            continue
        E = net.getEdge(e.get("id"))
        rows.append((float(e.get("speed")) / E.getSpeed(), E, float(e.get("speed")), float(e.get("occupancy", 0))))
    rows.sort(key=lambda r: r[0])
    print(f"{float(iv.get('begin')) / 3600:5.2f}h", " | ".join(
        f"{(E.getName() or E.getType()[8:])[:14]}({E.getID()[:12]}) v={v:.1f} occ{o:.0f}%" for _, E, v, o in rows[:a.top]))
