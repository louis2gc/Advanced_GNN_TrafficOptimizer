"""Add a short stub beyond the map edge wherever a road is cut AT a junction.

The OSM bbox sometimes cuts a road exactly at an intersection (e.g. West St northbound at Albany St). netconvert
then ends the road at that junction: through lanes connect to nothing and every car leaving the map must
finish its trip in the last few metres, queued behind the junction's signal. In reality the road continues.

For every car edge that ends at a node within BOUNDARY_M of the bbox side and has no straight continuation,
we add a node STUB_M further along the edge direction and an edge to it with the same lanes/speed/type,
connected lane-by-lane straight ahead. Symmetrically for roads that start at such a node with no straight
predecessor. The new stubs become the entry/exit edges of the demand model.

Usage: python scripts/extend_boundary.py NET.net.xml   (rewrites NET in place via netconvert)
"""
import math, subprocess, sys, tempfile, pathlib, sumolib

BBOX = (-74.0209900, 40.7003600, -74.0023600, 40.7098600)
BOUNDARY_M, STUB_M, STUB_IN_M = 15, 60, 60  # node within 15 m of the bbox side; exit / entry stub lengths (250 m entries were tried: more cars got in and jammed inside)
# Entry stubs are long so a queue at the first signal can extend 'north of the map' instead of blocking insertion.
path = sys.argv[1]
net = sumolib.net.readNet(path)


def dist(node):
    lon, lat = net.convertXY2LonLat(*node.getCoord())
    return min((lon - BBOX[0]) * 84300, (BBOX[2] - lon) * 84300, (lat - BBOX[1]) * 111000, (BBOX[3] - lat) * 111000)


def car(e):
    return e.allows("passenger") and not e.isSpecial() and not e.getType().endswith("_link")


def straight_out(e):
    return any(c.getDirection() == "s" for l in e.getLanes() for c in l.getOutgoing())


def straight_in(e):
    return any(c.getDirection() == "s" for i in e.getIncoming() for l in i.getLanes() for c in l.getOutgoing()
               if c.getToLane().getEdge() == e)


nodes, edges, cons = [], [], []
for e in net.getEdges():
    if not car(e):
        continue
    shp = e.getShape()
    t, f = e.getToNode(), e.getFromNode()
    # exit cut at a junction: ends near the side, the node has other car edges, no straight continuation
    if dist(t) < BOUNDARY_M and len([o for o in t.getOutgoing() if car(o)]) > 0 and not straight_out(e):
        (x0, y0), (x1, y1) = shp[-2], shp[-1]
        k = STUB_M / math.hypot(x1 - x0, y1 - y0)
        nid = f"stub_out_{e.getID()}"
        nodes.append(f'<node id="{nid}" x="{t.getCoord()[0] + (x1 - x0) * k:.2f}" y="{t.getCoord()[1] + (y1 - y0) * k:.2f}" type="priority"/>')
        edges.append(f'<edge id="out_{e.getID()}" from="{t.getID()}" to="{nid}" numLanes="{e.getLaneNumber()}" '
                     f'speed="{e.getSpeed():.2f}" type="{e.getType()}" name="{e.getName()}"/>')
        cons += [f'<connection from="{e.getID()}" to="out_{e.getID()}" fromLane="{i}" toLane="{i}"/>' for i in range(e.getLaneNumber())]
        print("exit stub ", e.getID(), e.getName(), e.getLaneNumber(), "lanes")
    # entry cut at a junction: starts near the side, the node has other car edges, no straight predecessor
    if dist(f) < BOUNDARY_M and len([i for i in f.getIncoming() if car(i)]) > 0 and not straight_in(e):
        (x0, y0), (x1, y1) = shp[0], shp[1]
        k = STUB_IN_M / math.hypot(x1 - x0, y1 - y0)
        nid = f"stub_in_{e.getID()}"
        nodes.append(f'<node id="{nid}" x="{f.getCoord()[0] - (x1 - x0) * k:.2f}" y="{f.getCoord()[1] - (y1 - y0) * k:.2f}" type="priority"/>')
        edges.append(f'<edge id="in_{e.getID()}" from="{nid}" to="{f.getID()}" numLanes="{e.getLaneNumber()}" '
                     f'speed="{e.getSpeed():.2f}" type="{e.getType()}" name="{e.getName()}"/>')
        cons += [f'<connection from="in_{e.getID()}" to="{e.getID()}" fromLane="{i}" toLane="{i}"/>' for i in range(e.getLaneNumber())]
        print("entry stub", e.getID(), e.getName(), e.getLaneNumber(), "lanes")

if not edges:
    print("no cut roads"); sys.exit(0)
tmp = pathlib.Path(tempfile.mkdtemp())
(tmp / "n.nod.xml").write_text("<nodes>\n" + "\n".join(nodes) + "\n</nodes>\n")
(tmp / "e.edg.xml").write_text("<edges>\n" + "\n".join(edges) + "\n</edges>\n")
(tmp / "c.con.xml").write_text("<connections>\n" + "\n".join(cons) + "\n</connections>\n")
subprocess.run(["netconvert", "-s", path, "-n", tmp / "n.nod.xml", "-e", tmp / "e.edg.xml", "-x", tmp / "c.con.xml",
                "--offset.disable-normalization", "--tls.rebuild", "-o", path, "--no-warnings"], check=True)
print(f"added {len(edges)} stubs")
