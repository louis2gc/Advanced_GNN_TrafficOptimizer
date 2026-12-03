"""Through (OO) traffic: entry edge -> exit edge, fitted to hourly OO targets with SUMO's routeSampler.

Targets: OO_b(h) = in_b(h) * OO(h) / C_in(h) on each entry edge b, and
         OO_b'(h) = OO(h) * w_b'(h) / sum_x w_x(h) on each exit edge b' (w = exit weight, MTA for the tunnel).
Interior targets: the two DOT count stations inside the map (Battery Park Underpass West St -> FDR, Battery Pl
eastbound at Washington St), so routeSampler cannot overload interior paths that the boundary counts leave free.
Candidate paths: 3 per (entry, exit) pair from duarouter with randomised edge weights (factor 1-2).
routeSampler picks how many cars use each candidate so the per-hour edge counts match the targets.
"""
import subprocess, sys
import numpy as np

# Interior DOT count stations (README, "Through traffic"): edge -> column of targets_<day>.csv (veh/h, all traffic).
# The through target is the count minus the parking/internal vehicles that the local layer routes over that edge.
INTERIOR_COUNTS = {"1227811498#0": "dot_viaduct_sb",      # West St -> Battery Park Underpass -> FDR, 2012-13
                   "165672323#0": "dot_battery_pl_eb",    # Battery Pl eastbound, West St -> Washington St, 2009
                   # tunnel destination split (the three ramps are fed only by the tunnel)
                   "1230733695#0": "tunnel_to_fdr",       # left across West St at Ward St -> underpass -> FDR
                   "22927903": "tunnel_to_west_st_nb",    # onto West St northbound
                   "46166213": "tunnel_to_grid"}          # Edgar St -> Trinity Pl / Greenwich St


def uturn_pair(entry, exit_edge, max_m=150):
    """True if the exit is the same named road in the opposite direction near the entry (a disguised U-turn)."""
    if not entry.getName() or entry.getName() != exit_edge.getName():
        return False
    (x0, y0), (x1, y1) = entry.getFromNode().getCoord(), exit_edge.getToNode().getCoord()
    return ((x0 - x1) ** 2 + (y0 - y1) ** 2) ** 0.5 < max_m


def local_usage(route_file, edges):
    """Vehicles of the parking/internal layer entering each given edge, per departure hour (approximation:
    hour of departure). Used to subtract them from all-traffic interior counts."""
    import xml.etree.ElementTree as ET
    use = {e: np.zeros(24) for e in edges}
    for _, v in ET.iterparse(route_file):
        if v.tag == "vehicle" and v.find("route") is not None:
            h = int(float(v.get("depart")) // 3600) % 24
            for e in set(v.find("route").get("edges").split()) & set(edges):
                use[e][h] += 1
            v.clear()
    return use


def drop_detours(net_file, cand, ratio=2.5, slack_m=300):
    """Remove candidate routes longer than ratio x straight-line(entry start, exit end) + slack_m.
    These are boundary artefacts, e.g. West St SB in at the north edge -> around the Battery -> Church St out at
    the north edge: a real driver would have turned off north of the map."""
    import sumolib, xml.etree.ElementTree as ET
    net = sumolib.net.readNet(str(net_file))
    tree = ET.parse(cand); root = tree.getroot(); n0 = n1 = 0
    for v in list(root.iter("vehicle")):
        r = v.find("route")
        if r is None:
            r = v.find("routeDistribution/route")
        edges = r.get("edges").split()
        length = sum(net.getEdge(e).getLength() for e in edges)
        (x0, y0), (x1, y1) = net.getEdge(edges[0]).getFromNode().getCoord(), net.getEdge(edges[-1]).getToNode().getCoord()
        n0 += 1
        if length > ratio * ((x0 - x1) ** 2 + (y0 - y1) ** 2) ** 0.5 + slack_m:
            root.remove(v); n1 += 1
    tree.write(cand)
    print(f"dropped {n1} of {n0} candidate routes as detours", flush=True)


def run(cmd):
    print("+", " ".join(map(str, cmd))[:160], flush=True)
    subprocess.run(list(map(str, cmd)), check=True)


def build_through(net_file, tools, out_dir, entries, exits, in_b, w_out, table, vtypes, seed, alternatives=3,
                  local_routes=None):
    trips = out_dir / "through_candidates.trips.xml"
    with open(trips, "w") as f:
        f.write("<routes>\n")
        k = 0
        for e in entries:
            for x in exits:
                if x.getToNode() == e.getFromNode():
                    continue  # immediate U-turn back out
                if uturn_pair(e, x):
                    continue  # same road, back out within 150 m (e.g. FDR SB in -> South St -> FDR NB out)
                for _ in range(alternatives):
                    f.write(f'  <trip id="c{k}" type="bg_through" depart="0" from="{e.getID()}" to="{x.getID()}"/>\n'); k += 1
        f.write("</routes>\n")
    cand = out_dir / "through_candidates.rou.xml"
    run(["duarouter", "-n", net_file, "--additional-files", vtypes, "--route-files", trips, "-o", cand, "--vtype-output", out_dir / "through.vtypes.xml",
         "--ignore-errors", "--no-step-log", "--no-warnings", "--weights.random-factor", "2.0", "--seed", seed])
    # drop_detours(net_file, cand)  # tried: routeSampler then piled traffic on the remaining routes (72k waiting)

    C_in, OO = table.C_in.values, table.OO.values
    local_use = local_usage(local_routes, list(INTERIOR_COUNTS)) if local_routes else None
    counts = out_dir / "through_targets.edgedata.xml"
    with open(counts, "w") as f:
        f.write("<data>\n")
        for h in range(24):
            f.write(f'  <interval id="h{h}" begin="{h * 3600}" end="{(h + 1) * 3600}">\n')
            for b, v in in_b.items():
                f.write(f'    <edge id="{b}" entered="{round(v[h] * OO[h] / C_in[h])}"/>\n')
            tot_w = sum(w[h] for w in w_out.values())
            for x, w in w_out.items():
                if x not in in_b:
                    f.write(f'    <edge id="{x}" entered="{round(OO[h] * w[h] / tot_w)}"/>\n')
            # interior counts (all traffic) minus what the parking/internal layer already puts on that edge
            for edge, col in INTERIOR_COUNTS.items():
                if col in table:
                    tgt = table[col].values[h] - (local_use[edge][h] if local_use else table[col].values[h] * (1 - OO[h] / C_in[h]))
                    f.write(f'    <edge id="{edge}" entered="{max(0, round(tgt))}"/>\n')
            f.write("  </interval>\n")
        f.write("</data>\n")
    out = out_dir / "through.rou.xml"
    run([sys.executable, tools / "routeSampler.py", "-r", cand, "--edgedata-files", counts, "--edgedata-attribute",
         "entered", "-o", out, "--seed", seed, "--prefix", "oo", "--attributes",
         'type="bg_through" departLane="best" departSpeed="max"', "--mismatch-output", out_dir / "through_mismatch.xml"])
    return out
