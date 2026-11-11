"""Through (OO) traffic: entry edge -> exit edge, fitted to hourly OO targets with SUMO's routeSampler.

Targets: OO_b(h) = in_b(h) * OO(h) / C_in(h) on each entry edge b, and
         OO_b'(h) = OO(h) * w_b'(h) / sum_x w_x(h) on each exit edge b' (w = exit weight, MTA for the tunnel).
Candidate paths: 3 per (entry, exit) pair from duarouter with randomised edge weights (factor 1-2).
routeSampler picks how many cars use each candidate so the per-hour edge counts match the targets.
"""
import subprocess, sys
import numpy as np


def run(cmd):
    print("+", " ".join(map(str, cmd))[:160], flush=True)
    subprocess.run(list(map(str, cmd)), check=True)


def build_through(net_file, tools, out_dir, entries, exits, in_b, w_out, table, vtypes, seed, alternatives=3):
    trips = out_dir / "through_candidates.trips.xml"
    with open(trips, "w") as f:
        f.write("<routes>\n")
        k = 0
        for e in entries:
            for x in exits:
                if x.getToNode() == e.getFromNode():
                    continue  # immediate U-turn back out
                for _ in range(alternatives):
                    f.write(f'  <trip id="c{k}" type="bg_through" depart="0" from="{e.getID()}" to="{x.getID()}"/>\n'); k += 1
        f.write("</routes>\n")
    cand = out_dir / "through_candidates.rou.xml"
    run(["duarouter", "-n", net_file, "--additional-files", vtypes, "--route-files", trips, "-o", cand, "--vtype-output", out_dir / "through.vtypes.xml",
         "--ignore-errors", "--no-step-log", "--no-warnings", "--weights.random-factor", "2.0", "--seed", seed])

    C_in, OO = table.C_in.values, table.OO.values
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
            f.write("  </interval>\n")
        f.write("</data>\n")
    out = out_dir / "through.rou.xml"
    run([sys.executable, tools / "routeSampler.py", "-r", cand, "--edgedata-files", counts, "--edgedata-attribute",
         "entered", "-o", out, "--seed", seed, "--prefix", "oo", "--attributes",
         'type="bg_through" departLane="best" departSpeed="max"', "--mismatch-output", out_dir / "through_mismatch.xml"])
    return out
