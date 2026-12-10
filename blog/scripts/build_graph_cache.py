"""Build blog/data/signal_graph.json: the 45-node / 114-edge signal graph the GNN sees.

Needs a SUMO install (`sumo` on PATH, to read the Webster signal programs through TraCI) and the
signal-program file data/sumo/demand/tls_webster.add.xml, which is gitignored (pass --tls if it lives
elsewhere). The graph comes from rl.sumo_env.SumoSignalEnv(...).graph, unchanged. The figure script
reads the cached JSON, so make_all.py runs without SUMO.

    python blog/scripts/build_graph_cache.py [--tls path/to/tls_webster.add.xml]
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
import rl.sumo_env as se  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tls", default="data/sumo/demand/tls_webster.add.xml")
    ap.add_argument("--out", default="blog/data/signal_graph.json")
    args = ap.parse_args()
    net = (ROOT / "data/sumo/lower_manhattan.net.xml").resolve()
    tls = Path(args.tls).resolve()
    # Minimal config: the net plus the signal programs, no demand (only the static programs are read).
    cfg = Path(tempfile.mkdtemp()) / "static.sumocfg"
    cfg.write_text(f'<configuration><input><net-file value="{net}"/><additional-files value="{tls}"/>'
                   f'</input><time><begin value="0"/><end value="10"/></time></configuration>')
    se.CONFIG = cfg
    env = se.SumoSignalEnv(variant="fleet_routes")
    g = env.graph
    nodes = []
    for n, k in enumerate(g.node_ids):
        juncs = {}
        for conn in env.net.getTLS(k).getConnections():
            node = conn[0].getEdge().getToNode()
            juncs[node.getID()] = node.getCoord()
        xs = [p[0] for p in juncs.values()]
        ys = [p[1] for p in juncs.values()]
        nodes.append({"id": k, "x": sum(xs) / len(xs), "y": sum(ys) / len(ys),
                      "approaches": len(env.signals[k].incoming), "phases": len(env.greens[n])})
    edges = [{"src": int(i), "dst": int(j), "length_m": float(a[0]), "min_lanes": int(a[1]),
              "free_flow_s": float(a[2])} for (i, j), a in zip(g.edge_index.T, g.edge_attr)]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"nodes": nodes, "edges": edges}, indent=1))
    print(f"{len(nodes)} nodes, {len(edges)} edges -> {args.out}")


if __name__ == "__main__":
    main()
