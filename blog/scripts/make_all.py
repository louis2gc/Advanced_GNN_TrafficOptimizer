"""Regenerate every blog figure. Run from the repo root:  python blog/scripts/make_all.py [fig04 fig07 ...]

Needs pandas + matplotlib only. The graph figure (fig11) reads blog/data/signal_graph.json and parses the SUMO net
XML directly. Rebuilding that JSON needs SUMO; see
build_graph_cache.py.
"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

SCRIPTS = [
    "fig00_feature_vectors", "fig02_ppo_losses", "fig03_may_selection", "fig04_june_test",
    "fig06_who_gains", "fig07_time_of_day", "fig08_graph_vs_nograph", "fig09_surge_robustness",
    "fig10_pickup_waits", "fig11_signal_graph", "figA1_preliminary_run",
]


def main():
    only = sys.argv[1:]
    for name in SCRIPTS:
        if only and not any(name.startswith(o) for o in only):
            continue
        print(f"[{name}]")
        importlib.import_module(name).main()


if __name__ == "__main__":
    main()
