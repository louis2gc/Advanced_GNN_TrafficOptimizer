"""Shared loaders, paired statistics and plot style for the blog figures. Run scripts from the repo root."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path.cwd()
CRUISE = ROOT / "results/cruise"
MORNING = ROOT / "results/morning_run"
FIG = ROOT / "blog/figures"
if not CRUISE.exists():
    raise SystemExit("Run from the repo root (results/cruise not found).")

# ---------------------------------------------------------------- palette (dataviz reference palette, light)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Fixed colour per policy, used in every figure (categorical slots 1-4 in order; baselines are grays).
COLOR = {
    "fleet_routes": "#2a78d6",          # slot 1 blue
    "traffic": "#eb6834",               # slot 2 orange
    "all_routes": "#1baf7a",            # slot 3 aqua
    "fleet_routes_nograph": "#eda100",  # slot 4 yellow
    "webster": INK2,
    "maxpressure": MUTED,
}
LABEL = {
    "webster": "Webster (fixed-time)",
    "maxpressure": "Max-pressure",
    "traffic": "traffic",
    "fleet_routes": "fleet_routes",
    "all_routes": "all_routes",
    "fleet_routes_nograph": "fleet_routes, no graph",
}
ORDER = ["webster", "maxpressure", "traffic", "fleet_routes", "all_routes", "fleet_routes_nograph"]
LEARNED = ["traffic", "fleet_routes", "all_routes", "fleet_routes_nograph"]

# June test files (final models, checkpoint 175).
TEST_FILE = {
    "webster": "webster", "maxpressure": "maxpressure", "traffic": "final_traffic_175",
    "fleet_routes": "lam_adamw_2_175", "all_routes": "final_all_routes_175",
    "fleet_routes_nograph": "final_fleet_routes_nograph_175",
}
CONDITIONS = ["normal", "train_event", "heldout_event", "surge"]
COND_LABEL = {"normal": "Normal day", "train_event": "Event, training venue",
              "heldout_event": "Event, held-out venue", "surge": "Surge (6x requests)"}
WINDOW_LABEL = {28800: "08:00", 45000: "12:30", 63000: "17:30", 79200: "22:00"}


def style():
    plt.rcParams.update({
        "font.family": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14,
        "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": AXIS, "axes.linewidth": 1.0,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.axisbelow": True, "legend.frameon": False,
        "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    })


def titles(fig, title, subtitle=None):
    """Takeaway title + subtitle (may contain one newline), left-aligned at the top of the figure.
    Returns the figure fraction below the header, to pass as subplots_adjust(top=...)."""
    h = fig.get_figheight()
    fig.text(0.015, 1 - 0.14 / h, title, ha="left", va="top", fontsize=17, fontweight="bold", color=INK)
    lines = 0
    if subtitle:
        fig.text(0.015, 1 - 0.50 / h, subtitle, ha="left", va="top", fontsize=13.5, color=INK2,
                 linespacing=1.3)
        lines = subtitle.count("\n") + 1
    return 1 - (0.55 + 0.25 * lines + 0.02) / h


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / name
    fig.savefig(out, dpi=200, transparent=True)   # no background: the figures sit on the page colour
    plt.close(fig)
    print("wrote", out.relative_to(ROOT))


# ---------------------------------------------------------------- data
def load_log(run):
    d = pd.read_csv(CRUISE / "runs" / run / "log.csv")
    d["total_h"] = d.wait_fleet_h + d.wait_bg_h
    d["it"] = d.iter + 1                       # iterations completed (checkpoint k saved after k iterations)
    return d


def load_test(cond):
    """{policy: DataFrame indexed by (day, start)}, rows aligned to Webster's episodes."""
    base = pd.read_csv(CRUISE / "test" / cond / "webster.csv").set_index(["day", "start"]).sort_index()
    out = {}
    for p, f in TEST_FILE.items():
        d = pd.read_csv(CRUISE / "test" / cond / f"{f}.csv").set_index(["day", "start"])
        assert len(d) == len(base) and d.index.is_unique, (cond, p)
        out[p] = d.loc[base.index]
    return out


def load_val(name, n=160):
    """May validation episodes indexed by (day, start, event). maxpressure.csv has 159 rows
    (2026-05-26 12:30 without event is missing)."""
    d = pd.read_csv(CRUISE / "val" / f"{name}.csv").set_index(["day", "start", "event"]).sort_index()
    assert d.index.is_unique and len(d) == n, name
    return d


def paired(a, b):
    """Mean and standard error of the paired difference a - b."""
    x = np.asarray(a, float) - np.asarray(b, float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def pct_change(x, ref):
    """Mean and SE of the per-episode percent change 100 * (x / ref - 1)."""
    p = 100 * (np.asarray(x, float) / np.asarray(ref, float) - 1)
    return p.mean(), p.std(ddof=1) / np.sqrt(len(p)), p
