"""Build the full background-traffic demand for the Lower Manhattan SUMO network (README.md explains every step).

  python -m sim.build_demand --day weekday --seed 1 [--scale 1.0] [--sigma 0.05]

Writes to data/sumo/:
  demand/vtypes.add.xml      vehicle types (through = grey, parking = blue, internal = green)
  demand/parking.add.xml     parking areas (one per interior street edge, capacity sized from the schedule)
  demand/local.rou.xml       parking trips (enter -> park -> leave) + internal trips, routed by duarouter
  demand/through.rou.xml     through traffic fitted by routeSampler
  demand/targets_<day>.csv   hourly C_in, OO, OI, IO, II, CRZ net flow, ... ; targets_<day>.json fit summary
  background_<day>.sumocfg   full-day simulation (fixed routes, no rerouting)
"""
import argparse, json, math, os, pathlib, subprocess, sys
import numpy as np, pandas as pd, sumolib

from sim.demand import common, targets, parking, internal, through

# Driver behaviour: sigma (random imperfection) 0.2 instead of 0.5, 2.0 m standstill gap instead of 2.5, 1 s
# headway. A common urban calibration; SUMO defaults carry noticeably fewer veh/h/lane than NYC streets.
VTYPES = """<additional>
    <vType id="bg_through" vClass="passenger" sigma="0.2" minGap="2.0" tau="1.0" color="170,170,170"/>
    <vType id="bg_park" vClass="passenger" sigma="0.2" minGap="2.0" tau="1.0" color="30,120,255"/>
    <vType id="bg_internal" vClass="passenger" sigma="0.2" minGap="2.0" tau="1.0" color="40,200,80"/>
</additional>
"""
DAY = 86400


def dropoff_rates(day):
    """2025 ride-hailing drop-offs per day by (hour, study zone): where parking cars go."""
    frames = [pd.read_parquet(f) for f in common.history_files("zone_hour_counts_*.parquet")]
    c = pd.concat(frames)
    c = c[(c.kind == "dropoff") & (c.weekday == (day == "weekday")) & c.zone.isin(common.STUDY_ZONES)]
    per = c.groupby(["hour", "zone"]).trips.sum()  # only relative weights matter
    return {h: per.get(h, pd.Series(dtype=float)).to_dict() for h in range(24)}


def write_local(path, vehicles, ii_trips, rng):
    items = []
    for i, v in enumerate(vehicles):
        pa = "pa_" + v["park"]["edge"]
        if v["t_leave"] < DAY:
            items.append((v["t_arrive"], f'    <trip id="park{i}" type="bg_park" depart="{v["t_arrive"]:.1f}" from="{v["entry"]}" '
                          f'to="{v["exit"]}" departLane="best" departSpeed="max">\n'
                          f'        <stop parkingArea="{pa}" duration="{v["t_leave"] - v["t_arrive"]:.0f}"/>\n    </trip>\n'))
        else:  # overnight: arrives this evening and stays; the same car (yesterday's) leaves this morning
            items.append((v["t_arrive"], f'    <trip id="park{i}" type="bg_park" depart="{v["t_arrive"]:.1f}" from="{v["entry"]}" '
                          f'to="{v["park"]["edge"]}" departLane="best" departSpeed="max">\n'
                          f'        <stop parkingArea="{pa}" until="{DAY * 2}"/>\n    </trip>\n'))
            d0 = rng.uniform(0, 600); until = max(v["t_leave"] - DAY, d0 + 60)
            items.append((d0, f'    <trip id="park{i}n" type="bg_park" depart="{d0:.1f}" from="{v["park"]["edge"]}" '
                          f'to="{v["exit"]}" departPos="0" departSpeed="0">\n'
                          f'        <stop parkingArea="{pa}" until="{until:.0f}"/>\n    </trip>\n'))
    for i, t in enumerate(ii_trips):
        items.append((t["depart"], f'    <trip id="ii{i}" type="bg_internal" depart="{t["depart"]:.1f}" from="{t["origin"]}" '
                      f'to="{t["dest"]}" departPos="random_free" departSpeed="0" arrivalPos="random"/>\n'))
    items.sort(key=lambda x: x[0])
    with open(path, "w") as f:
        f.write("<routes>\n" + "".join(s for _, s in items) + "</routes>\n")


def write_parking(path, pedges, peak):
    with open(path, "w") as f:
        f.write("<additional>\n")
        for p in pedges:
            cap = max(p["kerb_spaces"], math.ceil(1.2 * peak.get(p["edge"], 0)) + 1)
            f.write(f'    <parkingArea id="pa_{p["edge"]}" lane="{p["lane"]}" startPos="3" endPos="{p["length"] - 3:.1f}" '
                    f'roadsideCapacity="{cap}" onRoad="false" friendlyPos="true"/>\n')
        f.write("</additional>\n")


PLANS = {"am": 25200, "md": 43200, "pm": 57600}            # plan -> start of the 1 h demand window it is sized on
SCHEDULE = [(18000, "am"), (36000, "md"), (54000, "pm"), (72000, "md")]  # (time of day, plan); "md" at 00:00


def write_tls_plans(tools, out, local, thr, path, tod=False):
    """tod=False: one "am" plan all day (default). tod=True: am/md/pm plans + WAUT switching (tried: on the
    full day at 100% it was worse, 38.6k vs 27.9k cars waiting at midnight)."""
    import xml.etree.ElementTree as ET
    logics = []
    for prog, begin in (PLANS.items() if tod else [("am", PLANS["am"])]):
        f = out / f"tls_{prog}.add.xml"
        through.run([sys.executable, tools / "tlsCycleAdaptation.py", "-n", common.NET, "-r", f"{local},{thr}",
                     "-b", str(begin), "-o", f, "-p", prog, "--min-cycle", "60", "--max-cycle", "120",
                     "-g", "7", "-y", "3"])
        logics += list(ET.parse(f).getroot().iter("tlLogic"))
    ids = sorted({l.get("id") for l in logics})
    with open(path, "w") as fh:
        fh.write("<additional>\n")
        for l in logics:
            fh.write("    " + ET.tostring(l, encoding="unicode").strip() + "\n")
        for i in (ids if tod else []):
            fh.write(f'    <WAUT refTime="0" id="w_{i}" startProg="md">\n')
            for t, prog in SCHEDULE:
                fh.write(f'        <wautSwitch time="{t}" to="{prog}"/>\n')
            fh.write(f'    </WAUT>\n    <wautJunction wautID="w_{i}" junctionID="{i}"/>\n')
        fh.write("</additional>\n")


def write_cfg(path, net, routes, adds, begin=0, end=DAY, extra=""):
    rel = lambda p: os.path.relpath(p, path.parent)
    path.write_text(f"""<configuration>
    <input>
        <net-file value="{rel(net)}"/>
        <route-files value="{",".join(rel(r) for r in routes)}"/>
        <additional-files value="{",".join(rel(a) for a in adds)}"/>{extra}
    </input>
    <time><begin value="{begin}"/><end value="{end}"/></time>
    <processing><time-to-teleport value="300"/><ignore-route-errors value="true"/></processing>
    <report><no-step-log value="true"/><no-warnings value="true"/></report>
    <gui_only><gui-settings-file value="view.settings.xml"/></gui_only>
</configuration>
""")


def plot(res, dwell, occ_total, day, out_png):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    t = res["table"]; h = t.hour
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    ax[0].plot(h, t.C_in, "k-", label="C_in: all cars entering the map")
    ax[0].plot(h, t.OO, color="gray", ls="--", label="OO: through cars")
    ax[0].set_title("Boundary inflow (veh/h)"); ax[0].legend(fontsize=8)
    ax[1].plot(h, t.OI, color="tab:blue", label="OI: enter & park")
    ax[1].plot(h, t.IO, color="tab:orange", label="IO target: leave parking (beta*io)")
    ax[1].plot(h, dwell["model"], color="tab:orange", ls=":", label="IO from dwell model")
    ax[1].plot(h, t.II, color="tab:green", label="II: internal")
    ax[1].bar(h, t.N_crz_scaled, color="tab:purple", alpha=0.25, label="N = sigma*(CRZ in - out)")
    ax[1].axhline(0, color="k", lw=0.5); ax[1].set_title("Trips that start/end inside (veh/h)"); ax[1].legend(fontsize=7)
    ax[2].plot(np.arange(24 * 60) / 60, occ_total, color="tab:blue")
    ax[2].set_title("Parked background cars in the map (sampled schedule)"); ax[2].set_xlabel("hour")
    for a in ax[:2]: a.set_xlabel("hour")
    fig.suptitle(f"Background demand, {day}"); fig.tight_layout(); fig.savefig(out_png, dpi=110)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", choices=["weekday", "weekend"], default="weekday")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every volume (e.g. to leave room for ride-hailing)")
    ap.add_argument("--tunnel-fdr-share", type=float, default=0.2,
                    help="share of the tunnel's highway-only traffic that turns towards the FDR (assumption)")
    ap.add_argument("--tunnel-local-grid-share", type=float, default=0.5,
                    help="share of the tunnel's grid-bound traffic that enters the grid inside the map (assumption)")
    ap.add_argument("--tod-plans", action="store_true", help="time-of-day signal plans (am/md/pm) instead of one")
    ap.add_argument("--sigma", type=float, default=None, help="override the map's share of CRZ trip ends")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    out = common.OUT; out.mkdir(parents=True, exist_ok=True)
    tools = pathlib.Path(os.environ.get("SUMO_HOME") or __import__("sumo").SUMO_HOME) / "tools"
    net = sumolib.net.readNet(str(common.NET))

    res = targets.compute(net, a.day, a.sigma, a.tunnel_fdr_share, a.tunnel_local_grid_share)
    t = res["table"]
    for col in ["C_in", "OO", "OI", "IO", "II", "C_out"]:
        t[col] *= a.scale
    res["in_b"] = {k: v * a.scale for k, v in res["in_b"].items()}
    targets.save(res, a.day)

    pedges = parking.parking_edges(net, res["zones"])
    dwell = parking.fit_dwell(t.OI.values, t.IO.values, rng)
    vehicles = parking.sample_parking_trips(t.OI.values, dwell, res["in_b"], res["w_out"], pedges, dropoff_rates(a.day), rng)
    peak, occ_total = parking.peak_occupancy(vehicles, pedges)
    pool = internal.load_pool(a.day)
    ii = internal.sample_internal(t.II.values, pool, pedges, rng)

    vt = out / "vtypes.add.xml"; vt.write_text(VTYPES)
    pk = out / "parking.add.xml"; write_parking(pk, pedges, peak)
    local_trips = out / "local.trips.xml"; write_local(local_trips, vehicles, ii, rng)
    local = out / "local.rou.xml"
    through.run(["duarouter", "-n", common.NET, "--additional-files", f"{vt},{pk}", "--route-files", local_trips,
                 "-o", local, "--vtype-output", out / "local.vtypes.xml", "--ignore-errors", "--no-step-log", "--no-warnings", "--weights.random-factor", "1.5",
                 "--seed", a.seed])
    thr = through.build_through(common.NET, tools, out, res["entries"], res["exits"], res["in_b"], res["w_out"], t, vt, a.seed,
                                local_routes=local)

    # Fixed-time signal plans sized to this demand (Webster's method, SUMO tlsCycleAdaptation), one plan per
    # time of day like real NYC signals: "am" from 07-08h demand, "md" from 12-13h, "pm" from 16-17h, switched
    # by a WAUT schedule (05h am, 10h md, 15h pm, 20h md). Replaces netconvert's equal-split 90 s defaults;
    # this is also the "fixed-time" baseline for the controllers.
    tls = out / "tls_webster.add.xml"
    write_tls_plans(tools, out, local, thr, tls, tod=a.tod_plans)
    cfg = common.ROOT / f"data/sumo/background_{a.day}.sumocfg"
    write_cfg(cfg, common.NET, [local, thr], [vt, pk, tls])
    # 06:30 snapshot (full demand) used by data/sumo/weekday_morning.sumocfg; regenerated on every build so it
    # always matches the current network and routes.
    subprocess.run(["sumo", "-c", cfg.name, "--end", "23410", "--save-state.times", "23400",
                    "--save-state.files", "demand/state_weekday_0630.xml.gz", "--no-warnings"],
                   cwd=cfg.parent, check=True, stdout=subprocess.DEVNULL)

    nights = sum(v["t_leave"] >= DAY for v in vehicles)
    summ = dict(res["summary"], dwell=dict(mu_commuter_h=dwell["mu_c"], mu_visitor_h=dwell["mu_v"], w=dwell["w"],
                                            r2=dwell["r2"]),
                vehicles=dict(parking=len(vehicles), overnight=int(nights), internal=len(ii),
                              parking_edges=len(pedges), max_parked=int(occ_total.max())), scale=a.scale, seed=a.seed)
    (out / f"build_{a.day}.json").write_text(json.dumps(summ, indent=2, default=float))
    (common.ROOT / "docs/img").mkdir(parents=True, exist_ok=True)
    plot(res, dwell, occ_total, a.day, common.ROOT / f"docs/img/demand_{a.day}.png")
    print(json.dumps(summ, indent=2, default=float))
    print("config:", cfg.relative_to(common.ROOT))


if __name__ == "__main__":
    main()
