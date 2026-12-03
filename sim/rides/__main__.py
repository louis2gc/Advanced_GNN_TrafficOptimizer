"""Prepare a TLC episode, then build a fixed background replacement under Webster."""

import argparse
from collections import Counter
from datetime import date
import json
from pathlib import Path

import sumolib

from sim.control import CONFIG, Episode
from sim.demand.common import RAW
from sim.rides.balance import balance, gate_profiles, input_paths, materialize_scale, write_config
from sim.rides.demand import Roads, build_requests, load_manifest, save_manifest
from sim.rides.fleet import Fleet


def parse_surge(value):
    try:
        start, end, multiplier = value.split(",")
        start, end, multiplier = int(start), int(end), float(multiplier)
        if not 0 <= start < end <= 86400 or not 1 <= multiplier <= 10:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError("use START_S,END_S,MULTIPLIER with 1 <= multiplier <= 10") from None
    return start, end, multiplier


def prepare(args):
    if (not 0 < args.scale <= 1 or not 0 < args.end <= 86400 or args.seed < 0
            or min(args.hvfhv_drivers, args.yellow_drivers) < 1
            or min(args.external_lag, args.return_lag) < 0):
        raise SystemExit("invalid scale, end, seed, fleet sizes or off-map times")
    if args.surge is not None and args.surge[1] > args.end:
        raise SystemExit("the surge must end within the scenario")
    config = args.config.resolve()
    output = args.output.resolve()
    if (output / "requests.json").exists():
        raise SystemExit(f"use a new scenario directory: {output} already has a request manifest")
    net, = input_paths(config, "net-file")
    roads = Roads(sumolib.net.readNet(str(net)))
    materialize_scale(config, output / "base_routes", args.scale, args.seed)
    roads.gate_profiles = gate_profiles(output / "base_routes", roads)
    if any(not any(map(sum, profiles.values())) for profiles in roads.gate_profiles.values()):
        raise SystemExit("base routes must include through traffic at both entry and exit gates")
    requests, excluded = build_requests(roads, args.date, args.end, args.scale, args.seed, args.raw, args.surge)
    if not requests:
        raise SystemExit("no eligible TLC requests for the selected date and time window")
    meta = {
        "date": str(args.date), "end": args.end, "seed": args.seed, "source_background": str(config),
        "scale": args.scale, "drivers": {"hvfhv": args.hvfhv_drivers, "yellow": args.yellow_drivers},
        "external_lag": args.external_lag, "return_lag": args.return_lag, "surge": args.surge,
        "counts": dict(Counter(request.service for request in requests)), "excluded_after_sampling": excluded,
        "gate_profiles": roads.gate_profiles,
    }
    write_config(output / "baseline.sumocfg", config, output / "base_routes", args.end)
    save_manifest(output / "requests.json", meta, requests)
    print(json.dumps({key: value for key, value in meta.items() if key != "gate_profiles"}, indent=2))


def calibrate(scenario):
    manifest = load_manifest(scenario / "requests.json")
    settings, _ = manifest
    fleet = Fleet.open(scenario, manifest)
    end = settings["end"]
    # Only the final second needs signal/queue subscriptions for the calibration run.
    reference = Episode(scenario / "baseline.sumocfg", start=end - 1, end=end, scale=1,
                        seed=settings["seed"], control_signals=False)
    fleet.bind(reference)
    try:
        reference.reset()
        reference.step({})
    finally:
        reference.close()

    report = balance(scenario, fleet.roads, fleet.reference_trips(), settings["seed"])
    write_config(scenario / "balanced.sumocfg", scenario / "baseline.sumocfg", scenario / "balanced_routes", end)
    print(json.dumps({
        "scenario": str(scenario), "reference_insertions": sum(row["fleet_insertions"] for row in report.values()),
        "background_removed": sum(row["background_removed"] for row in report.values()),
        "unmatched_insertions": sum(row["unmatched_insertions"] for row in report.values()),
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--date", type=date.fromisoformat, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--raw", type=Path, default=RAW / "tlc")
    prep.add_argument("--config", type=Path, default=CONFIG)
    prep.add_argument("--end", type=int, default=36000, help="scenario end in seconds since midnight")
    prep.add_argument("--scale", type=float, default=0.5)
    prep.add_argument("--seed", type=int, default=1)
    prep.add_argument("--hvfhv-drivers", type=int, default=110)
    prep.add_argument("--yellow-drivers", type=int, default=35)
    prep.add_argument("--external-lag", type=int, default=300)
    prep.add_argument("--return-lag", type=int, default=600)
    prep.add_argument("--surge", type=parse_surge, help="START_S,END_S,MULTIPLIER")
    cal = commands.add_parser("calibrate")
    cal.add_argument("scenario", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        calibrate(args.scenario.resolve())


if __name__ == "__main__":
    main()
