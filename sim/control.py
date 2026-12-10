"""Run Webster or max-pressure on the weekday scenario using a shared TraCI loop."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from typing import NamedTuple
from uuid import uuid4

import traci
from traci import constants as tc

from sim.signals import ADVANCE, HOLD, Signal, SignalObservation, max_pressure

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "data/sumo/background_weekday.sumocfg"
LANE_VARS = (tc.LAST_STEP_VEHICLE_ID_LIST, tc.LAST_STEP_VEHICLE_HALTING_NUMBER, tc.LAST_STEP_OCCUPANCY)
VEHICLE_VARS = (tc.VAR_TYPE, tc.VAR_SPEED, tc.VAR_STOPSTATE)


class Observation(NamedTuple):
    time_s: int
    signals: dict[str, SignalObservation]


class StepResult(NamedTuple):
    observation: Observation
    waiting_vehicle_s: dict[str, int]
    done: bool


class Episode:
    """A SUMO episode with fixed-time warm-up and a policy-independent clock.

    Use control_signals=False for Webster. Traffic services can inject vehicles
    before each step and record simulation events after it.
    """

    def __init__(self, config=CONFIG, *, start=23400, end=36000, scale=0.5, seed=1,
                 interval=5, min_green=7, max_green=60, control_signals=True,
                 signal_ids=None, vehicle_classes=None, on_reset=None, before_step=None, after_step=None,
                 phase_event=None, load_state=None):
        if not 0 <= start < end or interval < 1 or not 1 <= min_green <= max_green or not scale > 0:
            raise ValueError("expected 0 <= start < end, positive scale and interval, 1 <= min_green <= max_green")
        self.command = ["sumo", "-c", str(Path(config).resolve()), "--end", str(end), "--step-length", "1",
                        "--scale", str(scale), "--seed", str(seed), "--no-warnings", "false"]
        if load_state is not None:              # (path, time): continue a saved simulation state
            self.command += ["--load-state", str(load_state[0]), "--begin", str(int(load_state[1]))]
        self.vehicle_vars = VEHICLE_VARS        # services may subscribe extra variables (sim.rides.cruise)
        self.start = start
        self.end = end
        self.interval = interval
        self.min_green = min_green
        self.max_green = max_green
        self.control_signals = control_signals
        self.signal_ids = None if signal_ids is None else set(signal_ids)
        self.vehicle_classes = dict(vehicle_classes or {})
        self.on_reset = on_reset
        self.before_step = before_step
        self.after_step = after_step
        self.phase_event = phase_event
        self.connection = None

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def reset(self):
        self.close()
        label = str(uuid4())
        # 300 one-second connection retries (traci default 60): on a busy shared filesystem SUMO can take
        # over a minute to load its inputs and open the port.
        traci.start(self.command, label=label, doSwitch=False, numRetries=300)
        self.connection = connection = traci.getConnection(label)
        try:
            self.time = int(connection.simulation.getTime())
            if self.time > self.start:
                raise ValueError("SUMO starts after the requested control window")
            if self.on_reset is not None:
                self.on_reset(connection)
            while self.time < self.start:
                self._advance()

            self.signals = {key: Signal.from_sumo(connection, key)
                            for key in sorted(connection.trafficlight.getIDList())}
            eligible = {key for key, signal in self.signals.items() if signal.advance_to}
            if self.signal_ids is not None and self.signal_ids - eligible:
                raise ValueError(f"ineligible signal IDs: {', '.join(sorted(self.signal_ids - eligible))}")
            selected = eligible if self.signal_ids is None else self.signal_ids
            self.controlled = selected if self.control_signals else set()
            self.incoming = tuple(sorted({lane for signal in self.signals.values() for lane in signal.incoming}))
            self.lanes = tuple(sorted(set(self.incoming) |
                                      {lane for signal in self.signals.values() for lane in signal.outgoing}))
            for lane in self.lanes:
                connection.lane.subscribe(lane, LANE_VARS)
            self.lane_values = connection.lane.getAllSubscriptionResults()
            self.lane_vehicles = {lane: set(self.lane_values[lane][tc.LAST_STEP_VEHICLE_ID_LIST])
                                  for lane in self.incoming}
            self.arrivals = Counter()
            self.phases = {}
            self.phase_started = {}
            for key, signal in self.signals.items():
                tls = connection.trafficlight
                phase = tls.getPhase(key)
                elapsed = tls.getSpentDuration(key)
                tls.subscribe(key, (tc.TL_CURRENT_PHASE, tc.TL_CURRENT_PROGRAM))
                self._record_phase(key, phase, elapsed, "initial")
                if key in self.controlled and phase in signal.advance_to:
                    # Finish a minimum green even if the handover occurs just after green begins.
                    tls.setPhaseDuration(key, max(1, self.max_green - elapsed))

            self.classes = {}
            self.counts = {name: Counter() for name in ("departed", "arrived", "teleports", "waiting_vehicle_s")}
            self.pending = set(connection.simulation.getPendingVehicles())
            self.active = self._subscribe_vehicles(connection.vehicle.getIDList())
            self.initial_active = self._active_counts()
            self.initial_pending = len(self.pending)
            self.queue_sum = self.queue_peak = self.pending_peak = self.last_queue = 0
            self.observation = self._observe()
            self.pending_peak = len(self.pending)
            return self.observation
        except BaseException:
            self.close()
            raise

    def _advance(self):
        if self.before_step is not None:
            self.before_step(self.connection, self.time)
        self.connection.simulationStep()
        self.time += 1
        if self.after_step is not None:
            self.after_step(self.connection, self.time)

    def _record_phase(self, key, phase, elapsed, reason):
        self.phases[key] = phase
        self.phase_started[key] = self.time - elapsed
        if self.phase_event is not None:
            self.phase_event({"time_s": self.time, "signal": key, "phase": phase,
                              "state": self.signals[key].states[phase], "elapsed_s": elapsed,
                              "reason": reason})

    def _update_phases(self):
        tls = self.connection.trafficlight
        for key, values in tls.getAllSubscriptionResults().items():
            if values[tc.TL_CURRENT_PROGRAM] != self.signals[key].program:
                raise ValueError(f"signal {key} changed programs during the episode; use a static Webster plan")
            phase = values[tc.TL_CURRENT_PHASE]
            if self.phases[key] != phase:
                elapsed = tls.getSpentDuration(key)
                reason = "program"
                previous = self.phases[key]
                if key in self.controlled and previous in self.signals[key].advance_to:
                    reason = "green_limit"
                self._record_phase(key, phase, elapsed, reason)
                if key in self.controlled and phase in self.signals[key].advance_to:
                    tls.setPhaseDuration(key, max(1, self.max_green - elapsed))

    def _subscribe_vehicles(self, ids):
        vehicles = self.connection.vehicle
        for vehicle_id in ids:
            vehicles.subscribe(vehicle_id, self.vehicle_vars)
        values = vehicles.getAllSubscriptionResults()
        self.classes.update({vehicle_id: self.vehicle_classes.get(data[tc.VAR_TYPE], "background")
                             for vehicle_id, data in values.items() if tc.VAR_TYPE in data})
        return values

    def _measure(self):
        sim = self.connection.simulation
        departed = sim.getDepartedIDList()
        arrived = sim.getArrivedIDList()
        teleports = sim.getStartingTeleportIDList()
        self.active = self._subscribe_vehicles((*departed, *sim.getEndingTeleportIDList()))
        # Use the retained type for vehicles that just left the network.
        for name, ids in (("departed", departed), ("arrived", arrived), ("teleports", teleports)):
            self.counts[name].update(self.classes.get(vehicle_id, "unclassified") for vehicle_id in ids)
        for vehicle_id, data in self.active.items():
            # Bit 0 is "stopped at a scheduled stop", including parking and service.
            if data[tc.VAR_SPEED] < 0.1 and not data[tc.VAR_STOPSTATE] & 1:
                self.counts["waiting_vehicle_s"][self.classes[vehicle_id]] += 1
        for vehicle_id in arrived:
            self.classes.pop(vehicle_id, None)
        self.pending = set(sim.getPendingVehicles())
        self.pending_peak = max(self.pending_peak, len(self.pending))

        self.lane_values = self.connection.lane.getAllSubscriptionResults()
        self.last_queue = sum(self.lane_values[lane][tc.LAST_STEP_VEHICLE_HALTING_NUMBER]
                              for lane in self.incoming)
        self.queue_sum += self.last_queue
        self.queue_peak = max(self.queue_peak, self.last_queue)
        for lane in self.incoming:
            current = set(self.lane_values[lane][tc.LAST_STEP_VEHICLE_ID_LIST])
            self.arrivals[lane] += len(current - self.lane_vehicles[lane])
            self.lane_vehicles[lane] = current

    def _observe(self):
        observations = {}
        for key, signal in self.signals.items():
            phase = self.phases[key]
            elapsed = self.time - self.phase_started[key]
            observations[key] = SignalObservation(
                phase, elapsed,
                tuple(self.lane_values[lane][tc.LAST_STEP_VEHICLE_HALTING_NUMBER] for lane in signal.incoming),
                tuple(self.arrivals[lane] for lane in signal.incoming),
                tuple(self.lane_values[lane][tc.LAST_STEP_VEHICLE_HALTING_NUMBER] for lane in signal.outgoing),
                tuple(self.lane_values[lane][tc.LAST_STEP_OCCUPANCY] / 100 for lane in signal.outgoing),
                (True, key in self.controlled and phase in signal.advance_to and elapsed >= self.min_green),
            )
        return Observation(self.time, observations)

    def step(self, actions):
        if self.connection is None or self.time >= self.end:
            raise RuntimeError("reset the episode before stepping")
        for key, action in actions.items():
            if (key not in self.signals or action not in (HOLD, ADVANCE) or
                    not self.observation.signals[key].action_mask[action]):
                raise ValueError(f"illegal action {action!r} for signal {key!r} at {self.time}")
        for key, action in actions.items():
            if action == ADVANCE:
                phase = self.signals[key].advance_to[self.phases[key]]
                self.connection.trafficlight.setPhase(key, phase)
                self._record_phase(key, phase, 0, "policy")

        waiting_before = self.counts["waiting_vehicle_s"].copy()
        self.arrivals.clear()
        for _ in range(min(self.interval, self.end - self.time)):
            self._advance()
            self._update_phases()
            self._measure()
        self.observation = self._observe()
        return StepResult(self.observation, dict(self.counts["waiting_vehicle_s"] - waiting_before),
                          self.time == self.end)

    def summary(self):
        seconds = self.time - self.start
        return {
            "start_s": self.start, "end_s": self.time,
            "signal_count": len(self.signals), "controlled_signal_count": len(self.controlled),
            **{name: dict(counts) for name, counts in self.counts.items()},
            "active_at_start": self.initial_active,
            "active_at_end": self._active_counts(),
            "pending_insertion_at_start": self.initial_pending,
            "pending_insertion_at_end": len(self.pending),
            "pending_insertion_peak": self.pending_peak,
            "approach_queue_end": self.last_queue,
            "approach_queue_peak": self.queue_peak,
            "approach_queue_mean": self.queue_sum / seconds if seconds else 0,
        }

    def _active_counts(self):
        return dict(Counter(self.classes[vehicle_id] for vehicle_id in self.active))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("webster", "max-pressure"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="directory for JSON run results")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--fleet", type=Path, help="calibrated scenario directory from python -m sim.rides")
    parser.add_argument("--start", type=int, default=23400, help="control window start in seconds since midnight")
    parser.add_argument("--end", type=int, help="control window end in seconds since midnight")
    parser.add_argument("--scale", type=float, help="SUMO scale applied during warm-up and control (no fleet)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--edge-output", type=Path, help="optional SUMO edge counts from the start of warm-up")
    parser.add_argument("--interval", type=int, default=5)
    parser.add_argument("--min-green", type=int, default=7)
    parser.add_argument("--max-green", type=int, default=60)
    parser.add_argument("--signals", nargs="+", help="eligible signal IDs to control with max-pressure")
    args = parser.parse_args()
    fleet = None
    if args.fleet is not None:
        from sim.rides.demand import load_manifest
        from sim.rides.fleet import Fleet

        if args.config is not None or args.scale not in (None, 1):
            parser.error("--fleet supplies its own configuration and has already been scaled")
        args.config = args.fleet / "balanced.sumocfg"
        if not args.config.is_file():
            parser.error("run python -m sim.rides calibrate on the fleet scenario first")
        manifest = load_manifest(args.fleet / "requests.json")
        settings, _ = manifest
        args.end = settings["end"] if args.end is None else args.end
        if args.end > settings["end"]:
            parser.error("--end exceeds the prepared fleet scenario")
        args.seed = settings["seed"] if args.seed is None else args.seed
        args.scale = 1
        fleet = Fleet.open(args.fleet, manifest)
    else:
        args.config = args.config or CONFIG
        args.scale = 0.5 if args.scale is None else args.scale
        args.end = 36000 if args.end is None else args.end
        args.seed = 1 if args.seed is None else args.seed

    args.output.mkdir(parents=True, exist_ok=True)
    run = vars(args) | {"config": str(args.config.resolve()), "output": str(args.output.resolve())}
    if args.fleet is not None:
        run["fleet"] = str(args.fleet.resolve())
    if args.edge_output is not None:
        run["edge_output"] = str(args.edge_output.resolve())
    with (args.output / "phases.jsonl").open("w") as phases:
        episode = Episode(
            args.config, start=args.start, end=args.end, scale=args.scale, seed=args.seed,
            interval=args.interval, min_green=args.min_green, max_green=args.max_green,
            control_signals=args.policy == "max-pressure", signal_ids=args.signals,
            phase_event=lambda event: print(json.dumps(event), file=phases),
        )
        if args.edge_output is not None:
            episode.command.extend(("--edgedata-output", run["edge_output"]))
        if fleet is not None:
            fleet.bind(episode)
        try:
            observation = episode.reset()
            signals = [asdict(signal) | {"controlled": key in episode.controlled}
                       for key, signal in episode.signals.items()]
            topology = {"signal_order": list(episode.signals), "signals": signals}
            (args.output / "signals.json").write_text(json.dumps(topology, indent=2) + "\n")
            while observation.time_s < args.end:
                actions = {key: max_pressure(episode.signals[key], observation.signals[key])
                           for key in episode.signals if key in episode.controlled}
                observation = episode.step(actions).observation
            summary = {"run": run, **episode.summary()}
            if fleet is not None:
                summary["fleet"] = fleet.write_results(args.output, args.start, args.end)
        finally:
            episode.close()
    report = json.dumps(summary, indent=2)
    (args.output / "summary.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
