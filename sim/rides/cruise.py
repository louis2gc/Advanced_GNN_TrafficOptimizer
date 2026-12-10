"""Persistent, cruising ride-hailing / taxi fleet making up about half of the vehicles on the road.

Unlike sim.rides.fleet (one SUMO vehicle per trip, idle drivers off the road), every online driver here is one
SUMO vehicle for its whole shift:

* idle drivers cruise: they drive to a curb drawn with the expected pickups of the hour, pull over for a few
  seconds (a parking stop, off the lane), then pick the next target; they never leave the map while idle;
* dispatch every 5 s assigns the idle driver with the lowest free-flow time from its current position;
* a passenger trip follows the TLC-based route of the request; drop-offs outside the map leave through the
  request's exit gate and the driver re-enters at a gate after `return_lag` s;
* requests whose pickup is outside the map enter with their own (external) driver, as in sim.rides.fleet;
* the number of online drivers follows an hourly target; surplus idle drivers leave through the nearest exit.

Scenario layout (python -m sim.rides.cruise prepare): requests.json (100% of TLC requests by default),
routes/ (background thinned per departure hour), cruise.sumocfg, and after `snapshot`, states/<level>/ with
SUMO states and fleet states every hour of a Webster run, so RL episodes start close to their window.

Fleet sizes and background thinning per hour come from data/sumo/cruise_calibration.json (`calibrate`),
fitted so that fleet and background each make up about half of the on-road vehicles (not parked) while the
total stays at the 50%-background reference level.
"""

import argparse
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import date
import heapq
import json
from math import dist, floor
import os
from pathlib import Path
import pickle
from statistics import fmean, median
from xml.etree import ElementTree as ET

import numpy as np
import sumolib
import traci
from traci import constants as tc

from sim.control import CONFIG, Episode, VEHICLE_VARS
from sim.demand.common import RAW, load_zones
from sim.rides.balance import FILES, input_paths, write_config, write_routes
from sim.rides.demand import CLASSES, TYPES, Position, Request, Roads, build_requests, load_manifest, save_manifest
from sim.rides.fleet import REQUEST_FIELDS

ROOT = Path(__file__).resolve().parents[2]
FLEET_VTYPES = ROOT / "data/sumo/fleet_vtypes.add.xml"
CALIBRATION = ROOT / "data/sumo/cruise_calibration.json"
# On-road (not parked) vehicles by hour, background only at 50% demand, seed 1 (mean over the hour), measured
# with `sumo -c data/sumo/background_weekday.sumocfg --scale 0.5 --summary-output` as running - stopped.
REFERENCE_ONROAD = [112, 68, 46, 40, 53, 113, 243, 312, 321, 307, 267, 261,
                    277, 296, 316, 342, 330, 324, 322, 288, 246, 222, 202, 181]
FLEET_VARS = VEHICLE_VARS + (tc.VAR_ROAD_ID, tc.VAR_LANEPOSITION)
PARKED = 2                                   # VAR_STOPSTATE bit: parking (off the lane)
LEVELS = (0.8, 1.0, 1.2)                     # background demand levels with their own snapshots


@dataclass
class Driver:
    id: str
    service: str
    state: str = "offline"                   # offline | idle | pickup | passenger | leaving | returning
    vehicle: str | None = None
    request_id: str | None = None
    available_s: int = 0
    entry_xy: tuple | None = None
    inserted: int = 0


@dataclass
class Trip:
    request_id: str
    service: str
    assigned_s: int
    vehicle_id: str
    driver_id: str | None
    departed_s: int | None = None
    pickup_s: int | None = None
    finished_s: int | None = None
    teleports: int = 0


@dataclass
class CruiseSettings:
    drivers: dict                            # service -> 24 hourly online-driver targets
    seed: int = 1
    external_lag: int = 300
    return_lag: int = 600
    pickup_stop: int = 5
    dropoff_stop: int = 5
    cruise_stop: tuple = (5, 30)
    dispatch_every: int = 5
    shift_every: int = 60
    extra: dict = field(default_factory=dict)


class CruiseFleet:
    def __init__(self, roads, requests, settings: CruiseSettings, centers=None):
        self.roads, self.settings = roads, settings
        self.requests = {request.id: request for request in requests}
        self.centers = centers
        self.restore = None                  # fleet state to load at the next reset (snapshots)
        self.save_at, self.save_to = {}, None
        self.rng_seed = settings.seed
        self._extra_ids = []
        self._cruise_weights()

    # ------------------------------------------------------------------ construction
    @classmethod
    def open(cls, scenario, manifest=None, roads=None):
        scenario = Path(scenario)
        meta, requests = manifest if manifest is not None else load_manifest(scenario / "requests.json")
        if meta.get("fleet_model") != "cruise":
            raise ValueError(f"{scenario} is not a cruise scenario (python -m sim.rides.cruise prepare)")
        if roads is None:
            net, = input_paths(scenario / "cruise.sumocfg", "net-file")
            roads = Roads(sumolib.net.readNet(str(net)))
            roads.curb_positions(load_zones())
        roads.gate_profiles = meta["gate_profiles"]
        c = meta["cruise"]
        settings = CruiseSettings(drivers=c["drivers"], seed=meta["seed"], external_lag=meta["external_lag"],
                                  return_lag=meta["return_lag"])
        return cls(roads, requests, settings)

    @staticmethod
    def core_edges(roads):
        """Edges in the largest strongly connected passenger component: from any of them every other one is
        reachable. Cruise targets and insertions are restricted to it (curbs on edges that only lead out of the
        map would make rerouting fail). Cached on the Roads object."""
        if getattr(roads, "_core", None) is None:
            edges = [e for e in roads.net.getEdges() if not e.isSpecial() and e.allows("passenger")]
            def reach(start, forward):
                seen, todo = {start}, [start]
                while todo:
                    e = todo.pop()
                    nxt = e.getOutgoing() if forward else e.getIncoming()
                    for n in nxt:
                        if n not in seen and n.allows("passenger"):
                            seen.add(n); todo.append(n)
                return seen
            center = np.mean([e.getFromNode().getCoord() for e in edges], 0)
            seed = min(edges, key=lambda e: dist(e.getFromNode().getCoord(), center))
            roads._core = {e.getID() for e in reach(seed, True) & reach(seed, False)}
        return roads._core

    def _cruise_weights(self):
        """Cruise targets: curb spots weighted by in-map pickups of the hour (plus a uniform floor)."""
        core = self.core_edges(self.roads)
        zones = sorted(z for z in self.roads.spots if any(p.edge in core for p in self.roads.spots[z]))
        self.spots = [p for zone in zones for p in self.roads.spots[zone] if p.edge in core]
        zone_of = [zone for zone in zones for p in self.roads.spots[zone] if p.edge in core]
        counts = np.zeros((24, len(self.roads.spots) and max(self.roads.spots) + 1))
        for r in self.requests.values():
            if r.pickup is not None:
                counts[r.time_s // 3600 % 24, r.pickup_zone] += 1
        n_core = Counter(zone_of)
        per_spot = np.array([[counts[h, z] / n_core[z] for z in zone_of] for h in range(24)])
        per_spot += per_spot.mean(1, keepdims=True) * 0.25 + 1e-9
        self.spot_p = per_spot / per_spot.sum(1, keepdims=True)

    def add_requests(self, requests):
        """Add requests (e.g. a venue event) to the running schedule; times may not lie in the past."""
        for r in requests:
            self.requests[r.id] = r
            if self.connection is not None:
                heapq.heappush(self.schedule, (self._release_time(r), r.id))
        self._extra_ids.extend(r.id for r in requests)

    def _release_time(self, r):
        return r.time_s + (self.settings.external_lag if r.pickup is None else 0)

    # ------------------------------------------------------------------ episode hooks
    connection = None

    def bind(self, episode):
        episode.on_reset = self.reset
        episode.before_step = self.before_step
        episode.after_step = self.after_step
        episode.vehicle_classes.update(CLASSES)
        episode.vehicle_vars = FLEET_VARS

    def reset(self, connection):
        self.connection = connection
        now = int(connection.simulation.getTime())
        if self.restore is not None:
            state = self.restore
            self.drivers = {d["id"]: Driver(**d) for d in state["drivers"]}
            self.queue = {s: deque(ids) for s, ids in state["queue"].items()}
            self.trips = {k: Trip(**t) for k, t in state["trips"].items()}
            self.external = dict(state["external"])
            self.teleporting = set(state["teleporting"])
            self.schedule = [(t, rid) for t, rid in state["schedule"] if rid in self.requests]
            # requests added before this reset (events) that the snapshot did not know about
            known = {rid for _, rid in self.schedule} | set(self.trips)
            for s in self.queue.values():
                known.update(s)
            self.schedule += [(self._release_time(self.requests[rid]), rid) for rid in self._extra_ids
                              if rid not in known and self._release_time(self.requests[rid]) >= now]
            heapq.heapify(self.schedule)
            self.by_vehicle = {d.vehicle: d for d in self.drivers.values() if d.vehicle}
            for vehicle in list(self.by_vehicle) + list(self.external):
                if vehicle in connection.vehicle.getIDList():
                    connection.vehicle.subscribe(vehicle, FLEET_VARS)
        else:
            self.drivers = {}
            for service, hourly in self.settings.drivers.items():
                for i in range(max(hourly)):
                    d = Driver(f"drv_{service}_{i:03d}", service)
                    self.drivers[d.id] = d
            self.queue = {s: deque() for s in TYPES}
            self.trips, self.external, self.teleporting, self.by_vehicle = {}, {}, set(), {}
            self.schedule = [(self._release_time(r), r.id) for r in self.requests.values()
                             if self._release_time(r) >= now]
            heapq.heapify(self.schedule)
        self.rng = np.random.default_rng(np.random.SeedSequence([self.rng_seed, 3]))

    def state(self):
        """Picklable dynamic state (requests themselves are reloaded from the scenario)."""
        # plain dicts: independent of the module the classes were pickled from (python -m runs as __main__)
        return dict(drivers=[dict(vars(d)) for d in self.drivers.values()],
                    queue={s: list(q) for s, q in self.queue.items()},
                    trips={k: dict(vars(t)) for k, t in self.trips.items()},
                    external={k: v for k, v in self.external.items()},
                    teleporting=sorted(self.teleporting), schedule=list(self.schedule))

    def before_step(self, connection, time):
        while self.schedule and self.schedule[0][0] <= time:
            _, rid = heapq.heappop(self.schedule)
            request = self.requests[rid]
            if request.pickup is None:
                self._spawn_external(connection, time, request)
            else:
                self.queue[request.service].append(rid)
        if time % self.settings.shift_every == 0:
            self._update_shifts(connection, time)
        if time % self.settings.dispatch_every == 0:
            self._reinsert_returning(connection, time)
            self._dispatch(connection, time)

    def after_step(self, connection, time):
        sim = connection.simulation
        for vehicle in sim.getDepartedIDList():
            if vehicle in self.external:
                self.trips[self.external[vehicle]].departed_s = time - 1
        for vehicle in sim.getStopStartingVehiclesIDList():
            driver = self.by_vehicle.get(vehicle)
            if driver is not None:
                self._on_stop(connection, time, driver)
        for vehicle in sim.getStartingTeleportIDList():
            rid = self.external.get(vehicle) or getattr(self.by_vehicle.get(vehicle), "request_id", None)
            if rid in self.trips:
                self.trips[rid].teleports += 1
            self.teleporting.add(vehicle)
        self.teleporting.difference_update(sim.getEndingTeleportIDList())
        for vehicle in sim.getArrivedIDList():
            self.teleporting.discard(vehicle)
            if vehicle in self.external:
                self.trips[self.external.pop(vehicle)].finished_s = time - 1
                continue
            driver = self.by_vehicle.pop(vehicle, None)
            if driver is not None:
                self._on_arrival(time, driver)
        if time in self.save_at:
            with open(self.save_at[time], "wb") as f:
                pickle.dump(self.state(), f)

    # ------------------------------------------------------------------ driver lifecycle
    def _vehicle_xy(self, connection, vehicle):
        values = connection.vehicle.getSubscriptionResults(vehicle)
        return values.get(tc.VAR_ROAD_ID), values.get(tc.VAR_LANEPOSITION)

    def _insert(self, connection, time, driver, at_gate_xy=None):
        driver.inserted += 1
        vehicle = f"{driver.id}.{driver.inserted}"
        if at_gate_xy is not None:
            edge = self.roads.gate_candidates(at_gate_xy, time, "in", self.rng)[0]
            depart_pos = "0"
        else:
            spot = self._cruise_spot(time)
            edge, depart_pos = spot.edge, str(max(0.0, spot.pos - 10))
        try:
            connection.route.add(vehicle, (edge,))
            connection.vehicle.add(vehicle, vehicle, typeID=TYPES[driver.service], depart="now",
                                   departLane="best", departPos=depart_pos, departSpeed="0")
        except traci.TraCIException:
            return False
        connection.vehicle.subscribe(vehicle, FLEET_VARS)
        driver.vehicle, driver.state, driver.request_id = vehicle, "idle", None
        self.by_vehicle[vehicle] = driver
        self._cruise(connection, time, driver, from_edge=edge)
        return True

    def _cruise_spot(self, time, avoid=None):
        hour = int(time // 3600) % 24
        for _ in range(8):
            spot = self.spots[self.rng.choice(len(self.spots), p=self.spot_p[hour])]
            if spot.edge != avoid:
                return spot
        return spot

    def _cruise(self, connection, time, driver, from_edge=None):
        """Send an idle driver to the next cruise curb (parking stop, then the next target)."""
        vehicle = driver.vehicle
        if from_edge and not from_edge.startswith(":") and from_edge not in self.core_edges(self.roads):
            return                                    # finish the route, re-enter at a curb (_on_arrival)
        for _ in range(6):
            spot = self._cruise_spot(time, avoid=from_edge)
            try:
                connection.vehicle.changeTarget(vehicle, spot.edge)
                connection.vehicle.setStop(vehicle, spot.edge, pos=spot.pos, laneIndex=spot.lane,
                                           duration=float(self.rng.integers(*self.settings.cruise_stop)),
                                           flags=tc.STOP_PARKING)
                return
            except traci.TraCIException:
                continue

    def _clear_stops(self, connection, vehicle):
        if connection.vehicle.isStopped(vehicle):
            connection.vehicle.resume(vehicle)
        for _ in range(len(connection.vehicle.getStops(vehicle))):
            connection.vehicle.replaceStop(vehicle, 0, "")

    def _on_stop(self, connection, time, driver):
        if driver.state == "idle":
            road, _ = self._vehicle_xy(connection, driver.vehicle)
            self._cruise(connection, time, driver, from_edge=road)
        elif driver.state == "pickup":
            request = self.requests[driver.request_id]
            trip = self.trips[request.id]
            if trip.pickup_s is None:
                trip.pickup_s = time - 1
                driver.state = "passenger"
                try:
                    connection.vehicle.setRoute(driver.vehicle, request.passenger_route)
                    if request.dropoff_in_map:
                        d = request.dropoff
                        connection.vehicle.setStop(driver.vehicle, d.edge, pos=d.pos, laneIndex=d.lane,
                                                   duration=self.settings.dropoff_stop)
                except traci.TraCIException:
                    connection.vehicle.changeTarget(driver.vehicle, request.dropoff.edge)
        elif driver.state == "passenger":
            trip = self.trips[driver.request_id]
            trip.finished_s = time - 1
            driver.state, driver.request_id = "idle", None
            road, _ = self._vehicle_xy(connection, driver.vehicle)
            self._cruise(connection, time, driver, from_edge=road)

    def _on_arrival(self, time, driver):
        if driver.state == "passenger":               # dropped off at an exit gate
            request = self.requests[driver.request_id]
            self.trips[request.id].finished_s = time - 1
            driver.state, driver.request_id = "returning", None
            driver.available_s = time + self.settings.return_lag
            driver.entry_xy = self.roads.net.getEdge(request.dropoff.edge).getToNode().getCoord()
        elif driver.state == "leaving":
            driver.state = "offline"
        else:                                         # route ended unexpectedly: re-enter at once
            if driver.state == "pickup":              # put the request back in the queue
                self.trips.pop(driver.request_id, None)
                self.queue[driver.service].appendleft(driver.request_id)
            driver.state, driver.request_id, driver.available_s = "returning", None, time
            driver.entry_xy = None
        driver.vehicle = None

    def _reinsert_returning(self, connection, time):
        for driver in self.drivers.values():
            if driver.state == "returning" and driver.available_s <= time:
                if driver.entry_xy is None:
                    self._insert(connection, time, driver)
                else:
                    self._insert(connection, time, driver, at_gate_xy=driver.entry_xy)

    def _target(self, service, time):
        hourly = self.settings.drivers[service]
        h, frac = divmod(time / 3600, 1)
        a, b = hourly[int(h) % 24], hourly[(int(h) + 1) % 24]
        return int(round(a + (b - a) * frac))

    def _update_shifts(self, connection, time):
        for service in TYPES:
            target = self._target(service, time)
            mine = [d for d in self.drivers.values() if d.service == service]
            online = [d for d in mine if d.state not in ("offline", "leaving")]
            if len(online) < target:
                for d in [d for d in mine if d.state == "offline"][:target - len(online)]:
                    self._insert(connection, time, d)
            elif len(online) > target:
                idle = [d for d in online if d.state == "idle" and d.vehicle not in self.teleporting]
                for d in idle[:len(online) - target]:
                    self._leave(connection, time, d)

    def _leave(self, connection, time, driver):
        road, _ = self._vehicle_xy(connection, driver.vehicle)
        if not road or road.startswith(":"):
            return
        xy = self.roads.net.getEdge(road).getToNode().getCoord()
        exits = sorted(self.roads.exits, key=lambda e: dist(xy, self.roads.net.getEdge(e).getToNode().getCoord()))
        for edge in exits[:6]:
            try:
                self._clear_stops(connection, driver.vehicle)
                connection.vehicle.changeTarget(driver.vehicle, edge)
                driver.state = "leaving"
                return
            except traci.TraCIException:
                continue

    def _dispatch(self, connection, time):
        for service, waiting in self.queue.items():
            if not waiting:
                continue
            idle = []
            for d in self.drivers.values():
                if d.service == service and d.state == "idle" and d.vehicle not in self.teleporting:
                    road, pos = self._vehicle_xy(connection, d.vehicle)
                    if road and not road.startswith(":"):
                        idle.append((d, road, pos))
            for _ in range(len(waiting)):
                if not idle:
                    break
                rid = waiting.popleft()
                request = self.requests[rid]
                best = self._choose(request, idle)
                if best is None:
                    waiting.append(rid)
                    continue
                d = idle.pop(best)[0]
                if not self._assign(connection, time, d, request):
                    waiting.append(rid)

    def _choose(self, request, idle):
        pickup = request.pickup
        to_edge = self.roads.net.getEdge(pickup.edge)
        best, best_cost = None, float("inf")
        for i, (d, road, pos) in enumerate(idle):
            if road == pickup.edge:
                if pos > pickup.pos - 10:
                    continue
                cost = (pickup.pos - pos) / to_edge.getSpeed()
            else:
                path, cost = self.roads.path(road, pickup.edge)
                if not path:
                    continue
                from_edge = self.roads.net.getEdge(road)
                cost -= pos / from_edge.getSpeed()
                cost -= (to_edge.getLength() - pickup.pos) / to_edge.getSpeed()
            if cost < best_cost:
                best, best_cost = i, cost
        return best

    def _assign(self, connection, time, driver, request):
        p = request.pickup
        try:
            self._clear_stops(connection, driver.vehicle)
            connection.vehicle.changeTarget(driver.vehicle, p.edge)
            connection.vehicle.setStop(driver.vehicle, p.edge, pos=p.pos, laneIndex=p.lane,
                                       duration=self.settings.pickup_stop)
        except traci.TraCIException:
            self._cruise(connection, time, driver)
            return False
        driver.state, driver.request_id = "pickup", request.id
        self.trips[request.id] = Trip(request.id, request.service, time, driver.vehicle, driver.id, departed_s=time)
        return True

    def _spawn_external(self, connection, time, request):
        vehicle = f"ext_{request.id}"
        try:
            connection.route.add(vehicle, request.passenger_route)
            connection.vehicle.add(vehicle, vehicle, typeID=TYPES[request.service], depart="now",
                                   departLane="best", departSpeed="0", arrivalPos=str(request.dropoff.pos))
        except traci.TraCIException:
            return
        connection.vehicle.subscribe(vehicle, FLEET_VARS)
        self.external[vehicle] = request.id
        self.trips[request.id] = Trip(request.id, request.service, time, vehicle, None)

    # ------------------------------------------------------------------ RL / results
    def assigned_vehicle_ids(self):
        """Fleet vehicles on the road (cruising, to pickup, with passenger, external), not teleporting."""
        return tuple(v for v in (*self.by_vehicle, *self.external) if v not in self.teleporting)

    def request_rows(self, start, end):
        for request in self.requests.values():
            if not start <= request.time_s < end:
                continue
            trip = self.trips.get(request.id)
            pickup = trip.pickup_s if trip else None
            finished = trip.finished_s if trip else None
            if trip is None:
                status = "waiting" if request.pickup else "outside_before_entry"
            elif request.pickup is not None and pickup is None:
                status = "toward_pickup"
            else:
                status = "completed" if finished is not None else "with_passenger"
            yield {
                "request_id": request.id, "service": request.service, "request_s": request.time_s,
                "pickup_zone": request.pickup_zone, "dropoff_zone": request.dropoff_zone,
                "pickup_in_map": request.pickup is not None, "dropoff_in_map": request.dropoff_in_map,
                "surge": request.surge, "driver": trip.driver_id if trip else None,
                "vehicle_id": trip.vehicle_id if trip else None, "status": status,
                "assigned_s": trip.assigned_s if trip else None, "inserted_s": trip.departed_s if trip else None,
                "pickup_s": pickup, "finished_s": finished,
                "pickup_wait_s": pickup - request.time_s if pickup is not None else None,
                "wait_accrued_s": ((pickup if pickup is not None else end) - request.time_s
                                   if request.pickup is not None else None),
                "teleports": trip.teleports if trip else 0,
            }

    def summary(self, start, end):
        rows = list(self.request_rows(start, end))
        out = {}
        for service in TYPES:
            cohort = [r for r in rows if r["service"] == service and r["pickup_in_map"]]
            waits = [r["pickup_wait_s"] for r in cohort if r["pickup_wait_s"] is not None]
            out[service] = {"requests_pickup_in_map": len(cohort), "picked_up": len(waits),
                            "pickup_wait_mean_s": fmean(waits) if waits else None,
                            "pickup_wait_median_s": median(waits) if waits else None,
                            "pickup_wait_p95_s": float(np.percentile(waits, 95)) if waits else None,
                            "statuses": dict(Counter(r["status"] for r in cohort))}
        return out


# ---------------------------------------------------------------------- scenario preparation
def thin_background(source_config, output, keep_by_hour, seed):
    """Keep a seeded fraction keep_by_hour[h] of the background trips departing in hour h, per (hour, type)."""
    rng = np.random.default_rng(seed)
    routes = {name: ET.parse(path).getroot() for name, path in
              zip(FILES, input_paths(source_config, "route-files"), strict=True)}
    for root in routes.values():
        strata = {}
        for vehicle in root:
            if vehicle.tag != "vehicle":
                continue
            strata.setdefault((floor(float(vehicle.get("depart")) / 3600), vehicle.get("type")), []).append(vehicle)
        kept = set()
        for (hour, _), group in strata.items():
            count = round(len(group) * keep_by_hour[hour % 24])
            kept.update(group[i] for i in rng.choice(len(group), size=count, replace=False))
        root[:] = [v for v in root if v.tag != "vehicle" or v in kept]
    write_routes(output, routes)


def write_cruise_config(path, source_config, routes, end):
    write_config(path, source_config, routes, end)
    config = ET.parse(path)
    node = config.getroot().find("input/additional-files")
    node.set("value", node.get("value") + "," + os.path.relpath(FLEET_VTYPES, path.parent))
    config.write(path, encoding="utf-8", xml_declaration=True)


def load_calibration(path=CALIBRATION):
    if not Path(path).exists():
        raise SystemExit(f"{path} missing: run python -m sim.rides.cruise calibrate first")
    return json.loads(Path(path).read_text())


def prepare(args):
    from sim.rides.balance import gate_profiles, materialize_scale
    cal = load_calibration(args.calibration)
    output = args.output.resolve()
    if (output / "requests.json").exists():
        raise SystemExit(f"{output} already has a request manifest")
    net, = input_paths(CONFIG, "net-file")
    roads = Roads(sumolib.net.readNet(str(net)))
    # background at 50% x hourly keep share; gate profiles (for external trip ends) from the 50% background
    keep = [0.5 * k for k in cal["background_keep"]]
    materialize_scale(CONFIG, output / "base50", 0.5, args.seed)
    roads.gate_profiles = gate_profiles(output / "base50", roads)
    thin_background(CONFIG, output / "routes", keep, args.seed)
    for name in FILES:
        (output / "base50" / name).unlink()
    (output / "base50").rmdir()
    requests, excluded = build_requests(roads, args.date, args.end, args.request_scale, args.seed, args.raw)
    meta = {"fleet_model": "cruise", "date": str(args.date), "end": args.end, "seed": args.seed,
            "scale": 1.0, "request_scale": args.request_scale, "background_keep": keep,
            "external_lag": args.external_lag, "return_lag": args.return_lag,
            "cruise": {"drivers": cal["drivers"]}, "counts": dict(Counter(r.service for r in requests)),
            "excluded_after_sampling": excluded, "gate_profiles": roads.gate_profiles, "surge": None,
            "drivers": {s: max(v) for s, v in cal["drivers"].items()}}
    write_cruise_config(output / "cruise.sumocfg", CONFIG, output / "routes", args.end)
    save_manifest(output / "requests.json", meta, requests)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("gate_profiles",)}, indent=1))


def snapshot(args):
    """One Webster run per background level, saving SUMO + fleet state at every full hour."""
    scenario = args.scenario.resolve()
    manifest = load_manifest(scenario / "requests.json")
    for level in args.levels:
        out = scenario / "states" / f"{level:g}"
        out.mkdir(parents=True, exist_ok=True)
        times = [h * 3600 for h in range(1, 24) if h * 3600 < manifest[0]["end"]]
        fleet = CruiseFleet.open(scenario, manifest)
        fleet.save_at = {t: out / f"fleet_{t}.pkl" for t in times}
        episode = Episode(scenario / "cruise.sumocfg", start=times[-1] + 1, end=times[-1] + 2, scale=level,
                          seed=manifest[0]["seed"], control_signals=False)
        episode.command += ["--save-state.times", ",".join(map(str, times)),
                            "--save-state.files", ",".join(str(out / f"sumo_{t}.xml.gz") for t in times)]
        fleet.bind(episode)
        try:
            episode.reset()
        finally:
            episode.close()
        print(f"{scenario.name} level {level:g}: {len(times)} snapshots", flush=True)
    files, added = repair_states(scenario)
    print(f"{scenario.name}: repaired {files} states ({added} routes)", flush=True)


def _embedded_routes(scenario):
    """{"!<vehicle id>": edges} for the vehicles with an embedded route in the scenario's route files."""
    routes = {}
    for f in sorted((Path(scenario) / "routes").glob("*.rou.xml")):
        for _, el in ET.iterparse(f):
            if el.tag == "vehicle":
                r = el.find("route")
                if r is not None and "edges" in r.attrib:
                    routes["!" + el.get("id")] = r.get("edges")
                el.clear()
    return routes


def repair_states(scenario):
    """Add the embedded routes SUMO leaves out of saved states.

    With --scale > 1 SUMO adds copies ('park6170.1') that share the original's embedded route ('!park6170').
    When the original has already left, the state still holds the copy but not the route, and --load-state
    then fails with "The route '!park6170' ... is not known". The edges come from the route files.
    Returns (files repaired, routes added)."""
    import gzip, re
    routes = None
    files = added = 0
    for path in sorted((Path(scenario) / "states").glob("*/sumo_*.xml.gz")):
        with gzip.open(path, "rt") as f:
            text = f.read()
        defined = set(re.findall(r'<route id="([^"]+)"', text))
        missing = sorted(set(re.findall(r'<vehicle [^>]*?route="(![^"]+)"', text)) - defined)
        if not missing:
            continue
        routes = routes if routes is not None else _embedded_routes(scenario)
        unknown = [r for r in missing if r not in routes]
        if unknown:
            raise ValueError(f"{path}: routes not in the route files: {unknown[:5]}")
        lines = "".join(f'    <route id="{r}" state="0" edges="{routes[r]}"/>\n' for r in missing)
        at = text.index("    <vehicle ")
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as f:
            f.write(text[:at] + lines + text[at:])
        tmp.replace(path)
        files += 1; added += len(missing)
    return files, added


def measure(scenario, level=1.0, start=0, end=86400, every=60, seed=None, background_only=False):
    """On-road (not parked) vehicles per hour by class, under Webster. Returns {class: [24 means]}."""
    manifest = load_manifest(Path(scenario) / "requests.json")
    episode = Episode(Path(scenario) / "cruise.sumocfg", start=start, end=end, scale=level,
                      seed=seed or manifest[0]["seed"], control_signals=False, interval=every)
    fleet = None
    if not background_only:
        fleet = CruiseFleet.open(scenario, manifest)
        fleet.bind(episode)
    sums = {c: np.zeros(24) for c in ("background", "fleet")}
    n = np.zeros(24)
    try:
        episode.reset()
        while episode.time < end:
            episode.step({})
            h = (episode.time - 1) // 3600 % 24
            n[h] += 1
            for vehicle, data in episode.active.items():
                if data[tc.VAR_STOPSTATE] & PARKED:
                    continue
                cls = episode.classes.get(vehicle, "background")
                sums["fleet" if cls != "background" else "background"][h] += 1
        summary = fleet.summary(start, end) if fleet else None
    finally:
        episode.close()
    return {c: (s / np.maximum(n, 1)).round(1).tolist() for c, s in sums.items()}, summary


def calibrate(args):
    """Fit hourly driver targets and background keep shares so fleet and background each give about half of
    the reference on-road count. Iterates prepare -> measure on one day."""
    ref = np.array(REFERENCE_ONROAD, float)
    path = Path(args.calibration)
    if path.exists() and not args.restart:
        cal = json.loads(path.read_text())
    else:                                        # first guess: half the background, drivers = half the load
        drivers = np.maximum(2, np.round(0.5 * ref)).astype(int)
        cal = {"background_keep": [0.5] * 24,
               "drivers": {"hvfhv": np.maximum(2, np.round(drivers * 0.8)).astype(int).tolist(),
                           "yellow": np.maximum(1, np.round(drivers * 0.2)).astype(int).tolist()},
               "history": []}
    for it in range(args.iterations):
        path.write_text(json.dumps(cal, indent=1))
        scen = args.work / f"iter{len(cal['history'])}"
        prepare(argparse.Namespace(calibration=path, output=scen, seed=args.seed, date=args.date, end=86400,
                                   request_scale=args.request_scale, raw=args.raw, external_lag=300,
                                   return_lag=600))
        onroad, waits = measure(scen)
        bg, fl = np.array(onroad["background"]), np.array(onroad["fleet"])
        share = fl / np.maximum(bg + fl, 1)
        cal["history"].append({"background": bg.tolist(), "fleet": fl.tolist(), "share": share.round(3).tolist(),
                               "total_vs_reference": ((bg + fl) / ref).round(3).tolist(), "waits": waits})
        print(f"iteration {it}: fleet share by hour {np.round(share, 2).tolist()}", flush=True)
        print(f"  total / reference {np.round((bg + fl) / ref, 2).tolist()}", flush=True)
        # multiplicative update toward half of the reference each
        target = 0.5 * ref
        keep = np.clip(np.array(cal["background_keep"]) * target / np.maximum(bg, 1), 0.02, 1.0)
        cal["background_keep"] = keep.round(4).tolist()
        for s in TYPES:
            cur = np.array(cal["drivers"][s], float)
            cal["drivers"][s] = np.maximum(1, np.round(cur * target / np.maximum(fl, 1))).astype(int).tolist()
    path.write_text(json.dumps(cal, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--date", type=date.fromisoformat, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--raw", type=Path, default=RAW / "tlc")
    p.add_argument("--end", type=int, default=86400)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--request-scale", type=float, default=1.0, help="share of TLC requests kept")
    p.add_argument("--external-lag", type=int, default=300)
    p.add_argument("--return-lag", type=int, default=600)
    p.add_argument("--calibration", type=Path, default=CALIBRATION)
    s = sub.add_parser("snapshot")
    s.add_argument("scenario", type=Path)
    s.add_argument("--levels", type=float, nargs="+", default=list(LEVELS))
    c = sub.add_parser("calibrate")
    c.add_argument("--date", type=date.fromisoformat, required=True)
    c.add_argument("--work", type=Path, required=True)
    c.add_argument("--raw", type=Path, default=RAW / "tlc")
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--request-scale", type=float, default=1.0)
    c.add_argument("--iterations", type=int, default=3)
    c.add_argument("--restart", action="store_true")
    c.add_argument("--calibration", type=Path, default=CALIBRATION)
    m = sub.add_parser("measure")
    m.add_argument("scenario", type=Path)
    m.add_argument("--level", type=float, default=1.0)
    r = sub.add_parser("repair", help="add missing embedded routes to saved states (see repair_states)")
    r.add_argument("scenarios", type=Path, nargs="+")
    a = ap.parse_args()
    if a.command == "repair":
        for scen in a.scenarios:
            files, added = repair_states(scen)
            print(f"{scen.name}: repaired {files} states ({added} routes)", flush=True)
    elif a.command == "prepare":
        prepare(a)
    elif a.command == "snapshot":
        snapshot(a)
    elif a.command == "calibrate":
        a.work.mkdir(parents=True, exist_ok=True)
        calibrate(a)
    else:
        print(json.dumps(measure(a.scenario, a.level), indent=1))


if __name__ == "__main__":
    main()
