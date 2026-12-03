"""Dispatch TLC-inspired requests against the current SUMO state."""

from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
import csv
from statistics import fmean, median

import numpy as np
import sumolib

from sim.demand.common import load_zones
from sim.rides.balance import input_paths
from sim.rides.demand import CLASSES, Position, Roads, TYPES, load_manifest

REQUEST_FIELDS = (
    "request_id", "service", "request_s", "pickup_zone", "dropoff_zone", "pickup_in_map", "dropoff_in_map",
    "surge", "driver", "vehicle_id", "status", "assigned_s", "inserted_s", "pickup_s", "finished_s",
    "pickup_wait_s", "wait_accrued_s", "teleports",
)


@dataclass
class Driver:
    id: str
    position: Position
    available_s: int = 0


@dataclass
class Trip:
    request_id: str
    service: str
    assigned_s: int
    route: tuple[str, ...]
    vehicle_id: str
    driver: Driver | None
    driver_id: str | None
    departed_s: int | None = None
    pickup_s: int | None = None
    finished_s: int | None = None
    teleports: int = 0


class Fleet:
    """One logical driver per local taxi, with idle time spent off the road."""

    def __init__(self, roads, requests, *, sizes, seed, external_lag=300, return_lag=600, pickup_stop=5):
        self.roads = roads
        self.requests = requests
        self.sizes = sizes
        self.seed = seed
        self.external_lag = external_lag
        self.return_lag = return_lag
        self.pickup_stop = pickup_stop

    @classmethod
    def open(cls, scenario, manifest=None):
        scenario = Path(scenario)
        settings, requests = manifest if manifest is not None else load_manifest(scenario / "requests.json")
        net, = input_paths(scenario / "baseline.sumocfg", "net-file")
        roads = Roads(sumolib.net.readNet(str(net)))
        roads.gate_profiles = settings["gate_profiles"]
        roads.curb_positions(load_zones())
        return cls(roads, requests, sizes=settings["drivers"], seed=settings["seed"],
                   external_lag=settings["external_lag"], return_lag=settings["return_lag"])

    def reset(self, connection):
        self.queue = {service: deque() for service in TYPES}
        self.schedule = iter(sorted(
            ((request.time_s + (self.external_lag if request.pickup is None else 0), request.id, request)
             for request in self.requests),
        ))
        self.next_request = next(self.schedule, None)
        self.active = {}
        self.trips = {}
        self.teleporting = set()
        self.idle = {}
        rng = np.random.default_rng(self.seed)
        self.return_rng = np.random.default_rng(np.random.SeedSequence([self.seed, 2]))
        positions = [position for spots in self.roads.spots.values() for position in spots]
        for service, size in self.sizes.items():
            self.idle[service] = {f"{service}_{i:03d}": Driver(f"{service}_{i:03d}", rng.choice(positions))
                                  for i in range(size)}
        for service, type_id in TYPES.items():
            connection.vehicletype.copy("bg_through", type_id)
            color = (174, 95, 255, 255) if service == "hvfhv" else (255, 215, 0, 255)
            connection.vehicletype.setColor(type_id, color)

    def bind(self, episode):
        """Bind the fleet lifecycle to an episode."""
        episode.on_reset = self.reset
        episode.before_step = self.before_step
        episode.after_step = self.after_step
        episode.vehicle_classes.update(CLASSES)

    def before_step(self, connection, time):
        while self.next_request is not None and self.next_request[0] <= time:
            _, _, request = self.next_request
            if request.pickup is None:
                self._spawn(connection, time, request)
            else:
                self.queue[request.service].append(request)
            self.next_request = next(self.schedule, None)

        if time % 5 == 0:
            for service, waiting in self.queue.items():
                # Try each waiting request, allowing others to use drivers that cannot reach the oldest.
                for _ in range(len(waiting)):
                    request = waiting.popleft()
                    match = self._choose_driver(request, time)
                    if match is None:
                        waiting.append(request)
                        continue
                    driver, route, position = match
                    self._spawn(connection, time, request, driver, route, position)
                    del self.idle[service][driver.id]

    def _choose_driver(self, request, time):
        pickup = request.pickup
        best = None
        best_rank = (float("inf"), "")
        to_edge = self.roads.net.getEdge(pickup.edge)
        for driver in self.idle[request.service].values():
            if driver.available_s > time:
                continue
            origin = driver.position
            departure_pos = origin.pos
            if origin.edge == pickup.edge:
                if origin.pos > pickup.pos:
                    continue
                # Off-road drivers already at the pickup reenter slightly upstream.
                departure_pos = min(origin.pos, pickup.pos - 7)
                path, cost = (origin.edge,), (pickup.pos - departure_pos) / to_edge.getSpeed()
            else:
                path, cost = self.roads.path(origin.edge, pickup.edge)
                if not path:
                    continue
                from_edge = self.roads.net.getEdge(origin.edge)
                cost -= departure_pos / from_edge.getSpeed()
                cost -= (to_edge.getLength() - pickup.pos) / to_edge.getSpeed()
            rank = (cost, driver.id)
            if rank < best_rank:
                best_rank = rank
                best = (driver, path, max(0, departure_pos))
        return best

    def _spawn(self, connection, time, request, driver=None, deadhead=(), depart_pos=0):
        route = deadhead[:-1] + request.passenger_route
        vehicle_id = f"fleet_{request.id}"
        connection.route.add(vehicle_id, route)
        pickup = request.pickup
        depart_lane = str(pickup.lane) if pickup is not None and route[0] == pickup.edge else "best"
        connection.vehicle.add(vehicle_id, vehicle_id, typeID=TYPES[request.service], depart="now",
                               departLane=depart_lane, departPos=str(depart_pos), departSpeed="0",
                               arrivalPos=str(request.dropoff.pos))
        if pickup is not None:
            connection.vehicle.setStop(vehicle_id, pickup.edge, pos=pickup.pos, laneIndex=pickup.lane,
                                       duration=self.pickup_stop)
        trip = Trip(request.id, request.service, time, route, vehicle_id, driver, driver.id if driver else None)
        self.trips[request.id] = self.active[vehicle_id] = (request, trip)

    def after_step(self, connection, time):
        sim = connection.simulation
        for vehicle_id in sim.getDepartedIDList():
            if vehicle_id in self.active:
                self.active[vehicle_id][1].departed_s = time - 1
        if not self.active:
            return
        for vehicle_id in sim.getStopStartingVehiclesIDList():
            if vehicle_id in self.active:
                request, trip = self.active[vehicle_id]
                if request.pickup is not None:
                    trip.pickup_s = time - 1
        for vehicle_id in sim.getStartingTeleportIDList():
            if vehicle_id in self.active:
                self.active[vehicle_id][1].teleports += 1
                self.teleporting.add(vehicle_id)
        self.teleporting.difference_update(sim.getEndingTeleportIDList())
        for vehicle_id in sim.getArrivedIDList():
            result = self.active.pop(vehicle_id, None)
            if result is None:
                continue
            request, trip = result
            self.teleporting.discard(vehicle_id)
            trip.finished_s = time - 1
            if trip.driver is not None:
                driver = trip.driver
                trip.driver = None
                driver.available_s = time
                driver.position = request.dropoff
                if not request.dropoff_in_map:
                    exit_xy = self.roads.net.getEdge(request.dropoff.edge).getToNode().getCoord()
                    driver.available_s += self.return_lag
                    entry = self.roads.gate_candidates(exit_xy, driver.available_s, "in", self.return_rng)[0]
                    driver.position = Position(entry, 0, 0)
                self.idle[request.service][driver.id] = driver

    def reference_trips(self):
        return [trip for _, trip in self.trips.values() if trip.departed_s is not None]

    def assigned_vehicle_ids(self):
        """Currently active, inserted vehicles with an assigned trip."""
        return tuple(vehicle_id for vehicle_id, (_, trip) in self.active.items()
                     if trip.departed_s is not None and vehicle_id not in self.teleporting)

    def request_rows(self, start, end):
        for request in self.requests:
            if not start <= request.time_s < end:
                continue
            result = self.trips.get(request.id)
            trip = result[1] if result else None
            assigned = trip.assigned_s if trip else None
            departed = trip.departed_s if trip else None
            pickup = trip.pickup_s if trip else None
            finished = trip.finished_s if trip else None
            if trip is None:
                status = "waiting" if request.pickup else "outside_before_entry"
            elif departed is None:
                status = "pending_insertion"
            elif request.pickup is not None and pickup is None:
                status = "arrived_without_pickup" if finished is not None else "toward_pickup"
            else:
                status = "completed" if finished is not None else "with_passenger"
            yield {
                "request_id": request.id, "service": request.service, "request_s": request.time_s,
                "pickup_zone": request.pickup_zone, "dropoff_zone": request.dropoff_zone,
                "pickup_in_map": request.pickup is not None, "dropoff_in_map": request.dropoff_in_map,
                "surge": request.surge, "driver": trip.driver_id if trip else None,
                "vehicle_id": trip.vehicle_id if trip else None, "status": status, "assigned_s": assigned,
                "inserted_s": departed, "pickup_s": pickup, "finished_s": finished,
                "pickup_wait_s": pickup - request.time_s if pickup is not None else None,
                "wait_accrued_s": ((pickup if pickup is not None else end) - request.time_s
                                   if request.pickup is not None else None),
                "teleports": trip.teleports if trip else 0,
            }

    def write_results(self, output, start, end):
        rows = list(self.request_rows(start, end))
        with (output / "ride_requests.csv").open("w") as file:
            writer = csv.DictWriter(file, fieldnames=REQUEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        summary = {}
        for service in TYPES:
            cohort = [row for row in rows if row["service"] == service]
            waits = [row["pickup_wait_s"] for row in cohort if row["pickup_wait_s"] is not None]
            local = [row for row in cohort if row["pickup_in_map"]]
            summary[service] = {
                "requests": len(cohort), "statuses": dict(Counter(row["status"] for row in cohort)),
                "surge_requests": sum(row["surge"] for row in cohort),
                "pickup_in_map": len(local), "picked_up": len(waits),
                "pickup_wait_mean_s": fmean(waits) if waits else None,
                "pickup_wait_median_s": median(waits) if waits else None,
                "pickup_wait_p95_s": float(np.percentile(waits, 95)) if waits else None,
                "wait_accrued_s": sum(row["wait_accrued_s"] for row in local),
            }
        return summary
