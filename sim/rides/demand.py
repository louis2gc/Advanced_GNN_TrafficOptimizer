"""Turn one day of TLC zone-level trip records into reproducible SUMO requests."""

from dataclasses import asdict, dataclass
from datetime import date
from functools import lru_cache
import json
from math import dist
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import Point, box
from sumolib.geomhelper import positionAtShapeOffset

from sim.demand.common import BBOX, PARKABLE, RAW, STUDY_ZONES, boundary_edges, load_zones, road_class, zone_inside_share

TYPES = {"hvfhv": "fleet_hvfhv", "yellow": "fleet_yellow"}
CLASSES = {TYPES["hvfhv"]: "ride_hailing", TYPES["yellow"]: "yellow_taxi"}


@dataclass(frozen=True)
class Position:
    edge: str
    lane: int
    pos: float


@dataclass(frozen=True)
class Request:
    id: str
    service: str
    time_s: int
    pickup_zone: int
    dropoff_zone: int
    pickup: Position | None
    dropoff: Position
    dropoff_in_map: bool
    passenger_route: tuple[str, ...]
    surge: bool = False

    @classmethod
    def from_dict(cls, row):
        return cls(**(row | {"pickup": Position(**row["pickup"]) if row["pickup"] else None,
                             "dropoff": Position(**row["dropoff"]),
                             "passenger_route": tuple(row["passenger_route"])}))


class Roads:
    def __init__(self, net):
        self.net = net
        entries, exits = boundary_edges(net)
        self.entries = tuple(sorted(edge.getID() for edge in entries))
        self.exits = tuple(sorted(edge.getID() for edge in exits))
        self.spots = {}
        self.gate_profiles = {}
        # Per-instance cache: a class-level @lru_cache keys on self and kept every Roads (and its whole
        # sumolib net) alive, so repeated Fleet.open() calls during RL training grew memory without bound.
        self.path = lru_cache(maxsize=32768)(self._path)

    def _path(self, first, last):
        route, seconds = self.net.getFastestPath(self.net.getEdge(first), self.net.getEdge(last), vClass="passenger")
        return (tuple(edge.getID() for edge in route) if route else (), seconds)

    def gate_candidates(self, xy, time, direction, rng):
        """Try plausible gates in a seeded order using distance and background flow."""
        hour = time // 3600 % 24
        profiles = self.gate_profiles[direction]
        eligible = [key for key in profiles if sum(profiles[key]) > 0]
        flows = np.array([profiles[key][hour] + 0.1 * sum(profiles[key]) / 24 for key in eligible])
        nodes = (self.net.getEdge(key).getFromNode() if direction == "in" else
                 self.net.getEdge(key).getToNode() for key in eligible)
        distances = np.array([dist(xy, node.getCoord()) for node in nodes])
        weights = flows * np.exp(-(distances - distances.min()) / 400)
        return rng.choice(eligible, size=len(eligible), replace=False, p=weights / weights.sum()).tolist()

    def curb_positions(self, zones):
        bounds = box(*BBOX)
        for edge in sorted(self.net.getEdges(), key=lambda item: item.getID()):
            if edge.isSpecial() or road_class(edge) not in PARKABLE or edge.getLength() < 35:
                continue
            lane = next((lane for lane in edge.getLanes() if lane.allows("passenger")), None)
            if lane is None:
                continue
            for fraction in (0.35, 0.65):
                pos = round(lane.getLength() * fraction, 1)
                xy = positionAtShapeOffset(lane.getShape(), pos)
                if xy is None:
                    continue
                point = Point(self.net.convertXY2LonLat(*xy))
                if not bounds.covers(point):
                    continue
                zone = next((z for z in STUDY_ZONES if zones[z][0].covers(point)), None)
                if zone is not None:
                    self.spots.setdefault(zone, []).append(Position(edge.getID(), lane.getIndex(), pos))
        return self.spots


def read_day(raw, day, service, end):
    name = Path(raw) / f"{service}_tripdata_{day:%Y-%m}.parquet"
    time = "request_datetime" if service == "fhvhv" else "tpep_pickup_datetime"
    midnight = pd.Timestamp(day)
    cols = [time, "PULocationID", "DOLocationID"]
    before = midnight + pd.Timedelta(seconds=end)
    # A partially intersecting zone can contribute either an internal or external trip end.
    filters = [[(time, ">=", midnight), (time, "<", before), (zone, "in", STUDY_ZONES)]
               for zone in cols[1:]]
    frame = pd.read_parquet(name, columns=cols, filters=filters).dropna()
    frame = frame.sort_values(cols, kind="stable")
    return zip((frame[time] - midnight).dt.total_seconds().astype(int), frame.PULocationID, frame.DOLocationID)


def sample_trip(roads, rng, time, pickup_zone, dropoff_zone, inside_pickup, inside_dropoff, centers):
    if ((inside_pickup and pickup_zone not in roads.spots) or
            (inside_dropoff and dropoff_zone not in roads.spots)):
        return None
    for _ in range(12):
        pickup = rng.choice(roads.spots[pickup_zone]) if inside_pickup else None
        dropoff = rng.choice(roads.spots[dropoff_zone]) if inside_dropoff else None
        if pickup and dropoff:
            if pickup.edge == dropoff.edge and dropoff.pos <= pickup.pos + 8:
                continue
            route, _ = roads.path(pickup.edge, dropoff.edge)
        elif pickup:
            for edge_id in roads.gate_candidates(centers[dropoff_zone], time, "out", rng):
                route, _ = roads.path(pickup.edge, edge_id)
                if route and edge_id != pickup.edge:
                    edge = roads.net.getEdge(edge_id)
                    dropoff = Position(edge_id, 0, round(edge.getLength() - 1, 1))
                    break
            else:
                continue
        else:
            for edge_id in roads.gate_candidates(centers[pickup_zone], time, "in", rng):
                route, _ = roads.path(edge_id, dropoff.edge)
                if route and edge_id != dropoff.edge:
                    break
            else:
                continue
        if route:
            return pickup, dropoff, route
    return None


def build_requests(roads, day: date, end, scale, seed, raw=RAW / "tlc", surge=None):
    zones = load_zones()
    shares = zone_inside_share(zones)
    roads.curb_positions(zones)
    centers = {key: roads.net.convertLonLat2XY(*geometry.centroid.coords[0])
               for key, (geometry, _) in zones.items()}
    rng = np.random.default_rng(seed)
    requests = []
    excluded = {"unknown_zone": 0, "no_valid_route": 0}
    for service, source in (("hvfhv", "fhvhv"), ("yellow", "yellow")):
        for time, pu, do in read_day(raw, day, source, end):
            pu, do = int(pu), int(do)
            inside_pickup = rng.random() < shares.get(pu, 0)
            inside_dropoff = rng.random() < shares.get(do, 0)
            if not (inside_pickup or inside_dropoff) or rng.random() >= scale:
                continue
            if pu not in centers or do not in centers:
                excluded["unknown_zone"] += 1
                continue
            trip = sample_trip(roads, rng, time, pu, do, inside_pickup, inside_dropoff, centers)
            if trip is None:
                excluded["no_valid_route"] += 1
                continue
            pickup, dropoff, route = trip
            requests.append(Request(f"request_{len(requests):05d}", service, time, pu, do, pickup,
                                    dropoff, inside_dropoff, route))
    if surge is not None:
        surge_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        first, last, multiplier = surge
        rate = multiplier - 1
        for request in list(requests):
            if not first <= request.time_s < last:
                continue
            extra = int(rate) + (surge_rng.random() < rate % 1)
            for _ in range(extra):
                pu, do = request.pickup_zone, request.dropoff_zone
                time = int(np.clip(request.time_s + surge_rng.integers(-30, 31), first, last - 1))
                trip = sample_trip(roads, surge_rng, time, pu, do, request.pickup is not None,
                                   request.dropoff_in_map, centers)
                if trip is None:
                    excluded["no_valid_route"] += 1
                    continue
                pickup, dropoff, route = trip
                requests.append(Request(f"surge_{len(requests):05d}", request.service, time, pu, do, pickup,
                                        dropoff, request.dropoff_in_map, route, True))
    requests.sort(key=lambda item: (item.time_s, item.id))
    return requests, excluded


def save_manifest(path, meta, requests):
    path.write_text(json.dumps({"settings": meta, "requests": [asdict(request) for request in requests]}) + "\n")


def load_manifest(path):
    data = json.loads(Path(path).read_text())
    return data["settings"], [Request.from_dict(row) for row in data["requests"]]
