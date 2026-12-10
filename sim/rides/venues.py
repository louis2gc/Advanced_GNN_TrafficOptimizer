"""Venue events: a burst of ride requests picked up around one place (end of a concert, a match, a ferry).

Requests are released over `duration_s`, front-loaded (Beta(1.2, 2.5) in time, as a crowd leaving), picked up at
curbs within `radius` m of the venue, with destinations drawn from that day's TLC requests picked up in the
venue's zone (in-map drop-offs get a new curb in the same zone; external ones keep the request's exit gate).
They are added to a running sim.rides.cruise fleet, so saved snapshots stay valid.

Venues inside the map (lon, lat). `TEST_VENUES` are never used for training (generalisation tests).
"""
from math import dist

from sumolib.geomhelper import positionAtShapeOffset

import numpy as np

from sim.rides.demand import Request

VENUES = {
    "whitehall_ferry": (-74.0131, 40.7013),      # Staten Island Ferry Whitehall Terminal / The Battery
    "battery_park_city": (-74.0178, 40.7046),    # Pier A Harbor House / south Battery Park City
    "pier11_wall_st": (-74.0066, 40.7035),       # Pier 11 / Wall St ferry, South St
}
TRAIN_VENUES = ("whitehall_ferry", "battery_park_city")
TEST_VENUES = ("pier11_wall_st",)


def venue_spots(roads, venue, radius=200.0):
    xy = roads.net.convertLonLat2XY(*VENUES[venue])
    found = []
    for zone, spots in roads.spots.items():
        for spot in spots:
            lane = roads.net.getEdge(spot.edge).getLanes()[spot.lane]
            p = positionAtShapeOffset(lane.getShape(), spot.pos)
            if dist(p, xy) <= radius:
                found.append((dist(p, xy), zone, spot))
    if not found:
        raise ValueError(f"no curb within {radius} m of {venue}")
    found.sort(key=lambda item: item[0])
    return found


def event_requests(roads, requests, venue, start_s, n, duration_s, rng, prefix="event", hvfhv_share=0.9,
                   radius=200.0):
    """n requests released in [start_s, start_s + duration_s) around `venue`."""
    spots = venue_spots(roads, venue, radius)
    zone = spots[0][1]
    pool = [r for r in requests if r.pickup is not None and r.pickup_zone == zone] or \
           [r for r in requests if r.pickup is not None]
    out = []
    times = start_s + np.sort(rng.beta(1.2, 2.5, n)) * duration_s
    for i, t in enumerate(times):
        for _ in range(10):
            _, _, pickup = spots[rng.integers(len(spots))]
            template = pool[rng.integers(len(pool))]
            if template.dropoff_in_map:
                candidates = roads.spots.get(template.dropoff_zone)
                if not candidates:
                    continue
                dropoff = candidates[rng.integers(len(candidates))]
                if dropoff.edge == pickup.edge:
                    continue
            else:
                dropoff = template.dropoff
            route, _ = roads.path(pickup.edge, dropoff.edge)
            if route:
                service = "hvfhv" if rng.random() < hvfhv_share else "yellow"
                out.append(Request(f"{prefix}_{i:05d}", service, int(t), zone, template.dropoff_zone, pickup,
                                   dropoff, template.dropoff_in_map, tuple(route), True))
                break
    return out
