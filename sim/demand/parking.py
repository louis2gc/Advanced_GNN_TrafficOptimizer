"""Parking areas, dwell-time model and parking trips (enter -> park for a while -> leave).

Dwell model (README.md, "How long cars stay parked"):
  Each car arriving in hour k is a commuter with probability w(k) (log-normal dwell, median mu_c hours)
  or a visitor (log-normal, median mu_v hours). Departures are a cyclic convolution of arrivals:
      IO_model(h) = sum_k OI(k) * [ w(k) P_c((h - k) mod 24) + (1 - w(k)) P_v((h - k) mod 24) ]
  where P_x(j) = P(floor(U + D_x) = j), U ~ Uniform(0,1) (arrival inside the hour), D_x the dwell in hours.
  w(k) is piecewise constant over 4 arrival blocks; (w, mu_c, mu_v) minimise sum_h (IO_model(h) - IO(h))^2.
  The wrap-around (mod 24) makes overnight parkers explicit: a car arriving at 20:00 that stays 11 h is
  already parked at 00:00 and leaves at 07:00, so sum_h departures == sum_h arrivals automatically.
"""
import numpy as np
from scipy.optimize import lsq_linear
from shapely.geometry import Point

from .common import PARKABLE, STUDY_ZONES, road_class, zone_inside_share

BLOCKS = {"night 0-4h": range(0, 5), "morning 5-10h": range(5, 11), "midday 11-15h": range(11, 16), "evening 16-23h": range(16, 24)}
SIG_C, SIG_V = 0.20, 0.70          # log-normal shape (log-space sd) for commuters / visitors
MU_C_GRID = [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0]  # candidate commuter median dwell (h)
MU_V_GRID = [0.25, 0.5, 0.75, 1.0, 1.5, 2.5, 4.0]  # candidate visitor median dwell (h)
SPACE_M = 6.5                      # metres of kerb per parking space


def offset_pmf(mu, sig, rng, n=200_000):
    d = rng.lognormal(np.log(mu), sig, n)
    return np.bincount(np.floor(rng.uniform(0, 1, n) + d).astype(int) % 24, minlength=24) / n


def fit_dwell(OI, IO, rng):
    best = None
    for mu_c in MU_C_GRID:
        for mu_v in MU_V_GRID:
            Pc, Pv = offset_pmf(mu_c, SIG_C, rng), offset_pmf(mu_v, SIG_V, rng)
            circ = lambda P, k: np.roll(P, k)  # P((h-k) mod 24) as a vector over h
            V = sum(OI[k] * circ(Pv, k) for k in range(24))
            cols = [sum(OI[k] * (circ(Pc, k) - circ(Pv, k)) for k in ks) for ks in BLOCKS.values()]
            sol = lsq_linear(np.column_stack(cols), IO - V, bounds=(0, 1))
            sse = float(((np.column_stack(cols) @ sol.x + V - IO) ** 2).sum())
            if best is None or sse < best["sse"]:
                best = dict(sse=sse, mu_c=mu_c, mu_v=mu_v, w=dict(zip(BLOCKS, sol.x.round(3))),
                            model=np.column_stack(cols) @ sol.x + V)
    best["r2"] = 1 - best["sse"] / ((IO - IO.mean()) ** 2).sum()
    wk = np.zeros(24)
    for name, ks in BLOCKS.items():
        wk[list(ks)] = best["w"][name]
    best["w_by_hour"] = wk
    return best


def parking_edges(net, zones):
    """Interior street edges where cars can park, with their taxi zone and length."""
    q = zone_inside_share(zones)
    out = []
    for e in net.getEdges():
        if e.isSpecial() or not e.allows("passenger") or road_class(e) not in PARKABLE or e.getLength() < 25:
            continue
        lon, lat = net.convertXY2LonLat(*e.getShape()[len(e.getShape()) // 2])
        z = next((z for z in STUDY_ZONES if zones[z][0].contains(Point(lon, lat))), None)
        if z is None:
            continue
        lane = next(l for l in e.getLanes() if l.allows("passenger"))
        out.append(dict(edge=e.getID(), lane=lane.getID(), length=e.getLength(), zone=z, q=q[z],
                        kerb_spaces=max(1, int((e.getLength() - 10) / SPACE_M))))
    return out


def edge_weights(pedges, zone_rate):
    """P(edge) ∝ zone_rate[z] * q_z * length_e / L_z(inside map)."""
    Lz = {}
    for p in pedges:
        Lz[p["zone"]] = Lz.get(p["zone"], 0) + p["length"]
    w = np.array([zone_rate.get(p["zone"], 0) * p["q"] * p["length"] / Lz[p["zone"]] for p in pedges])
    return w / w.sum()


def sample_parking_trips(OI, dwell, in_b, w_out, pedges, dropoff_zone_hour, rng):
    """Returns a list of vehicle dicts (arrive at t_a via entry, park duration d, leave via exit)."""
    entries = list(in_b); exits = list(w_out)
    vehicles = []
    for k in range(24):
        n = int(OI[k]) + int(rng.random() < OI[k] - int(OI[k]))
        if n == 0:
            continue
        pe = np.array([in_b[b][k] for b in entries]); pe /= pe.sum()
        pw = edge_weights(pedges, dropoff_zone_hour[k])
        for _ in range(n):
            t_a = k * 3600 + rng.uniform(0, 3600)
            commuter = rng.random() < dwell["w_by_hour"][k]
            d_h = rng.lognormal(np.log(dwell["mu_c"] if commuter else dwell["mu_v"]), SIG_C if commuter else SIG_V)
            t_d = t_a + d_h * 3600
            hd = int(t_d // 3600) % 24
            px = np.array([w_out[x][hd] for x in exits]); px /= px.sum()
            vehicles.append(dict(t_arrive=t_a, t_leave=t_d, commuter=bool(commuter),
                                 entry=entries[rng.choice(len(entries), p=pe)],
                                 exit=exits[rng.choice(len(exits), p=px)],
                                 park=pedges[rng.choice(len(pedges), p=pw)]))
    return vehicles


def peak_occupancy(vehicles, pedges):
    """Max simultaneous parked cars per parking edge (cyclic day), used to size capacities."""
    occ = {p["edge"]: np.zeros(24 * 60) for p in pedges}
    for v in vehicles:
        a = int(v["t_arrive"] // 60); b = int(v["t_leave"] // 60)
        idx = np.arange(a, b + 1) % (24 * 60)
        occ[v["park"]["edge"]][idx] += 1
    return {e: int(o.max()) for e, o in occ.items()}, np.sum(list(occ.values()), axis=0)
