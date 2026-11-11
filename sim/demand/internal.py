"""Internal (II) trips: both ends inside the map, sampled from 2025 ride-hailing trips.

For hour h we need II(h) trips. We draw 2025 trips whose pick-up AND drop-off zones are study zones and
whose pick-up hour is h, keeping their minute. Each end is accepted with probability q_z (the share of the
zone inside the map), so a zone half outside the map contributes half as many trip ends. Each end is then
placed on a street edge of that zone with probability proportional to edge length.
"""
import numpy as np, pandas as pd

from .common import STUDY_ZONES, day_mask, history_files


def load_pool(day):
    frames = []
    for f in history_files("fhvhv_*_study_zones.parquet"):
        d = pd.read_parquet(f, columns=["pickup_datetime", "PULocationID", "DOLocationID"])
        d = d[d.PULocationID.isin(STUDY_ZONES) & d.DOLocationID.isin(STUDY_ZONES)]
        frames.append(d[day_mask(d.pickup_datetime, day).values])
    d = pd.concat(frames)
    t = d.pickup_datetime
    d = d.assign(hour=t.dt.hour, sec=t.dt.hour * 3600 + t.dt.minute * 60 + t.dt.second)
    return d[["hour", "sec", "PULocationID", "DOLocationID"]].reset_index(drop=True)


def sample_internal(II, pool, pedges, rng):
    by_zone = {}
    for p in pedges:
        by_zone.setdefault(p["zone"], []).append(p)
    q = {p["zone"]: p["q"] for p in pedges}
    trips = []
    for h in range(24):
        n = int(II[h]) + int(rng.random() < II[h] - int(II[h]))
        cand = pool[pool.hour == h]
        tries = 0
        while n > 0 and len(cand) and tries < 100 * (n + 1):
            tries += 1
            r = cand.iloc[rng.integers(len(cand))]
            zo, zd = int(r.PULocationID), int(r.DOLocationID)
            if zo not in by_zone or zd not in by_zone or rng.random() > q[zo] * q[zd]:
                continue
            eo = by_zone[zo][rng.choice(len(by_zone[zo]), p=_lw(by_zone[zo]))]
            ed = by_zone[zd][rng.choice(len(by_zone[zd]), p=_lw(by_zone[zd]))]
            if eo["edge"] == ed["edge"]:
                continue
            trips.append(dict(depart=float(r.sec) + rng.uniform(0, 1), origin=eo["edge"], dest=ed["edge"],
                              zones=(zo, zd)))
            n -= 1
    return trips


def _lw(ps):
    w = np.array([p["length"] for p in ps]); return w / w.sum()
