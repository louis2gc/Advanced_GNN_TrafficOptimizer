"""Hourly trip-type targets for the map: OO (through), OI (enter & park), IO (leave parking), II (internal).

Equations (README.md, "How many trips of each type"):
  C_in(h)  = sum_b in_b(h)                                   boundary inflow (MTA tunnel + DOT-anchored rates)
  N(h)     = sigma * (I_CRZ(h) - O_CRZ(h))                    net parking change, scaled from the CRZ cordon
  OI(h)    = alpha * oi(h),  IO(h) = beta * io(h)             ride-hailing drop-off / pick-up shapes
  closure  : sum_h OI = sum_h IO  ->  beta = alpha * sum(oi) / sum(io)
  alpha    = argmin sum_h (N(h) - (OI(h) - IO(h)))^2          one-parameter least squares
  II(h)    = rho(h) * (OI(h) + IO(h)),  rho(h) = ii(h) / (oi(h) + io(h))
  OO(h)    = C_in(h) - OI(h);   C_out(h) = OO(h) + IO(h)
"""
import json
import numpy as np, pandas as pd

from .common import (RAW, OUT, STUDY_ZONES, boundary_edges, peak_rate, is_tunnel, day_mask, dot_hourly_profile,
                     load_zones, zone_inside_share, crz_zone_ids, history_files)

H = np.arange(24)


def mta_hourly(day):
    """Median over days (robust to holidays/storms) of hourly CRZ entries and tunnel crossings, Jan-Jun 2026."""
    crz = pd.read_parquet(RAW / "mta/crz_entries_hourly_2026H1.parquet")
    crz = crz[day_mask(crz.toll_date, day).values]
    I = crz.groupby(["toll_date", "hour_of_day"]).crz_entries.sum().unstack().median().reindex(H).values
    tun = pd.read_parquet(RAW / "mta/tunnel_crossings_hourly_2026H1.parquet")
    tun = tun[day_mask(tun.date, day).values]
    med = tun.groupby(["facility", "direction", "date", "hour"]).vehicles.sum().groupby(["facility", "direction", "hour"]).median()
    carey_in = med["Hugh L. Carey Tunnel", "Northbound to Manhattan"].reindex(H).values
    carey_out = med["Hugh L. Carey Tunnel", "Southbound to Brooklyn"].reindex(H).fillna(0).values
    qmt_out = med["Queens Midtown Tunnel", "Eastbound to Queens"].reindex(H).values
    out_shape = (carey_out + qmt_out) / (carey_out + qmt_out).sum()
    return dict(I_crz=I, O_crz=I.sum() * out_shape, carey_in=carey_in, carey_out=carey_out)


def taxi_shapes(day, zones):
    """q-weighted 2025 ride-hailing trips per day by hour: oi (drop-off in map), io (pick-up in map), ii (both)."""
    q = pd.Series(zone_inside_share(zones))
    oi = np.zeros(24); io = np.zeros(24); ii = np.zeros(24); days = set()
    for f in history_files("fhvhv_*_study_zones.parquet"):
        d = pd.read_parquet(f, columns=["pickup_datetime", "dropoff_datetime", "PULocationID", "DOLocationID"])
        d = d[day_mask(d.pickup_datetime, day).values]
        days |= set(d.pickup_datetime.dt.date)
        qp = d.PULocationID.map(q).fillna(0).values; qd = d.DOLocationID.map(q).fillna(0).values
        oi += np.bincount(d.dropoff_datetime.dt.hour, (1 - qp) * qd, 24)
        io += np.bincount(d.pickup_datetime.dt.hour, qp * (1 - qd), 24)
        ii += np.bincount(d.pickup_datetime.dt.hour, qp * qd, 24)
    n = max(len(days), 1)
    return oi / n, io / n, ii / n, n


def sigma_share(day, zones):
    """sigma = (q-weighted drop-offs in the map) / (drop-offs in all CRZ zones), 2025 ride-hailing."""
    q = zone_inside_share(zones); crz = crz_zone_ids(zones)
    num = den = 0.0
    for f in history_files("zone_hour_counts_*.parquet"):
        c = pd.read_parquet(f)
        c = c[(c.kind == "dropoff") & (c.weekday == (day == "weekday"))]
        num += (c.trips * c.zone.map(q).fillna(0)).sum()
        den += c[c.zone.isin(crz)].trips.sum()
    return num / den


def compute(net, day="weekday", sigma=None):
    entries, exits = boundary_edges(net)
    prof = dot_hourly_profile(day)
    mta = mta_hourly(day)
    zones = load_zones()

    # boundary inflow per entry edge: tunnel observed (MTA), others DOT-anchored class rate x hourly profile
    tun_in = [e for e in entries if is_tunnel(e)]; tun_out = [e for e in exits if is_tunnel(e)]
    in_b = {e.getID(): (mta["carey_in"] / len(tun_in) if is_tunnel(e) else peak_rate(e) * prof) for e in entries}
    w_out = {x.getID(): (mta["carey_out"] / len(tun_out) if is_tunnel(x) else peak_rate(x) * prof) for x in exits}
    C_in = np.sum(list(in_b.values()), axis=0)

    sig = sigma if sigma is not None else sigma_share(day, zones)
    N = sig * (mta["I_crz"] - mta["O_crz"])
    oi, io, ii, ndays = taxi_shapes(day, zones)
    k = oi.sum() / io.sum(); u = oi - k * io
    alpha = float(N @ u / (u @ u)); beta = alpha * k
    OI, IO = alpha * oi, beta * io
    fit = OI - IO
    r2 = 1 - ((N - fit) ** 2).sum() / ((N - N.mean()) ** 2).sum()
    rho = ii / (oi + io)
    II = rho * (OI + IO)
    OO = np.clip(C_in - OI, 0, None)
    C_out = OO + IO
    A = np.cumsum(OI - IO); A -= A.min()

    table = pd.DataFrame(dict(hour=H, C_in=C_in, OO=OO, OI=OI, IO=IO, II=II, C_out=C_out, N_crz_scaled=N,
                              I_crz=mta["I_crz"], O_crz=mta["O_crz"], carey_in=mta["carey_in"],
                              taxi_oi=oi, taxi_io=io, taxi_ii=ii, dot_profile=prof, parked_rise=A))
    summary = dict(day=day, sigma=sig, alpha=alpha, beta=beta, r2_net_fit=r2, taxi_days=ndays,
                   daily=dict(C_in=C_in.sum(), OO=OO.sum(), OI=OI.sum(), IO=IO.sum(), II=II.sum()),
                   n_entries=len(entries), n_exits=len(exits), tunnel_entries=[e.getID() for e in tun_in],
                   tunnel_exits=[e.getID() for e in tun_out])
    return dict(table=table, summary=summary, in_b=in_b, w_out=w_out, entries=entries, exits=exits, zones=zones)


def save(res, day):
    OUT.mkdir(parents=True, exist_ok=True)
    res["table"].round(2).to_csv(OUT / f"targets_{day}.csv", index=False)
    (OUT / f"targets_{day}.json").write_text(json.dumps(res["summary"], indent=2, default=float))
