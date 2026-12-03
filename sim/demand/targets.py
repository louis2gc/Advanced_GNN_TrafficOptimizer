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

from .common import (STATIONS, WEST_ST_SB_ENTRY, FDR_SB_ENTRY, BATTERY_PL_FROM_WEST_ST,
                     RAW, OUT, STUDY_ZONES, boundary_edges, peak_rate, is_tunnel, day_mask, dot_hourly_profile,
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


def station_hourly(day, segment, direction):
    """Mean hourly volume (sum of the four 15-min bins) at a DOT count station; falls back to all days."""
    d = pd.read_csv(RAW / "dot/dot_counts_battery_stations.csv")
    d = d[(d.segmentid == segment) & (d.direction == direction)]
    date = pd.to_datetime(dict(year=d.yr, month=d.m, day=d.d))
    sub = d[day_mask(date, day).values]
    if sub.hh.nunique() == 24:
        d = sub
    return d.groupby(["yr", "m", "d", "hh"]).vol.sum().groupby("hh").mean().reindex(H).interpolate().values


def tunnel_highway_share(day):
    """MTA CRZ data, Hugh L. Carey Tunnel: share of entries that stayed on West St / FDR only ('excluded
    roadway'), median over days by hour."""
    c = pd.read_parquet(RAW / "mta/crz_entries_hourly_2026H1.parquet")
    c = c[(c.detection_group == "Hugh L. Carey Tunnel") & day_mask(c.toll_date, day).values]
    g = c.groupby(["toll_date", "hour_of_day"])[["crz_entries", "excluded_roadway_entries"]].sum()
    f = g.excluded_roadway_entries / (g.excluded_roadway_entries + g.crz_entries)
    return f.groupby("hour_of_day").median().reindex(H).interpolate().values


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


def compute(net, day="weekday", sigma=None, p_fdr=0.2, p_local=0.5):
    entries, exits = boundary_edges(net)
    prof = dot_hourly_profile(day)
    mta = mta_hourly(day)
    zones = load_zones()

    # boundary inflow per entry edge: tunnel observed (MTA), others DOT-anchored class rate x hourly profile
    tun_in = [e for e in entries if is_tunnel(e)]; tun_out = [e for e in exits if is_tunnel(e)]
    in_b = {e.getID(): (mta["carey_in"] / len(tun_in) if is_tunnel(e) else peak_rate(e) * prof) for e in entries}
    w_out = {x.getID(): (mta["carey_out"] / len(tun_out) if is_tunnel(x) else peak_rate(x) * prof) for x in exits}
    # DOT-calibrated highway entries (README, "Boundary inflow"):
    #   West St SB = (West St -> underpass -> FDR) + (West St -> tunnel to Brooklyn, MTA) + 0.5 x Battery Pl EB
    #   FDR SB     = FDR -> underpass -> West St
    st = {k: station_hourly(day, *v) for k, v in STATIONS.items()}
    # Where tunnel traffic goes after the tunnel (README, "Tunnel destination split"):
    #   highway-only share f(h) (MTA excluded roadway) -> mostly West St north, a fraction p_fdr to the FDR
    #   grid share 1-f(h) -> a fraction p_local enters the grid here (Edgar St -> Trinity Pl), rest via West St north
    f_hwy = tunnel_highway_share(day)
    T = mta["carey_in"]
    tunnel_split = dict(tunnel_to_fdr=T * f_hwy * p_fdr,
                        tunnel_to_grid=T * (1 - f_hwy) * p_local,
                        tunnel_to_west_st_nb=T * (f_hwy * (1 - p_fdr) + (1 - f_hwy) * (1 - p_local)),
                        tunnel_highway_share=f_hwy)
    calibrated = {WEST_ST_SB_ENTRY: st["viaduct_sb"] + mta["carey_out"] + BATTERY_PL_FROM_WEST_ST * st["battery_pl_eb"],
                  # underpass station has ~1 day of counts: keep its daily total, use the DOT hourly shape
                  FDR_SB_ENTRY: st["underpass_nb"].mean() * prof / prof.mean()}
    for b, v in calibrated.items():
        if b in in_b:
            in_b[b] = v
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
                              taxi_oi=oi, taxi_io=io, taxi_ii=ii, dot_profile=prof, parked_rise=A,
                              west_st_sb_in=in_b.get(WEST_ST_SB_ENTRY, 0), fdr_sb_in=in_b.get(FDR_SB_ENTRY, 0),
                              dot_viaduct_sb=st["viaduct_sb"], dot_underpass_nb=st["underpass_nb"],
                              dot_battery_pl_eb=st["battery_pl_eb"], **tunnel_split))
    summary = dict(day=day, p_fdr=p_fdr, p_local=p_local, sigma=sig, alpha=alpha, beta=beta, r2_net_fit=r2, taxi_days=ndays,
                   daily=dict(C_in=C_in.sum(), OO=OO.sum(), OI=OI.sum(), IO=IO.sum(), II=II.sum()),
                   n_entries=len(entries), n_exits=len(exits), tunnel_entries=[e.getID() for e in tun_in],
                   tunnel_exits=[e.getID() for e in tun_out])
    return dict(table=table, summary=summary, in_b=in_b, w_out=w_out, entries=entries, exits=exits, zones=zones)


def save(res, day):
    OUT.mkdir(parents=True, exist_ok=True)
    res["table"].round(2).to_csv(OUT / f"targets_{day}.csv", index=False)
    (OUT / f"targets_{day}.json").write_text(json.dumps(res["summary"], indent=2, default=float))
