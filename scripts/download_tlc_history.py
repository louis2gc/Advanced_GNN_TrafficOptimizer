"""Download HVFHV trip records for past months and keep only trips touching the study zones.

Used as a *template* for trip timing / internal trips (never the ride-hailing evaluation year).
Each raw month (~500 MB) is streamed to a temp file, filtered, then deleted. Also writes a small
table of drop-offs / pickups per (zone, hour, weekday flag) for ALL zones, needed to compute the
study area's share of trip ends in the Congestion Relief Zone.
Usage: python scripts/download_tlc_history.py 2025 1 6 [out_dir]
"""
import os, sys, pathlib, tempfile, requests, pandas as pd

STUDY_ZONES = [12, 13, 87, 88, 209, 261]  # Battery Park, Battery Park City, FiDi N/S, Seaport, WTC
COLS = ["hvfhs_license_num", "request_datetime", "on_scene_datetime", "pickup_datetime", "dropoff_datetime",
        "PULocationID", "DOLocationID", "trip_miles", "trip_time"]
year, m0, m1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
out = pathlib.Path(sys.argv[4] if len(sys.argv) > 4 else "data/raw/tlc_history"); out.mkdir(parents=True, exist_ok=True)
for m in range(m0, m1 + 1):
    dst = out / f"fhvhv_{year}-{m:02d}_study_zones.parquet"
    if dst.exists():
        print("exists", dst); continue
    url = f"https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_{year}-{m:02d}.parquet"
    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
        with requests.get(url, stream=True, timeout=600) as r:
            r.raise_for_status()
            for chunk in r.iter_content(1 << 22): tmp.write(chunk)
    df = pd.read_parquet(tmp.name, columns=COLS)
    os.unlink(tmp.name)
    wk = df.pickup_datetime.dt.day_of_week < 5
    agg = pd.concat([
        df.assign(zone=df.DOLocationID, hour=df.dropoff_datetime.dt.hour, weekday=wk, kind="dropoff"),
        df.assign(zone=df.PULocationID, hour=df.pickup_datetime.dt.hour, weekday=wk, kind="pickup")])
    agg = agg.groupby(["kind", "zone", "hour", "weekday"]).size().rename("trips").reset_index()
    agg["n_days"] = agg.weekday.map({True: df[wk].pickup_datetime.dt.date.nunique(),
                                     False: df[~wk].pickup_datetime.dt.date.nunique()})
    agg.to_parquet(out / f"zone_hour_counts_{year}-{m:02d}.parquet", index=False)
    df = df[df.PULocationID.isin(STUDY_ZONES) | df.DOLocationID.isin(STUDY_ZONES)]
    df.to_parquet(dst, index=False)
    print(f"{year}-{m:02d}: kept {len(df)} trips -> {dst}", flush=True)
