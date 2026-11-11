"""Download MTA data (data.ny.gov, Socrata) aggregated to hourly, Jan-Jun 2026.

* CRZ entries (t6yz-b64h): vehicles entering Manhattan south of 60 St, by date/hour/detection group,
  split into crz_entries (entered the tolled street grid) and excluded_roadway_entries (stayed on FDR /
  West Side Hwy / Hugh L. Carey tunnel-West St connection only).
* MTA bridge & tunnel crossings (ebfx-2m7v): Hugh L. Carey + Queens Midtown tunnels, both directions.
Usage: python scripts/download_mta.py [out_dir]
"""
import io, sys, time, pathlib, requests, pandas as pd

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/mta"); OUT.mkdir(parents=True, exist_ok=True)
API = "https://data.ny.gov/resource/{}.csv"
MONTHS = ["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01", "2026-05-01", "2026-06-01", "2026-07-01"]

def get(ds, params, tries=5):
    for k in range(tries):
        try:
            r = requests.get(API.format(ds), params={**params, "$limit": 500000}, timeout=900)
            if r.status_code in (408, 429, 500, 502, 503, 504): raise requests.HTTPError(r.status_code)
            r.raise_for_status(); return pd.read_csv(io.StringIO(r.text))
        except (requests.HTTPError, requests.ConnectionError, requests.Timeout) as e:
            print(f"  retry {k+1}: {e}", flush=True); time.sleep(15 * (k + 1))
    raise RuntimeError(ds)

crz, tun = [], []
for a, b in zip(MONTHS, MONTHS[1:]):
    crz.append(get("t6yz-b64h", {"$select": "toll_date,hour_of_day,detection_group,sum(crz_entries) as crz_entries,"
                                            "sum(excluded_roadway_entries) as excluded_roadway_entries",
                                 "$where": f"toll_date >= '{a}' AND toll_date < '{b}'",
                                 "$group": "toll_date,hour_of_day,detection_group"}))
    tun.append(get("ebfx-2m7v", {"$select": "date,hour,facility,direction,sum(traffic_count) as vehicles",
                                 "$where": f"date >= '{a}' AND date < '{b}' AND facility in('Hugh L. Carey Tunnel','Queens Midtown Tunnel')",
                                 "$group": "date,hour,facility,direction"}))
    print("done", a, flush=True)
pd.concat(crz).to_parquet(OUT / "crz_entries_hourly_2026H1.parquet", index=False)
pd.concat(tun).to_parquet(OUT / "tunnel_crossings_hourly_2026H1.parquet", index=False)
print("MTA download complete")
