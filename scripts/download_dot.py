"""Download NYC DOT data relevant to the Lower Manhattan network via the Socrata API.

- DOT Traffic Speeds (i4gi-tjb9): Jan-Jun 2026, the 10 sensor links that touch / feed the study area
  (Manhattan has no surface-street links in this feed; only highways, bridges and tunnels).
- Automated Traffic Volume Counts (7ym2-wayt): all Manhattan counts 2022-2026, plus a subset inside the map bbox.
Usage: python scripts/download_dot.py [out_dir]
"""
import io, sys, time, pathlib, requests, pandas as pd

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/dot"); OUT.mkdir(parents=True, exist_ok=True)
API = "https://data.cityofnewyork.us/resource/{}.csv"
SPEED_LINKS = {  # link_id: name (from the feed's link_name)
    "4456501": "BBT W Toll Plaza - Manhattan Portal", "4456502": "BBT E Manhattan Portal - Toll Plaza",
    "4456494": "West St S Spring St - BBT Manhattan Portal outbound", "4616325": "11th Ave S Gansevoort - West St @ Spring St",
    "4616341": "FDR S Catherine Slip - BKN Bridge Manhattan Side", "4616342": "BKN Bridge Manhattan Side - FDR N Catherine Slip",
    "4616328": "FDR N Catherine Slip - 25th St", "4616333": "FDR S 25th St - Catherine Slip",
    "4616339": "BQE N Atlantic Ave - BKN Bridge Manhattan Side", "4616340": "BQE N Atlantic Ave - MAN Bridge Manhattan Side",
}
BBOX = (-74.02099, 40.70036, -74.00236, 40.70986)  # minlon, minlat, maxlon, maxlat (data/map.osm <bounds>)

def get(url, params, tries=5):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=600)
            if r.status_code in (408, 429, 500, 502, 503, 504): raise requests.HTTPError(r.status_code)
            r.raise_for_status(); return r
        except (requests.HTTPError, requests.ConnectionError, requests.Timeout) as e:
            print(f"  retry {k+1}/{tries}: {e}", flush=True); time.sleep(10 * (k + 1))
    raise RuntimeError(f"failed after {tries} tries: {url} {params}")

def fetch(ds, params, page=100_000):
    frames, off = [], 0
    while True:
        r = get(API.format(ds), {**params, "$limit": page, "$offset": off, "$order": ":id"})
        df = pd.read_csv(io.StringIO(r.text), dtype=str)
        frames.append(df); off += len(df); print(f"  {ds}: {off} rows", flush=True)
        if len(df) < page: return pd.concat(frames, ignore_index=True)

ids = ",".join(f"'{i}'" for i in SPEED_LINKS)
print("Speeds...")
months = ["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01", "2026-05-01", "2026-06-01", "2026-07-01"]
sp = pd.concat([fetch("i4gi-tjb9", {"$where": f"link_id in({ids}) AND data_as_of >= '{a}' AND data_as_of < '{b}'",
                                     "$select": "link_id,data_as_of,speed,travel_time,status,borough,link_name"})
                for a, b in zip(months, months[1:])], ignore_index=True)
sp.to_parquet(OUT / "dot_speeds_2026H1_study_links.parquet", index=False)
geo = fetch("i4gi-tjb9", {"$where": f"link_id in({ids}) AND data_as_of >= '2026-06-30' AND data_as_of < '2026-07-01'",
                          "$select": "link_id,link_name,link_points,encoded_poly_line"})
geo.drop_duplicates("link_id").to_csv(OUT / "dot_speed_links_geometry.csv", index=False)

print("Volume counts...")
vc = fetch("7ym2-wayt", {"$where": "boro = 'Manhattan' AND yr >= '2022'"})
vc.to_parquet(OUT / "dot_volume_counts_manhattan_2022_2026.parquet", index=False)
try:  # wktgeom is NY State Plane (EPSG:2263) -> lon/lat for the bbox filter
    from pyproj import Transformer
    xy = vc["wktgeom"].str.extract(r"POINT \(([-\d.]+) ([-\d.]+)\)").astype(float)
    lon, lat = Transformer.from_crs(2263, 4326, always_xy=True).transform(xy[0].values, xy[1].values)
    vc["lon"], vc["lat"] = lon, lat
    inb = vc[(vc.lon.between(BBOX[0], BBOX[2])) & (vc.lat.between(BBOX[1], BBOX[3]))]
    inb.to_parquet(OUT / "dot_volume_counts_study_bbox.parquet", index=False)
    print(f"  {len(inb)} count rows inside bbox, {inb.segmentid.nunique()} segments, years {sorted(inb.yr.unique())}")
except ImportError:
    print("  pyproj not installed; skipped bbox subset")
print("DOT download complete")
