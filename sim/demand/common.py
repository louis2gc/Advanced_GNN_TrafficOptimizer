"""Shared constants and helpers for the background-demand builder (see README.md, "Background traffic")."""
import glob, pathlib, zipfile
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
NET = ROOT / "data/sumo/lower_manhattan.net.xml"
OUT = ROOT / "data/sumo/demand"
RAW = ROOT / "data/raw"

BBOX = (-74.0209900, 40.7003600, -74.0023600, 40.7098600)  # minlon, minlat, maxlon, maxlat (data/map.osm)
BOUNDARY_M = 40           # an edge starting/ending within this distance of the bbox side is a boundary edge
STUDY_ZONES = [12, 13, 87, 88, 209, 261]  # TLC zones overlapping the map
CRZ_MAX_LAT = 40.768      # taxi zones whose centroid is south of ~60th St count as Congestion Relief Zone

# Peak-hour vehicles / hour / lane entering the map, by OSM road class. ASSUMPTION, rounded from DOT counts
# on/near the map (README, "Boundary inflow"). Not used for the tunnel, which has observed MTA counts.
RATE_PER_LANE = {"motorway": 600, "trunk": 500, "motorway_link": 400, "trunk_link": 400,
                 "primary": 350, "secondary": 350, "primary_link": 250, "tertiary": 250,
                 "unclassified": 180, "residential": 150, "living_street": 50}
HIGHWAY = {"motorway", "trunk", "motorway_link", "trunk_link"}
PARKABLE = {"primary", "secondary", "tertiary", "residential", "unclassified", "living_street"}
TUNNEL_NAME = "Brooklyn–Battery Tunnel"  # OSM name of the Hugh L. Carey Tunnel


def road_class(edge):
    return edge.getType().replace("highway.", "")


def peak_rate(edge):
    return RATE_PER_LANE.get(road_class(edge), 150) * edge.getLaneNumber()


def is_tunnel(edge):
    return edge.getName() == TUNNEL_NAME


def boundary_edges(net):
    """Entry edges start near the bbox side and point inward; exit edges the reverse."""
    def dist(node):
        lon, lat = net.convertXY2LonLat(*node.getCoord())
        return min((lon - BBOX[0]) * 84300, (BBOX[2] - lon) * 84300, (lat - BBOX[1]) * 111000, (BBOX[3] - lat) * 111000)
    car = [e for e in net.getEdges() if e.allows("passenger") and not e.isSpecial()]
    ent = [e for e in car if dist(e.getFromNode()) < BOUNDARY_M and dist(e.getToNode()) > dist(e.getFromNode()) + 5]
    ext = [e for e in car if dist(e.getToNode()) < BOUNDARY_M and dist(e.getFromNode()) > dist(e.getToNode()) + 5]
    return ent, ext


def day_mask(dates, day):
    dow = pd.to_datetime(dates).dt.day_of_week
    return (dow >= 5) if day == "weekend" else (dow < 5)


def dot_hourly_profile(day):
    """Mean DOT 15-min volume by hour over all Manhattan count stations 2022-2026, normalised to max = 1."""
    vc = pd.read_parquet(RAW / "dot/dot_volume_counts_manhattan_2022_2026.parquet", columns=["yr", "m", "d", "hh", "vol"])
    vc = vc.astype({"yr": int, "m": int, "d": int, "hh": int, "vol": float})
    vc = vc[day_mask(pd.to_datetime(dict(year=vc.yr, month=vc.m, day=vc.d)), day).values]
    prof = vc.groupby("hh").vol.mean().reindex(range(24)).fillna(0.0)
    return (prof / prof.max()).values


def load_zones():
    """TLC taxi-zone polygons in lon/lat: {LocationID: (shapely geometry, borough)}."""
    import shapefile
    from shapely.geometry import shape
    from shapely import transform as shp_transform
    from pyproj import Transformer
    zdir = OUT / "taxi_zones"
    if not list(zdir.glob("**/*.shp")):
        zipfile.ZipFile(RAW / "tlc/taxi_zones.zip").extractall(zdir)
    shp = sorted(zdir.glob("**/*.shp"))[0]
    tr = Transformer.from_crs(2263, 4326, always_xy=True)
    zones = {}
    r = shapefile.Reader(str(shp))
    for s, rec in zip(r.shapes(), r.records()):
        d = rec.as_dict()
        g = shp_transform(shape(s.__geo_interface__), lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))
        zones[int(d["LocationID"])] = (g, d["borough"])
    return zones


def zone_inside_share(zones):
    """q_z = share of each study zone's area that lies inside the map bbox."""
    from shapely.geometry import box
    b = box(*BBOX)
    return {z: zones[z][0].intersection(b).area / zones[z][0].area for z in STUDY_ZONES}


def crz_zone_ids(zones):
    return {z for z, (g, boro) in zones.items() if boro == "Manhattan" and g.centroid.y < CRZ_MAX_LAT}


def history_files(pattern):
    return sorted(glob.glob(str(RAW / "tlc_history" / pattern)))
