"""Download one run of Environment Canada's GDPS (CMC) or DWD's ICON and put every field we chart
on the common 0.25° grid (lat 90 -> -90, lon -180 -> 179.75), saved as one .npy file per field.

Usage: python fetch_more.py cmc|icon [YYYYMMDDHH]    (default: newest complete 00Z/12Z run)
Writes data/<model>/<run>/<field>.npy (steps x 721 x 1440, float32) + meta.json

Sources: MSC Datamart (Open Government Licence - Canada) and DWD Open Data (attribution).
"""
import os, sys, json, time, datetime as dt, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
import numpy as np

LAT = np.linspace(90, -90, 721)
LON = np.arange(-180, 180, 0.25)
STEPS = {"cmc": list(range(0, 241, 6)), "icon": list(range(0, 181, 6))}

CMC = "https://dd.weather.gc.ca/{d}/WXO-DD/model_gdps/15km/{h}/{s:03d}/{d}T{h}Z_MSC_GDPS_{v}_LatLon0.15_PT{s:03d}H.grib2"
CMC_VARS = {   # our name: (MSC name, scale, offset)
    "msl": ("Pressure_MSL", 0.01, 0), "tp": ("Precip-Accum_Sfc", 1, 0),
    "u10": ("WindU_AGL-10m", 1.94384, 0), "v10": ("WindV_AGL-10m", 1.94384, 0), "mucape": ("CAPE_Sfc", 1, 0),
    "gh850": ("GeopotentialHeight_IsbL-0850", None, 0), "gh500": ("GeopotentialHeight_IsbL-0500", None, 0),
    "gh200": ("GeopotentialHeight_IsbL-0200", None, 0), "t850": ("AirTemp_IsbL-0850", 1, -273.15),
    "u850": ("WindU_IsbL-0850", 1.94384, 0), "v850": ("WindV_IsbL-0850", 1.94384, 0),
    "u500": ("WindU_IsbL-0500", 1.94384, 0), "v500": ("WindV_IsbL-0500", 1.94384, 0),
    "u200": ("WindU_IsbL-0200", 1.94384, 0), "v200": ("WindV_IsbL-0200", 1.94384, 0),
    "vo500": ("RelativeVorticity_IsbL-0500", 1e5, 0),
}
ICON = "https://opendata.dwd.de/weather/nwp/v1/m/icon/p"
ICON_VARS = {  # our name: (variable, level or None, scale, offset)
    "msl": ("pmsl", None, 0.01, 0), "tp": ("tot_prec", None, 1, 0), "u10": ("u_10m", None, 1.94384, 0),
    "v10": ("v_10m", None, 1.94384, 0), "mucape": ("cape_ml", None, 1, 0), "tcwv": ("tqv", None, 1, 0),
    "gh850": ("fi", 850, 1 / 9.80665, 0), "gh500": ("fi", 500, 1 / 9.80665, 0), "gh200": ("fi", 200, 1 / 9.80665, 0),
    "t850": ("t", 850, 1, -273.15), "u850": ("u", 850, 1.94384, 0), "v850": ("v", 850, 1.94384, 0),
    "u500": ("u", 500, 1.94384, 0), "v500": ("v", 500, 1.94384, 0), "u200": ("u", 200, 1.94384, 0), "v200": ("v", 200, 1.94384, 0),
}


def get(u, tries=4):
    for t in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "gwcharts"}), timeout=120) as r:
                return r.read()
        except Exception:
            if t == tries - 1: raise


def decode(blob):
    """First GRIB message in a byte string -> (values 1-D, keys dict)."""
    import eccodes
    g = eccodes.codes_new_from_message(blob)
    try:
        vals = eccodes.codes_get_values(g)
        keys = {k: eccodes.codes_get(g, k) for k in ("Ni", "Nj", "latitudeOfFirstGridPointInDegrees", "longitudeOfFirstGridPointInDegrees",
                                                      "iDirectionIncrementInDegrees", "jDirectionIncrementInDegrees", "units",
                                                      "level", "uuidOfHGrid", "dataDate", "dataTime", "endStep")
                if eccodes.codes_is_defined(g, k)}
    finally:
        eccodes.codes_release(g)
    return vals, keys


# ------------------------------------------------------------------ regridding to 0.25°
def regular_to_quarter(vals, k):
    """Bilinear interpolation from a regular lat-lon grid (e.g. CMC 0.15°) to our 0.25° grid."""
    from scipy.ndimage import map_coordinates
    ni, nj = int(k["Ni"]), int(k["Nj"])
    a = vals.reshape(nj, ni)
    lat0, lon0 = k["latitudeOfFirstGridPointInDegrees"], k["longitudeOfFirstGridPointInDegrees"]
    di, dj = k["iDirectionIncrementInDegrees"], k["jDirectionIncrementInDegrees"]
    if lat0 < 0: dj = abs(dj)                                         # rows run south -> north
    else: dj = -abs(dj)
    LA, LO = np.meshgrid(LAT, LON, indexing="ij")
    jj = (LA - lat0) / dj
    ii = ((LO - lon0) % 360) / di
    a = np.concatenate([a, a[:, :1]], axis=1)                         # wrap round in longitude
    return map_coordinates(a, [jj, ii], order=1, mode="nearest").astype(np.float32)


_ICON_IDX = {}


def icon_index(run):
    """Nearest ICON cell for every 0.25° grid point, from the run's cell-centre coordinates."""
    if run in _ICON_IDX: return _ICON_IDX[run]
    from scipy.spatial import cKDTree
    clat, klat = decode(get(icon_url(run, "CLAT", 0)))
    clon, klon = decode(get(icon_url(run, "CLON", 0)))
    if clat.shape != clon.shape or not clat.size or not (np.isfinite(clat).all() and np.isfinite(clon).all()):
        raise ValueError("Invalid ICON native-grid coordinates")
    uuid = klat.get("uuidOfHGrid")
    if not uuid or uuid != klon.get("uuidOfHGrid"):
        raise ValueError("Mismatched ICON coordinate grids")
    if klat.get("units") != "Degree N" or klon.get("units") != "Degree E":
        raise ValueError("Unexpected ICON coordinate units")
    if np.abs(clat).max() > 90 or np.abs(clon).max() > 360:
        raise ValueError("Invalid ICON coordinate bounds")
    def xyz(la, lo):
        la, lo = np.radians(la), np.radians(lo)
        return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    tree = cKDTree(xyz(clat, clon))
    LA, LO = np.meshgrid(LAT, LON, indexing="ij")
    _, idx = tree.query(xyz(LA.ravel(), LO.ravel()), workers=-1)
    _ICON_IDX.clear()
    _ICON_IDX[run] = (idx.reshape(LA.shape).astype(np.int32), uuid, clat.size)
    return _ICON_IDX[run]


# ------------------------------------------------------------------ runs
def latest_run(model):
    now = dt.datetime.utcnow().replace(minute=0, second=0, microsecond=0)
    run = now.replace(hour=now.hour // 12 * 12)
    last = STEPS[model][-1]
    for _ in range(6):
        try:
            if model == "icon":
                missing = missing_icon_files(run)
                if missing:
                    raise ValueError(f"{len(missing)} missing ICON inputs; first is {missing[0]}")
                return run
            u = file_url(model, run, "msl", last)
            for t in range(3):   # Canada's server sometimes doesn't answer once; a short retry saves the whole job
                try:
                    urllib.request.urlopen(urllib.request.Request(u, method="HEAD", headers={"User-Agent": "gwcharts"}), timeout=30)
                    break
                except urllib.error.HTTPError as e:
                    if e.code == 404 or t == 2: raise
                except Exception:
                    if t == 2: raise
                time.sleep(20 * (t + 1))
            return run
        except Exception as exc:
            print(f"{model.upper()} {run:%Y%m%d%H}: {exc}", file=sys.stderr, flush=True)
            run -= dt.timedelta(hours=12)
    raise SystemExit(f"no complete {model.upper()} run found")


def file_url(model, run, name, step):
    d, h = run.strftime("%Y%m%d"), run.strftime("%H")
    if model == "cmc":
        return CMC.format(d=d, h=h, s=step, v=CMC_VARS[name][0])
    var, lev = ICON_VARS[name][:2]
    return icon_url(run, var, step, lev)


def icon_url(run, var, step, pressure_hpa=None):
    # GRIB2 fixed-surface type 100 uses pressure in Pa in the DWD feed.
    surface = "" if pressure_hpa is None else f"/lvt1/100/lv1/{pressure_hpa * 100}"
    cycle = run.strftime("%Y-%m-%dT%H") + "%3A00"
    return f"{ICON}/{var.upper()}{surface}/r/{cycle}/s/PT{step:03d}H00M.grib2"



class _DirectoryLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.names = set()

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.names.add(dict(attrs).get("href"))


def missing_icon_files(run):
    required = {file_url("icon", run, name, step)
                for name in ICON_VARS for step in STEPS["icon"] if name != "tp" or step}
    required.update(icon_url(run, coord, 0) for coord in ("CLAT", "CLON"))
    dirs = sorted({url.rsplit("/", 1)[0] + "/" for url in required})

    def listing(url):
        parser = _DirectoryLinks()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "gwcharts"}), timeout=12) as resp:
                parser.feed(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
        return {url + name for name in parser.names if name and name.endswith(".grib2")}

    with ThreadPoolExecutor(8) as pool:
        available = set().union(*pool.map(listing, dirs))
    return sorted(required - available)


def fetch(model, run=None, root=None):
    run = dt.datetime.strptime(run, "%Y%m%d%H") if run else latest_run(model)
    out = os.path.join(root or f"data/{model}", run.strftime("%Y%m%d%H")); os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "meta.json")): return out, run
    steps, names = STEPS[model], list(CMC_VARS if model == "cmc" else ICON_VARS)
    if model == "icon":
        idx, uuid, native_size = icon_index(run)
    arrays = {n: np.lib.format.open_memmap(os.path.join(out, f"{n}.npy.part"), mode="w+", dtype=np.float32, shape=(len(steps), 721, 1440)) for n in names}

    def one(job):
        k, step, name = job
        if name == "tp" and step == 0:
            arrays[name][k] = 0; return
        blob = get(file_url(model, run, name, step))
        vals, keys = decode(blob)
        if model == "cmc":
            scale, off = CMC_VARS[name][1:]
            if scale is None:                                         # height comes in dam or m depending on product
                scale = 10.0 if str(keys.get("units", "")).lower() in ("dam", "dm") else 1.0
            grid = regular_to_quarter(vals, keys)
        else:
            _, lev, scale, off = ICON_VARS[name]
            if vals.size != native_size or keys.get("uuidOfHGrid") != uuid:
                raise ValueError(f"Unexpected ICON grid for {name} +{step}h")
            if (keys.get("dataDate") != int(run.strftime("%Y%m%d"))
                or keys.get("dataTime") != run.hour * 100
                or str(keys.get("endStep")) not in {str(step), f"{step * 60}m"}
                or (lev is not None and keys.get("level") != lev)):
                raise ValueError(f"Unexpected ICON cycle, step or level for {name} +{step}h")
            grid = vals[idx].astype(np.float32)
        arrays[name][k] = grid * scale + off
    jobs = [(k, s, n) for k, s in enumerate(steps) for n in names]
    with ThreadPoolExecutor(12) as ex:
        for n, _ in enumerate(ex.map(one, jobs), 1):
            if n % 100 == 0: print(f"  {model}: {n}/{len(jobs)} files", flush=True)
    for n, a in arrays.items():
        a.flush(); del a
        os.replace(os.path.join(out, f"{n}.npy.part"), os.path.join(out, f"{n}.npy"))
    json.dump(dict(model=model, run=run.strftime("%Y%m%d%H"), steps=steps), open(os.path.join(out, "meta.json"), "w"))
    return out, run


if __name__ == "__main__":
    a = sys.argv[1:]
    print(*fetch(a[0], a[1] if len(a) > 1 else None))
