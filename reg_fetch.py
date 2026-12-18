"""Regional models (Model Forecast > Regional Models): download one forecast step at a time.

  icon-eu  DWD ICON-EU, ~6.5 km, Europe/N. Africa/Middle East (23.5°W-62.5°E, 29.5-70.5°N), 00/12Z, 0-120 h every 3 h
           opendata.dwd.de v1 feed (native ICON grid, CC BY 4.0)
  hrrr     NOAA HRRR, 3 km, contiguous US, 00/12Z, 0-48 h hourly (AWS Open Data, public domain; .idx byte ranges)
  hrdps    ECCC HRDPS, 2.5 km, Canada and the northern US, 00/12Z, 0-48 h every 3 h (MSC Datamart, Open Government Licence - Canada)

step_fields(model, run, step, prev) -> dict of 1-D float32 arrays on the model's own grid, in chart units:
  msl hPa, tp_int mm (precipitation in the interval before this step), tp mm (since start), t2m °C, u10/v10 kt (earth-relative),
  gust kt, cape J/kg, and where available refc dBZ (HRRR), simir °C (simulated 10.8 µm brightness temperature).
source_points(model, run) -> (lat, lon) 1-D arrays in the same order as the field values.
"""
import os, io, re, bz2, time, datetime as dt, urllib.request
import numpy as np
from concurrent.futures import ThreadPoolExecutor

KT = 1.94384
MODELS = {
    "icon-eu": dict(label="DWD ICON-EU 6.5 km", credit="Data: DWD (CC BY 4.0)", steps=list(range(0, 121, 3)), spacing_km=7.0),
    "hrrr": dict(label="NOAA HRRR 3 km", credit="Data: NOAA/NCEP (public domain)", steps=list(range(0, 49)), spacing_km=3.0),
    "hrdps": dict(label="ECCC HRDPS 2.5 km", credit="Data: Environment and Climate Change Canada (OGL-Canada)", steps=list(range(0, 49, 3)), spacing_km=2.5),
}


def get(u, rng=None, tries=4):
    for t in range(tries):
        try:
            h = {"User-Agent": "gwcharts"}
            if rng: h["Range"] = f"bytes={rng[0]}-{rng[1]}"
            with urllib.request.urlopen(urllib.request.Request(u, headers=h), timeout=120) as r:
                return r.read()
        except Exception:
            if t == tries - 1: raise
            time.sleep(3 * (t + 1))


def exists(u):
    try:
        urllib.request.urlopen(urllib.request.Request(u, method="HEAD", headers={"User-Agent": "gwcharts"}), timeout=30); return True
    except Exception:
        return False


def decode(blob, latlon=False):
    import eccodes
    g = eccodes.codes_new_from_message(blob)
    try:
        v = eccodes.codes_get_values(g).astype(np.float32)
        miss = eccodes.codes_get(g, "missingValue") if eccodes.codes_is_defined(g, "missingValue") else None
        if miss is not None and eccodes.codes_get(g, "bitmapPresent"): v[v == miss] = np.nan
        if latlon:
            return v, eccodes.codes_get_array(g, "latitudes").astype(np.float32), eccodes.codes_get_array(g, "longitudes").astype(np.float32)
        return v
    finally:
        eccodes.codes_release(g)


# ------------------------------------------------------------------ ICON-EU (DWD v1 feed, native grid)
DWD = "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p"


def icon_url(run, var, step):
    return f"{DWD}/{var}/r/{run:%Y-%m-%dT%H}%3A00/s/PT{step:03d}H00M.grib2"


def icon_get(run, var, step):
    b = get(icon_url(run, var, step))
    return bz2.decompress(b) if b[:3] == b"BZh" else b


def icon_fields(run, step, prev):
    names = {"PMSL": "msl", "TOT_PREC": "tp", "T_2M": "t2m", "U_10M": "u10", "V_10M": "v10", "VMAX_10M": "gust",
             "CAPE_ML": "cape", "SYNMSG_BT_CL_IR10.8": "simir"}
    if step == 0: names.pop("TOT_PREC"); names.pop("VMAX_10M")
    with ThreadPoolExecutor(8) as ex:
        raw = dict(zip(names.values(), ex.map(lambda v: decode(icon_get(run, v, step)), names)))
    f = dict(msl=raw["msl"] / 100, t2m=raw["t2m"] - 273.15, u10=raw["u10"] * KT, v10=raw["v10"] * KT,
             cape=raw["cape"], simir=raw["simir"] - 273.15)
    n = f["msl"].size
    f["tp"] = raw.get("tp", np.zeros(n, np.float32))
    f["gust"] = raw["gust"] * KT if "gust" in raw else np.hypot(f["u10"], f["v10"])
    f["tp_int"] = np.maximum(f["tp"] - (prev["tp"] if prev else 0), 0)
    return f


def icon_points(run):
    lat = decode(icon_get(run, "CLAT", 0)); lon = decode(icon_get(run, "CLON", 0))
    if np.nanmax(np.abs(lat)) < 3.2: lat, lon = np.degrees(lat), np.degrees(lon)
    return lat, lon


# ------------------------------------------------------------------ HRRR (AWS, byte ranges)
HRRR = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{d:%Y%m%d}/conus/hrrr.t{d:%H}z.wrfsfcf{s:02d}.grib2"


def hrrr_fields(run, step, prev):
    u = HRRR.format(d=run, s=step)
    idx = get(u + ".idx").decode().splitlines()
    want = {"msl": r":MSLMA:mean sea level:", "t2m": r":TMP:2 m above ground:", "u10": r":UGRD:10 m above ground:",
            "v10": r":VGRD:10 m above ground:", "gust": r":GUST:surface:", "cape": r":CAPE:surface:",
            "refc": r":REFC:entire atmosphere:", "simir": r":SBT114:top of atmosphere:"}
    if step:
        want["tp"] = rf":APCP:surface:0-({step} hour|{step // 24} day) acc" if step % 24 == 0 else rf":APCP:surface:0-{step} hour acc"
        want["tp_int"] = rf":APCP:surface:{step - 1}-{step} hour acc"
    rng = {}
    for i, line in enumerate(idx):
        for k, pat in want.items():
            if k not in rng and re.search(pat, line):
                end = int(idx[i + 1].split(":")[1]) - 1 if i + 1 < len(idx) else ""
                rng[k] = (int(line.split(":")[1]), end)
    missing = set(want) - set(rng)
    if missing: raise RuntimeError(f"HRRR f{step:02d}: missing {sorted(missing)}")
    with ThreadPoolExecutor(8) as ex:
        raw = dict(zip(rng, ex.map(lambda k: decode(get(u, rng[k])), rng)))
    lat, lon = hrrr_points(run)
    a = np.radians(np.sin(np.radians(38.5)) * (((lon + 180) % 360 - 180) + 97.5))   # grid-relative -> earth-relative
    uu, vv = raw["u10"], raw["v10"]
    f = dict(msl=raw["msl"] / 100, t2m=raw["t2m"] - 273.15, u10=(np.cos(a) * uu + np.sin(a) * vv) * KT,
             v10=(-np.sin(a) * uu + np.cos(a) * vv) * KT, gust=raw["gust"] * KT, cape=raw["cape"], refc=raw["refc"],
             simir=raw["simir"] - 273.15)
    z = np.zeros_like(f["msl"])
    f["tp"] = raw.get("tp", z); f["tp_int"] = raw.get("tp_int", z)
    return f


_PTS = {}


def hrrr_points(run):
    if "hrrr" not in _PTS:
        u = HRRR.format(d=run, s=0); idx = get(u + ".idx").decode().splitlines()
        i = next(i for i, l in enumerate(idx) if ":MSLMA:mean sea level:" in l)
        _, lat, lon = decode(get(u, (int(idx[i].split(":")[1]), int(idx[i + 1].split(":")[1]) - 1)), latlon=True)
        _PTS["hrrr"] = (lat, lon)
    return _PTS["hrrr"]


# ------------------------------------------------------------------ HRDPS (MSC Datamart)
HRDPS = "https://dd.weather.gc.ca/{d:%Y%m%d}/WXO-DD/model_hrdps/continental/2.5km/{d:%H}/{s:03d}/{d:%Y%m%dT%H}Z_MSC_HRDPS_{v}_RLatLon0.0225_PT{s:03d}H.grib2"


def hrdps_fields(run, step, prev):
    names = {"PRMSL_MSL": "msl", "TMP_AGL-2m": "t2m", "WIND_AGL-10m": "spd", "WDIR_AGL-10m": "dir", "CAPE_Sfc": "cape",
             "GUST-Max_AGL-10m": "gust", "APCP_Sfc": "tp", "APCP-Accum3h_Sfc": "tp_int"}
    if step == 0:
        for k in ("GUST-Max_AGL-10m", "APCP_Sfc", "APCP-Accum3h_Sfc"): names.pop(k)
    with ThreadPoolExecutor(8) as ex:
        raw = dict(zip(names.values(), ex.map(lambda v: decode(get(HRDPS.format(d=run, s=step, v=v))), names)))
    t2m = raw["t2m"] - 273.15 if np.nanmean(raw["t2m"]) > 150 else raw["t2m"]
    d = np.radians(raw["dir"]); s = raw["spd"] * KT
    f = dict(msl=raw["msl"] / 100, t2m=t2m, u10=-s * np.sin(d), v10=-s * np.cos(d), cape=raw["cape"])
    z = np.zeros_like(f["msl"])
    f["gust"] = raw["gust"] * KT if "gust" in raw else s
    f["tp"] = raw.get("tp", z); f["tp_int"] = raw.get("tp_int", z)
    return f


def hrdps_points(run):
    if "hrdps" not in _PTS:
        _, lat, lon = decode(get(HRDPS.format(d=run, s=0, v="PRMSL_MSL")), latlon=True)
        _PTS["hrdps"] = (lat, lon)
    return _PTS["hrdps"]


# ------------------------------------------------------------------ common
def step_fields(model, run, step, prev=None):
    return {"icon-eu": icon_fields, "hrrr": hrrr_fields, "hrdps": hrdps_fields}[model](run, step, prev)


def source_points(model, run):
    lat, lon = {"icon-eu": icon_points, "hrrr": hrrr_points, "hrdps": hrdps_points}[model](run)
    return lat, ((lon + 180) % 360) - 180


def last_url(model, run):
    s = MODELS[model]["steps"][-1]
    if model == "icon-eu": return icon_url(run, "PMSL", s)
    if model == "hrrr": return HRRR.format(d=run, s=s) + ".idx"
    return HRDPS.format(d=run, s=s, v="PRMSL_MSL")


def latest_run(model, now=None):
    """Newest 00/12Z run whose last step is on the server."""
    now = now or dt.datetime.utcnow()
    run = now.replace(minute=0, second=0, microsecond=0, hour=now.hour // 12 * 12)
    for _ in range(4):
        if exists(last_url(model, run)): return run
        run -= dt.timedelta(hours=12)
    raise SystemExit(f"no complete {model} run found")
