"""
forecast_publish.py — data for the Local Forecast tab (globalweathercharts.com/forecast).

For one model run it stores, for every land or coastal point of the global 0.25° grid, a fixed-size
record of numbers in one binary file, so the Worker can read just the bytes it needs for a place
(HTTP range read from R2) and work out the forecast there.

Models (00 and 12 UTC runs, 0–240 h every 6 h):
    ifs   ECMWF IFS 0.25° open data (CC BY 4.0)          single run
    aifs  ECMWF AIFS Single 0.25° open data (CC BY 4.0)  single run (AI model)
    gfs   NOAA GFS 0.25° (public domain, AWS Open Data)  single run
    ens   ECMWF ENS 0.25° open data (CC BY 4.0), 50 members -> statistics only, 0–360 h (15 days)
    gefs  NOAA GEFS 0.5° (public domain), 00 UTC run only (the 12 UTC run stops at 16 days), up to 31 members,
          -> outlook for days 16–22 and 23–30 against the model's own climate (gefs_climate.py)
ENS also uses each member's own 3-hourly (to 144 h) / 6-hourly maximum and minimum 2 m temperature and 10 m gust,
and the ERA5 normals of era5_normals.py (forecast/era5/normals_day.bin) for the departures from normal.

Single-run record: for each of the 41 steps, 11 numbers (int16):
    t2 td2 (°C x10) · u10 v10 gust (m/s x10) · tcc lcc (%) · msl ((hPa-1000) x10)
    tp6 (rain in the 6 h ending at the step, mm x10) · tx6 tn6 (max / min 2 m temperature in those 6 h, °C x10)
ENS record: for each step 5 numbers — t2 mean, 10th and 90th percentile (°C x10), mean 6-h rain (mm x10),
    chance of >= 0.2 mm in the 6 h (%); then for each of 12 local days 12 numbers — slots in the day,
    chance of >= 1 mm in the day (%), 25th/50th/75th percentile of the day's rain among the members
    with >= 1 mm (mm x10), mean day rain (mm x10), 10th/50th/90th percentile of the members' day maximum and
    day minimum temperature (from the 6-hourly 2 m temperature, °C x10).
    A "local day" runs from local midnight rounded to the nearest 6-hourly slot, using
    offset = 6 h x round(longitude / 90°) — the Worker uses exactly the same rule.
GEFS record: for each of the two periods 8 numbers — mean temperature anomaly (°C x10), chance of the upper
    and of the lower tercile (%), members' mean rain total (mm x10), normal rain total (mm x10), chance of the wet
    and of the dry tercile (%), 1 if the period is normally dry (upper tercile limit < 1 mm).
Missing values are -32768.

Points kept: land plus 0.5° of sea around every coast (from the ECMWF land-sea mask), so islands and
coastal places work. The list of kept points (forecast/mask.bin) is made once and reused by every model.

R2 (bucket gwcharts):
    forecast/mask.bin, forecast/mask.json       kept points: 722 row offsets (uint32) + 721 x 180-byte bitmaps
    forecast/<model>/<run>/data.bin             one record per kept point, in mask order
    forecast/<model>/<run>/meta.json            layout, scales, steps (written after data.bin)
    forecast/<model>/latest.json                {"run": ..., "made": ...}   (written last)
Keeps the newest 2 runs per model.

    python forecast_publish.py ifs                 # newest complete 00/12 UTC run; skips if already published
    python forecast_publish.py ens 2026120400      # a given run
    python forecast_publish.py gfs --local out/    # test: write to a folder, no upload
Needs R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY for uploads (same secrets as the chart jobs).
"""
import argparse, datetime as dt, json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import eccodes

BUCKET = os.environ.get("R2_BUCKET", "gwcharts")
ROOT = "forecast/"
NLAT, NLON = 721, 1440
STEPS = list(range(0, 241, 6))
VARS = ["t2", "td2", "u10", "v10", "gust", "tcc", "lcc", "msl", "tp6", "tx6", "tn6"]
SCALE = {"t2": 10, "td2": 10, "u10": 10, "v10": 10, "gust": 10, "tcc": 1, "lcc": 1, "msl": 10, "tp6": 10, "tx6": 10, "tn6": 10}
OFFSET = {"msl": 1000.0}
ENS_SLOT = ["t2mean", "t2p10", "t2p90", "tp6mean", "pop02"]
ENS_DAY = ["nslot", "pop1", "wet25", "wet50", "wet75", "rmean", "txp10", "txp50", "txp90", "tnp10", "tnp50", "tnp90",
           "txmax", "tnmin", "rmax", "rp90", "r50", "r100", "r150", "r250",
           "gmax", "gp90", "g50", "g75", "g100",
           "txd3", "txd6", "txd9", "tnd3", "tnd6", "tnd9", "tx40", "tx43", "tx45", "tx47", "tn6", "tn4", "tn2", "tn0"]
ENS_DAY_SCALE = [1, 1, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
                 10, 10, 10, 10, 1, 1, 1, 1,
                 10, 10, 1, 1, 1,
                 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
RAIN_CATS = [50, 100, 150, 250]            # mm in the local day
GUST_CATS = [50, 75, 100]                  # km/h
TX_ABS = [40, 43, 45, 47]                  # °C, summer maximum
TN_ABS = [6, 4, 2, 0]                      # °C, winter minimum
DEP = [3, 6, 9]                            # °C from the ERA5 normal
NDAYS = 17
ENS_STEPS = list(range(0, 361, 6))
GEFS_VARS = ["tanom", "pabove", "pbelow", "rmean", "rclim", "pwet", "pdry", "dryclim"]
GEFS_SCALE = [10, 1, 1, 10, 10, 1, 1, 1]
GEFS_PDS = "https://noaa-gefs-pds.s3.amazonaws.com"
MISSING = -32768
EC_SOURCES = ["https://data.ecmwf.int/forecasts", "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"]
GFS_BUCKET = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
ENS_MEMBERS = 50
KEEP_RUNS = 2


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def get(u, rng=None, tries=5):
    for t in range(tries):
        try:
            h = {"User-Agent": "gwcharts"}
            if rng: h["Range"] = f"bytes={rng[0]}-{rng[1]}"
            with urllib.request.urlopen(urllib.request.Request(u, headers=h), timeout=120) as r:
                return r.read()
        except Exception:
            if t == tries - 1: raise
            time.sleep(3 * (t + 1))


def decode(blob):
    """GRIB message -> (values on our grid: row 0 = 90°N, column 0 = 180°W, float32), info dict."""
    g = eccodes.codes_new_from_message(blob)
    try:
        v = eccodes.codes_get_values(g).astype(np.float32)
        ni, nj = eccodes.codes_get(g, "Ni"), eccodes.codes_get(g, "Nj")
        lon0 = eccodes.codes_get(g, "longitudeOfFirstGridPointInDegrees")
        lat0 = eccodes.codes_get(g, "latitudeOfFirstGridPointInDegrees")
        info = {k: eccodes.codes_get(g, k) for k in ("shortName", "stepRange", "units")}
        miss = eccodes.codes_get(g, "missingValue") if eccodes.codes_get(g, "bitmapPresent") else None
    finally:
        eccodes.codes_release(g)
    if (ni, nj) != (NLON, NLAT) or abs(lat0 - 90) > 1e-6:
        raise RuntimeError(f"unexpected grid {ni}x{nj} lat0={lat0}")
    v = v.reshape(NLAT, NLON)
    if miss is not None: v[v == miss] = np.nan
    if abs(lon0) < 1e-6:                     # grid starts at 0°E -> make it start at 180°W
        v = np.roll(v, NLON // 2, axis=1)
    return v, info


# ------------------------------------------------------------------ kept points
class Mask:
    def __init__(self, keep):
        self.keep = keep                                       # bool (721, 1440)
        self.flat = np.flatnonzero(keep.ravel())               # kept point -> flat grid index
        self.n = len(self.flat)

    def pick(self, field):
        return field.ravel()[self.flat]

    def blob(self):
        rows = self.keep.sum(axis=1).astype(np.uint32)
        off = np.concatenate([[0], np.cumsum(rows)]).astype(np.uint32)            # 722 values
        bits = np.packbits(self.keep, axis=1, bitorder="little")                   # 721 x 180 bytes
        return off.tobytes() + bits.tobytes()

    @staticmethod
    def from_blob(b):
        off = np.frombuffer(b[:722 * 4], np.uint32)
        bits = np.frombuffer(b[722 * 4:], np.uint8).reshape(NLAT, NLON // 8)
        keep = np.unpackbits(bits, axis=1, bitorder="little").astype(bool)
        m = Mask(keep)
        assert m.n == off[-1]
        return m


def build_mask():
    """Land (ECMWF land-sea mask > 0) widened by 2 grid points (0.5°) so coasts and islands are kept."""
    run = ec_latest("ifs", need_step=0)
    idx = ec_index("ifs", run, 0)
    j = next(j for j in idx if j["param"] == "lsm" and j.get("levtype") == "sfc")
    lsm, _ = decode(get(idx_url("ifs", run, 0, j["_src"]) + ".grib2", (j["_offset"], j["_offset"] + j["_length"] - 1)))
    land = lsm > 0.0
    keep = land.copy()
    for dj in range(-2, 3):
        for di in range(-2, 3):
            sh = np.roll(land, di, axis=1)
            if dj > 0: sh = np.vstack([np.zeros((dj, NLON), bool), sh[:-dj]])
            elif dj < 0: sh = np.vstack([sh[-dj:], np.zeros((-dj, NLON), bool)])
            keep |= sh
    m = Mask(keep)
    log(f"mask: {m.n} kept points of {NLAT * NLON} ({100 * m.n / (NLAT * NLON):.1f} %)")
    return m


# ------------------------------------------------------------------ ECMWF open data (byte ranges from .index files)
def idx_url(model, run, step, src):
    d, h = run.strftime("%Y%m%d"), run.strftime("%H")
    if model == "aifs": return f"{src}/{d}/{h}z/aifs-single/0p25/oper/{d}{h}0000-{step}h-oper-fc"
    if model == "ens": return f"{src}/{d}/{h}z/ifs/0p25/enfo/{d}{h}0000-{step}h-enfo-ef"
    return f"{src}/{d}/{h}z/ifs/0p25/oper/{d}{h}0000-{step}h-oper-fc"


def ec_index(model, run, step, sources=EC_SOURCES):
    last = None
    for src in sources:                      # ECMWF portal first, AWS mirror as fallback
        try:
            lines = get(idx_url(model, run, step, src) + ".index").decode().splitlines()
            out = [json.loads(l) for l in lines]
            for j in out: j["_src"] = src
            return out
        except Exception as e:
            last = e
    raise last


def ec_latest(model, need_step=240):
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).replace(minute=0, second=0, microsecond=0)
    run = now.replace(hour=now.hour // 12 * 12)
    for _ in range(6):
        try:
            ec_index(model, run, need_step)
            return run
        except Exception:
            run -= dt.timedelta(hours=12)
    raise SystemExit(f"no complete {model.upper()} run found")


def ec_fetch(model, run, step, want, number=None):
    """want: list of params; returns {param: [field per member] or field}. Params not in the file are skipped.
    If one server drops the download (the ECMWF portal sometimes closes connections), the same step is read from the next source."""
    last = None
    for i in range(len(EC_SOURCES)):
        try:
            return _ec_fetch_from(model, run, step, want, EC_SOURCES[i:])
        except Exception as e:
            last = e
            if i + 1 < len(EC_SOURCES):
                log(f"  {model} +{step} h: {type(e).__name__} from {EC_SOURCES[i].split('/')[2]}, trying {EC_SOURCES[i + 1].split('/')[2]}")
    raise last


def _ec_fetch_from(model, run, step, want, sources):
    idx = ec_index(model, run, step, sources)
    sel = []
    for j in idx:
        if j.get("levtype") != "sfc" or j["param"] not in want: continue
        if model == "ens":
            if j.get("type") != "pf": continue
            sel.append(((j["param"], int(j["number"])), j))
        else:
            sel.append(((j["param"], 0), j))
    url = idx_url(model, run, step, idx[0]["_src"]) + ".grib2"
    with ThreadPoolExecutor(12) as ex:
        blobs = list(ex.map(lambda kj: get(url, (kj[1]["_offset"], kj[1]["_offset"] + kj[1]["_length"] - 1)), sel))
    return {k: b for (k, _), b in zip(sel, blobs)}


# ------------------------------------------------------------------ single-run models
def quant(x, var):
    """physical -> scaled int16 with MISSING for NaN"""
    y = (x - OFFSET.get(var, 0.0)) * SCALE[var]
    out = np.full(y.shape, MISSING, np.int16)
    ok = np.isfinite(y)
    out[ok] = np.clip(np.rint(y[ok]), -32767, 32767).astype(np.int16)
    return out


def cloud_pct(v, info):
    return v * 100.0 if np.nanmax(v) <= 1.0001 else v


def ec_single(model, run, mask, steps):
    """IFS or AIFS -> (len(steps), len(VARS), n) int16"""
    out = np.full((len(steps), len(VARS), mask.n), MISSING, np.int16)
    inst = ["2t", "2d", "10u", "10v", "tcc", "lcc", "msl", "tp"]
    mxmn = ["mx2t3", "mn2t3", "mx2t6", "mn2t6", "10fg", "10fg3"] if model == "ifs" else []
    need = {}
    for s in steps:
        need.setdefault(s, set()).update(inst + mxmn)
        if model == "ifs" and 6 <= s <= 144:
            need.setdefault(s - 3, set()).update(mxmn)            # 3-hourly max/min/gust: two per 6 h
    need = {s: sorted(p) for s, p in need.items()}

    def one(s):
        return s, {k[0]: decode(b) for k, b in ec_fetch(model, run, s, need[s]).items()}

    got = {}
    with ThreadPoolExecutor(3) as ex:
        for s, f in ex.map(one, sorted(need)):
            got[s] = {p: (mask.pick(v), info) for p, (v, info) in f.items()}
            log(f"  {model} +{s} h ({len(f)} fields)")
    prev_tp = None
    for k, s in enumerate(steps):
        f = got[s]
        def put(var, x): out[k, VARS.index(var)] = quant(x, var)
        put("t2", f["2t"][0] - 273.15); put("td2", f["2d"][0] - 273.15)
        put("u10", f["10u"][0]); put("v10", f["10v"][0]); put("msl", f["msl"][0] / 100.0)
        put("tcc", cloud_pct(*f["tcc"])); put("lcc", cloud_pct(*f["lcc"]))
        if "tp" in f:
            tp, info = f["tp"]
            a, b = (int(x) for x in str(info["stepRange"]).split("-")) if "-" in str(info["stepRange"]) else (0, int(info["stepRange"]))
            tp_mm = tp * 1000.0 if info["units"] == "m" else tp
            if a == 0:                                        # accumulated from the start
                if s > 0 and prev_tp is not None: put("tp6", np.maximum(tp_mm - prev_tp, 0))
                prev_tp = tp_mm
            elif b - a == 6:
                put("tp6", np.maximum(tp_mm, 0))
        if model == "ifs" and s > 0:
            pair = [s - 3, s] if s <= 144 else [s]
            def ext(names, fn):
                vals = [got[t][n][0] for t in pair for n in names if n in got[t]]
                return fn(np.stack(vals), axis=0) if len(vals) == len(pair) else None
            tx = ext(["mx2t3", "mx2t6"], np.max); tn = ext(["mn2t3", "mn2t6"], np.min)
            gu = ext(["10fg3", "10fg"], np.max)
            if tx is not None: put("tx6", tx - 273.15)
            if tn is not None: put("tn6", tn - 273.15)
            if gu is not None: put("gust", gu)
    return out


GFS_WANT = {
    "t2": ":TMP:2 m above ground:", "td2": ":DPT:2 m above ground:", "u10": ":UGRD:10 m above ground:",
    "v10": ":VGRD:10 m above ground:", "gust": ":GUST:surface:", "tcc": ":TCDC:entire atmosphere:",
    "lcc": ":LCDC:low cloud layer:", "msl": ":PRMSL:mean sea level:",
}


def gfs_url(run, step):
    d, h = run.strftime("%Y%m%d"), run.strftime("%H")
    return f"{GFS_BUCKET}/gfs.{d}/{h}/atmos/gfs.t{h}z.pgrb2.0p25.f{step:03d}"


def gfs_latest():
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).replace(minute=0, second=0, microsecond=0)
    run = now.replace(hour=now.hour // 12 * 12)
    for _ in range(6):
        try:
            get(gfs_url(run, 240) + ".idx"); return run
        except Exception:
            run -= dt.timedelta(hours=12)
    raise SystemExit("no complete GFS run found")


def gfs_step(run, s):
    u = gfs_url(run, s)
    lines = get(u + ".idx").decode().splitlines()
    offs = [int(l.split(":")[1]) for l in lines]
    want = dict(GFS_WANT)
    if s > 0:
        want["tp6"] = f":APCP:surface:{s - 6}-{s} hour acc"
        want["tx6"] = f":TMAX:2 m above ground:{s - 6}-{s} hour max"
        want["tn6"] = f":TMIN:2 m above ground:{s - 6}-{s} hour min"
    picks = {}
    for n, l in enumerate(lines):
        end = offs[n + 1] - 1 if n + 1 < len(lines) else ""
        for k, pat in want.items():
            if k in picks or pat not in l: continue
            if k in ("tcc", "lcc") and " ave " in l.replace(":", " "): continue      # instantaneous cloud only
            picks[k] = (offs[n], end)
    blobs = {k: get(u, r) for k, r in picks.items()}
    return s, {k: decode(b)[0] for k, b in blobs.items()}


def gfs_single(run, mask, steps):
    out = np.full((len(steps), len(VARS), mask.n), MISSING, np.int16)
    with ThreadPoolExecutor(4) as ex:
        for s, f in ex.map(lambda s: gfs_step(run, s), steps):
            k = steps.index(s)
            for var, v in f.items():
                x = mask.pick(v)
                if var in ("t2", "td2", "tx6", "tn6"): x = x - 273.15
                elif var == "msl": x = x / 100.0
                out[k, VARS.index(var)] = quant(x, var)
            log(f"  gfs +{s} h ({len(f)} fields)")
    return out


# ------------------------------------------------------------------ ECMWF ENS -> statistics
def day_offset_hours(lon):
    """local-day offset used for daily windows: 6 h x round(lon / 90°)  (the Worker uses the same rule)"""
    return 6 * np.rint(lon / 90.0).astype(int)


def day_index(v, b):
    """window (b + 24k, b + 24(k+1)] that contains valid hour v -> k   (v, b in hours from run-day 00 UTC)"""
    return -((-(v - b)) // 24) - 1        # ceil((v-b)/24) - 1 for integers


def q16(x, scale):
    out = np.full(x.shape, MISSING, np.int16)
    ok = np.isfinite(x)
    out[ok] = np.clip(np.rint(x[ok] * scale), -32767, 32767).astype(np.int16)
    return out


def wet_percentiles(rain, qs=(0.25, 0.5, 0.75)):
    """rain (members, n); percentiles of the members with >= 1 mm (NaN where none)"""
    m = rain.shape[0]
    srt = np.sort(rain, axis=0)
    nwet = (rain >= 1.0).sum(axis=0)
    res = []
    for q in qs:
        pos = (m - nwet) + q * np.maximum(nwet - 1, 0)
        lo = np.floor(pos).astype(int); hi = np.minimum(lo + 1, m - 1); fr = pos - lo
        lo = np.minimum(lo, m - 1)
        a = np.take_along_axis(srt, lo[None], 0)[0]; b = np.take_along_axis(srt, hi[None], 0)[0]
        r = a + fr * (b - a)
        r[nwet == 0] = np.nan
        res.append(r)
    return res


def doy366(d):
    n = d.timetuple().tm_yday
    leap = d.year % 4 == 0 and (d.year % 100 != 0 or d.year % 400 == 0)
    return n if (leap or n < 60) else n + 1


def ens_fields(run, s):
    """one 6-hourly slot ending at step s: {param: [blob per member]} with 2t, tp at s and the max/min 2 m temperature and
    gust of the 6 hours (two 3-hourly values up to 144 h, one 6-hourly value after)"""
    want = ["2t", "tp", "mx2t3", "mn2t3", "mx2t6", "mn2t6", "10fg", "10fg3"]
    got = {s: ec_fetch("ens", run, s, want)}
    if 6 <= s <= 144: got[s - 3] = ec_fetch("ens", run, s - 3, ["mx2t3", "mn2t3", "10fg", "10fg3"])
    return got


def ens_stats(run, mask, steps, normals=None):
    """normals: function(doy366 array, which) -> normal values (°C) for the kept points, or None"""
    n = mask.n
    lon = -180.0 + 0.25 * (mask.flat % NLON)
    b = (-day_offset_hours(lon)) % 24                       # UTC hour of the local-day boundary (0/6/12/18)
    r0 = run.hour
    run_day = run.replace(hour=0)
    slot = np.full((len(steps), len(ENS_SLOT), n), MISSING, np.int16)
    day = np.full((NDAYS, len(ENS_DAY), n), MISSING, np.int16)
    d0 = day_index(r0 + 1, b)                                # day 0 = local day containing the run start
    cur = np.full(n, -99, int)
    M = ENS_MEMBERS
    xmax = np.full((M, n), -np.inf, np.float32); xmin = np.full((M, n), np.inf, np.float32)
    gmx = np.zeros((M, n), np.float32)
    rsum = np.zeros((M, n), np.float32); nsl = np.zeros(n, np.int16)

    def close(sel):
        d = cur[sel]
        ok = (d >= 0) & (d < NDAYS)
        sel, d = sel[ok], d[ok]
        if not len(sel): return
        rain = rsum[:, sel]; tx = xmax[:, sel]; tn = xmin[:, sel]; g = gmx[:, sel] * 3.6
        w25, w50, w75 = wet_percentiles(rain)
        ptx = np.percentile(tx, [10, 50, 90], axis=0); ptn = np.percentile(tn, [10, 50, 90], axis=0)
        pct = lambda m: 100.0 * m.mean(axis=0)
        vals = [nsl[sel].astype(float), pct(rain >= 1.0), w25, w50, w75, rain.mean(axis=0),
                ptx[0], ptx[1], ptx[2], ptn[0], ptn[1], ptn[2],
                tx.max(axis=0), tn.min(axis=0), rain.max(axis=0), np.percentile(rain, 90, axis=0)]
        vals += [pct(rain >= c) for c in RAIN_CATS]
        vals += [g.max(axis=0), np.percentile(g, 90, axis=0)] + [pct(g >= c) for c in GUST_CATS]
        if normals is not None:
            off = (b[sel] + 24 * (d + d0[sel] + 1) - 12) // 24                  # days from the run day to the local date
            doys = np.array([doy366((run_day + dt.timedelta(days=int(o))).date()) for o in range(off.min(), off.max() + 1)])
            dd = doys[off - off.min()]
            nx = normals(dd, 0, sel); nn = normals(dd, 1, sel)
            vals += [pct(tx >= nx + k) for k in DEP] + [pct(tn <= nn - k) for k in DEP]
        else:
            vals += [np.full(len(sel), np.nan)] * 6
        vals += [pct(tx >= c) for c in TX_ABS] + [pct(tn <= c) for c in TN_ABS]
        for f, (v, sc) in enumerate(zip(vals, ENS_DAY_SCALE)):
            day[d, f, sel] = q16(np.asarray(v, float), sc)

    def pick(blobs, param_names, scale_off=0.0):
        out = np.full((M, n), np.nan, np.float32); seen = 0
        for (p, mem), bl in blobs.items():
            if p in param_names and 1 <= mem <= M:
                out[mem - 1] = mask.pick(decode(bl)[0]) + scale_off; seen += 1
        return out, seen

    prev = None
    t0 = time.time()
    with ThreadPoolExecutor(2) as ex:               # download the next slot while this one is processed
        todo = [s for s in steps if s > 0]
        futs = {s: ex.submit(ens_fields, run, s) for s in todo[:2]}
        for k, s in enumerate(steps):
            if s == 0: continue
            got = futs.pop(s).result()
            j = todo.index(s)
            if j + 2 < len(todo): futs[todo[j + 2]] = ex.submit(ens_fields, run, todo[j + 2])
            t2, n1 = pick(got[s], {"2t"}, -273.15); tp, n2 = pick(got[s], {"tp"})
            if n1 < M or n2 < M: raise RuntimeError(f"ENS +{s} h: 2t {n1}, tp {n2} of {M} members")
            tp *= 1000.0
            parts = [got[t] for t in sorted(got)]
            mx = np.nanmax(np.stack([pick(g, {"mx2t3", "mx2t6"}, -273.15)[0] for g in parts]), axis=0)
            mn = np.nanmin(np.stack([pick(g, {"mn2t3", "mn2t6"}, -273.15)[0] for g in parts]), axis=0)
            gu = np.nanmax(np.stack([pick(g, {"10fg", "10fg3"})[0] for g in parts]), axis=0)
            mx = np.where(np.isfinite(mx), mx, t2); mn = np.where(np.isfinite(mn), mn, t2); gu = np.where(np.isfinite(gu), gu, 0)
            tp6 = np.maximum(tp - prev, 0) if prev is not None else tp if s == 6 else None
            if tp6 is None: raise RuntimeError("ENS steps must be consecutive")
            prev = tp
            slot[k, 0] = q16(t2.mean(axis=0), 10)
            p10, p90 = np.percentile(t2, [10, 90], axis=0)
            slot[k, 1] = q16(p10, 10); slot[k, 2] = q16(p90, 10)
            slot[k, 3] = q16(tp6.mean(axis=0), 10)
            slot[k, 4] = q16(100.0 * (tp6 >= 0.2).mean(axis=0), 1)
            # daily windows
            d = day_index(r0 + s, b) - d0
            new = np.flatnonzero(d != cur)
            close(new)
            cur[new] = d[new]
            xmax[:, new] = -np.inf; xmin[:, new] = np.inf; gmx[:, new] = 0; rsum[:, new] = 0; nsl[new] = 0
            np.maximum(xmax, mx, out=xmax); np.minimum(xmin, mn, out=xmin); np.maximum(gmx, gu, out=gmx); rsum += tp6; nsl += 1
            log(f"  ens +{s} h ({time.time() - t0:.0f}s)")
    close(np.arange(n))
    return slot, day


# ------------------------------------------------------------------ NOAA GEFS: days 16–30 outlook (00 UTC run only)
GEFS_MEMBERS = ["gec00"] + [f"gep{m:02d}" for m in range(1, 31)]
P1, P2 = (366, 528), (534, 720)


def gefs_file(run, mem, step):
    d = run.strftime("%Y%m%d")
    return f"{GEFS_PDS}/gefs.{d}/00/atmos/pgrb2ap5/{mem}.t00z.pgrb2a.0p50.f{step:03d}"


def gefs_members(run):
    def ok(m):
        try: get(gefs_file(run, m, 720) + ".idx", tries=1); return m
        except Exception: return None
    with ThreadPoolExecutor(16) as ex:
        return [m for m in ex.map(ok, GEFS_MEMBERS) if m]


def gefs_latest():
    run = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
    for _ in range(4):
        mem = gefs_members(run)
        if len(mem) >= 20: return run, mem
        run -= dt.timedelta(days=1)
    raise SystemExit("no GEFS 00 UTC run with 20+ members to 30 days found")


def gefs_outlook(run, mask, members):
    from gefs_climate import points05, dec05
    U, inv = points05(mask)
    steps = list(range(P1[0], P2[1] + 1, 6))

    def member(mem):
        T1 = np.zeros(len(U), np.float64); T2 = np.zeros_like(T1); R1 = np.zeros_like(T1); R2 = np.zeros_like(T1)
        def step(s):
            u = gefs_file(run, mem, s)
            lines = get(u + ".idx").decode().splitlines()
            offs = [int(l.split(":")[1]) for l in lines]
            got = {}
            for n, l in enumerate(lines):
                end = offs[n + 1] - 1 if n + 1 < len(lines) else ""
                if ":TMP:2 m above ground:" in l and "t" not in got: got["t"] = (offs[n], end)
                if f":APCP:surface:{s - 6}-{s} hour acc" in l and "r" not in got: got["r"] = (offs[n], end)
            if len(got) < 2: raise RuntimeError(f"GEFS {mem} +{s} h: fields missing")
            return s, dec05(get(u, got["t"]))[U] - 273.15, dec05(get(u, got["r"]))[U]
        with ThreadPoolExecutor(8) as ex:
            for s, t, r in ex.map(step, steps):
                if s <= P1[1]: T1 += t; R1 += r
                else: T2 += t; R2 += r
        n1 = len(range(P1[0], P1[1] + 1, 6)); n2 = len(range(P2[0], P2[1] + 1, 6))
        return np.stack([T1 / n1, T2 / n2, R1, R2]).astype(np.float32)

    t0 = time.time()
    vals = []
    with ThreadPoolExecutor(4) as ex:
        for mem, v in zip(members, ex.map(member, members)):
            vals.append(v); log(f"  gefs {mem} ({time.time() - t0:.0f}s)")
    X = np.stack(vals)                                               # (members, 4, U)
    return X, U, inv


def gefs_record(X, clim, inv):
    """X (members, 4, U); clim (4 vars, 3 stats [mean, p33, p67], U) -> (n_kept, 16) int16"""
    out = []
    for p in (0, 1):
        T, R = X[:, p], X[:, 2 + p]
        cT, cR = clim[p], clim[2 + p]
        cols = [T.mean(0) - cT[0], 100 * (T > cT[2]).mean(0), 100 * (T < cT[1]).mean(0),
                R.mean(0), cR[0], 100 * (R > cR[2]).mean(0), 100 * (R < cR[1]).mean(0), (cR[2] < 1.0).astype(float)]
        out += [q16(np.asarray(c, float)[inv], sc) for c, sc in zip(cols, GEFS_SCALE)]
    return np.stack(out, axis=1)


# ------------------------------------------------------------------ R2 / local output
def r2():
    import boto3
    from botocore.config import Config
    e = lambda k: os.environ[k].strip()
    return boto3.client("s3", endpoint_url=f"https://{e('R2_ACCOUNT_ID')}.r2.cloudflarestorage.com",
                        aws_access_key_id=e("R2_ACCESS_KEY_ID"), aws_secret_access_key=e("R2_SECRET_ACCESS_KEY"),
                        region_name="auto", config=Config(retries={"max_attempts": 8, "mode": "adaptive"}))


class Sink:
    def __init__(self, local=None):
        self.local, self.s3 = local, (None if local else r2())

    def put(self, key, body, ctype="application/json", cache="public, max-age=300"):
        if self.local:
            p = os.path.join(self.local, key); os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "wb").write(body); return
        self.s3.put_object(Bucket=BUCKET, Key=key, Body=body, ContentType=ctype, CacheControl=cache)

    def put_file(self, key, path):
        if self.local:
            p = os.path.join(self.local, key); os.makedirs(os.path.dirname(p), exist_ok=True)
            os.replace(path, p); return
        from boto3.s3.transfer import TransferConfig
        self.s3.upload_file(path, BUCKET, key, ExtraArgs={"ContentType": "application/octet-stream",
                            "CacheControl": "public, max-age=31536000, immutable"},
                            Config=TransferConfig(multipart_chunksize=64 * 2 ** 20, max_concurrency=8))

    def get(self, key):
        try:
            if self.local: return open(os.path.join(self.local, key), "rb").read()
            return self.s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()
        except Exception:
            return None

    def get_range(self, key, start, length):
        try:
            if self.local:
                with open(os.path.join(self.local, key), "rb") as f:
                    f.seek(start); return f.read(length)
            r = self.s3.get_object(Bucket=BUCKET, Key=key, Range=f"bytes={start}-{start + length - 1}")
            return r["Body"].read()
        except Exception:
            return None

    def runs(self, prefix):
        if self.local:
            d = os.path.join(self.local, prefix)
            return sorted(x for x in os.listdir(d) if x.isdigit()) if os.path.isdir(d) else []
        out, tok = set(), None
        while True:
            kw = dict(Bucket=BUCKET, Prefix=prefix, Delimiter="/")
            if tok: kw["ContinuationToken"] = tok
            r = self.s3.list_objects_v2(**kw)
            out |= {p["Prefix"][len(prefix):-1] for p in r.get("CommonPrefixes", []) if p["Prefix"][len(prefix):-1].isdigit()}
            if not r.get("IsTruncated"): break
            tok = r["NextContinuationToken"]
        return sorted(out)

    def delete_prefix(self, prefix):
        if self.local:
            import shutil; shutil.rmtree(os.path.join(self.local, prefix), ignore_errors=True); return
        r = self.s3.list_objects_v2(Bucket=BUCKET, Prefix=prefix)
        keys = [{"Key": o["Key"]} for o in r.get("Contents", [])]
        if keys: self.s3.delete_objects(Bucket=BUCKET, Delete={"Objects": keys, "Quiet": True})


def get_mask(sink):
    b = sink.get(ROOT + "mask.bin")
    if b: return Mask.from_blob(b)
    m = build_mask()
    sink.put(ROOT + "mask.bin", m.blob(), "application/octet-stream", "public, max-age=86400")
    sink.put(ROOT + "mask.json", json.dumps(dict(n=int(m.n), grid="0.25", lat0=90, lon0=-180, rows=NLAT, cols=NLON)).encode())
    return m


def load_normals(sink, run, n):
    """ERA5 normal max/min for the days of this run (range read of forecast/era5/normals_day.bin)"""
    key = ROOT + "era5/normals_day.bin"
    first = doy366(run.date()) - 1
    days = {}
    for k in range(-1, 19):
        q = (first + k) % 366
        b = sink.get_range(key, q * 2 * n * 2, 2 * n * 2)
        if b is None or len(b) != 4 * n: return None
        days[q + 1] = np.frombuffer(b, "<i2").reshape(2, n).astype(np.float32) / 10.0
    def f(doys, which, sel):
        out = np.empty(len(sel), np.float32)
        for dv in np.unique(doys):
            m = doys == dv
            out[m] = days[int(dv)][which, sel[m]] if int(dv) in days else np.nan
        return out
    return f


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["ifs", "aifs", "gfs", "ens", "gefs"])
    ap.add_argument("run", nargs="?", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--local", default=None, help="write to this folder instead of R2")
    ap.add_argument("--max-step", type=int, default=360, help="test only: stop at this step")
    a = ap.parse_args()
    model = a.model
    steps = [s for s in (ENS_STEPS if model == "ens" else STEPS) if s <= a.max_step]
    sink = Sink(a.local)
    members = None
    if a.run:
        run = dt.datetime.strptime(a.run, "%Y%m%d%H")
        if model == "gefs": members = gefs_members(run)
    elif model == "gefs":
        run, members = gefs_latest()
    else:
        run = gfs_latest() if model == "gfs" else ec_latest(model, 360 if model == "ens" else 240)
    if model == "gefs" and run.hour != 0: raise SystemExit("GEFS: only the 00 UTC run reaches 30 days")
    if run.hour not in (0, 12): raise SystemExit("only 00 and 12 UTC runs are used")
    rs = run.strftime("%Y%m%d%H")
    prefix = f"{ROOT}{model}/"
    latest = json.loads(sink.get(prefix + "latest.json") or b"{}")
    if latest.get("run") == rs and not a.force:
        log(f"{model} {rs} already published"); return
    if latest.get("run", "") > rs and not a.force:
        log(f"{model}: newer run {latest['run']} already published"); return
    mask = get_mask(sink)
    log(f"{model} {rs}: {mask.n} points, steps 0-{steps[-1]} h")
    t0 = time.time()
    meta = dict(model=model, run=rs, made=dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).strftime("%Y-%m-%dT%H:%M:%SZ"), steps=steps,
                n=int(mask.n), missing=MISSING)
    if model == "gefs":
        if len(members) < 20: raise SystemExit(f"GEFS {rs}: only {len(members)} members reach 30 days")
        week = min((run.timetuple().tm_yday - 1) // 7, 52)
        cb = sink.get(f"{ROOT}gefs_clim/week_{week:02d}.npy")
        if cb is None: raise SystemExit("GEFS climate missing: run gefs_climate.py all first")
        import io
        clim = np.load(io.BytesIO(cb))
        X, U, inv = gefs_outlook(run, mask, members)
        rec = gefs_record(X, clim, inv)
        day = lambda k: (run + dt.timedelta(days=k)).strftime("%Y-%m-%d")
        meta["steps"] = list(range(P1[0], P2[1] + 1, 6))
        meta.update(kind="gefs", members=members, vars=GEFS_VARS, scale=GEFS_SCALE, climate_week=week,
                    periods=[dict(first=day(15), last=day(21), days="16-22"), dict(first=day(22), last=day(29), days="23-30")],
                    note="anomaly and tercile chances against GEFSv12 reforecast 2000-2019 at the same lead time and season")
    elif model == "ens":
        normals = load_normals(sink, run, mask.n)
        if normals is None: log("ERA5 normals not found: departures from normal left empty (run era5_normals.py)")
        slot, day = ens_stats(run, mask, steps, normals)
        rec = np.concatenate([slot.transpose(2, 0, 1).reshape(mask.n, -1), day.transpose(2, 0, 1).reshape(mask.n, -1)], axis=1)
        meta.update(kind="ens", members=ENS_MEMBERS, slot_vars=ENS_SLOT, day_vars=ENS_DAY, ndays=NDAYS,
                    slot_scale=[10, 10, 10, 10, 1], day_scale=ENS_DAY_SCALE, normals=normals is not None,
                    day_rule="local day = (b+24k, b+24(k+1)] h, b = (-6*round(lon/90)) mod 24 UTC; day 0 holds the run start")
    else:
        arr = gfs_single(run, mask, steps) if model == "gfs" else ec_single(model, run, mask, steps)
        rec = arr.transpose(2, 0, 1).reshape(mask.n, -1)
        meta.update(kind="single", vars=VARS, scale=[SCALE[v] for v in VARS], offset=[OFFSET.get(v, 0) for v in VARS])
    rec = np.ascontiguousarray(rec, dtype="<i2")
    meta["record"] = int(rec.shape[1])                         # int16 numbers per point
    tmp = f"/tmp/forecast_{model}_{rs}.bin"
    rec.tofile(tmp)
    log(f"{model} {rs}: {os.path.getsize(tmp) / 2 ** 20:.0f} MB, made in {time.time() - t0:.0f}s; uploading")
    sink.put_file(f"{prefix}{rs}/data.bin", tmp)
    sink.put(f"{prefix}{rs}/meta.json", json.dumps(meta).encode(), cache="public, max-age=31536000, immutable")
    prev_run = latest.get("run") if latest.get("run") and latest.get("run") != rs else latest.get("prev")
    sink.put(prefix + "latest.json", json.dumps(dict(run=rs, made=meta["made"], prev=prev_run)).encode(), cache="public, max-age=120")
    for old in sink.runs(prefix)[:-KEEP_RUNS]:
        sink.delete_prefix(f"{prefix}{old}/"); log(f"deleted {model} {old}")
    log(f"{model} {rs} published in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
