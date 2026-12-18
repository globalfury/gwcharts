"""One-off: model climatology for the ECMWF sub-seasonal (EC46) charts.

Reads ECMWF's S2S reforecasts (IFS sub-seasonal, 10 members, 2006-2025, 1.5°), which Planette.ai keeps as a
public Icechunk/Zarr store on AWS (s3://planette-ifs-46-day/reforecasts, CC BY 4.0), and fits, for every grid
point, field and forecast week, a smooth annual cycle (mean + 3 harmonics of the start date's day of year) to
the 10-member-mean weekly means. Anomalies in ec46_publish.py are the real-time forecast minus this
climatology for the same start date and week, i.e. relative to the model's own climate (lead-dependent drift
removed), as ECMWF does for its own weekly anomaly charts.

Weeks: week w covers forecast days 7(w-1)+1 ... 7w after the start date (day 1 = first 24 h).
Fields: t2m (°C), tp (mm/day), msl (hPa), z500 (gpm), olr (W m-2).

Output: ec46_climate.npz  (coef[field] float32: harmonics x week x lat x lon; lat 90..-90, lon -180..178.5)
Usage:  python ec46_climate.py [--every 4] [--threads 8]
"""
import argparse, time
import numpy as np, xarray as xr, icechunk
from concurrent.futures import ThreadPoolExecutor

FIELDS = ["t2m", "tp", "msl", "z500", "olr"]
WEEKS = 6
NH = 3                      # harmonics


def design(doy):
    a = 2 * np.pi * doy / 365.25
    return np.array([1.0] + [f(k * a) for k in range(1, NH + 1) for f in (np.cos, np.sin)])


def open_store():
    st = icechunk.s3_storage(bucket="planette-ifs-46-day", prefix="reforecasts", region="us-east-2", anonymous=True)
    store = icechunk.Repository.open(st).readonly_session("main").store
    s = xr.open_zarr(store, group="single/1p5latx1p5lon", consolidated=False, chunks=None)
    p = xr.open_zarr(store, group="pressure/1p5latx1p5lon", consolidated=False, chunks=None)
    return s, p


def weekly(s, p, field, t):
    """10-member-mean weekly means (WEEKS, lat, lon) for one reforecast start date.
    Planette leads: daily-mean fields lead k = day k+1; instantaneous 00 UTC fields lead k = day k."""
    if field == "z500":
        a = p["z"].sel(init_time=t, pressure_level=500).values.mean(0); inst = True
    else:
        v = {"t2m": "t2m", "tp": "pr", "msl": "slp", "olr": "olr"}[field]
        a = s[v].sel(init_time=t).values.mean(0); inst = field == "msl"
    if field == "t2m": a = a - 273.15
    if field == "tp": a = a * 86400.0
    out = []
    for w in range(1, WEEKS + 1):
        lo, hi = 7 * (w - 1) + (1 if inst else 0), 7 * w + (1 if inst else 0)
        out.append(np.nanmean(a[lo:hi], axis=0))
    return np.stack(out).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=4); ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="ec46_climate.npz")
    a = ap.parse_args()
    s, p = open_store()
    inits = s.init_time.values[::a.every]
    print(f"{len(inits)} reforecast start dates x {len(FIELDS)} fields", flush=True)
    ny, nx = s.sizes["lat"], s.sizes["lon"]
    XtX = np.zeros((2 * NH + 1, 2 * NH + 1))
    XtY = {f: np.zeros((2 * NH + 1, WEEKS, ny, nx)) for f in FIELDS}
    t0 = time.time()

    def job(t):
        return t, {f: weekly(s, p, f, t) for f in FIELDS}

    with ThreadPoolExecutor(a.threads) as ex:
        for n, (t, res) in enumerate(ex.map(job, inits), 1):
            if any(np.isnan(res[f]).mean() > 0.01 for f in FIELDS):
                print(f"  skipped {str(t)[:10]} (missing data)", flush=True); continue
            doy = (t - t.astype("datetime64[Y]")).astype("timedelta64[D]").astype(int)
            x = design(doy)
            XtX += np.outer(x, x)
            for f in FIELDS:
                XtY[f] += x[:, None, None, None] * np.nan_to_num(res[f])
            if n % 50 == 0: print(f"  {n}/{len(inits)}  {time.time() - t0:.0f}s", flush=True)
    inv = np.linalg.inv(XtX)
    out = {f: np.einsum("ij,jwyx->iwyx", inv, XtY[f]).astype(np.float32) for f in FIELDS}
    np.savez_compressed(a.out, lat=s["lat"].values, lon=s["lon"].values, nh=NH, weeks=WEEKS,
                        samples=len(inits), first=str(inits[0])[:10], last=str(inits[-1])[:10], **out)
    print(f"wrote {a.out} in {time.time() - t0:.0f}s")


def climate(path, start, week):
    """Climatology (dict field -> lat x lon) for a start date (numpy datetime64 / datetime) and week 1..6."""
    z = np.load(path)
    t = np.datetime64(start, "D")
    doy = (t - t.astype("datetime64[Y]")).astype(int)
    x = design(doy)
    return {f: np.tensordot(x, z[f][:, week - 1], axes=1) for f in FIELDS}


if __name__ == "__main__":
    main()
