"""ECMWF EC46 (IFS sub-seasonal, 101 members, 46 days, 1.5°): weekly ensemble-mean anomalies for weeks 1-6.

Data: ECMWF IFS SUBS daily forecasts as converted by dynamical.org (Icechunk Zarr on AWS Open Data, CC BY 4.0).
ECMWF's licence releases each run about 48 h after its 00 UTC start, so the newest run is 2 days old.
Anomalies = forecast minus the model climatology for the same start date and week (ec46_climate.npz,
from the 2006-2025 reforecasts).

R2 layout:  clim/ec46/<run>/<chart>/<region>/w<1-6>.png, clim/ec46/<run>/manifest.json (written last),
            clim/ec46/runs.json (newest first)
Usage: python ec46_publish.py [--run YYYYMMDD] [--dry-run] [--regions india,global]
"""
import os, json, time, argparse, calendar, datetime as dt
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import clim_charts as cc
from ec46_climate import climate, FIELDS

MODEL = "ec46"
LABEL = "ECMWF EC46 sub-seasonal (101 members)"
CREDIT = "Data: ECMWF (CC BY 4.0) via dynamical.org"
DATASET = "ecmwf-ifs-subs-forecast-46-day-daily-1-5-degree"
HERE = os.path.dirname(os.path.abspath(__file__))
KEEP = 7                     # runs kept on R2


def open_ds():
    import dynamical_catalog as dc
    return dc.open(DATASET, chunks=None), dc.open(DATASET, group="pressure_level", chunks=None)


def complete(ds, i):
    a = ds["average_temperature_2m"].isel(init_time=i, lead_time=42, ensemble_member=[0, 50, 100], latitude=60).values
    return np.isfinite(a).all()


def newest(ds):
    for i in range(ds.sizes["init_time"] - 1, ds.sizes["init_time"] - 6, -1):
        if complete(ds, i): return i
    raise RuntimeError("no complete run in the last 5 days")


def weekly_means(ds, dp, i):
    """Ensemble-mean weekly means (field -> 6 x lat x lon) and the same for the full field, in chart units.
    dynamical.org leads: daily-mean fields at lead k = mean of day k (24 h ending at k*24 h); instantaneous
    fields at lead k = value at 00 UTC day k. Weeks use days 7(w-1)+1 ... 7w for both."""
    src = {"t2m": (ds, "average_temperature_2m", 1.0, 0.0), "tp": (ds, "precipitation_surface", 86400.0, 0.0),
           "msl": (ds, "pressure_reduced_to_mean_sea_level", 0.01, 0.0),
           "olr": (ds, "net_long_wave_radiation_flux_top_of_atmosphere", -1.0, 0.0)}

    def one(f):
        if f == "z500":
            a = dp["geopotential_height"].isel(init_time=i).sel(pressure_level=500).values
        else:
            d, v, sc, off = src[f]; a = d[v].isel(init_time=i).values * sc + off
        m = np.nanmean(a, axis=1)                    # ensemble mean: lead x lat x lon
        return f, np.stack([np.nanmean(m[7 * (w - 1) + 1: 7 * w + 1], axis=0) for w in range(1, 7)])
    with ThreadPoolExecutor(5) as ex:
        return dict(ex.map(one, FIELDS))


def build(run=None, regions=None, out="out_clim"):
    ds, dp = open_ds()
    i = list(ds.init_time.values.astype("datetime64[D]")).index(np.datetime64(dt.datetime.strptime(run, "%Y%m%d").date())) if run else newest(ds)
    init = ds.init_time.values[i].astype("datetime64[s]").astype(dt.datetime)
    run = init.strftime("%Y%m%d")
    t0 = time.time()
    wk = weekly_means(ds, dp, i)
    print(f"ec46 {run}: data read in {time.time() - t0:.0f}s", flush=True)
    lat, lon = ds.latitude.values, ds.longitude.values
    periods = []
    for w in range(1, 7):
        clim = climate(os.path.join(HERE, "ec46_climate.npz"), init, w)
        d0 = init + dt.timedelta(days=7 * (w - 1)); d1 = init + dt.timedelta(days=7 * w - 1)
        fields = {}
        for f in FIELDS:
            full = wk[f][w - 1]
            anom = cc.regrid(full - clim[f], lat, lon)
            fields[f] = (anom, cc.regrid(full, lat, lon) if f in ("msl", "z500") else None)
        periods.append(dict(key=f"w{w}", title=f"Week {w} ({d0:%d %b}–{d1:%d %b})", fields=fields,
                            valid=[f"{d0:%Y-%m-%d}", f"{d1:%Y-%m-%d}"],
                            line2=f"Start: 00Z {init:%a %d %b %Y}   Valid: {d0:%a %d %b} – {d1:%a %d %b %Y} (days {7 * w - 6}–{7 * w})"
                                  f"   Anomaly vs model climate 2006–2025"))
    base = cc.draw_all(MODEL, run, periods, LABEL, CREDIT, out=out, regions=regions,
                       extra=dict(init=init.strftime("%Y-%m-%dT%H:%MZ"), members=101, kind="weekly"))
    return run, base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run"); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--regions")
    a = ap.parse_args()
    from publish import r2, exists, put, get_json, BUCKET
    s3 = None if a.dry_run else r2()
    if s3 and not a.run:
        ds, _ = open_ds(); i = newest(ds)
        r = str(ds.init_time.values[i])[:10].replace("-", "")
        if exists(s3, f"clim/{MODEL}/{r}/manifest.json"):
            print(f"ec46 {r} already published - nothing to do"); return
    run, base = build(a.run, a.regions.split(",") if a.regions else None)
    if a.dry_run: print("dry run: not uploading"); return
    upload(s3, MODEL, run, base)


def upload(s3, model, run, base, keep=KEEP):
    """Upload charts, then manifest (= run complete), then the run list; delete runs beyond `keep`."""
    from publish import put, get_json, BUCKET
    files = [os.path.join(dp, f) for dp, _, fs in os.walk(base) for f in fs if f.endswith(".png")]
    root = os.path.dirname(os.path.dirname(os.path.dirname(base)))     # .../out_clim

    def up(p):
        with open(p, "rb") as fh:
            put(s3, os.path.relpath(p, root).replace(os.sep, "/"), fh.read(), "image/png", "public, max-age=86400, immutable")
    with ThreadPoolExecutor(24) as ex: list(ex.map(up, files))
    man = json.load(open(os.path.join(base, "manifest.json")))
    man["published"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    put(s3, f"clim/{model}/{run}/manifest.json", json.dumps(man), "application/json", "public, max-age=300")
    runs = sorted(set(get_json(s3, f"clim/{model}/runs.json", [])) | {run}, reverse=True)
    put(s3, f"clim/{model}/runs.json", json.dumps(runs[:keep]), "application/json", "public, max-age=120")
    for old in runs[keep:]:
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=f"clim/{model}/{old}/"):
            keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            if keys: s3.delete_objects(Bucket=BUCKET, Delete={"Objects": keys, "Quiet": True})
        print(f"deleted old run {old}", flush=True)
    print(f"published {model} {run}: {len(files)} charts", flush=True)


if __name__ == "__main__":
    main()
