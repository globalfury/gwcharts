"""Seasonal forecasts: ECMWF SEAS5 and NCEP CFSv2 monthly ensemble-mean anomalies from the Copernicus Climate Data
Store (C3S multi-system, "Seasonal forecast anomalies"). C3S computes the anomalies against each system's own
hindcast climate (1993-2016), so the two models are directly comparable. New forecasts appear on the 13th of
each month (12 UTC); lead month 1 is the start month itself.

Charts: 2 m temperature, precipitation, MSLP, 500 hPa height, SST and OLR anomalies for lead months 1-6, plus 3-month
means (months 2-4, 3-5, 4-6).

R2 layout:  clim/<seas5|cfsv2>/<YYYYMM>/<chart>/<region>/<m1..m6|s1..s3>.png, .../manifest.json,
            clim/<model>/runs.json
Usage: python seas_publish.py seas5|cfsv2 [--run YYYYMM] [--dry-run] [--regions india,global]
Needs CDS_API_KEY (Climate Data Store personal access token) besides the R2 secrets.
"""
import os, json, time, argparse, calendar, datetime as dt, tempfile
import numpy as np
import clim_charts as cc

MODELS = {
    "seas5": dict(centre="ecmwf", system="51", label="ECMWF SEAS5 seasonal (51 members)",
                  credit="Data: Copernicus C3S / ECMWF (CC BY 4.0)"),
    "cfsv2": dict(centre="ncep", system="2", label="NCEP CFSv2 seasonal (via C3S)",
                  credit="Data: NOAA/NCEP via Copernicus C3S"),
}
VARS = {   # chart: (dataset, variable, pressure level, scale to chart units)
    "t2m": ("seasonal-postprocessed-single-levels", "2m_temperature_anomaly", None, 1.0),
    "tp": ("seasonal-postprocessed-single-levels", "total_precipitation_anomalous_rate_of_accumulation", None, 86400 * 1000.0),
    "msl": ("seasonal-postprocessed-single-levels", "mean_sea_level_pressure_anomaly", None, 0.01),
    "z500": ("seasonal-postprocessed-pressure-levels", "geopotential_anomaly", "500", 1 / 9.80665),
    "sst": ("seasonal-postprocessed-single-levels", "sea_surface_temperature_anomaly", None, 1.0),
    "olr": ("seasonal-postprocessed-single-levels", "top_thermal_radiation_anomalous_rate_of_accumulation", None, -1.0),
}
LEADS = [1, 2, 3, 4, 5, 6]


def client():
    import cdsapi
    return cdsapi.Client(url=os.environ.get("CDS_API_URL", "https://cds.climate.copernicus.eu/api"),
                         key=os.environ["CDS_API_KEY"].strip(), quiet=True, progress=False)


def fetch(model, year, month, workdir):
    """Download the 4 ensemble-mean anomaly fields -> {chart: (6 x lat x lon) in chart units}, lat, lon."""
    import xarray as xr
    m = MODELS[model]; c = client(); out = {}; lat = lon = None
    for ch, (dataset, var, lev, sc) in VARS.items():
        req = dict(originating_centre=m["centre"], system=m["system"], variable=[var], product_type=["ensemble_mean"],
                   year=[f"{year}"], month=[f"{month:02d}"], leadtime_month=[str(x) for x in LEADS], data_format="grib")
        if lev: req["pressure_level"] = [lev]
        path = os.path.join(workdir, f"{model}_{ch}.grib")
        c.retrieve(dataset, req, path)
        ds = xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""})
        da = ds[list(ds.data_vars)[0]]
        mdim = next(d for d in da.dims if "month" in d.lower() or "step" in d.lower() or "lead" in d.lower())
        da = da.squeeze(drop=True).transpose(mdim, ...)
        da = da.sortby(mdim) if mdim == "forecastMonth" else da
        out[ch] = da.values.astype(np.float32) * sc
        lat, lon = da["latitude"].values, da["longitude"].values
    return out, lat, lon


def month_add(y, m, k):
    t = y * 12 + (m - 1) + k
    return t // 12, t % 12 + 1


def build(model, run, regions=None, out="out_clim", workdir=None):
    y, mo = int(run[:4]), int(run[4:6])
    workdir = workdir or tempfile.mkdtemp()
    data, lat, lon = fetch(model, y, mo, workdir)
    g = {ch: [cc.regrid(a, lat, lon) for a in arr] for ch, arr in data.items()}
    name = lambda k: dt.date(*month_add(y, mo, k - 1), 1).strftime("%b %Y")
    line = f"Start: 1 {dt.date(y, mo, 1):%b %Y} (issued 13 {dt.date(y, mo, 1):%b})   Anomaly vs the model's 1993–2016 hindcast climate"
    periods = []
    for k in LEADS:
        periods.append(dict(key=f"m{k}", title=f"{name(k)}", valid=[name(k)], line2=f"{line}   Lead month {k}",
                            fields={ch: (g[ch][k - 1], None) for ch in VARS}))
    for j, k0 in enumerate((2, 3, 4), 1):
        ks = [k0, k0 + 1, k0 + 2]
        lab = "".join(dt.date(*month_add(y, mo, k - 1), 1).strftime("%b")[0] for k in ks)
        title = f"{lab} {dt.date(*month_add(y, mo, ks[-1] - 1), 1):%Y} (3-month mean)"
        periods.append(dict(key=f"s{j}", title=title, valid=[name(ks[0]), name(ks[-1])], line2=f"{line}   Lead months {ks[0]}–{ks[-1]}",
                            fields={ch: (np.mean([g[ch][k - 1] for k in ks], axis=0), None) for ch in VARS}))
    M = MODELS[model]
    base = cc.draw_all(model, run, periods, M["label"], M["credit"], out=out, regions=regions,
                       extra=dict(init=f"{y}-{mo:02d}-01", kind="monthly"))
    return base


def newest_month(now=None):
    now = now or dt.datetime.utcnow()
    y, m = now.year, now.month
    if now.day < 13 or (now.day == 13 and now.hour < 13): y, m = month_add(y, m, -1)
    return f"{y}{m:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=list(MODELS)); ap.add_argument("--run"); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--regions")
    a = ap.parse_args()
    from publish import r2, exists
    from ec46_publish import upload
    s3 = None if a.dry_run else r2()
    run = a.run or newest_month()
    if s3 and not a.run and exists(s3, f"clim/{a.model}/{run}/manifest.json"):
        print(f"{a.model} {run} already published - nothing to do"); return
    try:
        base = build(a.model, run, a.regions.split(",") if a.regions else None)
    except Exception as e:
        print(f"{a.model} {run} not available yet ({str(e)[:300]}); will retry"); return
    if a.dry_run: print("dry run: not uploading"); return
    upload(s3, a.model, run, base, keep=6)


if __name__ == "__main__":
    main()
