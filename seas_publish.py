"""Seasonal forecasts: ECMWF SEAS5 and NCEP CFSv2 monthly ensemble-mean anomalies from the Copernicus Climate Data
Store (C3S multi-system, "Seasonal forecast anomalies"). C3S computes the anomalies against each system's own
hindcast climate (1993-2016). New forecasts appear on the 13th of each month; lead month 1 is the start month.

The CDS queues requests (40-80 min waits are common) and asks users to send them one at a time, so this script
never waits: each run of the workflow advances one step and stops.
  1. if a request is waiting at the CDS -> check it; when it has finished, download it
  2. if nothing is waiting and a file is still needed -> send ONE request (an identical request already on the
     account, e.g. from an earlier run, is reused instead of sending a new one)
  3. when both files of a model are in -> draw the charts and publish
State lives in R2: clim/seasonal/state.json (request IDs) and clim/seasonal/<model>_<run>_<part>.grib (downloads).

Charts: 2 m temperature, precipitation, MSLP, 500 hPa height, SST and OLR anomalies for lead months 1-6,
plus 3-month means (months 2-4, 3-5, 4-6).
R2 layout:  clim/<seas5|cfsv2>/<YYYYMM>/<chart>/<region>/<m1..m6|s1..s3>.png, .../manifest.json, clim/<model>/runs.json
Usage: python seas_publish.py [seas5|cfsv2|all] [--run YYYYMM] [--dry-run --local DIR]
Needs CDS_API_KEY (Climate Data Store personal access token) besides the R2 secrets.
"""
import os, io, json, time, argparse, datetime as dt, tempfile, urllib.request, urllib.error
import numpy as np

API = "https://cds.climate.copernicus.eu/api/retrieve/v1"
MODELS = {
    "seas5": dict(centre="ecmwf", system="51", label="ECMWF SEAS5 seasonal (51 members)",
                  credit="Data: Copernicus C3S / ECMWF (CC BY 4.0)"),
    "cfsv2": dict(centre="ncep", system="2", label="NCEP CFSv2 seasonal (via C3S)",
                  credit="Data: NOAA/NCEP via Copernicus C3S"),
}
SL_VARS = ["2m_temperature_anomaly", "total_precipitation_anomalous_rate_of_accumulation", "mean_sea_level_pressure_anomaly",
           "sea_surface_temperature_anomaly", "top_thermal_radiation_anomalous_rate_of_accumulation"]
# words in the GRIB parameter name -> (chart, scale to chart units)
def which(da):
    """Chart name and scale for a CDS anomaly field, from its GRIB parameter name and units."""
    n = (da.attrs.get("GRIB_name") or da.attrs.get("long_name") or "").lower()
    u = (da.attrs.get("GRIB_units") or da.attrs.get("units") or "").replace(" ", "")
    if "anomal" not in n: return None
    if "geopotential" in n: return "z500", 1 / 9.80665
    if "sea surface temperature" in n: return "sst", 1.0
    if "2 metre temperature" in n or "2m temperature" in n: return "t2m", 1.0
    if "sea level pressure" in n: return "msl", 0.01
    if "precipitation" in n: return "tp", 86400.0 if u.startswith("kg") else 86400 * 1000.0
    if "thermal" in n or "long-wave" in n or "longwave" in n: return "olr", -1.0
    return None
CHARTS = ["t2m", "tp", "msl", "z500", "sst", "olr"]
LEADS = [1, 2, 3, 4, 5, 6]


def request(model, part, run):
    m = MODELS[model]
    r = dict(originating_centre=m["centre"], system=m["system"], product_type=["ensemble_mean"],
             year=[run[:4]], month=[run[4:6]], leadtime_month=[str(x) for x in LEADS], data_format="grib")
    if part == "sl":
        return "seasonal-postprocessed-single-levels", dict(r, variable=list(SL_VARS))
    return "seasonal-postprocessed-pressure-levels", dict(r, variable=["geopotential_anomaly"], pressure_level=["500"])


# ------------------------------------------------------------------ CDS API (plain HTTP)
def cds(path, data=None):
    req = urllib.request.Request(API + path, data=json.dumps(data).encode() if data is not None else None,
                                 headers={"PRIVATE-TOKEN": os.environ["CDS_API_KEY"].strip(), "Content-Type": "application/json",
                                          "User-Agent": "gwcharts"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def norm(req):
    return json.dumps({k: (sorted(v) if isinstance(v, list) else v) for k, v in req.items()}, sort_keys=True)


def find_existing(dataset, req):
    """An identical request already on the account (waiting, running or finished in the last days)."""
    want = norm(req)
    try:
        jobs = cds("/jobs?limit=50").get("jobs", [])
    except Exception:
        return None
    for j in jobs:
        if j.get("processID") != dataset or j.get("status") not in ("accepted", "running", "successful"):
            continue
        try:
            ids = cds(f"/jobs/{j['jobID']}?request=true").get("metadata", {}).get("request", {}).get("ids", {})
        except Exception:
            continue
        if norm(ids) == want:
            return j["jobID"]
    return None


def submit(dataset, req):
    jid = find_existing(dataset, req)
    if jid:
        print(f"  reusing request {jid} already on the account", flush=True); return jid
    j = cds(f"/processes/{dataset}/execution", {"inputs": req})
    print(f"  sent request {j['jobID']} ({dataset})", flush=True)
    return j["jobID"]


def download(jid):
    href = cds(f"/jobs/{jid}/results")["asset"]["value"]["href"]
    with urllib.request.urlopen(urllib.request.Request(href, headers={"User-Agent": "gwcharts"}), timeout=600) as r:
        return r.read()


# ------------------------------------------------------------------ reading and drawing
def read_grib(blobs):
    """GRIB bytes (single + pressure levels) -> {chart: 6 x lat x lon in chart units}, lat, lon."""
    import xarray as xr
    out, lat, lon = {}, None, None
    with tempfile.TemporaryDirectory() as d:
        for i, b in enumerate(blobs):
            p = os.path.join(d, f"{i}.grib"); open(p, "wb").write(b)
            for ds in __import__("cfgrib").open_datasets(p, backend_kwargs={"indexpath": ""}):
                for v in ds.data_vars:
                    hit = which(ds[v])
                    if not hit: continue
                    ch, sc = hit
                    da = ds[v].squeeze(drop=True)
                    sdim = next(x for x in da.dims if x in ("step", "forecastMonth"))
                    da = da.sortby(sdim).transpose(sdim, "latitude", "longitude")
                    out[ch] = da.values.astype(np.float32) * sc
                    lat, lon = da["latitude"].values, da["longitude"].values
    missing = [c for c in CHARTS if c not in out]
    if missing: raise RuntimeError(f"fields missing from the CDS files: {missing}")
    return out, lat, lon


def month_add(y, m, k):
    t = y * 12 + (m - 1) + k
    return t // 12, t % 12 + 1


def build(model, run, blobs, regions=None, out="out_clim"):
    import clim_charts as cc
    y, mo = int(run[:4]), int(run[4:6])
    data, lat, lon = read_grib(blobs)
    g = {ch: [cc.regrid(a, lat, lon) for a in data[ch]] for ch in CHARTS}
    name = lambda k: dt.date(*month_add(y, mo, k - 1), 1).strftime("%b %Y")
    line = f"Start: 1 {dt.date(y, mo, 1):%b %Y} (issued 13 {dt.date(y, mo, 1):%b})   Anomaly vs the model's 1993–2016 hindcast climate"
    periods = []
    for k in LEADS:
        periods.append(dict(key=f"m{k}", title=f"{name(k)}", valid=[name(k)], line2=f"{line}   Lead month {k}",
                            fields={ch: (g[ch][k - 1], None) for ch in CHARTS}))
    for j, k0 in enumerate((2, 3, 4), 1):
        ks = [k0, k0 + 1, k0 + 2]
        lab = "".join(dt.date(*month_add(y, mo, k - 1), 1).strftime("%b")[0] for k in ks)
        title = f"{lab} {dt.date(*month_add(y, mo, ks[-1] - 1), 1):%Y} (3-month mean)"
        periods.append(dict(key=f"s{j}", title=title, valid=[name(ks[0]), name(ks[-1])], line2=f"{line}   Lead months {ks[0]}–{ks[-1]}",
                            fields={ch: (np.mean([g[ch][k - 1] for k in ks], axis=0), None) for ch in CHARTS}))
    M = MODELS[model]
    return cc.draw_all(model, run, periods, M["label"], M["credit"], out=out, regions=regions,
                       extra=dict(init=f"{y}-{mo:02d}-01", kind="monthly"))


def newest_month(now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    y, m = now.year, now.month
    if now.day < 13 or (now.day == 13 and now.hour < 13): y, m = month_add(y, m, -1)
    return f"{y}{m:02d}"


# ------------------------------------------------------------------ one step of the state machine
def step(models, run, s3, local=None):
    from publish import exists, put, get_json
    getb = (lambda k: open(os.path.join(local, k.replace("/", "_")), "rb").read()) if local else None
    state = get_json(s3, "clim/seasonal/state.json", {}) if s3 else (json.load(open(os.path.join(local, "state.json"))) if local and os.path.exists(os.path.join(local, "state.json")) else {})

    def save():
        if s3: put(s3, "clim/seasonal/state.json", json.dumps(state, indent=1), "application/json", "no-store")
        elif local: json.dump(state, open(os.path.join(local, "state.json"), "w"), indent=1)

    def have(key):
        if s3: return exists(s3, key)
        return local and os.path.exists(os.path.join(local, key.replace("/", "_")))

    def store(key, b):
        if s3: put(s3, key, b, "application/octet-stream", "no-store")
        else: open(os.path.join(local, key.replace("/", "_")), "wb").write(b)

    def load(key):
        if s3: return s3.get_object(Bucket=__import__("publish").BUCKET, Key=key)["Body"].read()
        return getb(key)

    # 1. a request waiting at the CDS?
    w = state.get("waiting")
    if w:
        st = cds(f"/jobs/{w['job']}").get("status")
        age = (time.time() - w["sent"]) / 3600
        print(f"waiting request {w['job']} ({w['model']} {w['run']} {w['part']}): {st}, sent {age:.1f} h ago", flush=True)
        if st == "successful":
            store(w["key"], download(w["job"])); state.pop("waiting"); save()
        elif st in ("failed", "rejected", "dismissed", "deleted") or age > 48:
            print("  giving up on this request; a new one will be sent next time", flush=True); state.pop("waiting"); save()
        else:
            return                                  # still queued or running: try again next run
    # 2./3. work through the models in order
    for model in models:
        if s3 and exists(s3, f"clim/{model}/{run}/manifest.json"):
            print(f"{model} {run}: already published", flush=True); continue
        keys = {p: f"clim/seasonal/{model}_{run}_{p}.grib" for p in ("sl", "pl")}
        need = [p for p in ("sl", "pl") if not have(keys[p])]
        if need:
            p = need[0]
            dataset, req = request(model, p, run)
            try:
                jid = submit(dataset, req)
            except urllib.error.HTTPError as e:
                print(f"{model} {run} not available yet or refused: HTTP {e.code} {e.read()[:300]!r}", flush=True); return
            state["waiting"] = dict(job=jid, model=model, run=run, part=p, key=keys[p], sent=time.time()); save()
            return                                  # one request at a time
        print(f"{model} {run}: both files in, drawing charts", flush=True)
        base = build(model, run, [load(keys["sl"]), load(keys["pl"])])
        if s3:
            from ec46_publish import upload
            upload(s3, model, run, base, keep=6)
            for k in keys.values():
                s3.delete_object(Bucket=__import__("publish").BUCKET, Key=k)
        continue                                    # next model: send its first request in the same run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="all", choices=["all"] + list(MODELS)); ap.add_argument("--run")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--local", help="with --dry-run: folder for state and downloads")
    a = ap.parse_args()
    if not os.environ.get("CDS_API_KEY"):
        print("CDS_API_KEY not set - skipping seasonal models"); return
    models = list(MODELS) if a.model == "all" else [a.model]
    run = a.run or newest_month()
    s3 = None
    if not a.dry_run:
        from publish import r2
        s3 = r2()
    elif a.local:
        os.makedirs(a.local, exist_ok=True)
    step(models, run, s3, a.local)


if __name__ == "__main__":
    main()
