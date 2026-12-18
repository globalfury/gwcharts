"""Regional models: newest complete 00/12Z run -> charts -> R2.

R2 layout: reg/<model>/<YYYYMMDDHH>/<field>/<region>/<hhh>.png, reg/<model>/<run>/manifest.json (written last),
           reg/<model>/runs.json (newest first; newest 4 runs kept = 2 days)
Usage: python reg_publish.py icon-eu|hrrr|hrdps [--run YYYYMMDDHH] [--dry-run] [--steps 0,6,12]
Charts of each step are uploaded as soon as they are drawn, so a run takes about as long as drawing it.
"""
import os, json, time, argparse, datetime as dt
from concurrent.futures import ThreadPoolExecutor
import reg_fetch as rf, reg_charts as rc

KEEP = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=list(rf.MODELS)); ap.add_argument("--run"); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--steps"); ap.add_argument("--out", default="out_reg"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    M = rf.MODELS[a.model]
    run = dt.datetime.strptime(a.run, "%Y%m%d%H") if a.run else rf.latest_run(a.model)
    rk = f"{run:%Y%m%d%H}"
    s3 = None
    if not a.dry_run:
        from publish import r2, exists
        s3 = r2()
        if not a.force and exists(s3, f"reg/{a.model}/{rk}/manifest.json"):
            print(f"{a.model} {rk} already published - nothing to do"); return
    steps = [int(x) for x in a.steps.split(",")] if a.steps else M["steps"]
    t0 = time.time()
    lat, lon = rf.source_points(a.model, run)
    rc.warm_features()
    mapper = rc.Mapper(a.model, lat, lon, M["spacing_km"])
    ex = ThreadPoolExecutor(24); pending = []; prev = None; n = 0
    for s in steps:
        ts = time.time()
        f = rf.step_fields(a.model, run, s, prev); prev = f
        n += rc.draw_step(a.model, run, s, M["steps"], f, mapper, M["label"], M["credit"], a.out)
        if s3:
            base = os.path.join(a.out, "reg", a.model, rk)
            files = [os.path.join(dp, x) for dp, _, fs in os.walk(base) for x in fs if x == f"{s:03d}.png"]
            pending += [ex.submit(upload, s3, a.out, p) for p in files]
        print(f"{a.model} {rk} +{s:03d}h: {time.time() - ts:.0f}s (total {n} charts, {time.time() - t0:.0f}s)", flush=True)
    for p in pending: p.result()
    base = rc.write_manifest(a.model, run, steps, M["label"], M["credit"], a.out)
    if not s3: print("dry run: not uploading"); return
    from publish import put, get_json, BUCKET
    man = json.load(open(os.path.join(base, "manifest.json"))); man["published"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    put(s3, f"reg/{a.model}/{rk}/manifest.json", json.dumps(man), "application/json", "public, max-age=300")
    runs = sorted(set(get_json(s3, f"reg/{a.model}/runs.json", [])) | {rk}, reverse=True)
    put(s3, f"reg/{a.model}/runs.json", json.dumps(runs[:KEEP]), "application/json", "public, max-age=120")
    for old in runs[KEEP:]:
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=f"reg/{a.model}/{old}/"):
            keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            if keys: s3.delete_objects(Bucket=BUCKET, Delete={"Objects": keys, "Quiet": True})
        print(f"deleted old run {old}", flush=True)
    print(f"published {a.model} {rk}: {n} charts in {time.time() - t0:.0f}s", flush=True)


def upload(s3, root, path):
    from publish import put
    with open(path, "rb") as fh:
        put(s3, os.path.relpath(path, root).replace(os.sep, "/"), fh.read(), "image/png", "public, max-age=86400, immutable")


if __name__ == "__main__":
    main()
