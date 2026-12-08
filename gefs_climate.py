"""
gefs_climate.py — one-time job: the GEFS model's own climate for the 16–30 day outlook of the Local Forecast tab.

Source: NOAA GEFSv12 reforecast (public domain, AWS bucket noaa-gefs-retrospective), 2000–2019, every Wednesday
00 UTC run (the ones that go to 35 days), members c00, p01–p04, read with byte ranges from the .idx files.

For every run and member it works out, at the 0.5° grid points the forecast page needs (those nearest to the
land/coastal points of forecast/mask.bin):
    T1 = mean 2 m temperature, lead 366–528 h  (days 16–22)      R1 = rain total over 360–528 h
    T2 = mean 2 m temperature, lead 534–720 h  (days 23–30)      R2 = rain total over 528–720 h
Then, for each of 53 weeks of the year, from all runs started within ±17 days of that week (≈ 100 runs × 5 members
= ~500 values per point), the mean and the 33rd / 67th percentiles (tercile limits) of each.
The daily job (forecast_publish.py gefs) compares the live GEFS run with these to say warmer / near / colder than
normal and wetter / near / drier than normal, with a chance in %. Because both come from the same model at the
same lead time, the model's own error at that lead time cancels out.

    python gefs_climate.py all                  # all 20 years (~95 s each), then the 53 week files -> R2 forecast/gefs_clim/
    python gefs_climate.py year 2007 --local d/ # one year only (test); --dates N / --members N for a quick test
    add --local DIR to write to a folder instead of R2. Years are kept in /tmp/gefs_years while it runs.
"""
import argparse, datetime as dt, io, json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import eccodes

from forecast_publish import Sink, Mask, ROOT, NLON, get, log

REF = "https://noaa-gefs-retrospective.s3.amazonaws.com/GEFSv12/reforecast"
MEMBERS = ["c00", "p01", "p02", "p03", "p04"]
P1 = (366, 528)       # instants for T; rain buckets ending at these steps
P2 = (534, 720)
CLIM = ROOT + "gefs_clim/"
YEARS = range(2000, 2020)


def points05(mask):
    """0.5° grid points (GEFS grid: row 0 = 90°N, column 0 = 0°E) nearest to the kept 0.25° points.
    Returns (unique flat indices U, index into U for every kept point)."""
    j = mask.flat // NLON; i = mask.flat % NLON
    lat = 90 - 0.25 * j; lon = -180 + 0.25 * i
    j5 = np.rint((90 - lat) / 0.5).astype(int)
    i5 = (np.rint((lon % 360) / 0.5).astype(int)) % 720
    flat5 = j5 * 720 + i5
    U, inv = np.unique(flat5, return_inverse=True)
    return U, inv


def dec05(blob):
    g = eccodes.codes_new_from_message(blob)
    try:
        v = eccodes.codes_get_values(g).astype(np.float32)
        ni, nj = eccodes.codes_get(g, "Ni"), eccodes.codes_get(g, "Nj")
        lat0 = eccodes.codes_get(g, "latitudeOfFirstGridPointInDegrees"); lon0 = eccodes.codes_get(g, "longitudeOfFirstGridPointInDegrees")
    finally:
        eccodes.codes_release(g)
    if (ni, nj) != (720, 361) or abs(lat0 - 90) > 1e-6 or abs(lon0) > 1e-6:
        raise RuntimeError(f"unexpected GEFS grid {ni}x{nj} lat0={lat0} lon0={lon0}")
    return v


def split_messages(buf):
    out, pos = [], 0
    while pos < len(buf):
        if buf[pos:pos + 4] != b"GRIB": raise RuntimeError("bad GRIB stream")
        n = int.from_bytes(buf[pos + 8:pos + 16], "big")                    # GRIB2 total length
        out.append(buf[pos:pos + n]); pos += n
    return out


def one_run(init, mem, U):
    """-> array (4, len(U)) : T1, T2 (°C), R1, R2 (mm)  or None if files are missing"""
    ds = init.strftime("%Y%m%d%H")
    base = f"{REF}/{init.year}/{ds}/{mem}/Days:10-35/"
    res = {}
    for var in ("tmp_2m", "apcp_sfc"):
        u = f"{base}{var}_{ds}_{mem}.grib2"
        try:
            idx = get(u + ".idx").decode().splitlines()
        except Exception:
            return None
        offs = [int(l.split(":")[1]) for l in idx]
        def step(l):
            f = l.split(":")[5]                 # "366 hour fcst" or "360-366 hour acc fcst"
            return int(f.split()[0].split("-")[-1])
        steps = [step(l) for l in idx]
        k0, k1 = steps.index(P1[0]), steps.index(P2[1])
        end = offs[k1 + 1] - 1 if k1 + 1 < len(offs) else ""
        msgs = split_messages(get(u, (offs[k0], end)))
        vals = {s: dec05(m)[U] for s, m in zip(steps[k0:k1 + 1], msgs)}
        res[var] = vals
    t, r = res["tmp_2m"], res["apcp_sfc"]
    def avg(a, b): return np.mean([t[s] for s in range(a, b + 1, 6)], axis=0) - 273.15
    def tot(a, b): return np.sum([r[s] for s in range(a, b + 1, 6)], axis=0)
    return np.stack([avg(*P1), avg(*P2), tot(*P1), tot(*P2)]).astype(np.float32)


def wednesdays(year):
    d = dt.datetime(year, 1, 1)
    while d.weekday() != 2: d += dt.timedelta(days=1)
    while d.year == year:
        yield d; d += dt.timedelta(days=7)


def do_year(year, sink, ndates=None, nmem=None, mask=None):
    mask = mask or Mask.from_blob(sink.get(ROOT + "mask.bin"))
    U, _ = points05(mask)
    dates = list(wednesdays(year))[:ndates]
    mems = MEMBERS[:nmem]
    out = np.full((len(dates), len(mems), 4, len(U)), np.nan, np.float16)
    t0 = time.time()
    jobs = [(a, b) for a in range(len(dates)) for b in range(len(mems))]
    with ThreadPoolExecutor(6) as ex:
        for (a, b), v in zip(jobs, ex.map(lambda ab: one_run(dates[ab[0]], mems[ab[1]], U), jobs)):
            if v is not None: out[a, b] = v
            if b == len(mems) - 1: log(f"  {dates[a]:%Y-%m-%d} done ({time.time() - t0:.0f}s)")
    ok = np.isfinite(out[:, :, 0, 0]).sum()
    log(f"{year}: {ok} of {len(jobs)} runs read")
    tmp = f"/tmp/gefs_year_{year}.npy"; np.save(tmp, out)
    sink.put_file(f"{CLIM}tmp/year_{year}.npy", tmp)
    sink.put(f"{CLIM}tmp/year_{year}.json", json.dumps([d.strftime("%Y-%m-%d") for d in dates]).encode())


def do_combine(sink, tmpdir, years=YEARS):
    data, doys = [], []
    for y in years:
        p = os.path.join(tmpdir, f"{CLIM}tmp/year_{y}.npy")
        if not os.path.exists(p): log(f"missing year {y}"); continue
        data.append(np.load(p, mmap_mode="r"))
        doys.append([dt.date.fromisoformat(d).timetuple().tm_yday for d in json.load(open(p.replace(".npy", ".json")))])
    nm = data[0].shape[1]
    for w in range(53):
        centre = 1 + 7 * w + 3
        parts = []
        for a, dy in zip(data, doys):
            dd = np.abs(np.array(dy) - centre); dd = np.minimum(dd, 365 - dd)
            k = np.flatnonzero(dd <= 17)
            if len(k): parts.append(np.asarray(a[k], np.float32))
        S = np.concatenate(parts)                                    # (n, m, 4, U)
        n = S.shape[0]
        S = S.transpose(2, 0, 1, 3).reshape(4, -1, S.shape[-1])
        mean = np.nanmean(S, axis=1); q = np.nanpercentile(S, [100 / 3, 200 / 3], axis=1)
        out = np.stack([mean, q[0], q[1]], axis=1).astype(np.float32)   # (4 vars, 3 stats, U)
        tmp = f"/tmp/gefs_week_{w:02d}.npy"; np.save(tmp, out)
        sink.put_file(f"{CLIM}week_{w:02d}.npy", tmp)
        log(f"week {w:02d}: {n} runs x {nm} members")
    sink.put(f"{CLIM}info.json", json.dumps(dict(
        source="NOAA GEFSv12 reforecast, Wednesdays 00 UTC, members " + ",".join(MEMBERS[:nm]),
        years=[int(y) for y in years], npoints=int(data[0].shape[-1]),
        vars=["T1 mean 2 m temperature days 16-22 (C)", "T2 mean 2 m temperature days 23-30 (C)",
              "R1 rain total days 16-22 (mm)", "R2 rain total days 23-30 (mm)"],
        stats=["mean", "p33", "p67"], weeks="week w = runs started within 17 days of day-of-year 7w+4",
        made=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))).encode())
    log("climate done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["all", "year", "combine"])
    ap.add_argument("year", nargs="?", type=int)
    ap.add_argument("--local", default=None)
    ap.add_argument("--dates", type=int, default=None)
    ap.add_argument("--members", type=int, default=None)
    a = ap.parse_args()
    sink = Sink(a.local)
    tmpdir = "/tmp/gefs_years"; tmp = Sink(tmpdir)
    if a.what == "year":
        do_year(a.year, tmp, a.dates, a.members, Mask.from_blob(sink.get(ROOT + "mask.bin"))); return
    if a.what == "all":
        mask = Mask.from_blob(sink.get(ROOT + "mask.bin"))
        for y in YEARS:
            if os.path.exists(os.path.join(tmpdir, f"{CLIM}tmp/year_{y}.npy")): continue
            do_year(y, tmp, mask=mask)
    do_combine(sink, tmpdir)


if __name__ == "__main__":
    main()
