"""
era5_normals.py — one-time job: ERA5 climatology (daily normal maximum and minimum 2 m temperature) for the
Local Forecast tab.

Source: ERA5 reanalysis (Copernicus Climate Change Service / ECMWF), daily maximum and minimum 2 m temperature
on the 0.25° grid as published by Google WeatherBench2 (public, no account):
  gs://weatherbench2/datasets/era5_daily/1959-2023_01_10-full_37-1h-0p25deg-chunk-1-s2s.zarr
  (daily max / min of the hourly ERA5 values over each UTC day).
Years 1991–2020: 10,958 days x 2 fields, ~2.2 MB each (~48 GB read once; nothing of it is stored).

For every kept point of forecast/mask.bin:
  - average of each day of the year over the 30 years (29 February from the 7 leap years),
  - smoothed over the year with a mean + 3 harmonics fit (the usual way to make daily normals),
  - the season limits: the coldest third of the year's normal minimum (33rd percentile of the 366 values) and the
    warmest third of the normal maximum (67th percentile).
Output in R2:
  forecast/era5/normals_pt.bin   point-major, int16 °C x10: 366 normal max, 366 normal min, min-p33, max-p67 (734 per point)
  forecast/era5/normals_day.bin  day-major,   int16 °C x10: [366 days][max, min][points] (for the ENS job)
  forecast/era5/info.json

    python era5_normals.py             # needs forecast/mask.bin in R2; ~30–60 min
    python era5_normals.py --local d/  # write to a folder
"""
import argparse, datetime as dt, json, os, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import numcodecs

from forecast_publish import Sink, Mask, ROOT, NLON, log, get

B = "https://storage.googleapis.com/weatherbench2/datasets/era5_daily/1959-2023_01_10-full_37-1h-0p25deg-chunk-1-s2s.zarr/"
EPOCH = dt.date(1959, 1, 1)
OUT = ROOT + "era5/"


def doy366(d):
    """day of year on a 366-day calendar (29 Feb = 60; 1 Mar = 61 in every year)"""
    n = d.timetuple().tm_yday
    leap = d.year % 4 == 0 and (d.year % 100 != 0 or d.year % 400 == 0)
    return n if (leap or n < 60) else n + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", default=None)
    ap.add_argument("--years", default="1991-2020")
    a = ap.parse_args()
    sink = Sink(a.local)
    mask = Mask.from_blob(sink.get(ROOT + "mask.bin"))
    j = mask.flat // NLON; i = mask.flat % NLON
    flat_era = j * NLON + (i + NLON // 2) % NLON           # ERA5 grid starts at 0°E, ours at 180°W
    meta = json.loads(get(B + ".zmetadata"))["metadata"]
    codec = numcodecs.get_codec(meta["2m_temperature_max/.zarray"]["compressor"])
    y0, y1 = (int(x) for x in a.years.split("-"))
    days = [dt.date(y0, 1, 1) + dt.timedelta(k) for k in range((dt.date(y1, 12, 31) - dt.date(y0, 1, 1)).days + 1)]
    n = mask.n
    S = {"max": np.zeros((366, n), np.float32), "min": np.zeros((366, n), np.float32)}
    C = np.zeros(366, np.int32)
    lock = threading.Lock()

    def one(d):
        k = (d - EPOCH).days
        out = {}
        for v in ("max", "min"):
            raw = get(B + f"2m_temperature_{v}/{k}.0.0")
            x = np.frombuffer(codec.decode(raw), np.float32)
            out[v] = x[flat_era] - np.float32(273.15)
        return d, out

    t0 = time.time()
    with ThreadPoolExecutor(16) as ex:
        for m, (d, out) in enumerate(ex.map(one, days)):
            q = doy366(d) - 1
            S["max"][q] += out["max"]; S["min"][q] += out["min"]; C[q] += 1
            if m % 365 == 0: log(f"  {d} ({m} of {len(days)} days, {time.time() - t0:.0f}s)")
    # mean + 3 harmonics over the 366-day year, in blocks of points (memory)
    t = 2 * np.pi * np.arange(366) / 366.0
    X = np.column_stack([np.ones(366)] + [f(h * t) for h in (1, 2, 3) for f in (np.cos, np.sin)])
    P = (X @ np.linalg.pinv(X)).astype(np.float32)          # projection onto the smooth curves (366 x 366)
    q = lambda x: np.clip(np.rint(x * 10), -32767, 32767).astype("<i2")
    dy = np.empty((366, 2, n), "<i2"); lim = np.empty((2, n), "<i2")
    for a0 in range(0, n, 50000):
        a1 = min(n, a0 + 50000)
        for k, v in enumerate(("max", "min")):
            nm = P @ (S[v][:, a0:a1] / C[:, None].astype(np.float32))
            dy[:, k, a0:a1] = q(nm)
            lim[k, a0:a1] = q(np.percentile(nm, 200 / 3 if v == "max" else 100 / 3, axis=0))
    del S
    tmp = "/tmp/era5_day.bin"; dy.tofile(tmp); sink.put_file(OUT + "normals_day.bin", tmp)
    pt = np.empty((n, 734), "<i2")
    pt[:, :366] = dy[:, 0, :].T; pt[:, 366:732] = dy[:, 1, :].T; pt[:, 732] = lim[1]; pt[:, 733] = lim[0]
    del dy
    tmp = "/tmp/era5_pt.bin"; pt.tofile(tmp); sink.put_file(OUT + "normals_pt.bin", tmp)
    sink.put(OUT + "info.json", json.dumps(dict(
        source="ERA5 (Copernicus Climate Change Service / ECMWF) daily max/min 2 m temperature, via Google WeatherBench2 era5_daily 0.25°",
        years=a.years, days=len(days), smoothing="mean + 3 harmonics over a 366-day year", n=int(n),
        point_record=["366 normal max", "366 normal min", "normal-min 33rd percentile", "normal-max 67th percentile"],
        scale=10, made=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))).encode())
    log(f"ERA5 normals done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
