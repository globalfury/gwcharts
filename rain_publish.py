"""
rain_publish.py — satellite rain layer for the Live Map (globalweathercharts.com/map).

Source: NASA GPM IMERG Early Run, half-hourly, 0.1° global (GPM_3IMERGHHE V07), from the NASA GES DISC
archive (US Government work, no copyright; needs a free NASA Earthdata login). It is a satellite
estimate (microwave + infrared), not radar, and arrives about 4–5 hours after the observation time.

For every half-hour of the last WINDOW_H hours it stores one 8-bit grey PNG, 3600 × 1800
(row 0 = 89.95°N, column 0 = 179.95°W, 0.1°):
    0        no rain (< 0.1 mm/h)
    1…126    rain rate, log scale 0.1 … 200 mm/h          rate = 0.1 · 2000^((k−1)/125)
    129…254  the same, falling as snow (probability of liquid < 50 %)   k − 128
    255      no estimate
and the totals for the last 3 h and 24 h (mm), 0 = < 0.2 mm, 1…254 log 0.2 … 1000 mm, 255 = no estimate.

R2 (bucket gwcharts):
    rain/imerg/f/<YYYYMMDDHHMM>.png        start time of the half-hour (UTC)
    rain/imerg/acc/<3h|24h>_<YYYYMMDDHHMM>.png   end time of the period
    rain/imerg/index.json                  frames, totals, encoding, grid (written last)

    python rain_publish.py                         # add new half-hours, totals, prune (the workflow)
    python rain_publish.py --local out/            # test: write to a folder, no upload
    python rain_publish.py --local out/ --files a.HDF5 b.HDF5 …   # test with files on disk
Needs EARTHDATA_USER + EARTHDATA_PASS (or EARTHDATA_TOKEN) to download, and the R2_* secrets to upload.
"""
import argparse, datetime as dt, io, json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
import urllib3.util.connection
from PIL import Image

# GitHub's runners have no IPv6 route; NASA's servers also answer on IPv6 ("Network is unreachable"). Use IPv4 only.
urllib3.util.connection.HAS_IPV6 = False
import socket as _socket
urllib3.util.connection.allowed_gai_family = lambda: _socket.AF_INET

BUCKET = os.environ.get("R2_BUCKET", "gwcharts")
PREFIX = "rain/imerg/"
ARCHIVE = "https://gpm1.gesdisc.eosdis.nasa.gov/data/GPM_L3/GPM_3IMERGHHE.07/"
URS = "urs.earthdata.nasa.gov"
WINDOW_H = int(os.environ.get("RAIN_WINDOW_H", "24"))
NX, NY, DX = 3600, 1800, 0.1
SOURCE = "NASA GPM IMERG Early Run (V07), half-hourly, 0.1°"

R_LO, R_HI, R_N = 0.1, 200.0, 125          # rain rate code 1..126
A_LO, A_HI, A_N = 0.2, 1000.0, 253         # totals code 1..254
SNOW, MISSING = 128, 255
FNAME = re.compile(r"3B-HHR-E\.MS\.MRG\.3IMERG\.(\d{8})-S(\d{6})-E(\d{6})\.\d{4}\.(V\w+)\.HDF5$")
FRAME_CACHE = "public, max-age=604800, immutable"


# ---------- encoding ----------
def enc_rate(rate, liquid):
    """rate mm/h (fill < 0), liquid % (0 = unknown) -> uint8 codes."""
    out = np.full(rate.shape, MISSING, np.uint8)
    ok = rate >= 0
    out[ok & (rate < R_LO)] = 0
    wet = ok & (rate >= R_LO)
    k = 1 + np.rint(np.log(np.minimum(rate[wet], R_HI) / R_LO) / np.log(R_HI / R_LO) * R_N)
    k = np.clip(k, 1, R_N + 1).astype(np.uint8)
    snow = (liquid[wet] > 0) & (liquid[wet] < 50)
    k[snow] += SNOW
    out[wet] = k
    return out


def dec_rate(code):
    """uint8 codes -> rate mm/h (NaN where missing)."""
    c = code.astype(np.int16)
    c = np.where((c >= SNOW + 1) & (c < MISSING), c - SNOW, c)
    r = np.where(c == 0, 0.0, R_LO * (R_HI / R_LO) ** ((c - 1) / R_N)).astype(np.float32)
    r[code == MISSING] = np.nan
    return r


def enc_acc(total, n_ok):
    out = np.full(total.shape, MISSING, np.uint8)
    ok = n_ok > 0
    out[ok & (total < A_LO)] = 0
    wet = ok & (total >= A_LO)
    k = 1 + np.rint(np.log(np.minimum(total[wet], A_HI) / A_LO) / np.log(A_HI / A_LO) * A_N)
    out[wet] = np.clip(k, 1, A_N + 1).astype(np.uint8)
    return out


def png(a):
    b = io.BytesIO()
    Image.fromarray(a, "L").save(b, "PNG", compress_level=6)
    return b.getvalue()


def unpng(data):
    return np.asarray(Image.open(io.BytesIO(data)).convert("L"))


# ---------- reading IMERG ----------
def read_imerg(data):
    """HDF5 bytes -> uint8 frame (NY, NX), row 0 = north."""
    import h5py
    with h5py.File(io.BytesIO(data), "r") as f:
        g = f["Grid"]
        p = np.asarray(g["precipitation"][0], np.float32)            # (lon 3600, lat 1800)
        liq = np.asarray(g["probabilityLiquidPrecipitation"][0]) if "probabilityLiquidPrecipitation" in g \
            else np.full(p.shape, 100, np.int16)
        lat = np.asarray(g["lat"][:])
    if p.shape != (NX, NY):
        raise ValueError(f"unexpected grid {p.shape}")
    p, liq = p.T, liq.T                                                # (lat, lon)
    if lat[0] < lat[-1]:                                               # stored south -> north
        p, liq = p[::-1], liq[::-1]
    p = np.where(np.isfinite(p), p, -1)
    return enc_rate(p, liq.astype(np.int16))


# ---------- NASA archive ----------
class NasaSession(requests.Session):
    """Keeps the Earthdata login on redirects to urs.earthdata.nasa.gov only (NASA's recipe)."""
    def rebuild_auth(self, prepared, response):
        if "Authorization" in prepared.headers:
            old, new = requests.utils.urlparse(response.request.url).hostname, requests.utils.urlparse(prepared.url).hostname
            if old != new and new != URS and old != URS:
                del prepared.headers["Authorization"]


def session():
    s = NasaSession()
    s.headers["User-Agent"] = "globalweathercharts.com rain layer"
    user, pw, tok = (os.environ.get(k, "").strip() for k in ("EARTHDATA_USER", "EARTHDATA_PASS", "EARTHDATA_TOKEN"))
    if user and pw:
        s.auth = (user, pw)
    elif tok:
        s.headers["Authorization"] = f"Bearer {tok}"
    return s


def get_listing(s, url, tries=4):
    """One archive-day listing; NASA's server sometimes drops a connection, so try a few times before failing."""
    for attempt in range(tries):
        try:
            r = s.get(url, timeout=60)
            if r.status_code < 500 or attempt == tries - 1:
                return r
            print("  retry listing", url, r.status_code, flush=True)
        except requests.exceptions.RequestException as e:
            if attempt == tries - 1:
                raise
            print("  retry listing", url, type(e).__name__, flush=True)
        time.sleep(15 * (attempt + 1))


def list_files(s, now):
    """{start datetime: url} for the archive days covering the window."""
    out = {}
    for back in range(0, WINDOW_H // 24 + 3):
        d = now - dt.timedelta(days=back)
        url = f"{ARCHIVE}{d:%Y}/{d.timetuple().tm_yday:03d}/"
        r = get_listing(s, url)
        if r.status_code == 404:
            continue
        r.raise_for_status()
        for name in set(re.findall(r'href="(3B-HHR-E[^"]+\.HDF5)"', r.text)):
            m = FNAME.match(name)
            if m:
                t = dt.datetime.strptime(m[1] + m[2], "%Y%m%d%H%M%S").replace(tzinfo=dt.timezone.utc)
                out[t] = url + name
    return out


def download(s, url):
    for attempt in range(6):
        try:
            r = s.get(url, timeout=180)
            if r.status_code == 401 or URS in r.url:
                raise SystemExit("NASA Earthdata login failed: check EARTHDATA_USER / EARTHDATA_PASS and that "
                                 "'NASA GESDISC DATA ARCHIVE' is approved in the Earthdata profile.")
            r.raise_for_status()
            if not r.content.startswith(b"\x89HDF"):
                raise ValueError("not an HDF5 file (login page?)")
            return r.content
        except SystemExit:
            raise
        except Exception as e:
            if attempt == 5:
                raise
            print("  retry", url.rsplit("/", 1)[-1], type(e).__name__); time.sleep(10 * (attempt + 1))


# ---------- storage ----------
def r2():
    import boto3
    from botocore.config import Config
    e = lambda k: os.environ[k].strip()
    return boto3.client("s3", endpoint_url=f"https://{e('R2_ACCOUNT_ID')}.r2.cloudflarestorage.com",
                        aws_access_key_id=e("R2_ACCESS_KEY_ID"), aws_secret_access_key=e("R2_SECRET_ACCESS_KEY"),
                        region_name="auto", config=Config(retries={"max_attempts": 8, "mode": "adaptive"},
                                                          max_pool_connections=16))


class Sink:
    """R2, or a local folder for tests."""
    def __init__(self, local=None):
        self.local, self.s3 = local, (None if local else r2())

    def put(self, key, body, ctype, cache):
        if self.local:
            p = os.path.join(self.local, key); os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "wb").write(body); return
        self.s3.put_object(Bucket=BUCKET, Key=key, Body=body, ContentType=ctype, CacheControl=cache)

    def get(self, key):
        try:
            if self.local:
                return open(os.path.join(self.local, key), "rb").read()
            return self.s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()
        except Exception:
            return None

    def keys(self, prefix):
        if self.local:
            d = os.path.join(self.local, prefix)
            return [prefix + x for x in os.listdir(d)] if os.path.isdir(d) else []
        out, tok = [], None
        while True:
            kw = dict(Bucket=BUCKET, Prefix=prefix)
            if tok: kw["ContinuationToken"] = tok
            r = self.s3.list_objects_v2(**kw)
            out += [o["Key"] for o in r.get("Contents", [])]
            if not r.get("IsTruncated"): break
            tok = r["NextContinuationToken"]
        return out

    def delete(self, keys):
        if not keys: return
        if self.local:
            for k in keys:
                try: os.remove(os.path.join(self.local, k))
                except OSError: pass
            return
        for i in range(0, len(keys), 1000):
            self.s3.delete_objects(Bucket=BUCKET, Delete={"Objects": [{"Key": k} for k in keys[i:i + 1000]], "Quiet": True})


def tkey(t):
    return t.strftime("%Y%m%d%H%M")


def totals(frames, hours, end):
    """Sum of the half-hourly rates (mm) of the frames starting in [end - hours, end)."""
    sel = [(t, a) for t, a in frames.items() if end - dt.timedelta(hours=hours) <= t < end]
    tot = np.zeros((NY, NX), np.float32); n = np.zeros((NY, NX), np.uint8)
    for _, a in sel:
        r = dec_rate(a); ok = np.isfinite(r)
        tot[ok] += r[ok] * 0.5; n += ok
    full = hours * 2
    # scale up where a few half-hours had no estimate (at least 2/3 present), else mark missing
    scale = np.where(n > 0, full / np.maximum(n, 1), 0).astype(np.float32)
    tot = np.where(n >= max(1, full * 2 // 3), tot * scale, tot)
    n = np.where(n >= max(1, full * 2 // 3), n, 0)
    return enc_acc(tot, n), len(sel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", help="write to this folder instead of R2 (test)")
    ap.add_argument("--files", nargs="*", help="IMERG HDF5 files on disk instead of downloading (test)")
    a = ap.parse_args()
    sink = Sink(a.local)
    now = dt.datetime.now(dt.timezone.utc)

    old = json.loads(sink.get(PREFIX + "index.json") or b"{}")
    have = {f["t"] for f in old.get("frames", [])}

    # what NASA has
    s = session()
    if a.files:
        avail = {}
        for p in a.files:
            m = FNAME.match(os.path.basename(p))
            avail[dt.datetime.strptime(m[1] + m[2], "%Y%m%d%H%M%S").replace(tzinfo=dt.timezone.utc)] = p
    else:
        avail = list_files(s, now)
    if not avail:
        raise SystemExit("no IMERG Early files found")
    newest = max(avail)
    start = newest - dt.timedelta(hours=WINDOW_H) + dt.timedelta(minutes=30)
    want = sorted(t for t in avail if t >= start)
    todo = [t for t in want if tkey(t) not in have]
    MAX_NEW = int(os.environ.get("RAIN_MAX_NEW", "16"))   # at most this many downloads per run (first runs fill the day in steps)
    if len(todo) > MAX_NEW:
        todo = sorted(todo)[-MAX_NEW:]
    print(f"NASA newest {newest:%Y-%m-%d %H:%M} UTC ({(now - newest).total_seconds() / 3600:.1f} h ago); "
          f"window {len(want)} half-hours, {len(todo)} new")

    if not todo and old.get("latest") == tkey(newest):
        print("nothing new"); return

    frames = {}

    def fetch(t):
        # one half-hour; a failure skips only this half-hour (the next run tries it again)
        src = avail[t]
        try:
            data = open(src, "rb").read() if a.files else download(s, src)
            arr = read_imerg(data)
            sink.put(f"{PREFIX}f/{tkey(t)}.png", png(arr), "image/png", FRAME_CACHE)
            return t, arr
        except SystemExit:
            raise
        except Exception as e:
            print("  SKIPPED", tkey(t), type(e).__name__, str(e)[:160])
            return t, None

    def reuse(t):
        b = sink.get(f"{PREFIX}f/{tkey(t)}.png")
        return t, (unpng(b) if b else None)

    skipped = 0
    with ThreadPoolExecutor(2) as ex:
        for t, arr in ex.map(fetch, sorted(todo, reverse=True)):     # newest first
            if arr is None:
                skipped += 1; continue
            frames[t] = arr; print("  new", tkey(t))
        for t, arr in ex.map(reuse, [t for t in want if t not in frames]):
            if arr is not None: frames[t] = arr
    if not frames:
        raise SystemExit("no half-hour could be downloaded from NASA this time")

    newest = max(frames)                      # newest half-hour actually on hand
    # totals ending at the end of the newest half-hour
    end = newest + dt.timedelta(minutes=30)
    acc = {}
    for h in (3, 24):
        if h > WINDOW_H: continue
        arr, n = totals(frames, h, end)
        k = f"acc/{h}h_{tkey(end)}.png"
        sink.put(PREFIX + k, png(arr), "image/png", FRAME_CACHE)
        acc[f"{h}h"] = {"end": tkey(end), "f": k, "n": n, "of": h * 2}
        print(f"  total {h} h from {n} of {h * 2} half-hours")

    ts = sorted(frames)
    index = {
        "source": SOURCE, "made": now.strftime("%Y-%m-%dT%H:%MZ"), "latest": tkey(newest),
        "frames": [{"t": tkey(t), "f": f"f/{tkey(t)}.png"} for t in ts],
        "acc": acc,
        "grid": {"nx": NX, "ny": NY, "lon0": -180 + DX / 2, "lat0": 90 - DX / 2, "dx": DX},
        "enc": {"rate": {"lo": R_LO, "hi": R_HI, "n": R_N, "snow": SNOW, "missing": MISSING},
                "acc": {"lo": A_LO, "hi": A_HI, "n": A_N, "missing": MISSING}},
    }
    sink.put(PREFIX + "index.json", json.dumps(index, separators=(",", ":")).encode(), "application/json",
             "public, max-age=60")
    print("index:", len(ts), "frames,", ts[0].strftime("%d %H:%M"), "to", ts[-1].strftime("%d %H:%M"), "UTC")

    # prune: frames and totals more than 2 h older than what the index now lists
    # (pages that still hold the previous index can finish loading)
    cut = tkey(start - dt.timedelta(hours=2)); cut_acc = tkey(end - dt.timedelta(hours=2))
    stamp = lambda k: re.findall(r"(\d{12})\.png$", k)
    old_keys = [k for k in sink.keys(PREFIX + "f/") if stamp(k) and stamp(k)[0] < cut] + \
               [k for k in sink.keys(PREFIX + "acc/") if stamp(k) and stamp(k)[0] < cut_acc]
    sink.delete(old_keys)
    if old_keys: print("deleted", len(old_keys), "old files")
    if skipped: print(skipped, "half-hours skipped this time; the next run tries them again")


if __name__ == "__main__":
    main()
