#!/usr/bin/env python3
"""
synoptic_model.py - ECMWF IFS analysis fields for the Global Synoptic Charts tab of globalweathercharts.com
(adapted from rsrw_model.py of the RS/RW T-phi page). They fill the gaps between observations and are the background
of the objective analysis (synoptic_oa.py).

Source: ECMWF open data (https://data.ecmwf.int/forecasts/), IFS HRES 0.25 deg, stream 'oper', runs 00/06/12/18 UTC.
For each synoptic hour the best field available is used:
   'an'   step 0 of the run of that hour          (the analysis)
   'fg6'  6-h forecast of the run 6 hours before  (first guess, used until the analysis is published)
   'fg12' 12-h forecast of the run 12 hours before
A later run replaces a first guess by the analysis as soon as ECMWF publishes it.

Fields: u, v, geopotential height, temperature, relative humidity, vertical velocity (Pa/s) and specific humidity
at 1000 ... 100 hPa; MSL pressure, 10-m wind, 2-m temperature and dew point, surface pressure and total column
water vapour (precipitable water) at the surface.
Written for the web page as two grids (int16, row-difference coded, gzip):
   g1  1.0 deg, whole globe                      global/<slot>Z/m1_<level>.gz   (kept 7 days)
   g2  0.5 deg, 40-110 E, 10 S - 45 N (India)    global/<slot>Z/m2_<level>.gz   (kept 45 days)
   global/<slot>Z/model.json  describes the fields (source, run, step, grids, variables and scales)
"""
import concurrent.futures as cf, datetime as dt, gzip, json, math, os, time

OD = "https://data.ecmwf.int/forecasts/{d:%Y%m%d}/{d:%H}z/ifs/0p25/oper/{d:%Y%m%d%H}0000-{s}h-oper-fc"
LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100]
UPPER = [('u', 0.1), ('v', 0.1), ('gh', 1.0), ('t', 0.1), ('r', 1.0), ('w', 0.001), ('q', 0.01)]   # m/s, m/s, gpm, degC, %, Pa/s, g/kg
SURF = [('msl', 0.1), ('10u', 0.1), ('10v', 0.1), ('2t', 0.1), ('2d', 0.1), ('sp', 0.1), ('tcwv', 0.1)]   # hPa, m/s, m/s, degC, degC, hPa, kg/m2
G1 = dict(lon0=-180.0, lat0=90.0, d=1.0, nx=360, ny=181)
G2 = dict(lon0=40.0, lat0=45.0, d=0.5, nx=141, ny=111)
RANK = {'an': 3, 'fg6': 2, 'fg12': 1}
KEEP_G1_DAYS, KEEP_G2_DAYS = 10, 45
LOG = print


def _session():
    import requests
    from requests.adapters import HTTPAdapter
    s = requests.Session(); s.mount('https://', HTTPAdapter(pool_connections=8, pool_maxsize=8, max_retries=2))
    return s

def candidates(slot_t):
    return [('an', slot_t, 0), ('fg6', slot_t - dt.timedelta(hours=6), 6), ('fg12', slot_t - dt.timedelta(hours=12), 12)]

def _index(S, run, step):
    r = S.get(OD.format(d=run, s=step) + '.index', timeout=60)
    if r.status_code != 200: return None
    out = []
    for ln in r.text.splitlines():
        try: out.append(json.loads(ln))
        except Exception: pass
    return out or None

def _grids(v):
    """0.25-deg global field (721 x 1440, 90N..90S, 180W..179.75E) -> (g1, g2) numpy arrays"""
    import numpy as np
    a = v.reshape(721, 1440)
    g1 = a[::4, ::4]                                                  # 181 x 360, 1 deg
    i0 = int((90 - G2['lat0']) / 0.25); j0 = int((G2['lon0'] + 180) / 0.25)
    g2 = a[i0:i0 + (G2['ny'] - 1) * 2 + 1:2, j0:j0 + (G2['nx'] - 1) * 2 + 1:2]
    return g1, g2

def _smooth(a, n=5, passes=2):
    """box smoothing over n x n points (periodic in longitude), repeated: removes the small-scale noise of MSL
    pressure over mountains so that the isobars are readable (as on manual charts)"""
    import numpy as np
    h = n // 2
    for _ in range(passes):
        b = np.concatenate([a[:, -h:], a, a[:, :h]], axis=1)
        c = np.cumsum(np.pad(b, ((0, 0), (1, 0))), axis=1); b = (c[:, n:] - c[:, :-n]) / n
        b = np.pad(b, ((h, h), (0, 0)), mode='edge')
        c = np.cumsum(np.pad(b, ((1, 0), (0, 0))), axis=0); a = (c[n:, :] - c[:-n, :]) / n
    return a

def _pack(arrs):
    import numpy as np
    out = []
    for a, sc in arrs:
        q = np.round(np.nan_to_num(a, nan=0) / sc)
        q = np.clip(q, -32767, 32767).astype(np.int16)
        q = np.diff(q, axis=1, prepend=np.zeros((q.shape[0], 1), np.int16)).astype(np.int16)   # row differences
        out.append(q.astype('<i2').tobytes())
    return gzip.compress(b''.join(out), 6)

def fetch_slot(S, run, step, log=LOG):
    """Download and decode the fields of one run/step. Returns {level or 'sfc': {var: (g1, g2)}} or None."""
    import eccodes as ec, numpy as np
    idx = _index(S, run, step)
    if not idx: return None
    want = [x for x in idx if (x.get('levtype') == 'pl' and x['param'] in dict(UPPER) and int(x.get('levelist', 0)) in LEVELS)
            or (x.get('levtype') == 'sfc' and x['param'] in dict(SURF))]
    if len(want) < len(LEVELS) * len(UPPER) + len(SURF) - 3:
        log(f"  model: {run:%d %H}Z +{step}h incomplete ({len(want)} fields)"); return None
    url = OD.format(d=run, s=step) + '.grib2'
    def get(x):
        r = S.get(url, headers={'Range': f"bytes={x['_offset']}-{x['_offset'] + x['_length'] - 1}"}, timeout=120)
        r.raise_for_status(); return x, r.content
    res = {}
    with cf.ThreadPoolExecutor(8) as ex:
        for x, b in ex.map(get, want):
            h = ec.codes_new_from_message(b)
            try:
                v = ec.codes_get_values(h)
                lon0 = ec.codes_get(h, 'longitudeOfFirstGridPointInDegrees')
            finally:
                ec.codes_release(h)
            v = v.reshape(721, 1440)
            if abs(lon0) < 1e-6: v = np.roll(v, 720, axis=1)            # grid from 0E -> from 180W
            p = x['param']
            if p in ('t', '2t', '2d'): v = v - 273.15
            if p == 'msl': v = _smooth(v / 100.0)
            if p == 'sp': v = v / 100.0
            if p == 'r': v = np.clip(v, 0, 100)
            if p == 'q': v = v * 1000.0
            lev = 'sfc' if x.get('levtype') == 'sfc' else int(x['levelist'])
            res.setdefault(lev, {})[p] = _grids(v.ravel())
    return res

def run(now, state, put, slot_has_obs, log=LOG, max_seconds=420):
    """state: dict kept in global/state.json ('model': {slot: kind}); put(web_path, bytes_or_obj).
    Returns {slot: kind} of the slots written in this run."""
    t0 = time.time(); S = _session(); done = {}
    ms = state.setdefault('model', {})
    base = now.replace(minute=0, second=0, microsecond=0)
    base -= dt.timedelta(hours=base.hour % 6)
    for back in range(0, 37, 6):                                        # the last 36 hours
        if time.time() - t0 > max_seconds: log("  model: time is up, the rest next run"); break
        st = base - dt.timedelta(hours=back); slot = st.strftime('%Y%m%d_%H')
        have = ms.get(slot)
        if have == 'an': continue
        for kind, rt, step in candidates(st):
            if have and RANK[kind] <= RANK.get(have, 0): break
            try:
                f = fetch_slot(S, rt, step, log)
            except Exception as e:
                log(f"  model {slot}: {kind} failed ({str(e)[:80]})"); f = None
            if not f: continue
            meta = {'src': 'ECMWF IFS ' + ('analysis' if kind == 'an' else f'{step}-h forecast (first guess)'),
                    'kind': kind, 'run': rt.strftime('%Y-%m-%d %H UTC'), 'step': step,
                    'grids': {'g1': G1, 'g2': G2}, 'levels': ['sfc'] + LEVELS,
                    'upper': [[n, s] for n, s in UPPER], 'surf': [[n, s] for n, s in SURF], 'delta': 1,
                    'licence': 'ECMWF open data, CC BY 4.0'}
            for lev, vs in f.items():
                names = SURF if lev == 'sfc' else UPPER
                if any(n not in vs for n, _ in names): continue
                for gi in (0, 1):
                    put(f"global/{slot}Z/m{gi + 1}_{lev}.gz", _pack([(vs[n][gi], s) for n, s in names]))
            put(f"global/{slot}Z/model.json", meta)
            ms[slot] = kind; done[slot] = kind
            state.setdefault('oa', {}).pop(slot, None)          # new background: redo the objective analysis
            log(f"  model {slot}: {meta['src']} from the {meta['run']} run")
            break
    cut = (now - dt.timedelta(days=KEEP_G2_DAYS)).strftime('%Y%m%d')
    state['model'] = {k: v for k, v in ms.items() if k[:8] >= cut}
    return done

