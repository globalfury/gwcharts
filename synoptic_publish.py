#!/usr/bin/env python3
"""
synoptic_publish.py - data for the Global Synoptic Charts tab (globalweathercharts.com/synoptic). Open data only.

Every run (hourly, .github/workflows/synoptic.yml):
  1. downloads the WMO GTS files that arrived at NOAA's NWS Telecommunication Gateway since the previous run
     (radiosonde, pilot balloon, SYNOP, ship, buoy, aircraft; text and BUFR) and the hourly METAR collectives,
     decodes them (synoptic_obs.py) and merges them into one JSON file per synoptic hour and kind;
  2. adds the ECMWF IFS analysis fields (ECMWF open data, CC BY 4.0) of the last 36 hours, or the 6/12-h
     first guess until the analysis is published (synoptic_model.py);
  3. makes the objective analysis (observations blended into the IFS field, synoptic_oa.py) for every 00/06/12/18
     UTC hour whose fields or observations changed;
  4. keeps the whole globe 10 days and the India region (40-110 E, 10 S - 45 N) 45 days.

R2 (bucket gwcharts), prefix synoptic/ (served by the Worker gwcharts-synoptic as /synoptic/data/...):
  index.json  state.json  base.json  names.json
  <YYYYMMDD_HH>Z/ua.json sf.json ac.json         observations (same format as the RS/RW page's global/ files)
  <YYYYMMDD_HH>Z/model.json m1_<lev>.gz m2_<lev>.gz   ECMWF IFS fields, 1 deg world / 0.5 deg India
  <YYYYMMDD_HH>Z/oa.json o1_<lev>.gz o2_<lev>.gz      objective analysis, same layout

Needs R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY (same secrets as the other jobs), or --local DIR.
"""
import argparse, datetime as dt, json, os, re, time, warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
import synoptic_obs as O

PREFIX = 'synoptic/'
BASE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'synoptic_base.json')
KEEP_DAYS, KEEP_REGION_DAYS, KEEP_WORLD_FIELDS_DAYS = 10, 45, 10
REGION = (40, 110, -10, 45)
MAX_SECONDS = 1500
LOG = print


# ------------------------------------------------------------------ storage: R2 or a local folder
class Store:
    def __init__(self, local=None):
        self.local = local; self.cache = {}
        if not local:
            import boto3
            from botocore.config import Config
            e = os.environ.__getitem__
            self.s3 = boto3.client('s3', endpoint_url=f"https://{e('R2_ACCOUNT_ID')}.r2.cloudflarestorage.com",
                                   aws_access_key_id=e('R2_ACCESS_KEY_ID'), aws_secret_access_key=e('R2_SECRET_ACCESS_KEY'),
                                   region_name='auto', config=Config(retries={'max_attempts': 5}))
            self.bucket = os.environ.get('R2_BUCKET', 'gwcharts')

    def get(self, key):
        key = PREFIX + key
        if key in self.cache: return self.cache[key]
        try:
            if self.local:
                p = os.path.join(self.local, key)
                return open(p, 'rb').read() if os.path.exists(p) else None
            return self.s3.get_object(Bucket=self.bucket, Key=key)['Body'].read()
        except Exception as e:
            if 'NoSuchKey' in str(e) or '404' in str(e): return None
            raise

    def get_json(self, key):
        b = self.get(key)
        return json.loads(b) if b else None

    def put(self, key, obj, cache='public, max-age=300'):
        body = obj if isinstance(obj, bytes) else json.dumps(obj, separators=(',', ':')).encode()
        ctype = 'application/octet-stream' if key.endswith('.gz') else 'application/json'
        key = PREFIX + key; self.cache[key] = body
        if self.local:
            p = os.path.join(self.local, key); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, 'wb').write(body); return
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=body, ContentType=ctype, CacheControl=cache)

    def keys(self):
        if self.local:
            root = os.path.join(self.local, PREFIX); out = []
            for d, _, fs in os.walk(root):
                for f in fs: out.append(os.path.relpath(os.path.join(d, f), root).replace(os.sep, '/'))
            return out
        out = []; tok = None
        while True:
            kw = dict(Bucket=self.bucket, Prefix=PREFIX)
            if tok: kw['ContinuationToken'] = tok
            r = self.s3.list_objects_v2(**kw)
            out += [o['Key'][len(PREFIX):] for o in r.get('Contents', [])]
            if not r.get('IsTruncated'): return out
            tok = r['NextContinuationToken']

    def delete(self, keys):
        if not keys: return
        if self.local:
            for k in keys:
                try: os.remove(os.path.join(self.local, PREFIX + k))
                except OSError: pass
            return
        for i in range(0, len(keys), 1000):
            self.s3.delete_objects(Bucket=self.bucket, Delete={'Objects': [{'Key': PREFIX + k} for k in keys[i:i + 1000]]})


# ------------------------------------------------------------------ helpers
def cut(days, now): return (now - dt.timedelta(days=days)).strftime('%Y%m%d')

def in_region(v): return REGION[0] <= v[1] <= REGION[1] and REGION[2] <= v[0] <= REGION[3]

def names_and_positions(st, now, log=LOG):
    """WMO (NOAA isd-history) and ICAO (AWC) station positions and names, refreshed weekly."""
    doc = st.get_json('names.json') or {}
    if doc.get('_t', '') < (now - dt.timedelta(days=7)).isoformat() or not doc.get('icao'):
        try:
            import csv, io
            r = O.session().get(O.ISD_HISTORY, timeout=120); r.raise_for_status(); best = {}
            for row in csv.DictReader(io.StringIO(r.text)):
                u = row.get('USAF', '')
                if not re.fullmatch(r'\d{5}0', u) or u.startswith('99'): continue
                la, lo = O.num(row.get('LAT')), O.num(row.get('LON'))
                if la is None or lo is None or (la == 0 and lo == 0): continue
                idx, end = u[:5], row.get('END', '')
                if idx not in best or end > best[idx][0]:
                    best[idx] = (end, round(la, 2), round(lo, 2), (row.get('STATION NAME') or '').title()[:28], row.get('CTRY', ''))
            wmo = {k: [v[1], v[2], v[3], v[4]] for k, v in best.items()}
            for k, (la, lo) in O.COORDS.items():
                if k in wmo: wmo[k][0], wmo[k][1] = la, lo
                else: wmo[k] = [la, lo, '', 'IN']
            wmo.setdefault('43086', [18.77, 79.43, 'Ramagundam', 'IN'])
            try: icao = O.awc_stations_full()
            except Exception as e:
                log(f"  METAR station list not read ({str(e)[:80]})"); icao = doc.get('icao', {})
            doc = {'_t': now.isoformat(), 'wmo': wmo, 'icao': icao}
            st.put('names.json', doc, cache='public, max-age=86400')
            log(f"  station lists refreshed: {len(wmo)} WMO, {len(icao)} ICAO")
        except Exception as e:
            log(f"  station lists not refreshed ({str(e)[:80]})")
    return ({k: (v[0], v[1]) for k, v in (doc.get('wmo') or {}).items()},
            {k: (v[0], v[1]) for k, v in (doc.get('icao') or {}).items()})


def merge_ua(old, new):
    for sid, e in new.items():
        o = old.get(sid)
        if not o: old[sid] = e; continue
        if e[2] == 'T' and o[2] in 'PB': o[2] = 'T'
        o[0], o[1] = e[0], e[1]
        for L, v in e[3].items():
            w = o[3].get(L)
            o[3][L] = v if not w else [a if a is not None else b for a, b in zip(v, w)]
    return old


# ------------------------------------------------------------------ main
def run(st, oa_hours=48, log=LOG):
    import synoptic_model as M, synoptic_oa as A
    t0 = time.time(); now = dt.datetime.utcnow()
    state = st.get_json('state.json') or {}
    index = st.get_json('index.json') or {}
    if state.get('base') != 'b1' or st.get('base.json') is None:
        st.put('base.json', open(BASE_FILE, 'rb').read(), cache='public, max-age=86400'); state['base'] = 'b1'
    wmo_pos, icao_pos = names_and_positions(st, now, log)
    # 1. gateway files and METAR
    raw = O.fetch_new(state.setdefault('lst', {}), now, log=log)
    B = O.decode_all(raw, now, O.decode_synop, wmo_pos, log=log) if raw else {}
    md = state.setdefault('metar', {})
    for back in range(0, 22, 3):
        t = (now - dt.timedelta(minutes=50, hours=back)).replace(minute=0, second=0, microsecond=0)
        t -= dt.timedelta(hours=t.hour % 3); s = t.strftime('%Y%m%d_%H')
        if md.get(s, 0) >= 2: continue
        try:
            recs = O.metar_cycle(t.hour, t, icao_pos, O.metar_decode, log)
            sf = B.setdefault(s, {'ua': {}, 'sf': {}, 'ac': {}})['sf']
            for ic, r in recs.items(): sf['M' + ic] = O._sf(r, 'M')
            if recs: md[s] = md.get(s, 0) + (1 if (now - t).total_seconds() < 4 * 3600 else 2)
        except Exception as e:
            log(f"  METAR {s}: {str(e)[:80]}")
    state['metar'] = {k: v for k, v in md.items() if k[:8] >= cut(KEEP_DAYS, now)}
    slots = dict(index.get('slots') or {})
    obs_cache = {}
    for s in sorted(B):
        if s[:8] < cut(KEEP_DAYS, now) or s > (now + dt.timedelta(hours=3)).strftime('%Y%m%d_%H'): continue
        info = slots.setdefault(s, {})
        for k in ('ua', 'sf', 'ac'):
            new = B[s].get(k) or {}
            if not new: continue
            old = st.get_json(f'{s}Z/{k}.json') or {}
            if k == 'ua': old = merge_ua(old, new)
            else: old.update(new)
            st.put(f'{s}Z/{k}.json', old); info[k] = len(old); obs_cache[(s, k)] = old
    log(f"  observations written in {time.time() - t0:.0f} s")
    # 2. ECMWF IFS fields
    def putm(web, obj):
        st.put(web[len('global/'):], obj)
    try:
        left = MAX_SECONDS * 0.55 - (time.time() - t0)
        for s, kind in M.run(now, state, putm, None, log, max_seconds=max(150, min(600, left))).items():
            slots.setdefault(s, {})['m'] = kind
    except Exception as e:
        log(f"  model fields skipped this time ({str(e)[:160]})")
    # 3. objective analysis
    oas = state.setdefault('oa', {})
    for s in sorted(slots, reverse=True):
        info = slots[s]
        if not info.get('m') or s < (now - dt.timedelta(hours=oa_hours)).strftime('%Y%m%d_%H'): continue
        sig = f"{info.get('m')}|{info.get('ua', 0)}|{info.get('sf', 0)}|{info.get('ac', 0)}"
        if oas.get(s) == sig: continue
        if time.time() - t0 > MAX_SECONDS: log("  oa: time is up, the rest next run"); break
        meta = st.get_json(f'{s}Z/model.json')
        if not meta: continue
        ob = {k: obs_cache.get((s, k)) or st.get_json(f'{s}Z/{k}.json') or {} for k in ('ua', 'sf', 'ac')}
        t1 = time.time()
        try:
            stats = A.run_slot(s, meta, lambda n: st.get(f'{s}Z/{n}'), ob['ua'], ob['sf'], ob['ac'],
                               lambda n, o: st.put(f'{s}Z/{n}', o), log)
            oas[s] = sig; info['oa'] = 1
            u = stats['levels'].get('850', {}).get('g1', {}).get('u', {}); p = stats['levels'].get('sfc', {}).get('g1', {}).get('msl', {})
            log(f"  oa {s}: {time.time() - t1:.0f} s; 850 hPa u from {u.get('n')} obs (rms O-B {u.get('ob')}, O-A {u.get('oa')} m/s); "
                f"MSLP from {p.get('n')} obs (rms O-B {p.get('ob')}, O-A {p.get('oa')} hPa)")
        except Exception as e:
            import traceback; traceback.print_exc(); log(f"  oa {s} failed ({str(e)[:120]})")
    state['oa'] = {k: v for k, v in oas.items() if k[:8] >= cut(KEEP_REGION_DAYS, now)}
    state['model'] = {k: v for k, v in (state.get('model') or {}).items() if k[:8] >= cut(KEEP_REGION_DAYS, now)}
    # 4. older than 10 days: India region only; delete what is past its time
    for s, info in list(slots.items()):
        if cut(KEEP_DAYS, now) > s[:8] >= cut(KEEP_REGION_DAYS, now) and not info.get('trim') and time.time() - t0 < MAX_SECONDS + 120:
            for k in ('ua', 'sf', 'ac'):
                d = st.get_json(f'{s}Z/{k}.json')
                if d is None: continue
                d = {kk: v for kk, v in d.items() if in_region(v)}
                st.put(f'{s}Z/{k}.json', d); info[k] = len(d)
            info['trim'] = 1
    try:
        old = []
        for k in st.keys():
            m = re.match(r'(\d{8})_\d\dZ/(.+)$', k)
            if not m: continue
            day, f = m[1], m[2]
            if day < cut(KEEP_REGION_DAYS, now) or (f[:2] in ('m1', 'o1') and day < cut(KEEP_WORLD_FIELDS_DAYS, now)): old.append(k)
        st.delete(old)
        if old: log(f"  deleted {len(old)} old files")
    except Exception as e:
        log(f"  old files not cleaned ({str(e)[:80]})")
    for s, kind in state['model'].items():
        if s in slots: slots[s]['m'] = kind
    slots = {k: v for k, v in sorted(slots.items()) if k[:8] >= cut(KEEP_REGION_DAYS, now) and v}
    st.put('index.json', {'slots': slots, 'levels': O.UA_LEVELS, 'made': now.strftime('%Y-%m-%d %H:%M UTC'),
                          'keep': KEEP_DAYS, 'keep_india': KEEP_REGION_DAYS, 'region': REGION}, cache='public, max-age=60')
    st.put('state.json', state, cache='no-store')
    log(f"  done in {time.time() - t0:.0f} s")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--local', default=None, help='write to this folder instead of R2')
    ap.add_argument('--first-hours', type=int, default=30, help='hours of gateway files read on the very first run')
    a = ap.parse_args()
    run(Store(a.local))
