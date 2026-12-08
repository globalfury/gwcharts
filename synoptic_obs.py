#!/usr/bin/env python3
"""
synoptic_obs.py - world observations for the Global Synoptic Charts tab of globalweathercharts.com (open data only).

Adapted from rsrw_global.py of the RS/RW T-phi page (same decoders). Every report comes from the WMO GTS as received
at NOAA's NWS Telecommunication Gateway (tgftp.nws.noaa.gov, US public domain):
  radiosonde TEMP (parts A/B) and pilot balloon PILOT (parts A/B), land and ship  - text and BUFR
  SYNOP (FM-12), SHIP (FM-13), drifting buoy (FM-18)                               - text
  aircraft AMDAR (FM-42), AIREP                                                    - text
  METAR                                                                            - hourly collective files
Station positions: NOAA NCEI isd-history (WMO), Aviation Weather Center station cache (ICAO).
No IMD CLIMS data: the public tab uses open data only.
"""
import concurrent.futures as cf, datetime as dt, io, json, math, os, re, time

TG = "https://tgftp.nws.noaa.gov/SL.us008001"
DIRS = {   # name -> (folder, kind)
    'temp':      (TG + '/DF.an/DC.vsndn/DS.raobf/', 'tac'),
    'tempship':  (TG + '/DF.an/DC.vsndn/DS.raobs/', 'tac'),
    'synop':     (TG + '/DF.an/DC.sflnd/DS.synop/', 'tac'),
    'ship':      (TG + '/DF.an/DC.sfmar/DS.ships/', 'tac'),
    'buoy':      (TG + '/DF.an/DC.sfmar/DS.dbuoy/', 'tac'),
    'amdar':     (TG + '/DF.an/DC.sluan/DS.amdar/', 'tac'),
    'airep':     (TG + '/DF.an/DC.sluan/DS.airep/', 'tac'),
    'bufr_th':   (TG + '/DF.bf/DC.vsndn/DS.raobf/RE.high/', 'bufr'),
    'bufr_tl':   (TG + '/DF.bf/DC.vsndn/DS.raobf/RE.low/', 'bufr'),
    'bufr_ts':   (TG + '/DF.bf/DC.vsndn/DS.raobs/', 'bufr'),
}
METAR_CYCLE = "https://tgftp.nws.noaa.gov/data/observations/metar/cycles/{:02d}Z.TXT"
AWC_STATIONS = "https://aviationweather.gov/data/cache/stations.cache.json.gz"
ISD_HISTORY = "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv"
LEVELS = [925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100]
UA_LEVELS = [1000] + LEVELS
LOG = print
_S = None


def session():
    global _S
    if _S is None:
        import requests
        from requests.adapters import HTTPAdapter
        _S = requests.Session(); _S.headers.update({'User-Agent': 'globalweathercharts.com synoptic charts'})
        _S.mount('https://', HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=2))
    return _S


def num(v):
    try:
        v = float(v); return v if math.isfinite(v) else None
    except Exception:
        return None


# ------------------------------------------------------------------ gateway folders: list and download new files
_MON = {m: i for i, m in enumerate(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'], 1)}

def listing(url, now=None):
    """[(name, mtime_utc, bytes)] of the sn.* files in a gateway folder, from its 'ls-lt' file."""
    r = session().get(url + 'ls-lt', timeout=60); r.raise_for_status()
    now = now or dt.datetime.utcnow(); out = []
    for ln in r.text.splitlines():
        f = ln.split()
        if len(f) < 9 or not f[-1].startswith('sn.'): continue
        try:
            mo, d, x = _MON[f[5]], int(f[6]), f[7]
            if ':' in x:
                hh, mi = map(int, x.split(':')); t = dt.datetime(now.year, mo, d, hh, mi)
                if t > now + dt.timedelta(days=2): t = t.replace(year=now.year - 1)
            else:
                t = dt.datetime(int(x), mo, d)
            out.append((f[-1], t, int(f[4])))
        except Exception:
            continue
    return out

def fetch_new(state, now, first_hours=30, max_files=400, log=LOG):
    """Download the gateway files changed since the last run. Returns {name: [bytes, ...]}."""
    jobs = []
    for name, (url, kind) in DIRS.items():
        for u in [url]:
            try: files = listing(u, now)
            except Exception as e:
                log(f"  global: {name}: listing failed ({str(e)[:80]})"); continue
            last = state.get(u)
            limit = now - dt.timedelta(hours=14 if kind == 'bufr' else first_hours)    # BUFR soundings are large: last 14 h at most
            since = max(limit, (dt.datetime.fromisoformat(last) - dt.timedelta(minutes=10)) if last else limit)
            new = [(f, t) for f, t, n in files if t >= since and 0 < n < 30_000_000]
            if files: state[u] = max(t for _, t, _ in files).isoformat()
            jobs += [(name, u + f) for f, _ in sorted(new, key=lambda x: x[1])][-max_files:]
            log(f"  global: {name:9s} {u.split('SL.us008001/')[-1]:38s} {len(files):4d} files, {len(new):4d} new")
    out = {}
    def get(job):
        n, u = job
        try:
            r = session().get(u, timeout=90)
            return n, (r.content if r.status_code == 200 else b'')
        except Exception:
            return n, b''
    with cf.ThreadPoolExecutor(8) as ex:
        for n, b in ex.map(get, jobs):
            if b: out.setdefault(n, []).append(b)
    log(f"  global: downloaded {sum(len(v) for v in out.values())} files, "
        f"{sum(len(x) for v in out.values() for x in v) / 1e6:.1f} MB")
    return out


# ------------------------------------------------------------------ text bulletins
def bulletins(raw):
    """Split a gateway text file into WMO bulletins: [(TTAAii, CCCC, YYGGgg, text)]."""
    txt = raw.decode('latin-1', 'ignore').replace('\r', '')
    out = []
    for part in re.split(r'####\d+####|\x01|\x03', txt):
        m = re.search(r'^\s*([A-Z]{4}\d{2}) ([A-Z]{4}) (\d{6})[^\n]*\n', part, re.M)
        if m: out.append((m[1], m[2], m[3], part[m.end():]))
    return out

def reports(text, marker=None):
    """Reports of a bulletin, split at '='; a leading marker line (AAXX YYGGi / BBXX) is carried into each report."""
    body = re.sub(r'\s+', ' ', text)
    reps = [r.strip() for r in body.split('=') if r.strip()]
    if marker:
        head = None; out = []
        for r in reps:
            m = re.match(rf'({marker} \S+)\s+(.*)', r) if marker == 'AAXX' else re.match(rf'({marker})\s+(.*)', r)
            if m: head, r = m[1], m[2]
            if head: out.append(head + ' ' + r)
        return out
    return reps


def obs_time(day, hour, minute, ref):
    """datetime of an observation given day/hour/minute and a reference time (the bulletin is at most ~25 days old)."""
    for back in range(0, 3):
        y, mo = ref.year, ref.month - back
        while mo < 1: mo += 12; y -= 1
        try:
            t = dt.datetime(y, mo, day, hour, minute)
        except ValueError:
            continue
        if t <= ref + dt.timedelta(hours=3): return t
    return None


# ------------------------------------------------------------------ TEMP / PILOT (text)
STD_A = {'00': 1000, '92': 925, '85': 850, '70': 700, '50': 500, '40': 400, '30': 300, '25': 250, '20': 200,
         '15': 150, '10': 100}
ORDER = ['00', '92', '85', '70', '50', '40', '30', '25', '20', '15', '10']

def _height(code, hhh):
    if not hhh.isdigit(): return None
    h = int(hhh)
    if code == '00': return -(h - 500) if h >= 500 else h
    if code == '92': return h
    if code == '85': return 1000 + h
    if code == '70': return (3000 + h) if h < 500 else (2000 + h)
    if code in ('50', '40'): return h * 10
    if code == '30': return (h + 1000) * 10 if h < 300 else h * 10
    if code == '25': return (h + 1000) * 10 if h < 500 else h * 10
    return (h + 1000) * 10                                       # 200, 150, 100

def _temp(g):
    """TTTaDD -> (T, Td)"""
    if len(g) != 5 or not g[:3].isdigit(): return None, None
    t = int(g[:2]) + int(g[2]) / 10
    if int(g[2]) % 2: t = -t
    dd = g[3:]
    if not dd.isdigit(): return t, None
    d = int(dd); dep = d / 10 if d <= 50 else (d - 50 if d >= 56 else None)
    return t, (round(t - dep, 1) if dep is not None else None)

def _wind(g, knots):
    """dddff -> (dir, kt)"""
    if len(g) != 5 or not g.isdigit(): return None, None
    ddd, ff = int(g[:3]), int(g[3:])
    sp = ff + (ddd % 5) * 100; dr = ddd - ddd % 5
    if dr > 360: return None, None
    kt = sp if knots else sp * 1.94384
    return dr % 360, round(kt)

def decode_ttaa(rep):
    """FM-35/36 TEMP part A. Returns (id, lat, lon, time_parts, {level: [dir, kt, z, T, Td]}) or None."""
    tk = rep.split()
    if len(tk) < 4 or tk[0] not in ('TTAA', 'UUAA', 'IIAA', 'XXAA'): return None
    yy, gg, idw = tk[1][:2], tk[1][2:4], tk[1][4]
    if not (yy.isdigit() and gg.isdigit()): return None
    day = int(yy); knots = day > 50; day = day - 50 if knots else day
    i = 2; lat = lon = None
    if tk[0] == 'TTAA':
        sid = tk[2]; i = 3
        if not re.fullmatch(r'\d{5}', sid): return None
    else:                                                          # ship / mobile: call sign? then 99LaLaLa QcLoLoLoLo MMMULaULo
        sid = None
        j = 2
        if not tk[j].startswith('99'): sid = tk[j]; j += 1
        if len(tk) <= j + 2 or not re.fullmatch(r'99\d{3}', tk[j]) or not re.fullmatch(r'[1357]\d{4}', tk[j + 1]): return None
        la = int(tk[j][2:]) / 10; q = tk[j + 1][0]; lo = int(tk[j + 1][1:]) / 10
        lat = la if q in '17' else -la; lon = lo if q in '13' else -lo
        sid = sid or f"S{lat:+.1f}{lon:+.1f}"; i = j + 3
    if 'NIL' in tk[i:i + 2]: return None
    last_wind = {'1': '10', '2': '20', '3': '30', '4': '40', '5': '50', '6': '60', '7': '70', '8': '85', '0': '00'}.get(idw)
    winds_on = last_wind is not None
    lev = {}; sfc = None
    while i < len(tk):
        g = tk[i]
        if len(g) != 5: i += 1; continue
        code = g[:2]
        if code in ('88', '77', '66', '31', '51', '21'): break
        if code == '99':                                           # surface
            p = g[2:]
            if p.isdigit():
                p = int(p); sfc = p + 1000 if p < 100 else p
            i += 3 if winds_on else 2
            continue
        if code not in STD_A: break
        L = STD_A[code]; z = _height(code, g[2:])
        t, td = _temp(tk[i + 1]) if i + 1 < len(tk) else (None, None)
        has_w = winds_on and ORDER.index(code) <= ORDER.index(last_wind)
        d, k = _wind(tk[i + 2], knots) if has_w and i + 2 < len(tk) else (None, None)
        i += 3 if has_w else 2
        if sfc is not None and L > sfc: continue                   # below ground
        if z is None and t is None and k is None: continue
        lev[L] = [d, k, z, t, td]
    return sid, lat, lon, (day, int(gg), 0), lev

def decode_ppbb(rep):
    """FM-32 PILOT part B (winds at heights): groups 9tnu1u2u3 (units of 300 m; '1' = 500 m) each followed by
    one dddff group per height. Returns (id, time_parts, [(height_m, dir, kt)])"""
    tk = rep.split()
    if len(tk) < 4 or tk[0] != 'PPBB': return None
    yy, gg = tk[1][:2], tk[1][2:4]
    if not (yy.isdigit() and gg.isdigit()): return None
    day = int(yy); knots = day > 50; day = day - 50 if knots else day
    sid = tk[2]
    if not re.fullmatch(r'\d{5}', sid) or 'NIL' in tk[3:4]: return None
    out = []; i = 3
    while i < len(tk):
        g = tk[i]
        if g in ('21212', '31313', '41414') or len(g) != 5 or g[0] not in '19' or not g[1].isdigit(): break
        unit = 300 if g[0] == '9' else 500; tens = int(g[1])
        hs = []
        for k, u in enumerate(g[2:]):
            if u.isdigit(): hs.append((tens * 10 + int(u)) * unit)
            elif u == '/' and k == 0 and tens == 0 and any(c.isdigit() for c in g[3:]): hs.append(0)   # surface
        for k, h in enumerate(hs):
            if i + 1 + k >= len(tk): break
            d, kt = _wind(tk[i + 1 + k], knots)
            if kt is not None: out.append((h, d, kt))
        i += 1 + len(hs)
    return sid, (day, int(gg), 0), out

def decode_ppaa(rep):
    """FM-32 PILOT part A (winds at standard levels): 44nP1P1 / 55nP1P1 then n dddff groups."""
    tk = rep.split()
    if len(tk) < 4 or tk[0] != 'PPAA': return None
    yy, gg = tk[1][:2], tk[1][2:4]
    if not (yy.isdigit() and gg.isdigit()): return None
    day = int(yy); knots = day > 50; day = day - 50 if knots else day
    sid = tk[2]
    if not re.fullmatch(r'\d{5}', sid): return None
    lev = {}; i = 3
    while i < len(tk):
        m = re.fullmatch(r'(?:44|55)(\d)(\d\d)', tk[i])
        if not m: break
        n, p1 = int(m[1]), m[2]
        if p1 not in ORDER: break
        k0 = ORDER.index(p1)
        for k in range(n):
            if i + 1 + k >= len(tk) or k0 + k >= len(ORDER): break
            d, kt = _wind(tk[i + 1 + k], knots)
            if kt is not None: lev[STD_A[ORDER[k0 + k]]] = [d, kt, None, None, None]
        i += 1 + n
    return sid, (day, int(gg), 0), lev


# ------------------------------------------------------------------ SHIP / BUOY / AMDAR (text)
def decode_ship(rep, decode_synop):
    """FM-13 SHIP: 'BBXX D....  YYGGiw 99LaLaLa QcLoLoLoLo iRiXhVV Nddff ...' -> (id, lat, lon, time_parts, rec)"""
    tk = rep.split()
    if len(tk) < 7 or tk[0] != 'BBXX': return None
    sid, yg = tk[1], tk[2]
    if not re.fullmatch(r'\d{4}[\d/]', yg) or not re.fullmatch(r'99\d{3}', tk[3]) or not re.fullmatch(r'[1357]\d{4}', tk[4]):
        return None
    la = int(tk[3][2:]) / 10; q = tk[4][0]; lo = int(tk[4][1:]) / 10
    lat = la if q in '17' else -la; lon = lo if q in '13' else -lo
    idx, rec = decode_synop('AAXX ' + yg + ' 99999 ' + ' '.join(tk[5:]))
    if not rec: return None
    return sid, lat, lon, (int(yg[:2]), int(yg[2:4]), 0), rec

def decode_buoy(rep):
    """FM-18 BUOY: 'ZZYY A1bwnbnbnb YYMMJ GGggiw QcLaLaLaLaLa LoLoLoLoLoLo ... 111QdQx 0ddff 1snTTT 2snTdTdTd 3PoPoPoPo 4PPPP'"""
    tk = rep.split()
    if len(tk) < 6 or tk[0] != 'ZZYY': return None
    sid, ymj, gg = tk[1], tk[2], tk[3]
    if not (re.fullmatch(r'\d{5}', ymj) and re.fullmatch(r'\d{4}[\d/]', gg)): return None
    if not (re.fullmatch(r'[1357]\d{5}', tk[4]) and re.fullmatch(r'\d{6}', tk[5])): return None
    q = tk[4][0]; la = int(tk[4][1:]) / 1000; lo = int(tk[5]) / 1000
    lat = la if q in '17' else -la; lon = lo if q in '13' else -lo
    iw = gg[4]; rec = {}
    if '111' not in ' '.join(tk): return None
    try: k = next(j for j, g in enumerate(tk) if g.startswith('111') and len(g) == 5)
    except StopIteration: return None
    for g in tk[k + 1:]:
        if len(g) != 5 or g[0] not in '012345' or g[:3] in ('222', '333', '444'): break
        b = g[1:]
        if g[0] == '0' and b.isdigit():
            dd, ff = int(b[:2]), int(b[2:])
            if dd <= 36: rec['wd'] = dd * 10 % 360; rec['ws'] = round(ff if iw in '34' else ff * 1.94384)
        elif g[0] in '12' and b[0] in '01' and b[1:].isdigit():
            rec['t' if g[0] == '1' else 'td'] = (-1 if b[0] == '1' else 1) * int(b[1:]) / 10
        elif g[0] == '4' and b.isdigit():
            v = int(b) / 10; rec['p'] = round(v + 1000 if v < 500 else v, 1)
    if not rec: return None
    return sid, lat, lon, (int(ymj[:2]), int(gg[:2]), int(gg[2:4])), rec

_AMDAR = re.compile(r'(?:ASC|DES|LVR|LVW|UNS|///)\s+(\S+)\s+(\d{4})([NS])\s+(\d{5})([EW])\s+(\d{2})(\d{2})(\d{2})\s+'
                    r'([FA])(\d{3})\s+([MP]S)(\d{3})\s+(?:\S+\s+)?(\d{3})/(\d{3})')
_AIREP = re.compile(r'(?:ARP|ARS)\s+(\S+)\s+(\d{2})(\d{2})([NS])\s*(\d{3})(\d{2})([EW])\s+(\d{2})(\d{2})\s+F(\d{3})\b(.*?)'
                    r'([MP]S)(\d{2,3})\s+(\d{3})/(\d{2,3})(KT|KMH)?', re.S)

def fl_to_hpa(fl):
    """flight level (hundreds of feet, standard atmosphere) -> hPa"""
    h = fl * 30.48
    if h <= 11000: return 1013.25 * (1 - 2.25577e-5 * h) ** 5.25588
    return 226.32 * math.exp(-(h - 11000) / 6341.6)

def _dm(v, deg_digits):
    s = str(v).zfill(deg_digits + 2); return int(s[:deg_digits]) + int(s[deg_digits:]) / 60

def decode_amdar(text):
    """FM-42 AMDAR (and the AMDAR-style 'ARP' lines) -> [(lat, lon, (day, hh, mm), p_hPa, T, dir, kt, id)]"""
    out = []
    for m in _AMDAR.finditer(re.sub(r'\s+', ' ', text)):
        la = _dm(m[2], 2) * (1 if m[3] == 'N' else -1); lo = _dm(m[4], 3) * (1 if m[5] == 'E' else -1)
        fl = int(m[10]) if m[9] == 'F' else -int(m[10])
        t = int(m[12]) / 10 * (1 if m[11] == 'PS' else -1)
        d, f = int(m[13]), int(m[14])
        if d > 360 or f > 400 or fl < 0: continue
        out.append((round(la, 2), round(lo, 2), (int(m[6]), int(m[7]), int(m[8])), fl_to_hpa(fl), t, d % 360, f, m[1]))
    return out

def decode_airep(text, day):
    """AIREP 'ARP <id> ddmmNdddmmW hhmm Ffff ... MSnn ddd/ff KT' -> same tuples as decode_amdar"""
    out = []
    for m in _AIREP.finditer(re.sub(r'\s+', ' ', text)):
        if len(m[11]) > 80: continue
        la = (int(m[2]) + int(m[3]) / 60) * (1 if m[4] == 'N' else -1)
        lo = (int(m[5]) + int(m[6]) / 60) * (1 if m[7] == 'E' else -1)
        t = int(m[13]) * (1 if m[12] == 'PS' else -1); t = t / 10 if len(m[13]) == 3 else t
        d, f = int(m[14]), int(m[15])
        if m[16] == 'KMH': f = round(f / 1.852)
        if d > 360 or f > 400 or abs(la) > 90 or abs(lo) > 180: continue
        out.append((round(la, 2), round(lo, 2), (day, int(m[8]), int(m[9])), fl_to_hpa(int(m[10])), t, d % 360, f, m[1]))
    return out


# ------------------------------------------------------------------ BUFR (ecCodes)
def _ecc():
    try:
        import eccodes
    except ImportError:
        import subprocess, sys
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'eccodes'], check=False)
        import eccodes
    return eccodes

def _arr(ec, h, key):
    try:
        v = ec.codes_get_array(h, key)
        return [None if (x is None or (isinstance(x, float) and (not math.isfinite(x) or abs(x) > 1e30)) or x == ec.CODES_MISSING_DOUBLE or x == ec.CODES_MISSING_LONG) else x for x in v]
    except Exception:
        return None

def bufr_messages(raw, log=LOG):
    """Yield decoded dicts from all BUFR messages in a gateway file."""
    ec = _ecc(); pos = 0; n = 0
    while True:
        i = raw.find(b'BUFR', pos)
        if i < 0: break
        try:
            ln = int.from_bytes(raw[i + 4:i + 7], 'big')
            msg = raw[i:i + ln] if 8 < ln < 5_000_000 else None
        except Exception:
            msg = None
        pos = i + 4
        if not msg or not msg.endswith(b'7777'): continue
        pos = i + ln
        h = None
        try:
            h = ec.codes_new_from_message(msg)
            ec.codes_set(h, 'skipExtraKeyAttributes', 1)
            ec.codes_set(h, 'unpack', 1)
            cat, nsub = ec.codes_get(h, 'dataCategory'), ec.codes_get(h, 'numberOfSubsets')
            keys = ('year', 'month', 'day', 'hour', 'minute', 'blockNumber', 'stationNumber', 'latitude', 'longitude',
                    'pressure', 'airTemperature', 'dewpointTemperature', 'nonCoordinateGeopotentialHeight', 'windDirection',
                    'windSpeed', 'pressureReducedToMeanSeaLevel', 'presentWeather', 'cloudCoverTotal', 'horizontalVisibility',
                    'flightLevel', 'height', 'heightOrAltitude', 'shipOrMobileLandStationIdentifier', 'nonCoordinatePressure',
                    'airTemperatureAt2M')
            per = cat == 2 and nsub > 1 and not ec.codes_get(h, 'compressedData')
            for sub in (range(1, nsub + 1) if per else [0]):
                d = {'cat': cat, 'nsub': 1 if per else nsub}
                for k in keys:
                    v = _arr(ec, h, f'/subsetNumber={sub}/{k}' if per else k)
                    if v is not None: d[k] = v
                n += 1
                yield d
        except Exception:
            continue
        finally:
            if h is not None:
                try: ec.codes_release(h)
                except Exception: pass

def _first(d, k):
    v = d.get(k); return v[0] if v else None

def _kt(ms): return None if ms is None else round(ms * 1.94384)
def _c(k): return None if k is None else round(k - 273.15, 1)


# ------------------------------------------------------------------ station positions (WMO index -> lat, lon)
def isd_world():
    """{wmo_id: (lat, lon)} for all WMO stations in NOAA's station list."""
    import csv
    r = session().get(ISD_HISTORY, timeout=120); r.raise_for_status()
    best = {}
    for row in csv.DictReader(io.StringIO(r.text)):
        u = row.get('USAF', '')
        if not re.fullmatch(r'\d{5}0', u) or u.startswith('99'): continue
        la, lo = num(row.get('LAT')), num(row.get('LON'))
        if la is None or lo is None or (la == 0 and lo == 0): continue
        idx, end = u[:5], row.get('END', '')
        if idx not in best or end > best[idx][0]: best[idx] = (end, round(la, 2), round(lo, 2))
    return {k: (v[1], v[2]) for k, v in best.items()}

def awc_stations():
    """{ICAO: (lat, lon)} for METAR stations (AWC station cache)."""
    import gzip
    r = session().get(AWC_STATIONS, timeout=120); r.raise_for_status()
    raw = r.content
    try: raw = gzip.decompress(raw)
    except Exception: pass
    out = {}
    for s in json.loads(raw):
        ic = s.get('icaoId'); la, lo = num(s.get('lat')), num(s.get('lon'))
        if ic and la is not None and lo is not None: out[ic] = (round(la, 3), round(lo, 3))
    return out


# ------------------------------------------------------------------ METAR (hourly collectives)
def metar_cycle(hour, when, pos, metar_decode, log=LOG):
    """{ICAO: rec} for the METARs of one synoptic hour from the gateway's hourly METAR collective."""
    r = session().get(METAR_CYCLE.format(hour), timeout=120)
    if r.status_code != 200: raise RuntimeError(f"METAR cycle {r.status_code}")
    out = {}; t0 = when
    blocks = re.split(r'\n(?=\d{4}/\d{2}/\d{2} \d{2}:\d{2}\n)', '\n' + r.text)
    for b in blocks:
        m = re.match(r'\s*(\d{4})/(\d{2})/(\d{2}) (\d{2}):(\d{2})\n(.*)', b, re.S)
        if not m: continue
        t = dt.datetime(int(m[1]), int(m[2]), int(m[3]), int(m[4]), int(m[5]))
        if not (-35 * 60 <= (t - t0).total_seconds() <= 10 * 60): continue
        raw = ' '.join(m[6].split())
        ic = raw.split()[0] if raw else ''
        if ic in ('METAR', 'SPECI'): ic = raw.split()[1]
        if ic not in pos: continue
        rec = metar_decode(raw)
        if not rec: continue
        if ic in out and abs((out[ic][1] - t0).total_seconds()) <= abs((t - t0).total_seconds()): continue
        out[ic] = (rec, t)
    res = {}
    for ic, (rec, t) in out.items():
        la, lo = pos[ic]; rec['lat'], rec['lon'] = la, lo; res[ic] = rec
    log(f"  global METAR {when:%Y-%m-%d %H} UTC: {len(res)} stations")
    return res

_WXM = [(r'\+TS(RA|SH|GR|GS)', 97), (r'TS(RA|SH|GR|GS)', 95), (r'TS', 17), (r'\+SHRA', 82), (r'SHRA', 80),
        (r'\+RA', 65), (r'-RA', 61), (r'RA', 63), (r'\+DZ', 55), (r'-DZ', 51), (r'DZ', 53), (r'\+SN', 75), (r'-SN', 71),
        (r'SHSN', 85), (r'SN', 73), (r'GR|GS', 89), (r'SQ', 18), (r'FC', 19), (r'(DS|SS)', 31), (r'(MI|BC|PR)FG', 11),
        (r'FZFG|FG', 45), (r'BR', 10), (r'DU|SA', 6), (r'HZ', 5), (r'FU', 4)]
_COV = {'SKC': 0, 'CLR': 0, 'NSC': 0, 'NCD': 0, 'FEW': 2, 'SCT': 4, 'BKN': 6, 'OVC': 8, 'VV': 9}

def metar_decode(raw):
    """Small METAR decoder: wind, temperature/dew point, QNH, weather, cloud."""
    raw = re.sub(r'(\d)\s+(KT|MPS|KMH)\b', r'\1\2', raw.replace('=', ' '))
    tk = raw.split()
    if tk and tk[0] in ('METAR', 'SPECI'): tk = tk[1:]
    if len(tk) < 3 or 'NIL' in tk[:4]: return None
    rec = {}
    for g in tk[2:]:
        if g in ('RMK', 'TEMPO', 'BECMG', 'NOSIG'): break
        m = re.fullmatch(r'(\d{3}|VRB)(\d{2,3})(?:G\d{2,3})?(KT|MPS|KMH)', g)
        if m:
            sp = int(m[2]); sp = sp * 1.94384 if m[3] == 'MPS' else (sp / 1.852 if m[3] == 'KMH' else sp)
            if m[1] != 'VRB': rec['wd'] = int(m[1]) % 360; rec['ws'] = round(sp)
            elif sp < 3: rec['wd'] = 0; rec['ws'] = 0
            continue
        m = re.fullmatch(r'(M?\d{2})/(M?\d{2})?', g)
        if m:
            rec['t'] = int(m[1].replace('M', '-'))
            if m[2]: rec['td'] = int(m[2].replace('M', '-'))
            continue
        m = re.fullmatch(r'Q(\d{4})', g)
        if m: rec['p'] = int(m[1]); continue
        m = re.fullmatch(r'A(\d{4})', g)
        if m: rec['p'] = round(int(m[1]) / 100 * 33.8639, 1); continue
        m = re.fullmatch(r'(FEW|SCT|BKN|OVC|VV)(\d{3}|///)\S*|(SKC|CLR|NSC|NCD)', g)
        if m: rec['N'] = max(rec.get('N', 0), _COV[m[1] or m[3]]); continue
        if g == 'CAVOK': rec['N'] = 0; rec['vis'] = 10; continue
        m = re.fullmatch(r'M?(\d{1,2})(?:/(\d))?SM', g)
        if m and 'vis' not in rec:
            v = int(m[1]) / (int(m[2]) if m[2] else 1); rec['vis'] = min(10, round(v * 1.609, 2)); continue
        if re.fullmatch(r'\d{4}', g) and 'vis' not in rec: rec['vis'] = round(int(g) / 1000, 2) if g != '9999' else 10; continue
        if 'ww' not in rec and re.fullmatch(r'[+-]?(VC)?(MI|BC|PR|DR|BL|SH|TS|FZ)?(DZ|RA|SN|SG|IC|PL|GR|GS|UP|BR|FG|FU|VA|DU|SA|HZ|PO|SQ|FC|SS|DS)+', g):
            if g.startswith('VC'): continue
            for pat, code in _WXM:
                if re.search(pat, g): rec['ww'] = code; break
    if 'wd' in rec and rec.get('ws') == 0: rec['wd'] = 0
    return rec or None


# ------------------------------------------------------------------ standard heights for pilot balloons
def std_heights(lat):
    """approximate height (m) of the standard levels at a latitude (tropical / mid-latitude / polar winter-ish)"""
    a = abs(lat)
    trop = {1000: 110, 925: 790, 850: 1500, 700: 3150, 600: 4400, 500: 5850, 400: 7550, 300: 9650, 250: 10900,
            200: 12400, 150: 14200, 100: 16600}
    mid = {1000: 110, 925: 760, 850: 1450, 700: 3000, 600: 4200, 500: 5560, 400: 7180, 300: 9160, 250: 10360,
           200: 11780, 150: 13610, 100: 16180}
    pol = {1000: 100, 925: 700, 850: 1350, 700: 2850, 600: 3980, 500: 5300, 400: 6880, 300: 8830, 250: 10050,
           200: 11500, 150: 13400, 100: 16000}
    if a <= 25: return trop
    if a >= 55: return pol
    f = (a - 25) / 30 if a < 40 else (a - 40) / 15
    lo, hi = (trop, mid) if a < 40 else (mid, pol)
    return {k: lo[k] + (hi[k] - lo[k]) * (f if a >= 40 else (a - 25) / 15) for k in trop}

def heights_to_levels(obs, lat):
    z = std_heights(lat); out = {}
    obs = sorted(o for o in obs if o[2] is not None)
    if not obs: return out
    H = [o[0] for o in obs]
    for L in UA_LEVELS:
        zz = z[L]
        if zz < H[0] - 150 or zz > H[-1] + 150: continue
        j = min(range(len(H)), key=lambda k: abs(H[k] - zz))
        if abs(H[j] - zz) > 600: continue
        out[L] = [obs[j][1], obs[j][2], None, None, None]
    return out


# ------------------------------------------------------------------ slot helpers
def slot_of(t, step=3, tol_min=90):
    """nearest synoptic slot (every `step` hours) within tol_min minutes, as 'YYYYMMDD_HH'"""
    if t is None: return None
    base = t.replace(minute=0, second=0, microsecond=0)
    h = int(round((t.hour + t.minute / 60) / step) * step)
    s = base.replace(hour=0) + dt.timedelta(hours=h)
    if abs((t - s).total_seconds()) > tol_min * 60: return None
    return s.strftime('%Y%m%d_%H')


def ua_level_for_pressure(p):
    tol = {1000: 25, 925: 25, 850: 30, 700: 35, 600: 35, 500: 35, 400: 30, 300: 25, 250: 20, 200: 20, 150: 15, 100: 10}
    best = min(UA_LEVELS, key=lambda L: abs(L - p))
    return best if abs(best - p) <= tol[best] else None


# ------------------------------------------------------------------ decode everything into slot buckets
def decode_all(files, now, decode_synop, wmo_pos, log=LOG):
    """files: {source_name: [bytes]} -> {slot: {'ua': {...}, 'sf': {...}, 'ac': {...}}}"""
    B = {}
    def bucket(slot, kind):
        return B.setdefault(slot, {'ua': {}, 'sf': {}, 'ac': {}})[kind]
    stats = {}
    def count(k, n=1): stats[k] = stats.get(k, 0) + n
    pilots_b = {}
    t0 = time.time()
    for name, blobs in files.items():
        for raw in blobs:
            if DIRS[name][1] == 'tac':
                for tt, cccc, yygggg, text in bulletins(raw):
                    try: ref = obs_time(int(yygggg[:2]), int(yygggg[2:4]), int(yygggg[4:]), now) or now
                    except Exception: ref = now
                    if name in ('temp', 'tempship', 'tempmob'):
                        for rep in reports(text):
                            rep = rep.strip()
                            try:
                                if rep.startswith(('TTAA', 'UUAA', 'IIAA')):
                                    r = decode_ttaa(rep)
                                    if not r: continue
                                    sid, la, lo, (d, h, mi), lev = r
                                    if la is None:
                                        p = wmo_pos.get(sid)
                                        if not p: count('temp_nopos'); continue
                                        la, lo = p
                                    t = obs_time(d, h, mi, ref); s = slot_of(t, 6, 180)
                                    if not s or not lev: continue
                                    e = bucket(s, 'ua').setdefault(sid, [la, lo, 'T', {}])
                                    for L, v in lev.items():
                                        old = e[3].get(str(L))
                                        if old: v = [a if a is not None else b for a, b in zip(v, old)]
                                        e[3][str(L)] = v
                                    e[2] = 'T'; count('temp')
                                elif rep.startswith('PPAA'):
                                    r = decode_ppaa(rep)
                                    if not r: continue
                                    sid, (d, h, mi), lev = r
                                    p = wmo_pos.get(sid)
                                    if not p: count('pilot_nopos'); continue
                                    t = obs_time(d, h, mi, ref); s = slot_of(t, 6, 180)
                                    if not s or not lev: continue
                                    e = bucket(s, 'ua').setdefault(sid, [p[0], p[1], 'P', {}])
                                    for L, v in lev.items():
                                        o = e[3].get(str(L))
                                        if not o or o[1] is None: e[3][str(L)] = (o[:0] if o else []) or v
                                    count('pilot')
                                elif rep.startswith('PPBB'):
                                    r = decode_ppbb(rep)
                                    if not r: continue
                                    sid, (d, h, mi), obs = r
                                    p = wmo_pos.get(sid)
                                    if not p: count('pilot_nopos'); continue
                                    t = obs_time(d, h, mi, ref); s = slot_of(t, 6, 180)
                                    if not s or not obs: continue
                                    e = bucket(s, 'ua').setdefault(sid, [p[0], p[1], 'P', {}])
                                    for L, v in heights_to_levels(obs, p[0]).items():
                                        o = e[3].get(str(L))
                                        if not o: e[3][str(L)] = v
                                        elif o[1] is None: o[0], o[1] = v[0], v[1]
                                    count('pilot')
                            except Exception:
                                count('temp_err')
                    elif name == 'synop':
                        for rep in reports(text, 'AAXX'):
                            try:
                                idx, rec = decode_synop(rep)
                                if not idx or not rec: continue
                                p = wmo_pos.get(idx)
                                if not p: count('synop_nopos'); continue
                                yg = rep.split()[1]
                                t = obs_time(int(yg[:2]), int(yg[2:4]), 0, ref)
                                if t is None or t.hour % 3: continue
                                rec['lat'], rec['lon'] = p
                                bucket(t.strftime('%Y%m%d_%H'), 'sf')[idx] = _sf(rec, 'S'); count('synop')
                            except Exception:
                                count('synop_err')
                    elif name == 'ship':
                        for rep in reports(text, 'BBXX'):
                            try:
                                r = decode_ship(rep, decode_synop)
                                if not r: continue
                                sid, la, lo, (d, h, mi), rec = r
                                t = obs_time(d, h, mi, ref); s = slot_of(t, 3, 45)
                                if not s: continue
                                rec['lat'], rec['lon'] = la, lo
                                bucket(s, 'sf')['H' + sid] = _sf(rec, 'H'); count('ship')
                            except Exception:
                                count('ship_err')
                    elif name == 'buoy':
                        for rep in reports(text):
                            try:
                                r = decode_buoy(rep)
                                if not r: continue
                                sid, la, lo, (d, h, mi), rec = r
                                t = obs_time(d, h, mi, ref); s = slot_of(t, 3, 45)
                                if not s: continue
                                rec['lat'], rec['lon'] = la, lo
                                bucket(s, 'sf')['Y' + (sid if '/' not in sid else f'{la:.1f},{lo:.1f}')] = _sf(rec, 'Y'); count('buoy')
                            except Exception:
                                count('buoy_err')
                    elif name in ('amdar', 'airep'):
                        rows = decode_amdar(text) if name == 'amdar' else decode_airep(text, ref.day)
                        for la, lo, (d, h, mi), p, tc, wd, kt, fid in rows:
                            t = obs_time(d, h, mi, ref); s = slot_of(t, 3, 90); L = ua_level_for_pressure(p)
                            if not s or not L: continue
                            bucket(s, 'ac')[f"{fid}@{h:02d}{mi:02d}"] = [la, lo, L, wd, kt, tc, round(p)]
                            count(name)
            else:                                                   # BUFR
                try:
                    for d in bufr_messages(raw):
                        try: _bufr_one(d, bucket, count, now)
                        except Exception: count('bufr_err')
                except Exception:
                    count('bufr_file_err')
        if time.time() - t0 > G_MAX_SECONDS * 0.7:
            log("  global: decoding time is up, the rest is skipped this run"); break
    log("  global decoded: " + ", ".join(f"{k} {v}" for k, v in sorted(stats.items())))
    return B

def _sf(rec, src):
    q = lambda k, lo, hi: rec[k] if rec.get(k) is not None and lo <= rec[k] <= hi else None   # plausibility limits
    rec = dict(rec, p=q('p', 870, 1085), t=q('t', -80, 60), td=q('td', -90, 40), tx=q('tx', -80, 60), tn=q('tn', -90, 50),
               ws=q('ws', 0, 150), rr24=q('rr24', 0, 1500), dp24=q('dp24', -40, 40))
    if rec['ws'] is None: rec['wd'] = None
    return [round(rec['lat'], 2), round(rec['lon'], 2), src] + [rec.get(k) for k in
            ('p', 't', 'td', 'wd', 'ws', 'ww', 'N', 'dp24', 'tx', 'tn', 'rr24', 'vis')]

def _bufr_one(d, bucket, count, now):
    cat, nsub = d.get('cat'), d.get('nsub') or 1
    def tm(i=0):
        try:
            g = lambda k: int(d[k][min(i, len(d[k]) - 1)])
            return dt.datetime(g('year'), g('month'), g('day'), g('hour'), g('minute') if d.get('minute') else 0)
        except Exception:
            return None
    if cat == 2 and nsub == 1:                                      # sounding (TEMP / PILOT in BUFR)
        P = d.get('pressure') or []
        if len(P) < 3: return
        la, lo = _first(d, 'latitude'), _first(d, 'longitude')
        if la is None or lo is None: return
        b, s = _first(d, 'blockNumber'), _first(d, 'stationNumber')
        sid = f"{int(b):02d}{int(s):03d}" if b is not None and s is not None else None
        if not sid:
            sh = d.get('shipOrMobileLandStationIdentifier')
            sid = str(sh[0]).strip() if sh and sh[0] else f"B{la:+.1f}{lo:+.1f}"
        t = tm(); sl = slot_of(t, 6, 180)
        if not sl: return
        T, TD, Z = d.get('airTemperature') or [], d.get('dewpointTemperature') or [], d.get('nonCoordinateGeopotentialHeight') or []
        WD, WS = d.get('windDirection') or [], d.get('windSpeed') or []
        n = max(len(T), len(WS)) or len(P)              # extra pressures after the levels belong to the wind-shear part
        get = lambda a, i: a[i] if i < len(a) and len(a) >= n - 1 else None
        lev = {}
        for i, p in enumerate(P[:n]):
            if p is None: continue
            L = round(p / 100)
            if L not in UA_LEVELS or abs(p / 100 - L) > 0.6: continue
            v = [get(WD, i), _kt(get(WS, i)), get(Z, i), _c(get(T, i)), _c(get(TD, i))]
            if v[0] is not None: v[0] = round(v[0]) % 360
            if v[2] is not None: v[2] = round(v[2])
            if all(x is None for x in v): continue
            old = lev.get(L)
            lev[L] = [a if a is not None else c for a, c in zip(v, old)] if old else v
        if not lev: return
        e = bucket(sl, 'ua').setdefault(sid, [round(la, 2), round(lo, 2), 'B', {}])
        for L, v in lev.items():
            o = e[3].get(str(L))
            e[3][str(L)] = [a if a is not None else c for a, c in zip(v, o)] if o else v
        count('bufr_sounding')
    elif cat == 4:                                                   # aircraft
        la, lo = d.get('latitude') or [], d.get('longitude') or []
        P = d.get('pressure') or d.get('nonCoordinatePressure') or []
        FL = d.get('flightLevel') or d.get('height') or d.get('heightOrAltitude') or []
        T, WD, WS = d.get('airTemperature') or [], d.get('windDirection') or [], d.get('windSpeed') or []
        n = len(la)
        for i in range(n):
            a, o = la[i], lo[i] if i < len(lo) else None
            if a is None or o is None: continue
            p = (P[i] / 100 if i < len(P) and P[i] else None)
            if p is None and i < len(FL) and FL[i] is not None: p = fl_to_hpa(FL[i] / 30.48)
            if p is None: continue
            L = ua_level_for_pressure(p); t = tm(i); sl = slot_of(t, 3, 90)
            if not L or not sl: continue
            wd = WD[i] if i < len(WD) else None; ws = WS[i] if i < len(WS) else None
            tc = _c(T[i]) if i < len(T) else None
            if ws is None and tc is None: continue
            bucket(sl, 'ac')[f"{a:.2f},{o:.2f},{L},{t:%H%M}"] = [round(a, 2), round(o, 2), L,
                                                                 None if wd is None else round(wd) % 360, _kt(ws), tc, round(p)]
            count('bufr_aircraft')
    elif cat in (0, 1):                                              # surface land / sea in BUFR
        la, lo = d.get('latitude') or [], d.get('longitude') or []
        for i in range(min(len(la), nsub)):
            a, o = la[i], lo[i] if i < len(lo) else None
            if a is None or o is None: continue
            t = tm(i)
            if t is None: continue
            sl = slot_of(t, 3, 0 if cat == 0 else 45)
            if not sl: continue
            g = lambda k: (d.get(k) or [None] * (i + 1))[i] if len(d.get(k) or []) > i else None
            b, s = g('blockNumber'), g('stationNumber')
            sid = f"{int(b):02d}{int(s):03d}" if b is not None and s is not None else ('H' + str(g('shipOrMobileLandStationIdentifier') or f"{a:.1f}{o:.1f}").strip())
            rec = {'lat': a, 'lon': o, 'p': (round(g('pressureReducedToMeanSeaLevel') / 100, 1) if g('pressureReducedToMeanSeaLevel') else None),
                   't': _c(g('airTemperature') or g('airTemperatureAt2M')), 'td': _c(g('dewpointTemperature')),
                   'wd': (round(g('windDirection')) % 360 if g('windDirection') is not None else None), 'ws': _kt(g('windSpeed')),
                   'N': (min(8, round(g('cloudCoverTotal') / 12.5)) if g('cloudCoverTotal') is not None else None),
                   'vis': (round(g('horizontalVisibility') / 1000, 2) if g('horizontalVisibility') is not None else None),
                   'ww': (int(g('presentWeather')) if g('presentWeather') is not None and g('presentWeather') < 100 else None)}
            if rec['t'] is None and rec['p'] is None and rec['ws'] is None: continue
            bucket(sl, 'sf').setdefault(sid, _sf(rec, 'S' if cat == 0 else 'H'))
            count('bufr_surface')



# ------------------------------------------------------------------ SYNOP (FM-12) decoder (from rsrw_surface.py)
def decode_synop(text):
    """Decode one FM-12 land SYNOP ('AAXX YYGGi IIiii ...'). Returns (idx, rec) or (None, None)."""
    tk = text.replace('=', ' ').split()
    if 'AAXX' in tk: tk = tk[tk.index('AAXX'):]
    if len(tk) < 5 or tk[0] != 'AAXX' or not re.fullmatch(r'\d{4}[\d/]', tk[1]): return None, None
    iw = tk[1][4]; idx = tk[2]
    if not re.fullmatch(r'\d{5}', idx) or 'NIL' in tk[3:5]: return None, None
    end = len(tk)
    for k in ('333', '444', '555'):
        if k in tk[3:]: end = min(end, tk.index(k, 3))
    s1, s3 = tk[3:end], (tk[tk.index('333', 3) + 1:] if '333' in tk[3:] else [])
    if len(s1) < 2: return None, None
    rec = {}; ix = s1[0][1] if len(s1[0]) == 5 else '/'
    vv = s1[0][3:5] if len(s1[0]) == 5 else '//'
    if vv.isdigit():                                               # horizontal visibility, km
        v = int(vv)
        km = v / 10 if v <= 50 else (v - 50 if 56 <= v <= 80 else (30 + (v - 80) * 5 if 81 <= v <= 88 else
             (70 if v == 89 else {90: 0.04, 91: 0.05, 92: 0.2, 93: 0.5, 94: 1, 95: 2, 96: 4, 97: 10, 98: 20, 99: 50}.get(v))))
        if km is not None: rec['vis'] = round(km, 2)
    g = s1[1]
    if len(g) == 5:
        if g[0].isdigit(): rec['N'] = int(g[0])
        dd, ff = g[1:3], g[3:5]
        if dd.isdigit() and ff.isdigit():
            ff = int(ff); i = 2
            if ff == 99 and len(s1) > 2 and s1[2].startswith('00') and s1[2][2:].isdigit(): ff = int(s1[2][2:])
            if dd != '99':
                kt = ff if iw in '34' else ff * 1.94384
                rec['wd'] = int(dd) * 10 % 360 if int(dd) != 0 else 0; rec['ws'] = round(kt)
                if int(dd) > 36: rec.pop('wd'); rec.pop('ws')
    last = 0
    for g in s1[2:]:
        if len(g) != 5 or not g[0].isdigit(): continue
        k = int(g[0])
        if k <= last: continue                                     # groups come in order 1..9
        last = k; b = g[1:]
        if k == 1 and b[0] in '01' and b[1:].isdigit():
            rec['t'] = (-1 if b[0] == '1' else 1) * int(b[1:]) / 10
        elif k == 2 and b[0] in '01' and b[1:].isdigit():
            rec['td'] = (-1 if b[0] == '1' else 1) * int(b[1:]) / 10
        elif k == 4 and b[0] in '09' and b.isdigit():
            v = int(b) / 10; rec['p'] = round(v + 1000 if v < 500 else v, 1)
        elif k == 6 and b[:3].isdigit() and b[3] in '123456789':
            rr = _rain(b[:3])
            if rr is not None: rec['rr'], rec['rr_h'] = rr, {'1': 6, '2': 12, '3': 18, '4': 24, '5': 1, '6': 2, '7': 3, '8': 9, '9': 15}[b[3]]
        elif k == 7 and ix in '14' and b[:2].isdigit():
            rec['ww'] = int(b[:2])
    last = 0
    for g in s3:                                                   # section 3: max / min temperature, 24-h rainfall
        if g == '555': break
        if len(g) != 5 or not g[0].isdigit(): continue
        k = int(g[0])
        if k <= last: continue
        last = k; b = g[1:]
        if k == 1 and b[0] in '01' and b[1:].isdigit():
            rec['tx'] = (-1 if b[0] == '1' else 1) * int(b[1:]) / 10
        elif k == 2 and b[0] in '01' and b[1:].isdigit():
            rec['tn'] = (-1 if b[0] == '1' else 1) * int(b[1:]) / 10
        elif k == 6 and b[:3].isdigit() and b[3] in '123456789' and 'rr' not in rec:
            rr = _rain(b[:3])
            if rr is not None: rec['rr'], rec['rr_h'] = rr, {'1': 6, '2': 12, '3': 18, '4': 24, '5': 1, '6': 2, '7': 3, '8': 9, '9': 15}[b[3]]
        elif k == 7 and b.isdigit():
            rec['rr24'] = 0.0 if b == '9999' else int(b) / 10
    for g in s3:
        if g == '555': break
        if re.fullmatch(r'5[89]\d{3}', g):
            rec['dp24'] = (1 if g[1] == '8' else -1) * int(g[2:]) / 10; break
    if 'rr24' not in rec and rec.get('rr_h') == 24: rec['rr24'] = rec['rr']
    if 't' in rec and 'td' in rec and rec['td'] > rec['t'] + 0.5: rec.pop('td')      # obvious coding error
    return idx, rec


def _rain(rrr):
    v = int(rrr)
    if v <= 988: return float(v)
    if v == 990: return 0.0                                        # trace
    if v >= 991: return round((v - 990) / 10, 1)
    return None



# Indian station positions from the IMD station table (they replace the isd-history positions)
COORDS = {
 "42027": (34.08, 74.83), "42071": (31.63, 74.87), "42079": (31.53, 76.90), "42101": (30.33, 76.47),
 "42111": (30.32, 78.03), "42123": (29.92, 73.88), "42165": (28.00, 73.30), "42182": (28.58, 77.20),
 "42309": (27.23, 94.12), "42314": (27.48, 95.02), "42339": (26.30, 73.02), "42348": (26.82, 75.80),
 "42361": (26.23, 78.25), "42369": (26.75, 80.88), "42379": (26.75, 83.37), "42399": (26.53, 88.72),
 "42410": (26.10, 91.58), "42452": (25.15, 75.85), "42475": (25.45, 81.73), "42492": (25.60, 85.10),
 "42587": (24.05, 84.07), "42591": (24.75, 84.95), "42619": (24.82, 92.80), "42623": (24.77, 93.90),
 "42634": (23.25, 69.67), "42647": (23.07, 72.63), "42667": (23.28, 77.35), "42675": (23.20, 79.95),
 "42701": (23.32, 85.32), "42724": (23.88, 91.25), "42809": (22.65, 88.45), "42840": (21.20, 72.83),
 "42867": (21.10, 79.05), "42875": (21.22, 81.67), "42886": (21.92, 84.08), "42895": (21.52, 86.93),
 "42971": (20.25, 85.83), "43003": (19.12, 72.85), "43014": (19.85, 75.40), "43041": (19.08, 82.03),
 "43063": (18.53, 73.85), "43110": (16.98, 73.33), "43117": (17.67, 75.90), "43128": (17.45, 78.47),
 "43150": (17.72, 83.23), "43185": (16.20, 81.15), "43192": (15.48, 73.82), "43243": (14.90, 79.98),
 "43279": (13.00, 80.18), "43285": (12.92, 74.88), "43295": (12.97, 77.58), "43311": (11.12, 72.73),
 "43333": (11.67, 92.72), "43346": (10.92, 79.83), "43353": (9.95, 76.27), "43369": (8.30, 73.15),
 "43371": (8.48, 76.95),
 "42056": (32.78, 74.83), "42516": (25.57, 91.88), "42706": (23.14, 87.04), "42726": (23.73, 92.76),
 "43049": (19.26, 84.90),
}


def awc_stations_full():
    import gzip
    r = session().get(AWC_STATIONS, timeout=120); r.raise_for_status()
    raw = r.content
    try: raw = gzip.decompress(raw)
    except Exception: pass
    out = {}
    for s in json.loads(raw):
        ic = s.get('icaoId'); la, lo = num(s.get('lat')), num(s.get('lon'))
        if ic and la is not None and lo is not None:
            out[ic] = [round(la, 3), round(lo, 3), (s.get('site') or '')[:28], s.get('country') or '']
    return out


G_MAX_SECONDS = 720
