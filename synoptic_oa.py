#!/usr/bin/env python3
"""
synoptic_oa.py - objective analysis for the "Automatic charts" view of the Global Synoptic Charts tab.

Method: successive-correction (Cressman 1959) analysis. The background is the ECMWF IFS analysis of the hour
(or its 6/12-h first guess until the analysis is published), as stored by synoptic_model.py. The observations of
the same hour (radiosonde, pilot balloon, aircraft; SYNOP, ship, buoy, METAR) correct it where they are:

    for each pass k with radius R_k:   A_k(g) = A_{k-1}(g) + sum_i w_i (O_i - A_{k-1}(x_i)) / sum_i w_i
                                       w_i = (R_k^2 - r_i^2) / (R_k^2 + r_i^2)   for r_i < R_k, else 0

r is the distance on the sphere (in degrees of latitude; longitude differences multiplied by cos(latitude)).
Passes: 1-degree world grid R = 4.0, 2.5, 1.5 degrees; 0.5-degree India grid R = 2.5, 1.5, 0.8 degrees.
Far from observations the analysis is the IFS field unchanged, so data-sparse regions keep the model pattern.

Before use every observation is compared with the background at its place (gross-error check) and dropped if the
difference is larger than: wind (vector) 12 m/s upper air, 8 m/s surface; height 40 m (1000-700 hPa), 60 m
(600-500), 100 m (400-100); temperature 5 degC upper air, 8 degC surface; relative humidity 40 %; MSL pressure 6 hPa.
Upper-air reports below the ground (surface pressure of the background lower than the level) are not used.
MSL pressure is analysed from SYNOP, ship and buoy reports only (METAR gives QNH, not MSL pressure over high ground),
and only where the ground is low (surface pressure of the background 900 hPa or more), because MSL pressure reduced
from high stations (Tibet, Andes, Rockies) is unreliable.

Analysed: upper levels u, v, height, temperature, relative humidity (from T and Td); surface MSL pressure, 10-m u
and v, 2-m temperature and dew point. Vertical velocity, specific humidity, surface pressure and precipitable water
are copied from the IFS field unchanged. Output files have the same layout as the model files (o1_<level>.gz,
o2_<level>.gz) plus oa.json with the number of observations used and rejected and the fit (rms O-B, O-A).
"""
import gzip, json, math
import numpy as np

KT = 1.94384
PASSES = {'g1': (4.0, 2.5, 1.5), 'g2': (2.5, 1.5, 0.8)}
GROSS_W = {'sfc': 8.0, 'up': 12.0}


def gross_z(L): return 40.0 if L >= 700 else (60.0 if L >= 500 else 100.0)


def unpack(raw, G, names):
    """our int16 row-difference gzip file -> {var: 2-d float array}"""
    a = np.frombuffer(gzip.decompress(raw), '<i2').astype(np.int32)
    n = G['nx'] * G['ny']; out = {}
    for k, (nm, sc) in enumerate(names):
        b = a[k * n:(k + 1) * n].reshape(G['ny'], G['nx'])
        out[nm] = np.cumsum(b, axis=1).astype(np.float64) * sc
    return out


def pack(fields, names):
    out = []
    for nm, sc in names:
        q = np.round(np.nan_to_num(fields[nm], nan=0) / sc)
        q = np.clip(q, -32767, 32767).astype(np.int32)
        d = np.diff(q, axis=1, prepend=np.zeros((q.shape[0], 1), np.int32))
        out.append(np.clip(d, -32768, 32767).astype('<i2').tobytes())
    return gzip.compress(b''.join(out), 6)


def rh_of(t, td):
    return 100.0 * np.exp(17.625 * td / (243.04 + td)) / np.exp(17.625 * t / (243.04 + t))


class Grid:
    def __init__(self, G):
        self.G = G; self.nx, self.ny, self.d = G['nx'], G['ny'], G['d']
        self.lon = G['lon0'] + np.arange(self.nx) * self.d
        self.lat = G['lat0'] - np.arange(self.ny) * self.d
        self.glob = self.nx * self.d >= 359.9

    def idx(self, lon, lat):
        """fractional grid index (i, j) or None outside"""
        x = (lon - self.G['lon0']) / self.d
        if self.glob: x %= self.nx
        y = (self.G['lat0'] - lat) / self.d
        if y < 0 or y > self.ny - 1 or (not self.glob and (x < 0 or x > self.nx - 1)): return None
        return x, y

    def interp(self, a, lon, lat):
        p = self.idx(lon, lat)
        if p is None: return math.nan
        x, y = p; i, j = int(x), int(y); fx, fy = x - i, y - j
        i1 = (i + 1) % self.nx if self.glob else min(i + 1, self.nx - 1); j1 = min(j + 1, self.ny - 1)
        return (a[j, i] * (1 - fx) * (1 - fy) + a[j, i1] * fx * (1 - fy) + a[j1, i] * (1 - fx) * fy + a[j1, i1] * fx * fy)


def cressman(grid, field, obs, radii, mask=None):
    """obs: list of (lon, lat, value). Successive correction of `field` (2-d). Returns (analysis, (rms_ob, rms_oa))."""
    A = field.copy()
    if not obs: return A, (None, None)
    lons = np.array([o[0] for o in obs]); lats = np.array([o[1] for o in obs]); vals = np.array([o[2] for o in obs])
    def misfit(F):
        b = np.array([grid.interp(F, lo, la) for lo, la in zip(lons, lats)])
        return vals - b
    d0 = misfit(A); ok = np.isfinite(d0)
    rms_ob = float(np.sqrt(np.mean(d0[ok] ** 2))) if ok.any() else None
    coslat = np.cos(np.radians(grid.lat))
    for R in radii:
        inc = misfit(A); good = np.isfinite(inc)
        num = np.zeros_like(A); den = np.zeros_like(A)
        rj = int(math.ceil(R / grid.d))
        for lo, la, dv in zip(lons[good], lats[good], inc[good]):
            p = grid.idx(lo, la)
            if p is None: continue
            x, y = p; j0, j1 = max(0, int(y) - rj), min(grid.ny - 1, int(y) + rj + 1)
            cl = max(0.2, math.cos(math.radians(la)))
            ri = int(math.ceil(R / grid.d / cl))
            ii = np.arange(int(x) - ri, int(x) + ri + 2)
            if grid.glob: ii = ii % grid.nx
            else: ii = ii[(ii >= 0) & (ii < grid.nx)]
            jj = np.arange(j0, j1 + 1)
            dlat = grid.lat[jj][:, None] - la
            dlon = ((grid.lon[ii][None, :] - lo + 180) % 360) - 180
            dlon = dlon * np.cos(np.radians((grid.lat[jj][:, None] + la) / 2))
            r2 = dlat ** 2 + dlon ** 2
            w = np.where(r2 < R * R, (R * R - r2) / (R * R + r2), 0.0)
            num[np.ix_(jj, ii)] += w * dv; den[np.ix_(jj, ii)] += w
        upd = den > 0
        A[upd] += num[upd] / den[upd]
        if mask is not None: A[~mask] = field[~mask]
    d1 = misfit(A); ok = np.isfinite(d1)
    rms_oa = float(np.sqrt(np.mean(d1[ok] ** 2))) if ok.any() else None
    return A, (rms_ob, rms_oa)


def _uv(wd, kt):
    a = math.radians(wd); s = kt / KT
    return -s * math.sin(a), -s * math.cos(a)


def analyse_level(lev, grid, bg, ua, sf, ac, use_metar_p=False):
    """bg: {var: 2-d} background; returns (analysis {var: 2-d}, stats)"""
    out = {k: v.copy() for k, v in bg.items()}; st = {}
    radii = PASSES['g1' if grid.glob else 'g2']
    if lev == 'sfc':
        sp = None
        obs = {'msl': [], 'u': [], 'v': [], 't': [], 'td': []}
        rej = 0
        for k, r in sf.items():
            la, lo, src = r[0], r[1], r[2]; p, t, td, wd, ws = r[3], r[4], r[5], r[6], r[7]
            if grid.idx(lo, la) is None: continue
            if p is not None and src in 'SHY' and not (grid.interp(bg['sp'], lo, la) < 900):   # not over high ground
                b = grid.interp(bg['msl'], lo, la)
                if math.isfinite(b) and abs(p - b) <= 6: obs['msl'].append((lo, la, p))
                else: rej += 1
            if ws is not None and wd is not None:
                u, v = _uv(wd, ws); bu, bv = grid.interp(bg['10u'], lo, la), grid.interp(bg['10v'], lo, la)
                if math.isfinite(bu) and math.hypot(u - bu, v - bv) <= GROSS_W['sfc']:
                    obs['u'].append((lo, la, u)); obs['v'].append((lo, la, v))
                else: rej += 1
            if t is not None:
                b = grid.interp(bg['2t'], lo, la)
                if math.isfinite(b) and abs(t - b) <= 8: obs['t'].append((lo, la, t))
                else: rej += 1
                if td is not None:
                    b = grid.interp(bg['2d'], lo, la)
                    if math.isfinite(b) and abs(td - b) <= 8: obs['td'].append((lo, la, td))
                    else: rej += 1
        for var, key in (('msl', 'msl'), ('10u', 'u'), ('10v', 'v'), ('2t', 't'), ('2d', 'td')):
            out[var], fit = cressman(grid, bg[var], obs[key], radii)
            st[var] = {'n': len(obs[key]), 'ob': _r(fit[0]), 'oa': _r(fit[1])}
        out['2d'] = np.minimum(out['2d'], out['2t'])
        st['rejected'] = rej
        return out, st
    L = int(lev)
    obs = {'u': [], 'v': [], 'gh': [], 't': [], 'r': []}; rej = 0
    rows = []
    for k, r in ua.items():
        v = r[3].get(str(L)) or r[3].get(L)
        if v: rows.append((r[1], r[0], v[0], v[1], v[2], v[3], v[4]))
    for k, r in (ac or {}).items():
        if int(r[2]) == L: rows.append((r[1], r[0], r[3], r[4], None, r[5], None))
    sp = bg.get('_sp')
    for lo, la, wd, kt, z, t, td in rows:
        if grid.idx(lo, la) is None: continue
        if sp is not None:
            s = grid.interp(sp, lo, la)
            if math.isfinite(s) and s < L: continue
        if kt is not None and wd is not None:
            u, v = _uv(wd, kt); bu, bv = grid.interp(bg['u'], lo, la), grid.interp(bg['v'], lo, la)
            if math.isfinite(bu) and math.hypot(u - bu, v - bv) <= GROSS_W['up']:
                obs['u'].append((lo, la, u)); obs['v'].append((lo, la, v))
            else: rej += 1
        if z is not None:
            b = grid.interp(bg['gh'], lo, la)
            if math.isfinite(b) and abs(z - b) <= gross_z(L): obs['gh'].append((lo, la, z))
            else: rej += 1
        if t is not None:
            b = grid.interp(bg['t'], lo, la)
            if math.isfinite(b) and abs(t - b) <= 5: obs['t'].append((lo, la, t))
            else: rej += 1
            if td is not None:
                rh = float(rh_of(t, td)); b = grid.interp(bg['r'], lo, la)
                if math.isfinite(b) and abs(rh - b) <= 40: obs['r'].append((lo, la, min(100.0, rh)))
                else: rej += 1
    mask = None
    if sp is not None: mask = sp >= L
    for var in ('u', 'v', 'gh', 't', 'r'):
        out[var], fit = cressman(grid, bg[var], obs[var], radii, mask)
        st[var] = {'n': len(obs[var]), 'ob': _r(fit[0]), 'oa': _r(fit[1])}
    out['r'] = np.clip(out['r'], 0, 100)
    st['rejected'] = rej
    out.pop('_sp', None)
    return out, st


def _r(x): return None if x is None else round(x, 2)


def run_slot(slot, meta, get_bytes, ua, sf, ac, put, log=print):
    """Objective analysis of one hour on both grids. get_bytes(name) -> bytes of 'm1_850.gz' etc.;
    put(name, bytes_or_obj) writes 'o1_850.gz' etc. Returns the stats written to oa.json."""
    stats = {'method': 'Cressman successive correction, background ' + meta.get('src', 'ECMWF IFS'),
             'run': meta.get('run'), 'levels': {}}
    upper = [tuple(x) for x in meta['upper']]; surf = [tuple(x) for x in meta['surf']]
    for gi, gname in ((1, 'g1'), (2, 'g2')):
        grid = Grid(meta['grids'][gname])
        try: sfc_bg = unpack(get_bytes(f"m{gi}_sfc.gz"), grid.G, surf)
        except Exception as e:
            log(f"  oa {slot} {gname}: no surface background ({e})"); continue
        a, s = analyse_level('sfc', grid, sfc_bg, ua, sf, ac)
        put(f"o{gi}_sfc.gz", pack(a, surf)); stats['levels'].setdefault('sfc', {})[gname] = s
        for L in meta['levels']:
            if L == 'sfc': continue
            try: bg = unpack(get_bytes(f"m{gi}_{L}.gz"), grid.G, upper)
            except Exception: continue
            bg['_sp'] = sfc_bg['sp']
            a, s = analyse_level(str(L), grid, bg, ua, sf, ac)
            put(f"o{gi}_{L}.gz", pack(a, upper)); stats['levels'].setdefault(str(L), {})[gname] = s
    put('oa.json', stats)
    return stats
