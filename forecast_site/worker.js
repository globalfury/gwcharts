// gwcharts-forecast — the Local Forecast tab (globalweathercharts.com/forecast)
// Built by build_forecast_worker.py (it puts the page HTML in place of __PAGE__). Do not edit the built file by hand.
//
// Routes (Cloudflare): globalweathercharts.com/forecast*   binding CHARTS -> R2 bucket gwcharts
//   /forecast                      search page
//   /forecast/<place-slug>         forecast for a place, e.g. /forecast/lucknow
//   /forecast/<lat>,<lon>          forecast for any point, e.g. /forecast/26.85,80.95
//   /forecast/api/point?lat=&lon=  forecast JSON      /forecast/api/search?q=   place search JSON
// Data (made by forecast_publish.py): forecast/mask.bin, forecast/<model>/latest.json, …/<run>/meta.json, …/<run>/data.bin

const PAGE = __PAGE__;
const SITE = "https://globalweathercharts.com";
const MISSING = -32768;
const SINGLE = ["ifs", "aifs", "gfs"];
const NEARBY = new Set(["NP", "BD", "LK", "BT", "MV", "MM", "PK", "AF"]);
const MODELS = ["ifs", "aifs", "gfs", "ens", "gefs"];
const NAMES = { ifs: "ECMWF IFS", aifs: "ECMWF AIFS", gfs: "NOAA GFS", ens: "ECMWF ENS", gefs: "NOAA GEFS", icon: "DWD ICON", cmc: "ECCC CMC" };
// Blend weights (%) by lead time — see the plan, section 4b. Missing models: weights shared out in proportion.
const WEIGHTS = {
  A: { ifs: 40, aifs: 10, gfs: 30, icon: 10, cmc: 10 },            // days 1–2 (ECMWF ENS no weight; its runs are used for the extremes)
  B: { ifs: 20, aifs: 15, ens: 30, gfs: 15, icon: 10, cmc: 10 },   // days 3–5
  C: { ifs: 10, aifs: 15, ens: 50, gfs: 15, cmc: 10 },             // days 6–10
};
const DISCLAIMER = "Automated forecast generated from global weather models (ECMWF, NOAA, DWD and others) and observations. It is not an official forecast or warning. For weather warnings and decisions affecting safety, always follow your national weather service and local authorities.";
const ATTRIBUTION = "Adapted from ECMWF IFS 15-day Forecast Data by ECMWF, licensed under CC BY 4.0, available at https://data.ecmwf.int/forecasts/ · ECMWF AIFS and ECMWF ENS open data (CC BY 4.0) · NOAA GFS and GEFS, GEFSv12 reforecast (public domain) · Places: GeoNames (CC BY 4.0)";

// ------------------------------------------------------------------ small cache in the isolate
const MEM = new Map();
async function cached(key, ttl, fn) {
  const hit = MEM.get(key);
  if (hit && hit.t > Date.now()) return hit.v;
  const v = await fn();
  if (v !== null && v !== undefined) MEM.set(key, { v, t: Date.now() + ttl });
  return v;
}
async function r2json(env, key) { const o = await env.CHARTS.get(key); return o ? o.json() : null; }
async function r2buf(env, key, range) {
  const o = await env.CHARTS.get(key, range ? { range } : undefined);
  return o ? o.arrayBuffer() : null;
}

// ------------------------------------------------------------------ kept-point mask
const POP = new Uint8Array(256).map((_, i) => { let c = 0, x = i; while (x) { c += x & 1; x >>= 1; } return c; });
async function getMask(env) {
  return cached("mask", 864e5, async () => {
    const b = await r2buf(env, "forecast/mask.bin");
    if (!b) return null;
    const dv = new DataView(b);
    const off = new Uint32Array(722);
    for (let k = 0; k < 722; k++) off[k] = dv.getUint32(k * 4, true);
    return { off, bits: new Uint8Array(b, 722 * 4) };
  });
}
function rank(mask, j, i) {
  const row = j * 180, byte = i >> 3, bit = i & 7;
  if (!((mask.bits[row + byte] >> bit) & 1)) return -1;
  let r = mask.off[j];
  for (let k = 0; k < byte; k++) r += POP[mask.bits[row + k]];
  return r + POP[mask.bits[row + byte] & ((1 << bit) - 1)];
}
// numpy-style round half to even (forecast_publish.py uses np.rint for the local-day rule)
function rint(x) { const f = Math.floor(x), d = x - f; return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1); }
const phaseOf = lon => ((-6 * rint(lon / 90)) % 24 + 24) % 24;   // UTC hour where the local day starts

function corners(lat, lon) {
  const y = (90 - lat) / 0.25, x = (((lon + 180) % 360) + 360) % 360 / 0.25;
  const j0 = Math.min(Math.max(Math.floor(y), 0), 719), i0 = Math.floor(x) % 1440;
  const fy = Math.min(Math.max(y - j0, 0), 1), fx = x - Math.floor(x);
  const i1 = (i0 + 1) % 1440;
  return [[j0, i0, (1 - fy) * (1 - fx)], [j0, i1, (1 - fy) * fx], [j0 + 1, i0, fy * (1 - fx)], [j0 + 1, i1, fy * fx]]
    .map(([j, i, w]) => ({ j, i, w, lon: -180 + 0.25 * i }));
}

// ------------------------------------------------------------------ model data at a point
async function latestRuns(env) {
  // newest published run of each model, and the run before it (for "change since the previous run")
  return cached("latest", 120e3, async () => {
    const cur = {}, prev = {};
    await Promise.all(MODELS.map(async m => {
      const l = await r2json(env, `forecast/${m}/latest.json`);
      if (!l) return;
      const meta = await cached(`meta:${m}:${l.run}`, 864e5, () => r2json(env, `forecast/${m}/${l.run}/meta.json`));
      if (meta) cur[m] = meta;
      if (l.prev && m !== "gefs") {
        const pm = await cached(`meta:${m}:${l.prev}`, 864e5, () => r2json(env, `forecast/${m}/${l.prev}/meta.json`));
        if (pm) prev[m] = pm;
      }
    }));
    return { cur, prev };
  });
}

async function readRecords(env, key, recLen, pts) {
  // pts: [{r (rank), w}] ; adjacent ranks read together. Returns [{w, a: Int16Array}]
  const recB = recLen * 2;
  const groups = [];
  [...pts].sort((a, b) => a.r - b.r).forEach(p => {
    const g = groups[groups.length - 1];
    if (g && p.r === g.r0 + g.items.length) g.items.push(p); else groups.push({ r0: p.r, items: [p] });
  });
  const out = [];
  await Promise.all(groups.map(async g => {
    const buf = await r2buf(env, key, { offset: g.r0 * recB, length: g.items.length * recB });
    if (!buf) return;
    g.items.forEach((p, k) => out.push({ ...p, a: new Int16Array(buf.slice(k * recB, (k + 1) * recB)) }));
  }));
  return out;
}
function mix(recs, idx) {
  let s = 0, w = 0;
  for (const r of recs) { const v = r.a[idx]; if (v !== MISSING && r.w > 0) { s += v * r.w; w += r.w; } }
  return w > 0 ? s / w : null;
}

async function cornersAt(env, lat, lon) {
  const mask = await getMask(env);
  if (!mask) return null;
  return corners(lat, lon).filter(c => c.w > 1e-6).map(c => ({ ...c, r: rank(mask, c.j, c.i) })).filter(c => c.r >= 0);
}

async function normalsAt(env, cs) {
  // ERA5 1991–2020 normal max/min for each day of the year (366), and the season limits
  const recs = await readRecords(env, "forecast/era5/normals_pt.bin", 734, cs);
  if (!recs.length) return null;
  const tx = [], tn = [];
  for (let d = 0; d < 366; d++) { tx.push(mix(recs, d) / 10); tn.push(mix(recs, 366 + d) / 10); }
  return { tx, tn, tnLimit: mix(recs, 732) / 10, txLimit: mix(recs, 733) / 10 };
}

async function pointData(env, cs, lon, metas) {
  const phase = phaseOf(lon);
  const models = {};
  await Promise.all(Object.entries(metas).map(async ([m, meta]) => {
    const recs = await readRecords(env, `forecast/${meta.model}/${meta.run}/data.bin`, meta.record, cs);
    if (!recs.length) return;
    const run = Date.UTC(+meta.run.slice(0, 4), +meta.run.slice(4, 6) - 1, +meta.run.slice(6, 8), +meta.run.slice(8, 10));
    const valid = meta.steps.map(s => run + s * 36e5);
    if (meta.kind === "gefs") {
      const nv = meta.vars.length;
      const periods = meta.periods.map((p, k) => {
        const o = { ...p };
        meta.vars.forEach((v, q) => { const x = mix(recs, k * nv + q); o[v] = x === null ? null : x / meta.scale[q]; });
        return o;
      });
      models[m] = { kind: "gefs", run, made: meta.made, valid: [], periods, members: meta.members.length };
      return;
    }
    if (meta.kind === "single") {
      const nv = meta.vars.length, ser = {};
      meta.vars.forEach((v, q) => {
        ser[v] = meta.steps.map((_, k) => { const x = mix(recs, k * nv + q); return x === null ? null : x / meta.scale[q] + meta.offset[q]; });
      });
      models[m] = { kind: "single", run, made: meta.made, valid, ser };
    } else {
      const ns = meta.steps.length, nsv = meta.slot_vars.length, ndv = meta.day_vars.length;
      const slot = {};
      meta.slot_vars.forEach((v, q) => { slot[v] = meta.steps.map((_, k) => { const x = mix(recs, k * nsv + q); return x === null ? null : x / meta.slot_scale[q]; }); });
      // daily values: only grid points that use the same local-day rule as the place
      const same = recs.filter(r => phaseOf(r.lon) === phase);
      const use = same.length ? same : recs;
      const r0 = +meta.run.slice(8, 10);
      const d0 = Math.ceil((r0 + 1 - phase) / 24) - 1;
      const runDay = run - r0 * 36e5;
      const days = [];
      for (let d = 0; d < meta.ndays; d++) {
        const o = { end: runDay + (phase + 24 * (d + d0 + 1)) * 36e5 };
        meta.day_vars.forEach((v, q) => { const x = mix(use, ns * nsv + d * ndv + q); o[v] = x === null ? null : x / meta.day_scale[q]; });
        if (o.nslot !== null) o.nslot = Math.round(o.nslot);
        if (o.nslot) days.push(o);
      }
      models[m] = { kind: "ens", run, made: meta.made, valid, slot, days, members: meta.members };
    }
  }));
  return { models, phase };
}

// ------------------------------------------------------------------ places
async function getPlaces(env) {
  return cached("places", 6 * 36e5, async () => {
    const p = await r2json(env, "forecast/places.json");
    if (!p) return null;
    const slug = new Map();
    p.norm = p.places.map(x => norm(x[1] || x[0]));
    p.places.forEach((x, k) => { const s = slugify(x[1] || x[0]); if (s && !slug.has(s)) slug.set(s, k); });
    p.slug = slug;
    return p;
  });
}
function norm(s) { return (s || "").normalize("NFKD").replace(/[̀-ͯ]/g, "").toLowerCase().replace(/[^a-z0-9]+/g, " ").trim(); }
function slugify(s) { return norm(s).replace(/ /g, "-"); }
function km(a, b, c, d) {
  const R = 6371, r = Math.PI / 180, x = Math.sin((c - a) * r / 2) ** 2 + Math.cos(a * r) * Math.cos(c * r) * Math.sin((d - b) * r / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(x));
}
function placeObj(P, k) {
  const x = P.places[k], s = slugify(x[1] || x[0]);
  return { name: x[0], state: x[2], cc: x[3], country: P.countries[x[3]] || x[3], lat: x[4], lon: x[5], pop: x[6], tz: P.tz[x[7]], elev: x[8],
           url: P.slug.get(s) === k ? `/forecast/${s}` : `/forecast/${x[4].toFixed(2)},${x[5].toFixed(2)}` };
}
function nearestPlace(P, lat, lon, maxKm) {
  let best = -1, bd = maxKm;
  for (let k = 0; k < P.places.length; k++) {
    const x = P.places[k];
    if (Math.abs(x[4] - lat) > 3) continue;
    const d = km(lat, lon, x[4], x[5]);
    if (d < bd - (x[6] > 100000 ? 2 : 0)) { bd = d; best = k; }
  }
  return best < 0 ? null : { k: best, km: bd };
}
function search(P, q) {
  const n = norm(q);
  if (!n) return [];
  const parts = q.split(",").map(norm).filter(Boolean);
  const head = parts[0] || n, rest = parts.slice(1).join(" ");
  const res = [];
  for (let k = 0; k < P.places.length && res.length < 400; k++) {
    const x = P.places[k];
    let hit = P.norm[k].startsWith(head) ? (P.norm[k] === head ? 3 : 2) : 0;
    if (!hit) for (const o of x[9] || []) { const no = norm(o); if (no.startsWith(head)) { hit = 2; break; } }
    if (!hit) continue;
    if (rest) { const st = norm(x[2]) + " " + norm(P.countries[x[3]] || "") + " " + x[3].toLowerCase(); if (!st.includes(rest)) continue; }
    res.push([hit, x[6] * (x[3] === "IN" ? 10 : NEARBY.has(x[3]) ? 3 : 1), k]);       // India first, then its neighbours
  }
  res.sort((a, b) => b[0] - a[0] || b[1] - a[1]);
  return res.slice(0, 8).map(r => placeObj(P, r[2]));
}

// ------------------------------------------------------------------ helpers for the forecast
const r1 = x => x === null || x === undefined || !isFinite(x) ? null : Math.round(x * 10) / 10;
const ri = x => x === null || x === undefined || !isFinite(x) ? null : Math.round(x);
function blend(vals, cls) {
  const W = WEIGHTS[cls]; let s = 0, w = 0; const used = [];
  for (const [m, v] of Object.entries(vals)) if (v !== null && v !== undefined && isFinite(v) && W[m]) { s += v * W[m]; w += W[m]; used.push(m); }
  return w ? { v: s / w, used, wts: Object.fromEntries(used.map(m => [m, Math.round(1000 * W[m] / w) / 10])) } : { v: null, used: [], wts: {} };
}
function compass(u, v) {
  if (u === null || v === null) return "";
  const d = (Math.atan2(-u, -v) * 180 / Math.PI + 360) % 360;
  return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][Math.round(d / 45) % 8];
}
function rh(t, td) {
  if (t === null || td === null) return null;
  const e = T => Math.exp(17.625 * T / (243.04 + T));
  return Math.min(100, 100 * e(td) / e(t));
}
function feels(t, rhv, kmh) {
  if (t === null) return null;
  if (t >= 27 && rhv !== null && rhv >= 40) {
    const F = t * 9 / 5 + 32, R = rhv;
    const HI = -42.379 + 2.04901523 * F + 10.14333127 * R - .22475541 * F * R - .00683783 * F * F - .05481717 * R * R + .00122874 * F * F * R + .00085282 * F * R * R - .00000199 * F * F * R * R;
    return (HI - 32) * 5 / 9;
  }
  if (t <= 10 && kmh !== null && kmh > 4.8) return 13.12 + .6215 * t - 11.37 * kmh ** .16 + .3965 * t * kmh ** .16;
  return t;
}
function fmt(ms, tz, opt) { return new Intl.DateTimeFormat("en-GB", { timeZone: tz, ...opt }).format(new Date(ms)); }
function localHour(ms, tz) { return +new Intl.DateTimeFormat("en-GB", { timeZone: tz, hour: "2-digit", hourCycle: "h23" }).format(new Date(ms)); }
function sunTimes(noonMs, lat, lon) {
  const r = Math.PI / 180, jd = noonMs / 864e5 + 2440587.5;
  const n = Math.round(jd - 2451545.0 + 0.0008), Js = n - lon / 360;
  const M = (357.5291 + 0.98560028 * Js) % 360, C = 1.9148 * Math.sin(M * r) + 0.02 * Math.sin(2 * M * r) + 0.0003 * Math.sin(3 * M * r);
  const L = (M + C + 180 + 102.9372) % 360, Jt = 2451545.0 + Js + 0.0053 * Math.sin(M * r) - 0.0069 * Math.sin(2 * L * r);
  const sd = Math.sin(L * r) * Math.sin(23.4397 * r), cd = Math.cos(Math.asin(sd));
  const cw = (Math.sin(-0.833 * r) - Math.sin(lat * r) * sd) / (Math.cos(lat * r) * cd);
  if (cw > 1) return { polar: "night" }; if (cw < -1) return { polar: "day" };
  const w = Math.acos(cw) / r / 360, toMs = J => (J - 2440587.5) * 864e5;
  return { rise: toMs(Jt - w), set: toMs(Jt + w) };
}

// ------------------------------------------------------------------ the forecast
const RAIN_CATS = [50, 100, 150, 250], GUST_CATS = [50, 75, 100], TX_ABS = [40, 43, 45, 47], TN_ABS = [6, 4, 2, 0], DEP = [3, 6, 9];
function ymd(ms, tz) { return new Intl.DateTimeFormat("en-CA", { timeZone: tz, year: "numeric", month: "2-digit", day: "2-digit" }).format(new Date(ms)); }
function doy366(iso) {
  const [y, m, d] = iso.split("-").map(Number);
  const n = Math.round((Date.UTC(y, m - 1, d) - Date.UTC(y, 0, 1)) / 864e5) + 1;
  const leap = (y % 4 === 0 && y % 100 !== 0) || y % 400 === 0;
  return leap || n < 60 ? n : n + 1;
}
const FOGW = { ifs: 70, aifs: 5, gfs: 25 };   // fog and mist weights (%)
const lvl3 = ["Low", "Medium", "High"];
function spreadLevel(sp) { return sp < 2 ? 2 : sp <= 4 ? 1 : 0; }

function buildForecast(pd, place, now, N) {
  const { models, phase } = pd, tz = place.tz;
  const ens = models.ens || null, singles = SINGLE.filter(m => models[m]);
  const M = ens ? ens.members || 50 : 50;
  const H = 36e5;
  const slotsIn = (m, a, b) => models[m].valid.map((t, k) => [t, k]).filter(([t]) => t > a && t <= b).map(([, k]) => k);
  // ---- one 6-hourly time, blended
  function slotAt(t, cls) {
    const pick = v => Object.fromEntries(singles.map(m => { const k = models[m].valid.indexOf(t); return [m, k < 0 ? null : models[m].ser[v][k]]; }));
    const ek = ens ? ens.valid.indexOf(t) : -1;
    const t2 = blend({ ...pick("t2"), ens: ek >= 0 ? ens.slot.t2mean[ek] : null }, cls).v;
    const td = blend(pick("td2"), cls).v, u = blend(pick("u10"), cls).v, v = blend(pick("v10"), cls).v;
    const tcc = blend(pick("tcc"), cls).v, lcc = blend(pick("lcc"), cls).v;
    const kmh = u === null ? null : Math.hypot(u, v) * 3.6, RH = rh(t2, td);
    const hr = localHour(t, tz), night = hr >= 20 || hr <= 9;
    const pr = pick("tp6"), PS = {};
    for (const m of Object.keys(pr)) PS[m] = pr[m] === null ? null : pr[m] >= 0.2 ? 100 : 0;
    if (ek >= 0) PS.ens = ens.slot.pop02[ek];
    const pops = blend(PS, cls).v;
    // fog and mist: own fixed weights IFS 70 · AIFS 5 · GFS 25 (a missing value is left out and the rest renormalised)
    let flag = "", wouldFog = false, fi = null;
    const fw = v => { let s = 0, ws = 0; for (const m of Object.keys(FOGW)) { const M = models[m]; if (!M) continue; const k = M.valid.indexOf(t);
        const x = k < 0 || !M.ser[v] ? null : M.ser[v][k]; if (x === null || x === undefined || Number.isNaN(x)) continue; s += FOGW[m] * x; ws += FOGW[m]; }
      return ws ? s / ws : null; };
    const used = Object.keys(FOGW).filter(m => models[m] && models[m].valid.indexOf(t) >= 0);
    if (used.length) {
      const ft2 = fw("t2"), ftd = fw("td2"), fu = fw("u10"), fv = fw("v10"), flcc = fw("lcc");
      const PR = {}; for (const m of used) { const x = models[m].ser.tp6[models[m].valid.indexOf(t)]; if (x !== null && x !== undefined) PR[m] = x >= 0.2 ? 100 : 0; }
      let ps = 0, pw = 0; for (const m in PR) { ps += FOGW[m] * PR[m]; pw += FOGW[m]; }
      const fpop = pw ? ps / pw : null;
      const fkmh = fu === null || fv === null ? null : Math.hypot(fu, fv) * 3.6, fRH = rh(ft2, ftd);
      fi = { dep: ft2 !== null && ftd !== null ? ft2 - ftd : null, RH: fRH, kmh: fkmh, lcc: flcc, pop: fpop, used };
      const wet = fpop !== null && fpop >= 30;
      if (night && fi.dep !== null && fkmh !== null) {
        if ((fi.dep <= 1 || fRH >= 95) && fkmh <= 5 && (flcc === null || flcc <= 25 || flcc >= 90)) wouldFog = true;
        if (wouldFog && !wet) flag = "Fog likely";
        else if (!wouldFog && fRH >= 85 && fkmh <= 10 && !wet) flag = "Mist";
      }
      fi.rainBlock = wouldFog && wet;
    }
    return { t, t2, td, u, v, kmh, tcc, lcc, RH, flag, fi, pops, hr, night };
  }
  const day0 = Math.floor((now - phase * H) / (24 * H)) * 24 * H + phase * H + 24 * H;   // end of the local day holding "now"
  const days = [], corr = { x: [], n: [] };
  for (let n = 0; n < 15; n++) {
    const end = day0 + n * 24 * H, start = end - 24 * H, noon = end - 12 * H, cls = n < 2 ? "A" : n < 5 ? "B" : "C";
    const ed0 = ens ? ens.days.find(d => Math.abs(d.end - end) < 60e3) : null;
    const ed = ed0 && ed0.nslot >= 3 ? ed0 : null;
    const date = ymd(noon, tz);
    const dm = fmt(noon, tz, { weekday: "short", day: "numeric", month: "short" });
    const label = n === 0 ? "Today" : n === 1 ? "Tomorrow" : fmt(noon, tz, { weekday: "short" });
    // ERA5 normal and season for this local date
    let nd = null;
    if (N) {
      const q = doy366(date) - 1, tx = N.tx[q], tn = N.tn[q];
      nd = { tx: r1(tx), tn: r1(tn), season: tn <= N.tnLimit ? "winter" : tx >= N.txLimit ? "summer" : null };
    }
    // single models over the local day
    const per = {};
    if (n < 10) for (const m of singles) {
      const ks = slotsIn(m, start, end);
      if (ks.length < 3) continue;
      const S = models[m].ser, vals = f => ks.map(k => S[f][k]).filter(x => x !== null);
      const t2 = vals("t2"), tx = vals("tx6"), tn = vals("tn6"), tp = vals("tp6"), g = vals("gust");
      per[m] = { t2max: t2.length ? Math.max(...t2) : null, t2min: t2.length ? Math.min(...t2) : null,
                 tx: tx.length ? Math.max(...tx) : null, tn: tn.length ? Math.min(...tn) : null,
                 rain: tp.length ? tp.reduce((a, b) => a + b, 0) : null, gust: g.length ? Math.max(...g) * 3.6 : null };
    }
    const detailed = Object.keys(per).length > 0;
    if (!detailed && !ed) continue;
    // ---- extremes from the ECMWF ensemble (every day, whatever its weight in the blend)
    const X = ed ? {
      rmax: r1(ed.rmax), rp90: r1(ed.rp90), rcat: [ed.r50, ed.r100, ed.r150, ed.r250].map(ri),
      gmax: ri(ed.gmax), gp90: ri(ed.gp90), gcat: [ed.g50, ed.g75, ed.g100].map(ri),
      txmax: r1(ed.txmax), txp10: r1(ed.txp10), txp50: r1(ed.txp50), txp90: r1(ed.txp90),
      tnmin: r1(ed.tnmin), tnp10: r1(ed.tnp10), tnp50: r1(ed.tnp50), tnp90: r1(ed.tnp90),
      txd: [ed.txd3, ed.txd6, ed.txd9].map(ri), tnd: [ed.tnd3, ed.tnd6, ed.tnd9].map(ri),
      txabs: [ed.tx40, ed.tx43, ed.tx45, ed.tx47].map(ri), tnabs: [ed.tn6, ed.tn4, ed.tn2, ed.tn0].map(ri),
      pop: ri(ed.pop1), wet: Math.round((ed.pop1 || 0) * M / 100), members: M,
      lo: r1(ed.wet25), hi: r1(ed.wet75), rmean: r1(ed.rmean) } : null;
    const lines = [];
    if (X && X.rmax !== null && X.rmax >= 50) lines.push({ cls: "wet", text: [`Wettest model run: ${Math.round(X.rmax)} mm`] });
    let tail = null;
    if (X && nd && nd.season === "winter") {
      const k = DEP.filter((_, i) => X.tnd[i] > 0).pop();
      const used = TN_ABS.map((thr, i) => ({ thr, pct: X.tnabs[i], used: nd.tn > thr }));
      tail = { kind: "winter", extreme: X.tnmin, p: X.tnp10, normal: nd.tn, dep: X.tnd, abs: used };
      if (k || used.some(u => u.used && u.pct > 0))
        lines.push({ cls: "cold", text: [`Coldest model run: ${Math.round(X.tnmin)} °C`].concat(k ? [`Night up to ${k} °C colder than normal`] : []) });
    } else if (X && nd && nd.season === "summer") {
      const k = DEP.filter((_, i) => X.txd[i] > 0).pop();
      const used = TX_ABS.map((thr, i) => ({ thr, pct: X.txabs[i], used: nd.tx < thr }));
      tail = { kind: "summer", extreme: X.txmax, p: X.txp90, normal: nd.tx, dep: X.txd, abs: used };
      if (k || used.some(u => u.used && u.pct > 0))
        lines.push({ cls: "hot", text: [`Warmest model run: ${Math.round(X.txmax)} °C`].concat(k ? [`Day up to ${k} °C warmer than normal`] : []) });
    }
    const singleG = Object.values(per).map(p => p.gust).filter(x => x !== null);
    const gTop = Math.max(singleG.length ? Math.max(...singleG) : 0, X && X.gmax !== null ? X.gmax : 0);
    if (gTop >= 50) lines.push({ cls: "gust", text: [`Strongest gust in the models: ${Math.round(gTop)} km/h`] });
    const sun = sunTimes(noon, place.lat, place.lon);
    const hm = ms => fmt(ms, tz, { hour: "2-digit", minute: "2-digit", hourCycle: "h23" });
    const base = { n, date, label, dm, lines, sunrise: sun.rise ? hm(sun.rise) : null, sunset: sun.set ? hm(sun.set) : null, polar: sun.polar || null,
                   rmean: X ? X.rmean : null };
    // ---- agreement: rain, Tmax, Tmin, each on its own
    const agree = {};
    if (X) {
      const p = X.pop;
      agree.rain = { lvl: lvl3[p <= 10 || p >= 90 ? 2 : p >= 25 && p <= 75 ? 0 : 1], val: `${p} % runs wet` };
    }
    if (!detailed) {
      // days 11–15 (or a day the single runs do not reach): ECMWF ensemble only, as ranges
      if (X) {
        agree.tmax = { lvl: lvl3[spreadLevel(X.txp90 - X.txp10)], val: `spread ${(X.txp90 - X.txp10).toFixed(1)} °C` };
        agree.tmin = { lvl: lvl3[spreadLevel(X.tnp90 - X.tnp10)], val: `spread ${(X.tnp90 - X.tnp10).toFixed(1)} °C` };
      }
      const P = X ? X.pop : null;
      days.push({ ...base, kind: "ext", trange: [ri(X.txp10), ri(X.txp90)], nrange: [ri(X.tnp10), ri(X.tnp90)], tmid: ri(X.txp50), tnmid: ri(X.tnp50),
                  pop: P, rain: P >= 20 && X.lo !== null ? [X.lo, X.hi] : null,
                  ex: { ensOnly: true, X, normal: nd, tail, agree, weights: { ens: 100 } } });
      continue;
    }
    // ---- daily blend (days 1–10)
    const ref = ["ifs", "gfs"].find(m => per[m] && per[m].tx !== null && per[m].t2max !== null);
    const cx = ref ? per[ref].tx - per[ref].t2max : 0, cn = ref ? per[ref].tn - per[ref].t2min : 0;
    if (ref) { corr.x.push(cx); corr.n.push(cn); }
    const TX = {}, TN = {}, RAIN = {}, GU = {};
    for (const m of Object.keys(per)) {
      TX[m] = per[m].tx !== null ? per[m].tx : per[m].t2max === null ? null : per[m].t2max + cx;   // AIFS: corrected 6-hourly values
      TN[m] = per[m].tn !== null ? per[m].tn : per[m].t2min === null ? null : per[m].t2min + cn;
      RAIN[m] = per[m].rain; GU[m] = per[m].gust;
    }
    if (X) { TX.ens = X.txp50; TN.ens = X.tnp50; }                     // the ensemble's own max/min (median of the runs)
    const bx = blend(TX, cls), bn = blend(TN, cls), bg = blend(GU, cls);
    const PM = {};
    for (const m of Object.keys(RAIN)) PM[m] = RAIN[m] === null ? null : RAIN[m] >= 1 ? 100 : 0;
    if (X) PM.ens = X.pop;
    const pb = blend(PM, cls), P = pb.v === null ? null : Math.round(pb.v);
    const times = [...new Set(singles.flatMap(m => models[m].valid.filter(t => t > start && t <= end)))].sort();
    const sl = times.map(t => slotAt(t, cls));
    const dayS = sl.filter(s => s.hr >= 7 && s.hr <= 18);
    const cloud = (dayS.length ? dayS : sl).map(s => s.tcc).filter(x => x !== null);
    const tcc = cloud.length ? cloud.reduce((a, b) => a + b, 0) / cloud.length : null;
    const uu = sl.map(s => s.u).filter(x => x !== null), vv = sl.map(s => s.v).filter(x => x !== null);
    const um = uu.length ? uu.reduce((a, b) => a + b) / uu.length : null, vm = vv.length ? vv.reduce((a, b) => a + b) / vv.length : null;
    const kmh = sl.map(s => s.kmh).filter(x => x !== null);
    const fogM = sl.some(s => s.flag === "Fog likely" && s.hr <= 9), fogN = sl.some(s => s.flag === "Fog likely" && s.hr >= 20);
    const mistM = !fogM && sl.some(s => s.flag === "Mist" && s.hr <= 9);
    const lo = X && X.lo !== null && P >= 20 ? X.lo : null, hi = lo !== null ? X.hi : null;
    // agreement on temperatures: ensemble spread, one step lower when IFS, AIFS and GFS differ by more than 3 °C
    const sx = singles.map(m => TX[m]).filter(x => x !== null && x !== undefined), sn = singles.map(m => TN[m]).filter(x => x !== null && x !== undefined);
    const dis = a => a.length > 1 && Math.max(...a) - Math.min(...a) > 3;
    if (X) {
      let a = spreadLevel(X.txp90 - X.txp10); if (dis(sx)) a = Math.max(0, a - 1);
      agree.tmax = { lvl: lvl3[a], val: `spread ${(X.txp90 - X.txp10).toFixed(1)} °C` + (dis(sx) ? ", single models differ > 3 °C" : "") };
      let b = spreadLevel(X.tnp90 - X.tnp10); if (dis(sn)) b = Math.max(0, b - 1);
      agree.tmin = { lvl: lvl3[b], val: `spread ${(X.tnp90 - X.tnp10).toFixed(1)} °C` + (dis(sn) ? ", single models differ > 3 °C" : "") };
    }
    // words and icon
    const tmax = bx.v, tmin = bn.v;
    const snow = tmax !== null && tmax <= 2, mixed = !snow && tmax !== null && tmin !== null && tmax <= 6 && tmin <= 1;
    const what = snow ? "snow" : mixed && P !== null && P >= 20 ? "rain or snow" : "rain";
    let sky = tcc === null ? "" : tcc < 15 ? "sunny" : tcc < 40 ? "mostly sunny" : tcc < 70 ? "partly cloudy" : tcc < 90 ? "mostly cloudy" : "cloudy";
    if (sky === "sunny" && P !== null && P >= 20) sky = "mostly sunny";
    const heavy = hi !== null && P >= 30 ? (hi >= 250 ? "exceptionally heavy" : hi >= 150 ? "extremely heavy" : hi >= 100 ? "very heavy" : hi >= 50 ? "heavy" : "") : "";
    let rainTxt = P === null ? "" : P >= 70 ? `${cap(what)} likely` : P >= 40 ? `Chance of ${what}` : P >= 20 ? `Slight chance of ${what}` : P >= 10 ? `${cap(what)} unlikely` : `No ${what} expected`;
    if (heavy && !snow) rainTxt += `, ${heavy} rain possible`;
    const first = fogM ? `Fog in the early morning, then ${sky || "clearing"}` : mistM ? `Mist in the morning, then ${sky || "clearing"}` : cap(sky);
    let text = [first, rainTxt].filter(Boolean).join(". ") + ".";
    if (bg.v !== null && bg.v >= 50) text += " Gusty winds.";
    if (fogN && !fogM) text += " Fog possible late at night.";
    const icon = snow && P !== null && P >= 30 ? "snow" : P !== null && P >= 60 ? (heavy ? "heavy" : "rain") : P !== null && P >= 30 ? "showers"
      : fogM ? "fog" : mistM ? "mist" : sky === "sunny" ? "sun" : sky === "mostly sunny" ? "mostlysun" : sky === "partly cloudy" || !sky ? "partly" : "cloud";
    const fog = sl.filter(s => s.night && s.fi).map(s => ({ time: fmt(s.t, tz, { weekday: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hourCycle: "h23" }),
      dep: r1(s.fi.dep), rh: ri(s.fi.RH), kmh: ri(s.fi.kmh), lcc: ri(s.fi.lcc), pop: ri(s.fi.pop), used: s.fi.used.join("+"),
      flag: s.flag || (s.fi.rainBlock ? "– (rain)" : "–") }));
    const ex = {
      weights: bx.wts, tx: { ...Object.fromEntries(Object.entries(TX).map(([m, v]) => [m, r1(v)])), blend: r1(tmax) },
      tn: { ...Object.fromEntries(Object.entries(TN).map(([m, v]) => [m, r1(v)])), blend: r1(tmin) }, ensBracket: !WEIGHTS[cls].ens,
      rain: Object.fromEntries(Object.entries(RAIN).map(([m, v]) => [m, r1(v)])),
      pop: { v: P, parts: Object.entries(PM).filter(([m, v]) => v !== null && pb.wts[m]).map(([m, v]) => [m, Math.round(v), pb.wts[m]]) },
      gust: { ...Object.fromEntries(Object.entries(GU).filter(([, v]) => v !== null).map(([m, v]) => [m, ri(v)])), blend: ri(bg.v) },
      X, normal: nd, tail, agree, fog };
    days.push({ ...base, kind: "day", tmax: ri(tmax), tmin: ri(tmin), pop: P, rain: lo !== null ? [lo, hi] : null,
                wind: { kmh: kmh.length ? ri(kmh.reduce((a, b) => a + b) / kmh.length) : null, dir: compass(um, vm) },
                gustTop: ri(gTop), cloud: ri(tcc), fog: fogM, icon, text, ex });
  }
  // ---- trend sentence for days 11–15 (ensemble median vs the last daily days)
  const avg = a => a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0;
  const ext = days.filter(d => d.kind === "ext" && d.n >= 10), near = days.filter(d => d.kind === "day" && d.n >= 7);
  let trend = "";
  if (ext.length && near.length) {
    const dT = avg(ext.map(d => d.tmid)) - avg(near.map(d => d.tmax).filter(x => x !== null));
    const farP = avg(ext.map(d => d.pop || 0)), nearP = avg(days.filter(d => d.kind === "day" && d.n >= 5).map(d => d.pop || 0));
    const tt = dT >= 1.5 ? "turning warmer" : dT <= -1.5 ? "turning cooler" : "temperatures much the same";
    const pp = farP >= nearP + 15 ? "rain chance rising" : farP <= nearP - 15 ? "rain chance falling" : farP < 15 ? "mostly dry" : "some chance of rain at times";
    trend = cap(`${tt}, ${pp}`) + ".";
  }
  // ---- days 16–30: NOAA GEFS against its own climate
  const weeks = [];
  if (models.gefs) for (const p of models.gefs.periods) {
    const f = (d, o) => new Intl.DateTimeFormat("en-GB", { timeZone: "UTC", ...o }).format(d);
    const A = new Date(p.first + "T12:00:00Z"), B = new Date(p.last + "T12:00:00Z");
    const label = A.getUTCMonth() === B.getUTCMonth() ? `${f(A, { day: "numeric" })}–${f(B, { day: "numeric", month: "short" })}` : `${f(A, { day: "numeric", month: "short" })} – ${f(B, { day: "numeric", month: "short" })}`;
    const pa = p.pabove, pbl = p.pbelow;
    let t = { cat: "near", chance: pa === null ? null : Math.max(0, Math.round(100 - pa - pbl)) };
    if (pa !== null && (pa >= 50 || (pa >= 40 && pa >= pbl + 20))) t = { cat: "warmer", chance: Math.round(pa) };
    else if (pbl !== null && (pbl >= 50 || (pbl >= 40 && pbl >= pa + 20))) t = { cat: "colder", chance: Math.round(pbl) };
    t.anom = r1(p.tanom);
    let r;
    if (p.dryclim >= 0.5) r = p.rmean !== null && p.rmean >= 5 ? { cat: "some", text: `Some rain possible (about ${Math.round(p.rmean)} mm), though this is normally a dry time` } : { cat: "dry", text: "Little or no rain, as normal for the season" };
    else if (p.pwet !== null && (p.pwet >= 50 || (p.pwet >= 40 && p.pwet >= p.pdry + 20))) r = { cat: "wetter", text: `Wetter than normal (${Math.round(p.pwet)} % chance)` };
    else if (p.pdry !== null && (p.pdry >= 50 || (p.pdry >= 40 && p.pdry >= p.pwet + 20))) r = { cat: "drier", text: `Drier than normal (${Math.round(p.pdry)} % chance)` };
    else r = { cat: "near", text: "Rain near normal" };
    r.mean = r1(p.rmean); r.normal = r1(p.rclim);
    const ttxt = t.cat === "warmer" ? `Warmer than normal (${t.chance} % chance), about ${t.anom >= 0 ? "+" : ""}${t.anom} °C`
      : t.cat === "colder" ? `Colder than normal (${t.chance} % chance), about ${t.anom} °C` : `Temperature near normal (${t.anom >= 0 ? "+" : ""}${t.anom} °C)`;
    weeks.push({ first: p.first, last: p.last, label, days: p.days, temp: t, rain: r, ttxt, rtxt: r.text, members: models.gefs.members });
  }
  const runs = Object.fromEntries(Object.entries(models).map(([m, d]) => [m, { name: NAMES[m], run: fmt(d.run, "UTC", { day: "numeric", month: "short", hour: "2-digit", hourCycle: "h23" }) + " UTC" }]));
  const made = Object.values(models).map(d => Date.parse(d.made)).filter(isFinite);
  return { days, trend, weeks, runs, made: made.length ? new Date(Math.max(...made)).toISOString() : null, missing: MODELS.filter(m => !models[m]).map(m => NAMES[m]) };
}
function cap(s) { return s ? s[0].toUpperCase() + s.slice(1) : s; }

// ------------------------------------------------------------------ put it together for a place
function strongest(d) { return d.kind === "day" ? d.gustTop : d.ex && d.ex.X ? d.ex.X.gmax : null; }
async function forecastFor(env, place) {
  const [cs, runs] = await Promise.all([cornersAt(env, place.lat, place.lon), latestRuns(env)]);
  if (!cs || !runs || !Object.keys(runs.cur).length) return { error: "nodata", place };
  if (!cs.length) return { error: "sea", place };
  const N = await normalsAt(env, cs);
  const now = Date.now();
  const pd = await pointData(env, cs, place.lon, runs.cur);
  const fc = buildForecast(pd, place, now, N);
  // change since the previous run (each model's previous 00/12 UTC run where kept)
  if (Object.keys(runs.prev).length) {
    const pm = { ...runs.cur, ...runs.prev };
    delete pm.gefs;
    const pdp = await pointData(env, cs, place.lon, pm);
    const fp = buildForecast(pdp, place, now, N);
    const byDate = Object.fromEntries(fp.days.map(d => [d.date, d]));
    for (const d of fc.days) {
      const o = byDate[d.date];
      if (!o) continue;
      d.change = d.kind === "day" && o.kind === "day"
        ? { tmax: [o.tmax, d.tmax], tmin: [o.tmin, d.tmin], pop: [o.pop, d.pop], rain: [o.rain, d.rain], gust: [strongest(o), strongest(d)] }
        : { tmax: [o.trange || [o.tmax, o.tmax], d.trange || [d.tmax, d.tmax]], pop: [o.pop, d.pop], rain: [o.rain, d.rain], gust: [strongest(o), strongest(d)] };
    }
    fc.prevRuns = Object.fromEntries(Object.entries(fp.runs).filter(([m]) => runs.prev[m]));
  }
  const P = await getPlaces(env);
  let tphi = null;
  if (P && P.sondes) {
    let bd = 1e9;
    for (const s of P.sondes) { const d = km(place.lat, place.lon, s[2], s[3]); if (d < bd) { bd = d; tphi = { id: s[0], name: s[1], km: Math.round(d) }; } }
  }
  const inIndia = place.lat > 5 && place.lat < 38 && place.lon > 66 && place.lon < 99;
  const links = { map: `/map#m=ifs&lev=10m&lat=${place.lat.toFixed(2)}&lon=${place.lon.toFixed(2)}&z=6`, tphi, sat: inIndia ? "/sat#india" : "/sat", charts: inIndia ? "/india" : "/",
    vis: `https://charts.ecmwf.int/products/visibility_meteogram?lat=${place.lat.toFixed(2)}&lon=${place.lon.toFixed(2)}` };
  return { place, ...fc, normals: !!N, links, disclaimer: DISCLAIMER, attribution: ATTRIBUTION };
}

async function placeFromLatLon(env, lat, lon) {
  const P = await getPlaces(env);
  const near = P ? nearestPlace(P, lat, lon, 250) : null;
  const np = near ? placeObj(P, near.k) : null;
  const tz = np ? np.tz : `Etc/GMT${-Math.round(lon / 15) >= 0 ? "+" : ""}${-Math.round(lon / 15)}`;
  const ll = `${Math.abs(lat).toFixed(2)}°${lat >= 0 ? "N" : "S"}, ${Math.abs(lon).toFixed(2)}°${lon >= 0 ? "E" : "W"}`;
  if (np && near.km < 3) return { ...np, lat, lon, label: ll, url: `/forecast/${lat.toFixed(2)},${lon.toFixed(2)}` };
  return { name: ll, state: np ? `near ${np.name}${np.state ? ", " + np.state : ""} (${Math.round(near.km)} km)` : "", cc: np ? np.cc : "",
           country: np ? np.country : "", lat, lon, tz, elev: null, url: `/forecast/${lat.toFixed(2)},${lon.toFixed(2)}`, coords: true };
}

// ------------------------------------------------------------------ HTTP
function json(o, status = 200, maxAge = 300) {
  return new Response(JSON.stringify(o), { status, headers: { "content-type": "application/json; charset=utf-8", "cache-control": `public, max-age=${maxAge}` } });
}
function esc(s) { return String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]); }
function page({ title, desc, canonical, data, status = 200 }) {
  const v = { TITLE: esc(title), DESC: esc(desc), CANONICAL: esc(canonical), DATA: JSON.stringify(data || null).replace(/</g, "\\u003c") };
  const html = PAGE.replace(/{{(TITLE|DESC|CANONICAL|DATA)}}/g, (_, k) => v[k]);
  return new Response(html, { status, headers: { "content-type": "text/html; charset=utf-8", "cache-control": "public, max-age=600" } });
}
function parseLL(s) {
  const m = /^(-?\d{1,2}(?:\.\d+)?),\s*(-?\d{1,3}(?:\.\d+)?)$/.exec(s);
  if (!m) return null;
  const lat = +m[1], lon = +m[2];
  return Math.abs(lat) <= 90 && Math.abs(lon) <= 180 ? [lat, lon] : null;
}

async function handle(req, env) {
  const url = new URL(req.url);
  const path = decodeURIComponent(url.pathname).replace(/\/+$/, "") || "/";
  if (path === "/forecast/api/search") {
    const P = await getPlaces(env);
    return json(P ? search(P, url.searchParams.get("q") || "") : [], 200, 3600);
  }
  if (path === "/forecast/api/point") {
    const lat = +url.searchParams.get("lat"), lon = +url.searchParams.get("lon");
    if (!isFinite(lat) || !isFinite(lon) || Math.abs(lat) > 90 || Math.abs(lon) > 180) return json({ error: "bad" }, 400);
    const fc = await forecastFor(env, await placeFromLatLon(env, Math.round(lat * 100) / 100, Math.round(lon * 100) / 100));
    return json(fc, fc.error ? 404 : 200, 600);
  }
  if (path === "/forecast") {
    // opening page: New York, 3 days (the site is global)
    const P = await getPlaces(env), k = P ? P.slug.get("new-york-city") : undefined;
    const fc = k === undefined ? { home: true } : await forecastFor(env, placeObj(P, k));
    fc.home = true;
    return page({ title: "Local Forecast — weather forecast for any place, up to 30 days · Global Weather Charts",
                  desc: "Forecast for any place on Earth up to 30 days ahead, blended from ECMWF and NOAA models: temperature, chance of rain and amount, wind and gusts, fog, the most extreme model runs, an outlook for days 11–15, and warmer/colder, wetter/drier than normal for days 16–30.",
                  canonical: `${SITE}/forecast`, data: fc });
  }
  const m = /^\/forecast\/(.+)$/.exec(path);
  if (!m) return Response.redirect(`${url.origin}/forecast`, 302);
  let place = null;
  const ll = parseLL(m[1]);
  if (ll) place = await placeFromLatLon(env, Math.round(ll[0] * 100) / 100, Math.round(ll[1] * 100) / 100);
  else {
    const P = await getPlaces(env), k = P ? P.slug.get(slugify(m[1])) : undefined;
    if (k === undefined) return page({ title: "Place not found · Local Forecast · Global Weather Charts", desc: "Search for a place.", canonical: `${SITE}/forecast`, data: { home: true, notfound: m[1] }, status: 404 });
    place = placeObj(P, k);
    if (`/forecast/${m[1]}` !== place.url) return Response.redirect(`${url.origin}${place.url}`, 301);
  }
  const fc = await forecastFor(env, place);
  const nm = place.coords ? place.name : `${place.name}${place.state ? ", " + place.state : ""}`;
  const d0 = fc.days && fc.days[0];
  return page({ title: `${place.name} weather forecast — 10 days and 30-day outlook · Local Forecast · Global Weather Charts`,
                desc: d0 ? `${nm}: ${d0.text} Max ${d0.tmax} °C, min ${d0.tmin} °C. Forecast up to 30 days, blended from ECMWF and NOAA models, with the chance of rain.` : `10-day forecast for ${nm}.`,
                canonical: `${SITE}${place.url}`, data: fc, status: fc.error ? 404 : 200 });
}

export default {
  async fetch(req, env, ctx) {
    const url = new URL(req.url);
    const cache = typeof caches !== "undefined" ? caches.default : null;
    const cacheable = req.method === "GET" && url.pathname.startsWith("/forecast");
    if (cache && cacheable) { const hit = await cache.match(req); if (hit) return hit; }
    let res;
    try { res = await handle(req, env); }
    catch (e) { return new Response("Something went wrong: " + (e && e.message), { status: 500 }); }
    if (cache && cacheable && res.status === 200) ctx.waitUntil(cache.put(req, res.clone()));
    return res;
  },
};
