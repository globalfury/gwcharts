"""Climate-model charts (Model Forecast > Climate Models): ECMWF EC46 weekly, ECMWF SEAS5 and NCEP CFSv2 monthly.
Ensemble-mean anomalies drawn with the regions, India-view boundaries and layout of charts.py.

Each publisher (ec46_publish.py, seas_publish.py) builds a list of periods (weeks or months); every period
holds, per chart, an anomaly field and optionally the ensemble-mean full field for contours, all on a global
regular grid (lat 90..-90, lon -180..). This module regrids to 0.5°, draws every chart x region x period and
writes manifest.json.

Output: <out>/clim/<model>/<run>/<chart>/<region>/<period>.png  (period = w1..w6 or m1..m7)
"""
import os, io, json, time, datetime as dt
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker as mticker
from matplotlib.colors import BoundaryNorm, ListedColormap
import cartopy.crs as ccrs, cartopy.feature as cfeature
from scipy.ndimage import map_coordinates, gaussian_filter
import charts
from charts import REGIONS, BRAND

RES = 0.5
LAT = np.arange(90, -90 - RES / 2, -RES)
LON = np.arange(-180, 180, RES)


def regrid(a, lat, lon):
    """Bilinear from any regular global grid (lat descending or ascending, lon starting at -180 or 0) to 0.5°."""
    a = np.asarray(a, dtype=np.float32); lat = np.asarray(lat, float); lon = np.asarray(lon, float)
    if lat[0] < lat[-1]: a, lat = a[::-1], lat[::-1]
    o = np.argsort(((lon + 180) % 360) - 180); lon = ((lon[o] + 180) % 360) - 180; a = a[:, o]
    a = np.concatenate([a, a[:, :1]], axis=1); lon = np.append(lon, lon[0] + 360)   # wrap
    dy, dx = lat[0] - lat[1], lon[1] - lon[0]
    LA, LO = np.meshgrid(LAT, LON, indexing="ij")
    jj = (lat[0] - LA) / dy; ii = (((LO - lon[0]) % 360)) / dx
    out = map_coordinates(np.nan_to_num(a), [jj, ii], order=1, mode="nearest").astype(np.float32)
    if np.isnan(a).any():                                  # e.g. SST over land: keep it blank
        ok = map_coordinates(np.isfinite(a).astype(np.float32), [jj, ii], order=1, mode="nearest")
        out = np.where(ok > 0.5, out / np.maximum(ok, 1e-6), np.nan).astype(np.float32)   # mean of the valid neighbours
    return out


def pal(colors, over=None, under=None):
    c = ListedColormap(colors)
    if over: c.set_over(over)
    if under: c.set_under(under)
    return c


RB = ["#052453", "#08306b", "#1c5aa6", "#3a84c2", "#76b0d8", "#b6d6ea", "#ffffff", "#fbd0b9", "#f6a582", "#e3684f", "#c3292c", "#8e0c25", "#5a001a"]
BG = ["#3d2203", "#543005", "#8c510a", "#bf812d", "#dfc27d", "#f2e4bd", "#ffffff", "#cdeae4", "#80cdc1", "#35978f", "#01665e", "#014636", "#00281f"]
OL = ["#002611", "#00441b", "#1b7837", "#5aae61", "#a6dba0", "#d9f0d3", "#ffffff", "#ead9eb", "#c2a5cf", "#9970ab", "#762a83", "#57166a", "#2d0035"]

CHARTS = {
    "t2m": dict(name="2 m temperature anomaly", unit="2 m temperature anomaly (°C)",
                levels=[-6, -4, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 4, 6], cmap=RB, contour=None),
    "tp": dict(name="Precipitation anomaly", unit="Precipitation anomaly (mm/day)",
               levels=[-8, -4, -2, -1, -0.5, -0.2, 0.2, 0.5, 1, 2, 4, 8], cmap=BG, contour=None),
    "msl": dict(name="MSLP anomaly", unit="Mean sea level pressure anomaly (hPa)", cname="mean MSLP (hPa)",
                levels=[-12, -8, -6, -4, -2, -1, 1, 2, 4, 6, 8, 12], cmap=RB, contour=dict(ci=4, cig=8, div=1)),
    "z500": dict(name="500 hPa height anomaly", unit="500 hPa geopotential height anomaly (dam)", cname="mean 500 hPa height (dam)",
                 levels=[-15, -12, -9, -6, -4, -2, 2, 4, 6, 9, 12, 15], cmap=RB, contour=dict(ci=60, cig=120, div=10)),
    "sst": dict(name="Sea surface temperature anomaly", unit="Sea surface temperature anomaly (°C)",
                levels=[-3, -2, -1.5, -1, -0.5, -0.25, 0.25, 0.5, 1, 1.5, 2, 3], cmap=RB, contour=None),
    "olr": dict(name="OLR anomaly (convection)", unit="Outgoing long-wave radiation anomaly (W m⁻²) — negative = more cloud/convection",
                levels=[-40, -30, -20, -15, -10, -5, 5, 10, 15, 20, 30, 40], cmap=OL, contour=None),
}


def cmap_for(C):
    c = C["cmap"]
    return pal(c[1:-1], over=c[-1], under=c[0])


def view(reg, glob):
    if glob:
        lx = np.append(LON, 180.0); return lx, LAT, (lambda a: np.concatenate([a, a[:, :1]], axis=1))
    (x0, x1), (y0, y1) = reg["lon"], reg["lat"]
    lonx = LON % 360 if x1 > 180 else LON
    ii = np.where((lonx >= x0 - 2) & (lonx <= x1 + 2))[0]; ii = ii[np.argsort(lonx[ii])]
    jj = np.where((LAT >= y0 - 2) & (LAT <= y1 + 2))[0]
    return lonx[ii], LAT[jj], (lambda a: a[jj][:, ii])


def draw(job):
    """job: dict(chart, region, anom, full, out, label, credit, line2, period_title)"""
    C, reg = CHARTS[job["chart"]], REGIONS[job["region"]]
    glob = reg.get("proj") == "rob"
    lons, lats, cut = view(reg, glob)
    pc = ccrs.PlateCarree()
    fig, ax, bottom = charts.figure_for(reg)
    sh = cut(job["anom"])
    if job["chart"] == "z500": sh = sh / 10.0
    cmap = cmap_for(C); norm = BoundaryNorm(C["levels"], cmap.N)
    kw = dict(levels=C["levels"], cmap=cmap, norm=norm, extend="both", transform=pc)
    if glob:
        LO, LA = np.meshgrid(lons, lats); cf = ax.contourf(LO, LA, sh, transform_first=True, **kw)
    else:
        cf = ax.contourf(lons, lats, sh, **kw)
    charts.draw_boundaries(ax, reg, glob)
    if not glob:
        ax.add_feature(cfeature.LAKES.with_scale("50m"), facecolor="none", edgecolor="#555", linewidth=0.4)
    cc = C.get("contour")
    if cc and job.get("full") is not None:
        c = gaussian_filter(cut(job["full"]).astype(float), 1.0)
        ci = cc["cig"] if glob else cc["ci"]
        lev = np.arange(np.floor(np.nanmin(c) / ci) * ci, np.nanmax(c) + ci, ci)
        cs = ax.contour(lons, lats, c, levels=lev, colors="#222", linewidths=0.55 if glob else 0.8, transform=pc)
        ax.clabel(cs, cs.levels, fmt=lambda v: f"{v / cc['div']:.0f}", fontsize=7 if glob else 8, inline_spacing=2)
    if not glob:
        span = reg["lon"][1] - reg["lon"][0]; gs = 5 if span <= 40 else 10 if span <= 90 else 20
        gl = ax.gridlines(draw_labels=True, linewidth=0.4, color="#888", alpha=0.6, linestyle="--",
                          xlocs=mticker.MultipleLocator(gs), ylocs=mticker.MultipleLocator(gs))
        gl.top_labels = gl.right_labels = False
        gl.xlabel_style = gl.ylabel_style = {"size": 9}
    H = fig.get_figheight(); top = 1 - 0.32 / H
    n = C["name"]; n = n if n[:2].isupper() or n[0].isdigit() else n[0].lower() + n[1:]
    title = f"{job['label']} · {job['period_title']}: ensemble-mean {n}"
    if cc and job.get("full") is not None: title += f", {C['cname']}"
    fig.text(0.04, top, title, fontsize=12.5 if len(title) < 78 else 11, fontweight="bold", va="top")
    fig.text(0.04, top - 0.30 / H, job["line2"], fontsize=10, va="top")
    fig.text(0.97, 0.012 if glob else 0.04 / H, f"{BRAND}  ·  {job['credit']}", fontsize=9, ha="right", va="bottom", color="#555")
    cax = fig.add_axes([0.15, 0.075, 0.70, 0.022] if glob else [0.06, bottom - 0.62 / H, 0.56, 0.17 / H])
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal", ticks=C["levels"])
    cb.ax.tick_params(labelsize=8.5); cb.set_label(C["unit"], fontsize=9)
    os.makedirs(os.path.dirname(job["out"]), exist_ok=True)
    from PIL import Image
    buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig)
    Image.open(buf).convert("RGB").quantize(colors=128, method=Image.Quantize.FASTOCTREE).save(job["out"], "PNG", optimize=True)


_JOBS = []


def _do(i):
    draw(_JOBS[i]); return i


def draw_all(model, run, periods, label, credit, out="out_clim", regions=None, jobs=None, extra=None):
    """periods: list of dict(key='w1', title='Week 1', line2='...', fields={chart: (anom, full_or_None)}) on the 0.5° grid."""
    t0 = time.time(); charts.boundaries()
    list(cfeature.LAKES.with_scale("50m").geometries())      # download once before forking (see reg_charts.warm_features)
    regions = regions or list(REGIONS)
    base = os.path.join(out, "clim", model, run)
    _JOBS.clear()
    for p in periods:
        for ch, (anom, full) in p["fields"].items():
            for r in regions:
                _JOBS.append(dict(chart=ch, region=r, anom=anom, full=full, label=label, credit=credit, line2=p["line2"],
                                  period_title=p["title"], out=os.path.join(base, ch, r, p["key"] + ".png")))
    import multiprocessing as mp
    with mp.get_context("fork").Pool(jobs or os.cpu_count() or 2) as pool:
        for n, _ in enumerate(pool.imap_unordered(_do, range(len(_JOBS)), chunksize=2), 1):
            if n % 100 == 0: print(f"  {n}/{len(_JOBS)}  {time.time() - t0:.0f}s", flush=True)
    charts_in = [c for c in CHARTS if any(c in p["fields"] for p in periods)]
    man = dict(model=model, label=label, credit=credit, run=run,
               periods=[dict(key=p["key"], title=p["title"], line2=p["line2"], valid=p.get("valid")) for p in periods],
               fields={c: CHARTS[c]["name"] for c in charts_in}, regions={r: REGIONS[r]["name"] for r in regions})
    if extra: man.update(extra)
    with open(os.path.join(base, "manifest.json"), "w") as fh: json.dump(man, fh, indent=1)
    print(f"{model} {run}: {len(_JOBS)} charts in {time.time() - t0:.0f}s", flush=True)
    return base
