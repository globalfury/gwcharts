"""Regional-model charts (Model Forecast > Regional Models), drawn in the style of charts.py.

The model's own grid (native ICON, Lambert conformal HRRR, rotated lat-lon HRDPS) is mapped once per run to a
regular lat-lon grid for every region by nearest neighbour (KD-tree on the unit sphere); points outside the
model domain are left blank. Charts are drawn with imshow, so a full run takes minutes on 2 cores.

Output: <out>/reg/<model>/<run>/<field>/<region>/<hhh>.png and manifest.json
"""
import os, io, json, time, datetime as dt
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker as mticker
from matplotlib.colors import BoundaryNorm
import cartopy.crs as ccrs, cartopy.feature as cfeature
from scipy.ndimage import gaussian_filter
import charts
from charts import BRAND, palette, ramp, PCP

REGIONS = {
    "icon-eu": {
        "europe": dict(name="Europe (full domain)", lon=(-23, 62), lat=(29.5, 70.5)),
        "wdsrc": dict(name="Mediterranean & Middle East (WD source)", lon=(-6, 62), lat=(29.5, 47)),
        "weur": dict(name="Western & Central Europe", lon=(-12, 24), lat=(40, 60)),
    },
    "hrrr": {
        "conus": dict(name="United States (CONUS)", lon=(-125, -66.5), lat=(23.5, 50)),
        "west": dict(name="Western US", lon=(-125, -102), lat=(30.5, 49.5)),
        "plains": dict(name="Central US & Plains", lon=(-107, -86), lat=(27, 45)),
        "east": dict(name="Eastern US", lon=(-92, -66.5), lat=(24.5, 47.5)),
    },
    "hrdps": {
        "canada": dict(name="Canada (full domain)", lon=(-142, -50), lat=(40, 70)),
        "west": dict(name="Western Canada", lon=(-139, -100), lat=(46, 62)),
        "east": dict(name="Eastern Canada & Great Lakes", lon=(-96, -52), lat=(40, 56)),
    },
}
STATES = {"hrrr", "hrdps"}               # draw state / province lines

FIELDS = {
    "mslp_pcpn": dict(name="MSLP, 10 m wind & precipitation", levels=[0.1, 0.25, 0.5, 1, 2, 4, 6, 10, 15, 20, 30, 50, 75],
                      cmap=palette(PCP, over="#e9c8f5"), shade="tp_int", contour="msl", barbs=True),
    "apcp": dict(name="Total precipitation since start", levels=[1, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500],
                 cmap=palette(PCP, over="#e9c8f5"), shade="tp", contour="msl", unit="Accumulated precipitation since start (mm)"),
    "t2m": dict(name="2 m temperature & 10 m wind", levels=list(range(-40, 46, 2)),
                cmap=palette(ramp("turbo", 42, 0.04, 0.97), over="#5a0a0a", under="#1e0a3c"), shade="t2m", barbs=True,
                unit="2 m temperature (°C)", extend="both"),
    "gust": dict(name="10 m wind gusts", levels=[10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 100],
                 cmap=palette(["#e8f4fa", "#bfe1f1", "#8cc8e6", "#5aa9d6", "#77c17a", "#c5d84f", "#f3d33b", "#f39a2b",
                               "#e45a25", "#c42b2b", "#962064", "#6a1b8a"], over="#e0b0f0"), shade="gust", contour="msl",
                 unit="Maximum 10 m wind gust (kt)"),
    "cape": dict(name="CAPE & 10 m wind", levels=[100, 250, 500, 750, 1000, 1500, 2000, 2500, 3000, 4000, 5000],
                 cmap=palette(["#e3f2d6", "#b8dfa0", "#7fc77a", "#f3e96a", "#f6bf3c", "#ef8427", "#de4321", "#b5182a", "#7d1160", "#b84fd0"],
                              over="#f0c8f8"), shade="cape", barbs=True, unit="CAPE (J/kg)"),
    "refc": dict(name="Simulated radar reflectivity", levels=[5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70],
                 cmap=palette(["#9ee8f5", "#4fc3f0", "#1e88e5", "#0d47a1", "#4caf50", "#2e7d32", "#1b5e20", "#ffeb3b",
                               "#ffb300", "#ff6f00", "#e53935", "#b71c1c", "#c2185b"], over="#7b1fa2"), shade="refc",
                 unit="Composite reflectivity (dBZ)"),
    "simir": dict(name="Simulated satellite (infrared)", levels=list(range(-80, 31, 5)), shade="simir", ir=True,
                  unit="Simulated 10.8 µm brightness temperature (°C)", extend="both"),
}
FIELDS_FOR = {"icon-eu": ["mslp_pcpn", "apcp", "t2m", "gust", "cape", "simir"],
              "hrrr": ["mslp_pcpn", "apcp", "t2m", "gust", "cape", "refc", "simir"],
              "hrdps": ["mslp_pcpn", "apcp", "t2m", "gust", "cape"]}


def ir_cmap():
    """Grey for warm/low cloud, colours for cold cloud tops (like the site's satellite IR)."""
    from matplotlib.colors import ListedColormap
    lev = FIELDS["simir"]["levels"]; n = len(lev) - 1; cols = []
    for i in range(n):
        t = (lev[i] + lev[i + 1]) / 2
        if t > -30: g = 0.15 + 0.80 * (t - 30) / -60; cols.append((g, g, g))
        else: cols.append(plt.get_cmap("turbo")(0.95 - (t + 30) / -50 * 0.9))
    c = ListedColormap(cols); c.set_over((0.12, 0.12, 0.12)); c.set_under("#ffffff")
    return c


FIELDS["simir"]["cmap"] = ir_cmap()


# ------------------------------------------------------------------ regridding
def projection(reg):
    (x0, x1), (y0, y1) = reg["lon"], reg["lat"]
    lat0 = (y0 + y1) / 2; d = (y1 - y0) / 4
    return ccrs.LambertConformal(central_longitude=(x0 + x1) / 2, central_latitude=lat0, standard_parallels=(lat0 - d, lat0 + d))


class Mapper:
    """Nearest model point for each pixel of every region's map (Lambert conformal, regular in map x/y)."""

    def __init__(self, model, lat, lon, spacing_km, width_px=1250):
        from scipy.spatial import cKDTree
        t = time.time(); pc = ccrs.PlateCarree()
        self.tree = cKDTree(self._xyz(lat, lon)); self.maps = {}
        for k, reg in REGIONS[model].items():
            (x0, x1), (y0, y1) = reg["lon"], reg["lat"]; proj = projection(reg)
            e = np.linspace(0, 1, 60)
            blon = np.concatenate([x0 + (x1 - x0) * e, np.full(60, x1), x1 - (x1 - x0) * e, np.full(60, x0)])
            blat = np.concatenate([np.full(60, y0), y0 + (y1 - y0) * e, np.full(60, y1), y1 - (y1 - y0) * e])
            P = proj.transform_points(pc, blon, blat)
            xmin, xmax, ymin, ymax = P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()
            res = max((xmax - xmin) / width_px, spacing_km * 800)
            xs = np.arange(xmin + res / 2, xmax, res); ys = np.arange(ymax - res / 2, ymin, -res)
            X, Y = np.meshgrid(xs, ys)
            G = pc.transform_points(proj, X.ravel(), Y.ravel())
            LO, LA = G[:, 0].reshape(X.shape), G[:, 1].reshape(X.shape)
            d, i = self.tree.query(self._xyz(LA.ravel(), LO.ravel()), workers=-1)
            ok = d * 6371 < spacing_km * 1.6
            self.maps[k] = dict(i=i.astype(np.int32), ok=ok, shape=X.shape, xs=xs, ys=ys, lon=LO, lat=LA, proj=proj,
                                extent=(xs[0] - res / 2, xs[-1] + res / 2, ys[-1] - res / 2, ys[0] + res / 2))
        print(f"  mapper {model}: {time.time() - t:.0f}s", flush=True)

    @staticmethod
    def _xyz(lat, lon):
        la, lo = np.radians(lat), np.radians(lon)
        return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])

    def region(self, key, v):
        m = self.maps[key]
        a = v[m["i"]].astype(np.float32); a[~m["ok"]] = np.nan
        return a.reshape(m["shape"])


# ------------------------------------------------------------------ drawing
def figure(g):
    x0, x1, y0, y1 = g["extent"]
    W = 11.0; maph = min(12.5, max(4.5, W * 0.90 * (y1 - y0) / (x1 - x0))); H = maph + 2.15
    fig = plt.figure(figsize=(W, H), dpi=105)
    ax = fig.add_axes([0.05, 1.15 / H, 0.90, maph / H], projection=g["proj"])
    ax.set_extent(g["extent"], crs=g["proj"])
    return fig, ax, 1.15 / H


def draw(job):
    F, reg, g = FIELDS[job["field"]], job["reg"], job["grid"]
    d = job["data"]; pc = ccrs.PlateCarree(); proj = g["proj"]
    fig, ax, bottom = figure(g)
    sh = d[F["shade"]]
    if not F.get("ir") and F.get("extend") != "both": sh = np.where(sh >= F["levels"][0], sh, np.nan)
    cmap = F["cmap"]; norm = BoundaryNorm(F["levels"], cmap.N)
    im = ax.imshow(sh, extent=g["extent"], origin="upper", transform=proj, cmap=cmap, norm=norm, interpolation="nearest", zorder=1)
    if job["model"] in STATES:
        ax.add_feature(cfeature.STATES.with_scale("50m"), facecolor="none", edgecolor="#777" if not F.get("ir") else "#c8c8c8",
                       linewidth=0.45, zorder=2)
    ax.add_feature(cfeature.LAKES.with_scale("50m"), facecolor="none", edgecolor="#555", linewidth=0.4, zorder=2)
    charts.draw_boundaries(ax, reg, False)
    xs, ys = g["xs"], g["ys"]
    if F.get("contour"):
        st = max(1, int(round(len(xs) / 400)))
        m = d["msl"][::st, ::st]
        c = gaussian_filter(np.nan_to_num(m, nan=float(np.nanmean(m))), 2.0); c = np.where(np.isfinite(m), c, np.nan)
        ci = 2 if (reg["lon"][1] - reg["lon"][0]) < 45 else 4
        lev = np.arange(np.floor(np.nanmin(c) / ci) * ci, np.nanmax(c) + ci, ci)
        cs = ax.contour(xs[::st], ys[::st], c, levels=lev, colors="#1a1a1a" if not F.get("ir") else "#ffe066",
                        linewidths=0.75, transform=proj, zorder=4)
        ax.clabel(cs, cs.levels, fmt="%d", fontsize=7.5, inline_spacing=2)
    if F.get("barbs"):
        ny, nx = d["u10"].shape; sx = max(1, nx // 34)
        jj, ii = slice(sx // 2, None, sx), slice(sx // 2, None, sx)
        uu, vv, LO, LA = d["u10"][jj, ii], d["v10"][jj, ii], g["lon"][jj, ii], g["lat"][jj, ii]
        m = np.isfinite(uu)
        ax.barbs(LO[m], LA[m], uu[m], vv[m], length=4.6, linewidth=0.45, color="#222", transform=pc, zorder=5)
    gl = ax.gridlines(draw_labels=True, x_inline=False, y_inline=True, linewidth=0.4, color="#888", alpha=0.6, linestyle="--",
                      xlocs=mticker.MultipleLocator(10), ylocs=mticker.MultipleLocator(5 if reg["lat"][1] - reg["lat"][0] <= 25 else 10), zorder=6)
    gl.top_labels = gl.right_labels = False; gl.xlabel_style = {"size": 8.5}
    gl.ylabel_style = {"size": 8, "color": "#444", "bbox": dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75)}
    H = fig.get_figheight(); top = 1 - 0.32 / H
    fig.text(0.04, top, f"{job['label']} · {job['title']}", fontsize=12.5, fontweight="bold", va="top")
    fig.text(0.04, top - 0.30 / H, job["line2"], fontsize=10, va="top")
    fig.text(0.97, 0.04 / H, f"{BRAND}  ·  {job['credit']}", fontsize=9, ha="right", va="bottom", color="#555")
    cax = fig.add_axes([0.06, bottom - 0.66 / H, 0.56, 0.17 / H])
    ticks = F["levels"] if len(F["levels"]) <= 16 else F["levels"][::2]
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=ticks, extend=F.get("extend", "max"))
    cb.ax.tick_params(labelsize=8.5); cb.set_label(job["unit"], fontsize=9)
    os.makedirs(os.path.dirname(job["out"]), exist_ok=True)
    from PIL import Image
    buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig)
    Image.open(buf).convert("RGB").quantize(colors=128, method=Image.Quantize.FASTOCTREE).save(job["out"], "PNG")


_JOBS = []


def _do(i):
    draw(_JOBS[i]); return i


def titles(model, field, step, steps):
    F = FIELDS[field]
    if field == "mslp_pcpn":
        k = steps.index(step); dh = step - steps[k - 1] if k else 0
        t = f"MSLP (hPa), 10 m wind (kt), {dh}-h precipitation (mm)" if dh else "MSLP (hPa), 10 m wind (kt)"
        return t, f"{dh}-h precipitation (mm)" if dh else "Precipitation (mm)"
    t = {"apcp": "Total precipitation since start of run (mm), MSLP (hPa)", "t2m": "2 m temperature (°C), 10 m wind (kt)",
         "gust": "10 m wind gust (kt), MSLP (hPa)", "cape": "CAPE (J/kg), 10 m wind (kt)",
         "refc": "Simulated composite radar reflectivity (dBZ)", "simir": "Simulated infrared satellite (°C)"}[field]
    if field == "cape" and model == "icon-eu": t = "Mixed-layer CAPE (J/kg), 10 m wind (kt)"
    if field == "cape" and model == "hrrr": t = "Surface-based CAPE (J/kg), 10 m wind (kt)"
    return t, F.get("unit", "")


def warm_features():
    """Download/read the Natural Earth shapes once, before worker processes are forked: several processes
    downloading the same file at once on a fresh machine leave a half-written shapefile (struct.error)."""
    for f in (cfeature.STATES.with_scale("50m"), cfeature.LAKES.with_scale("50m")):
        list(f.geometries())
    charts.boundaries()


def draw_step(model, run, step, steps, fields_native, mapper, label, credit, out, jobs=None):
    """Draw every field x region for one step (fields already in chart units on the model grid)."""
    _JOBS.clear()
    valid = run + dt.timedelta(hours=step)
    ist = valid + dt.timedelta(hours=5, minutes=30)
    line2 = f"Init: {run:%HZ %a %d %b %Y}   Forecast hour: {step}   Valid: {valid:%HZ %a %d %b %Y} ({ist:%H:%M} IST)"
    for rk, reg in REGIONS[model].items():
        grid = mapper.maps[rk]
        data = {k: mapper.region(rk, v) for k, v in fields_native.items()}
        for f in FIELDS_FOR[model]:
            if FIELDS[f]["shade"] not in data: continue
            t, unit = titles(model, f, step, steps)
            _JOBS.append(dict(model=model, field=f, reg=reg, data=data, grid=grid, label=label, credit=credit,
                              title=t, unit=unit, line2=line2,
                              out=os.path.join(out, "reg", model, f"{run:%Y%m%d%H}", f, rk, f"{step:03d}.png")))
    import multiprocessing as mp
    with mp.get_context("fork").Pool(jobs or os.cpu_count() or 2) as pool:
        list(pool.imap_unordered(_do, range(len(_JOBS))))
    return len(_JOBS)


def write_manifest(model, run, steps, label, credit, out):
    base = os.path.join(out, "reg", model, f"{run:%Y%m%d%H}")
    man = dict(model=model, label=label, credit=credit, run=f"{run:%Y%m%d%H}", init=f"{run:%Y-%m-%dT%HZ}", steps=steps,
               fields={f: FIELDS[f]["name"] for f in FIELDS_FOR[model]},
               regions={k: r["name"] for k, r in REGIONS[model].items()})
    with open(os.path.join(base, "manifest.json"), "w") as fh: json.dump(man, fh, indent=1)
    return base
