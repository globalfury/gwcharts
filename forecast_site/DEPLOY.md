# Local Forecast — Brick 1 + 30-day outlook: how to put it live

Parts A–D add the new tab at globalweathercharts.com/forecast without changing any existing page.
Parts E–G link it from the other pages, the Technical notes and the sitemap. AdSense review is pending,
so you may prefer to do E–G after Google's answer.

## A. GitHub (repo files)
Upload, using **Add file → Upload files** on the repo's main page:
- `forecast_publish.py`, `forecast_places.py`, `gefs_climate.py`, `era5_normals.py`, `README.md` (replaces the old one: new "Local Forecast" section at the end)
- the folder `forecast_site/` with `worker.js`, `page.html`, `menu_snip.html`, `legal_snip.html`,
  `build_forecast_worker.py`, `notes_section.txt`, `DEPLOY.md` (you can drag the whole folder)

Then **Add file → Create new file**, name `.github/workflows/forecast.yml`, paste the file's contents → Commit.
Same again for `.github/workflows/forecast-climate.yml`.

## B. First data runs
1. Actions → **Local Forecast data** → Run workflow → model `all`, tick **places** → Run (about 15 minutes).
   It makes, in R2 under `forecast/`: `mask.bin`, `places.json`, then gfs, ifs, aifs and ens runs.
   The gefs step fails this first time ("GEFS climate missing") — that is expected.
2. Actions → **Local Forecast climate (one-time)** → Run workflow (about 50–70 minutes): first the ERA5
   normals (1991–2020 daily normal max/min, `forecast/era5/`), then the GEFS model climate from NOAA's
   2000–2019 reforecasts (`forecast/gefs_clim/`).
   Then run **Local Forecast data** once more with model `ens` and tick **force**, so the ensemble gets the
   departures from normal (until the normals exist it leaves them empty).
3. Actions → **Local Forecast data** → Run workflow → model `gefs` → Run (about 5 minutes).
After that everything runs by itself at :35 past 03–11 and 15–23 UTC, 00 and 12 UTC runs only.
R2 space: about 5 GB in all (2 runs per model, ENS ~820 MB per run; ERA5 normals 1.2 GB; GEFS climate 280 MB) — still inside or near Cloudflare's 10 GB free storage.

## C. Cloudflare Worker
1. Workers & Pages → Create → Worker → name **gwcharts-forecast** → Deploy → Edit code → select all, paste
   `gwcharts-forecast-worker.js` → Deploy.
2. Settings → Bindings → Add → R2 bucket: variable name **CHARTS**, bucket **gwcharts** → Deploy.
3. Settings → Domains & Routes → Add → Route: clear the example text, type **globalweathercharts.com/forecast\***,
   zone globalweathercharts.com, failure mode **Fail open** → Add.
4. Same page: turn **workers.dev** and **Preview URLs** off.

## D. Check
- https://globalweathercharts.com/forecast — search page, India and world lists
- https://globalweathercharts.com/forecast/lucknow and …/forecast/26.85,80.95
- type "Bombay", "Madras", "shim" in the search box; type "26.85, 80.95"
- on the phone: **My location** (allow location)
- open "For experts" — model table, wind map / T-phi gram links
- /forecast opens on New York, 3 days; For experts stays closed until clicked
- Dates: buttons Today / 3 / 10 / 15 / 30 days; pick a From and To date and Show; check that the link keeps
  `?from=…&to=…` and opens the same view when shared; days 11–15 show ranges, days 16–30 show
  warmer/colder and wetter/drier than normal

## E. Menu link on the other pages (one Replace per Worker)
In each Worker: Edit code → Replace (Ctrl+H), **Find** exactly:

    Live map</a><a

**Replace with** (one line):

    Live map</a><style>@media (min-width:1101px){header nav a,header a.tnl{padding-left:9px;padding-right:9px}}</style><a href=/forecast>Local Forecast</a><a

| Worker | Matches expected |
|---|---|
| gwcharts-site (home, obs, cyclone, notes, region/model template) | 5 (Replace All) |
| gwcharts-sat (/sat + the menu it adds to /, /obs, /tphi) | count shown; Replace All |
| gwcharts-map | 1 |
| gwcharts-waves | 1 |
| gwcharts-info (About, Privacy, Terms, Contact) | rebuild needed, or 1 in its template |

The small style keeps the desktop menu on one line at 1366 px (link side padding 12 → 9 px, desktop only).
Then Deploy each and check a few pages: exactly one "Local Forecast" link, header still one line on a laptop.

## F. Technical notes (/notes) — with checklist item 13
In **gwcharts-site**: Replace

    have not been quality-controlled.</p>

with the whole contents of `notes_section.txt` (one line; it starts with the same words). This adds the
section "Local Forecast" (id `forecast`), which the forecast page links to ("How this forecast is made").

## G. Search engines
Add https://globalweathercharts.com/forecast to the sitemap (the ready gwcharts-info sitemap version, or
the old one), then Google Search Console → URL inspection → Request indexing; Bing → URL submission.
City pages for search traffic come in Brick 3.
