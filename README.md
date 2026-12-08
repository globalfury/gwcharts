# Global Weather Charts — chart maker

Draws weather model charts for globalweathercharts.com.

- **Models:** ECMWF IFS and AIFS 0.25° (ECMWF open data, CC BY 4.0); NOAA GFS and AIGFS 0.25° (public domain); CMC GDPS 15 km (ECCC, Open Government Licence – Canada) and DWD ICON 13 km (Deutscher Wetterdienst), both regridded to 0.25°
- **Ensembles:** ECMWF EPS (50 members, 0.25°, ECMWF open data, CC BY 4.0) and NOAA GEFS (31 members, 0.25°, public domain), 00Z and 12Z runs: ensemble-mean MSLP with mean 24-h precipitation, and the probability of more than 10, 25 and 50 mm in 24 h, +24 h to +240 h every 6 h
- **Charts:** MSLP & 6-h precipitation, total precipitation, 500 hPa height & vorticity, 850 hPa temperature, 200 hPa jet, CAPE, precipitable water
- **Cyclones:** ECMWF 51-member ensemble cyclone tracks for every basin (Bay of Bengal, Arabian Sea, West/East/Central Pacific, North Atlantic, South-West Indian Ocean, Australian region, South Pacific): spaghetti, strike probability, wind and pressure plumes, landfall summary, run comparison. Kept 15 days. Charts are kept 7 days.
- **Regions:** Global, India, North Indian Ocean, Mediterranean to India, East Asia, West Pacific, Australia, Europe, Africa & Middle East, North America, Tropical Atlantic, South America

Every hour GitHub Actions runs `publish.py` for each model. When a new run is available it is downloaded, every chart is drawn, and the charts are stored in Cloudflare R2. Runs are kept for 7 days.

Files: `fetch_ifs.py`, `fetch_gfs.py`, `fetch_more.py` (download), `charts.py` (drawing), `publish.py` (the automatic job), `.github/workflows/charts.yml` (the schedule); `cyclone_ens.py` + `places.json` with `.github/workflows/cyclone.yml` (cyclone tab). Ensembles: `fetch_ens.py` (download + ensemble mean and probabilities), `ens_charts.py` (drawing, reuses `charts.py`), `ens_publish.py` with `.github/workflows/ens.yml` (hourly at :52).

## Global T-phi grams (globalweathercharts.com/tphi)

Every hour (`.github/workflows/tphi.yml`) `tphi_publish.py` reads the radiosonde ascents reported worldwide on the WMO GTS, as relayed in real time by the US National Weather Service (tgftp.nws.noaa.gov, public domain): high-resolution BUFR where a country sends it, otherwise the TEMP message (TTAA/TTBB). For each new ascent it draws a T-phi gram with 39 thermodynamic indices (`tphi_core.py`) and stores it in R2 under `tphi/`. Station names come from NOAA's IGRA station list (`tphi_stations.json`). The page globalweathercharts.com/tphi, and its link in the top menu, come from the Worker `gwcharts-tphi`.

Files: `tphi_feed.py` (download + decoding), `tphi_core.py` (chart), `tphi_publish.py` (the automatic job), `tphi_stations.json`.

## Cyclones — multi-model ensemble of open models (globalweathercharts.com/cyclone#mme)

Twice a day (`.github/workflows/mme.yml`, hourly 03:50–11:50 and 15:50–23:50 UTC) `cyclone_mme.py` takes mean-sea-level pressure and 10 m wind from seven open global models as soon as each model's 00/12 UTC run is complete (`mme_fields.py`): ECMWF HRES and AIFS (ECMWF open data, CC BY 4.0), NCEP GFS and NOAA AIGFS (public domain, AWS Open Data), CMC GDPS (ECCC, OGL-Canada), DWD ICON (DWD Open Data) and the Met Office global model (CC BY-SA 4.0, AWS Open Data). All are put on one global 0.25° grid (50°S–50°N) and tracked with the same tracker (`mme_track.py`). Tracks of the same storm from different models are grouped and sorted into the basins of the ECMWF ENS tab (Bay of Bengal, Arabian Sea, West/East/Central Pacific, North Atlantic, South-West Indian Ocean, Australian region, South Pacific). Shown: in the Bay of Bengal and Arabian Sea every depression tracked by at least 2 models; elsewhere storms reaching 34 kt over the tropical sea in at least 2 models, or numbered by JTWC. For every system it draws: landfall summary (consensus and every model), tracks, wind and pressure plumes, track spread, run comparison (last 6 runs) and a zip with the consensus track and all model tracks. The consensus is the equal-weight mean of the models tracking the system (at least 3). Storm numbers and observed tracks come from the JTWC best track (via NCAR/RAL TCGP). Each model's tracks are stored as soon as they are made, so later calls only fetch the models that were not ready yet. Stored in R2 under `cyclone/mme/`, kept 15 days; the page tab comes from the Worker `gwcharts-mme`.

Files: `mme_fields.py` (download), `mme_track.py` (tracker), `cyclone_mme.py` (systems, consensus, figures, upload).

## Live map — animated wind (globalweathercharts.com/map)

A Windy-style map of the whole world: coloured wind speed with moving particles, ECMWF IFS or GFS,
every 6 hours for 10 days, city temperatures (2 m) and the values at any tapped point. India is the default view.
Levels: GFS 10 m, 925, 850, 700, 500, 300, 250, 200, 150, 100, 70, 50, 30, 10 hPa;
ECMWF the same except 70 and 30 hPa (not in ECMWF open data).

| Piece | What it does |
|---|---|
| `map_publish.py ifs` / `map_publish.py gfs` | Takes the newest complete 00/12 UTC run (ECMWF open data, CC BY 4.0, via `ecmwf-opendata`; GFS from NOAA on AWS Open Data via `fetch_gfs.py`), u/v wind and temperature for 0–240 h every 6 h, smooths them to a 0.5° global grid and stores each level and hour as one PNG (red = u, green = v, blue = temperature) in R2 under `map/<model>/<run>/<level>/<hhh>.png`, plus `map/<model>/<run>/meta.json`, `map/places.json` and finally `map/<model>/latest.json`. Keeps the newest 2 runs per model. About 100 MB and 3–6 minutes per run. |
| `.github/workflows/map.yml` | "Live map (wind)": both models at :25 past 04–10 and 16–22 UTC (a run is published once, later tries skip it). **Run workflow** for a manual run. |
| Worker `gwcharts-map` | Route `globalweathercharts.com/map*`, binding `CHARTS` → R2 `gwcharts`. Serves the page and `/map/data/…`. The browser draws the wind field and particles; boundaries are the site's India-view borders. |

## ECMWF MJO-Waves (globalweathercharts.com/waves)

NCICS-style maps of 5-day OLR anomalies with the Madden–Julian Oscillation (MJO), Kelvin waves, equatorial Rossby (ER) waves and the low-frequency background (> 120 days) picked out by wavenumber–frequency filtering (Wheeler & Kiladis 1999; Wheeler & Weickmann 2001), with the ECMWF ensemble as the forecast.

| Piece | What it does |
|---|---|
| `waves_publish.py` | Once a day, for the newest complete ECMWF ENS 00 UTC run: observed OLR from NOAA CPC Blended OLR (1° daily, public domain, ~2 days late) as anomalies from its 1991–2020 daily climatology; days between the last observation and the run date from the day-1 forecast of the run started on that day; then the 50-member ENS-mean OLR (−ttr, ECMWF open data, CC BY 4.0) for days 1–15, less ECMWF's running day-1 difference from the CPC data. About 2 years of this record, padded with zeros (climatology), is filtered in space and time for each mode. Draws 6 maps (South Asia, Indian Ocean & Maritime Continent, West Pacific, Africa & Arabian Sea, Americas & Atlantic, global tropics: 4 observed + 4 forecast/projection pentads) and 2 Hovmöllers (5°S–5°N, 10–20°N). Stored in R2 under `waves/<YYYYMMDD>/` (maps, Hovmöllers, `meta.json`) and `waves/index.json` (written last); working state in `waves/state/`. Products kept 15 days. 3–5 minutes per run (the very first run also downloads ~2 years of CPC files, ~550 MB, kept in the Actions cache). |
| `.github/workflows/waves.yml` | "ECMWF MJO-Waves": hourly at :12 past 08–14 UTC (a run is published once, later tries skip it). **Run workflow** for a manual run (optional run date and force). |
| Worker `gwcharts-waves` | Route `globalweathercharts.com/waves*`, binding `CHARTS` → R2 `gwcharts`. Serves the page and `/waves/data/…`. |

## Local Forecast (globalweathercharts.com/forecast)

A 10-day forecast for any place on land, islands and coasts: one blended forecast per place for the public,
with a "For experts" section comparing the models.

| Piece | What it does |
|---|---|
| `forecast_publish.py ifs\|aifs\|gfs\|ens` | For the newest complete 00/12 UTC run, 0–240 h every 6 h, it stores one fixed-size record per land/coastal 0.25° grid point (421,556 points; land plus 0.5° of sea) in `forecast/<model>/<run>/data.bin`, with `meta.json` and finally `forecast/<model>/latest.json`. Single runs (ECMWF IFS and AIFS open data, CC BY 4.0; NOAA GFS, public domain): 2 m temperature and dew point, 10 m wind and gust, total and low cloud, MSLP, 6-h rain, 6-h max/min temperature. ECMWF ENS (50 members, CC BY 4.0): statistics only — ensemble mean/10 %/90 % temperature and 6-h rain chance per step; for each local day the chance of ≥ 1 mm, the 25/50/75 % rain among wet members and the members' max/min temperature spread. Only the needed GRIB messages are downloaded (byte ranges). About 360 MB per single model and 280 MB for ENS per run; the newest 2 runs per model are kept. IFS/AIFS/GFS ~1 min each, ENS ~3 min. |
| `forecast_publish.py gefs` | Days 16–30 outlook from the NOAA GEFS **00 UTC** run (the 12 UTC run stops at 16 days; 06/18 UTC are never used), every member that reaches +720 h (at least 20 of 31), 0.5°: mean 2 m temperature and rain total for days 16–22 and 23–30, compared with the model's own climate (`gefs_climate.py`): anomaly and chance (%) of the upper and lower third, for temperature and rain; flag for normally dry periods. ~12 MB per run. ECMWF ENS runs to +360 h (15 days, 17 local days): every run's own 3/6-hourly max/min 2 m temperature and 10 m gust, and per day the wettest run, p90, share of runs reaching 50/100/150/250 mm, warmest/coldest run, p10/p90, gust strongest/p90 and share reaching 50/75/100 km/h, share of runs 3/6/9 °C beyond the ERA5 normal, share past 40/43/45/47 °C (max) and 6/4/2/0 °C (min); ~820 MB per run, ~20–30 min. `latest.json` also names the previous run, for "change since the previous run". |
| `gefs_climate.py all` | One-time (workflow "Local Forecast climate (one-time)", ~40 min): NOAA GEFSv12 reforecast 2000–2019 (public domain), every Wednesday 00 UTC, members c00 + p01–p04, byte ranges; for 108,304 half-degree points and 53 weeks of the year (runs within ±17 days, ~500 values each): mean and 33/67 % limits of the days 16–22 and 23–30 mean temperature and rain total → `forecast/gefs_clim/week_NN.npy` (5 MB each). |
| `era5_normals.py` | One-time (in the workflow "Local Forecast climate (one-time)", ~10–20 min): ERA5 (Copernicus C3S / ECMWF) daily max/min 2 m temperature 1991–2020, 0.25°, read from the public Google WeatherBench2 copy (no account); for every kept point the 366 daily normals (mean + 3 harmonics) and the coldest-third / warmest-third limits → `forecast/era5/normals_pt.bin` (point-major, for the Worker) and `normals_day.bin` (day-major, for the ENS job), ~620 MB each. |
| `forecast_places.py` | Place list for the search box (`forecast/places.json`): GeoNames (CC BY 4.0) cities of 15,000+ worldwide and places of 1,000+ in India and its neighbours (38,736 places, with old names such as Bombay, Madras, Benares), time zones, and the radiosonde stations of the T-phi gram page. Places in Gilgit-Baltistan and Azad Kashmir are listed under India. Run once (workflow input "places"). |
| `.github/workflows/forecast.yml` | "Local Forecast data": at :35 past 03–11 and 15–23 UTC, runs GFS, IFS, AIFS and ENS in turn; a run is published once, later tries skip it. **Run workflow** for a manual run (model, run, force, places). |
| Worker `gwcharts-forecast` | Built from `forecast_site/` by `python forecast_site/build_forecast_worker.py` → `forecast_site/gwcharts-forecast-worker.js`. Route `globalweathercharts.com/forecast*` (Fail open), binding `CHARTS` → R2 `gwcharts`. Reads only the bytes for the 4 grid points around a place (R2 range reads), blends the models with lead-time weights (days 1–2 IFS 40 · AIFS 10 · GFS 30 · ICON 10 · CMC 10, ENS 0; days 3–5 IFS 20 · AIFS 15 · ENS mean 30 · GFS 15 · ICON 10 · CMC 10; days 6–10 IFS 10 · AIFS 15 · ENS mean 50 · GFS 15 · CMC 10; missing models share their weight); chance of rain = the same weighted average of each model's chance; amount = ENS wet-member p25–p75; extreme lines from the 50 ENS runs (wettest run, coldest/warmest run vs the ERA5 normal, strongest gust); fog and mist from IFS 70 · AIFS 5 · GFS 25 (visibility only as a link to ECMWF's visibility meteogram); model agreement, change since the previous run and all percentages only under "For experts". Serves the page (`/forecast`, `/forecast/<place>`, `/forecast/<lat>,<lon>`, with `?from=YYYY-MM-DD&to=YYYY-MM-DD` for a date or range up to 30 days: days 1–10 daily cards, days 11–15 ensemble ranges with a trend sentence, days 16–30 GEFS warmer/colder and wetter/drier than normal; a range gets a summary) and JSON (`/forecast/api/point`, `/forecast/api/search`). |

## Global Synoptic Charts (globalweathercharts.com/synoptic)

A live, zoomable world map from the surface to 100 hPa drawn by the browser from the observations themselves, with
ECMWF analysis fields in the data gaps. Two views: **Manual analysis** (any number of observation and model layers one
over another; streamline, trough, ridge, jet axis, shear line, isoline, C/A/L/H tools; Save PNG) and **Automatic
charts** (objective analysis: observations blended into the ECMWF field; surface, 850, 700, 500, 300, 200 hPa,
vertical velocity, precipitable water, moisture flux, wind shear; highs, lows and circulations found automatically).
Open data only. Adapted from the Synoptic Chart Analysis tab of the RS/RW T-phi page (without the IMD CLIMS data).

| Piece | What it does |
|---|---|
| `synoptic_publish.py` | Every hour: downloads the WMO GTS files that reached NOAA's NWS Telecommunication Gateway since the previous run (radiosonde, pilot balloon, SYNOP, ship, buoy, AMDAR/AIREP, text and BUFR) and the hourly METAR collectives, decodes them and merges them into one JSON per hour and kind; adds the ECMWF IFS analysis fields (or the 6/12-h first guess until the analysis is out); makes the objective analysis for each changed 00/06/12/18 UTC hour of the last 48 h; keeps the globe 10 days and the India region 45 days. R2 prefix `synoptic/`. `--local DIR` writes to a folder instead. |
| `synoptic_obs.py` | Decoders (TEMP/PILOT parts A and B, BUFR soundings with ecCodes, SYNOP, SHIP, BUOY, AMDAR, AIREP, METAR), plausibility limits, sorting into synoptic hours; station positions from NOAA isd-history and the AWC station list. |
| `synoptic_model.py` | ECMWF IFS open data (CC BY 4.0), byte ranges from the `.index`: u, v, height, temperature, RH, ω, specific humidity at 1000–100 hPa; MSLP (smoothed), 10-m wind, 2-m T and Td, surface pressure, precipitable water. 1° world and 0.5° India grids, int16 row differences, gzip. |
| `synoptic_oa.py` | Cressman successive-correction analysis on the ECMWF background (radii 4/2.5/1.5° world, 2.5/1.5/0.8° India), gross-error check against the background, below-ground masking; writes `o1_/o2_<level>.gz` and `oa.json` (obs used/rejected, rms O−B → O−A). |
| `synoptic_base.json` | Map outlines (Natural Earth 10 m, India's view of borders; Indian states). |
| `.github/workflows/synoptic.yml` | "Global Synoptic Charts": every hour at :07 UTC; **Run workflow** for a manual run. |
| Worker `gwcharts-synoptic` | Built from `synoptic_site/` by `python synoptic_site/build_synoptic_worker.py` → `synoptic_site/gwcharts-synoptic-worker.js`. Route `globalweathercharts.com/synoptic*` (Fail open), binding `CHARTS` → R2 `gwcharts`. Serves the page and `/synoptic/data/…`. Deploy steps: `synoptic_site/DEPLOY.md`; Technical notes text: `synoptic_site/notes_section.txt`. |
