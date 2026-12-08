# Global Synoptic Charts: how to put it live

Parts A–D add the new tab at globalweathercharts.com/synoptic without changing any existing page.
Parts E–G link it from the other pages, the Technical notes and the sitemap.
It is independent of the Local Forecast tab: the two can be put live together, in any order.

## A. GitHub (repo files)
Upload, using **Add file → Upload files** on the repo's main page:
- `synoptic_publish.py`, `synoptic_obs.py`, `synoptic_model.py`, `synoptic_oa.py`, `synoptic_base.json`,
  `README.md` (replaces the old one: new "Global Synoptic Charts" section)
- the folder `synoptic_site/` with `worker.js`, `page.html`, `menu_snip.html`, `legal_snip.html`,
  `build_synoptic_worker.py`, `gwcharts-synoptic-worker.js`, `notes_section.html`, `notes_section.txt`, `DEPLOY.md`
  (you can drag the whole folder)

Then **Add file → Create new file**, name `.github/workflows/synoptic.yml`, paste the file's contents → Commit.

## B. First data run
Actions → **Global Synoptic Charts** → Run workflow → Run (about 5 minutes the first time: it reads the last
30 hours of GTS reports, the METARs of the last 21 hours, the ECMWF IFS fields of the last 36 hours and makes the
objective analysis). In the log, check lines like
`oa 20261208_00: 7 s; 850 hPa u from 768 obs (rms O-B 2.3, O-A 1.4 m/s)`.
After that it runs by itself every hour at :07 UTC (1–2 minutes a run).
R2 space: about 0.7–1 GB (whole globe 10 days, India region 45 days).

## C. Cloudflare Worker
1. Workers & Pages → Create → Worker → name **gwcharts-synoptic** → Deploy → Edit code → select all, paste
   `gwcharts-synoptic-worker.js` → Deploy.
2. Settings → Bindings → Add → R2 bucket: variable name **CHARTS**, bucket **gwcharts** → Deploy.
3. Settings → Domains & Routes → Add → Route: clear the example text, type **globalweathercharts.com/synoptic\***,
   zone globalweathercharts.com, failure mode **Fail open** → Add.
4. Same page: turn **workers.dev** and **Preview URLs** off.

## D. Check
- https://globalweathercharts.com/synoptic — Manual analysis opens on India, 850 hPa observed winds + ECMWF winds in the gaps
- Time list: the newest hours say "analysis" or "first guess"; ◀ ▶ step through hours
- Quick → "500 hPa: observed winds + analysis heights and winds in gaps"; click a radiosonde → table and hodograph
- Draw a trough, then Save PNG
- **Automatic charts** → Surface, 850, 500, 200, Diagnostics; Fields → "ECMWF IFS analysis only" for comparison;
  the line under the chart gives the number of observations and the fit
- Region → World; on a phone, pinch to zoom

## E. Menu link on the other pages (one Replace per Worker)
In each Worker: Edit code → Replace (Ctrl+H), **Find** exactly:

    Observations</a><a

**Replace with** (one line):

    Observations</a><style>@media (min-width:1101px){header{gap:10px!important}header nav{gap:2px!important}header nav a,header a.tnl{font-size:13px!important;padding-left:5px!important;padding-right:5px!important}}</style><a href=/synoptic>Global Synoptic Charts</a><a

Do it in gwcharts-site, gwcharts-sat, gwcharts-map, gwcharts-waves, gwcharts-info, gwcharts-tphi and gwcharts-mme
(every Worker that draws the top menu; Replace All where the count is more than one, as for the Local Forecast link).
Not in gwcharts-forecast: the new gwcharts-forecast-worker.js already has the link and the style. The small style keeps the desktop menu on one line at 1366 px now that it has one more item
(link text 13 px, side padding 5 px, desktop only; phones keep their scrolling menu).
If `Observations</a><a` is not found in a Worker, search for `Observations</a>` and tell me what follows it.
Then Deploy each and check a few pages: exactly one "Global Synoptic Charts" link, header on one line on a laptop.

## F. Technical notes (/notes)
In **gwcharts-site**: Replace

    have not been quality-controlled.</p>

with the whole contents of `synoptic_site/notes_section.txt` (one line; it starts with the same words). This adds the
section "Global Synoptic Charts" (id `synoptic`), which the tab links to ("how it is made"). It works before or
after the Local Forecast notes (that text starts with the same words too).

## G. Search engines
Add https://globalweathercharts.com/synoptic to the sitemap, then Google Search Console → URL inspection →
Request indexing; Bing → URL submission.
