"""
forecast_places.py — the place list behind the Local Forecast search box (forecast/places.json in R2).

Source: GeoNames (CC BY 4.0, www.geonames.org) — every city of 15,000+ people in the world, plus every
place of 1,000+ people in India and its neighbours (Nepal, Bangladesh, Sri Lanka, Bhutan, Maldives,
Myanmar, Pakistan, Afghanistan). Places in Gilgit-Baltistan and in Azad Kashmir are listed under India
(Ladakh / Jammu and Kashmir), as on the site's India-view maps. Also the radiosonde stations of the T-phi
gram page (tphi_stations.json), so the page can link to the nearest one.

Each place: [name, ascii name, state/province, country code, lat, lon, population, timezone no., elevation m,
             other names]
    python forecast_places.py              # download GeoNames, build, upload to R2
    python forecast_places.py --local out/ # write to a folder instead
Run it once (and again now and then); it is not part of the run-by-run job.
"""
import argparse, io, json, os, re, unicodedata, urllib.request, zipfile

from forecast_publish import Sink, ROOT

GN = "https://download.geonames.org/export/dump/"
NEAR = {"IN", "NP", "BD", "LK", "BT", "MV", "MM", "PK", "AF"}
INDIA_VIEW = {("PK", "07"): ("IN", "Ladakh"), ("PK", "06"): ("IN", "Jammu and Kashmir")}


def fetch(name):
    with urllib.request.urlopen(urllib.request.Request(GN + name, headers={"User-Agent": "gwcharts"}), timeout=300) as r:
        return r.read()


def rows(zname):
    z = zipfile.ZipFile(io.BytesIO(fetch(zname)))
    with z.open(zname.replace(".zip", ".txt")) as fh:
        for line in io.TextIOWrapper(fh, "utf-8"):
            yield line.rstrip("\n").split("\t")


def ascii_name(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().strip()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--local", default=None); a = ap.parse_args()
    admin1 = {}
    for line in fetch("admin1CodesASCII.txt").decode().splitlines():
        p = line.split("\t")
        if len(p) >= 2: admin1[p[0]] = p[1]
    countries = {}
    for line in fetch("countryInfo.txt").decode().splitlines():
        if line.startswith("#"): continue
        p = line.split("\t")
        if len(p) > 4: countries[p[0]] = p[4]

    seen, places, tzs = set(), [], {}
    def add(r):
        gid, name, asc, alts, lat, lon, fcl, fcode, cc = r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]
        if gid in seen or fcl != "P": return
        seen.add(gid)
        a1 = r[10]; pop = int(r[14] or 0)
        elev = r[15] or r[16]
        elev = int(elev) if elev and elev.lstrip("-").isdigit() and int(elev) > -500 else None
        state = admin1.get(f"{cc}.{a1}", "")
        zone = r[17]
        if (cc, a1) in INDIA_VIEW: (cc, state), zone = INDIA_VIEW[(cc, a1)], "Asia/Kolkata"
        tz = tzs.setdefault(zone, len(tzs))
        others = []
        limit = 30 if cc in NEAR else 8
        if pop >= 100000:                                       # other spellings for big places (Bombay, Madras, Benares…)
            low = {asc.lower(), name.lower()}
            for x in alts.split(","):
                x = x.strip()
                if not x or x.lower() in low or len(x) > 30 or not re.fullmatch(r"[A-Z][a-z]+(?:[ .'-][A-Za-z]+)*", x): continue
                low.add(x.lower()); others.append(x)
                if len(others) >= limit: break
        places.append([name, asc or ascii_name(name), state, cc, round(float(lat), 4), round(float(lon), 4), pop, tz, elev, others])

    for r in rows("cities15000.zip"): add(r)
    for r in rows("cities1000.zip"):
        if r[8] in NEAR: add(r)
    places.sort(key=lambda p: -p[6])
    tz_list = [None] * len(tzs)
    for k, v in tzs.items(): tz_list[v] = k
    here = os.path.dirname(os.path.abspath(__file__))
    st = json.load(open(os.path.join(here, "tphi_stations.json")))
    sondes = [[k, v[0], round(v[2], 3), round(v[3], 3)] for k, v in st.items() if v[2] is not None and v[3] is not None]
    out = dict(source="GeoNames (CC BY 4.0) · radiosonde stations: NOAA IGRA",
               cols=["name", "ascii", "state", "cc", "lat", "lon", "pop", "tz", "elev", "other"],
               places=places, tz=tz_list, countries=countries, sondes=sondes)
    body = json.dumps(out, ensure_ascii=False, separators=(",", ":")).encode()
    Sink(a.local).put(ROOT + "places.json", body, cache="public, max-age=86400")
    print(f"{len(places)} places, {len(tz_list)} time zones, {len(sondes)} radiosonde stations, {len(body) / 2 ** 20:.1f} MB")


if __name__ == "__main__":
    main()
