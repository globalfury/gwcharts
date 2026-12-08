// gwcharts-synoptic: the Global Synoptic Charts tab of globalweathercharts.com
// Route globalweathercharts.com/synoptic* (Fail open); binding CHARTS -> R2 bucket gwcharts.
//   /synoptic                 the page (manual analysis; #auto for the automatic charts)
//   /synoptic/data/<path>     R2 object synoptic/<path> (observations, ECMWF fields, objective analysis)
const PAGE = __PAGE__;
const TYPES = { json: "application/json; charset=utf-8", gz: "application/octet-stream" };

export default {
  async fetch(req, env, ctx) {
    const url = new URL(req.url);
    const p = url.pathname.replace(/\/+$/, "") || "/";
    if (p === "/synoptic") {
      return new Response(PAGE, { headers: { "content-type": "text/html; charset=utf-8", "cache-control": "public, max-age=600" } });
    }
    if (p.startsWith("/synoptic/data/")) {
      const key = "synoptic/" + p.slice("/synoptic/data/".length);
      if (key.includes("..") || key.endsWith("state.json")) return new Response("Not found", { status: 404 });
      const o = await env.CHARTS.get(key);
      if (!o) return new Response("Not found", { status: 404, headers: { "cache-control": "public, max-age=60" } });
      const ext = key.split(".").pop();
      const maxAge = key.endsWith("index.json") ? 60 : /_\d\dZ\//.test(key) ? 300 : 3600;
      return new Response(o.body, { headers: { "content-type": TYPES[ext] || "application/octet-stream",
        "cache-control": `public, max-age=${maxAge}`, "access-control-allow-origin": "*", "etag": o.httpEtag } });
    }
    if (p.startsWith("/synoptic/")) return Response.redirect(url.origin + "/synoptic", 301);
    return fetch(req);
  }
};
