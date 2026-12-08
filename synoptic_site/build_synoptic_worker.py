"""Builds gwcharts-synoptic-worker.js (paste into the Cloudflare Worker gwcharts-synoptic) from
worker.js + page.html + the site's menu (mobile menu + AdSense) and footer snippets."""
import json, os
H = os.path.dirname(os.path.abspath(__file__))
rd = lambda f: open(os.path.join(H, f), encoding="utf-8").read()
ADS = '<script async src="https://pagead2.googlesyndication.com/pagead/js/adsbygoogle.js?client=ca-pub-2319552462675344" crossorigin="anonymous"></script>'
page = rd("page.html").replace("__MENU__", rd("menu_snip.html") + "\n" + ADS).replace("__LEGAL__", rd("legal_snip.html"))
out = rd("worker.js").replace("__PAGE__", json.dumps(page, ensure_ascii=False))
open(os.path.join(H, "gwcharts-synoptic-worker.js"), "w", encoding="utf-8").write(out)
print(f"gwcharts-synoptic-worker.js: {len(out.encode()) / 1024:.0f} KB")
