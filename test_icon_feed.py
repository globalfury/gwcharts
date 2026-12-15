import datetime as dt
import io
import unittest
from unittest.mock import patch

import fetch_more as f


class IconFeedTest(unittest.TestCase):
    run_date = dt.datetime(2026, 12, 15)

    def test_urls(self):
        self.assertTrue(f.file_url("icon", self.run_date, "msl", 180).endswith(
            "/p/PMSL/r/2026-12-15T00%3A00/s/PT180H00M.grib2"))
        self.assertTrue(f.file_url("icon", self.run_date, "gh500", 24).endswith(
            "/p/FI/lvt1/100/lv1/50000/r/2026-12-15T00%3A00/s/PT024H00M.grib2"))
        self.assertTrue(f.icon_url(self.run_date, "clat", 0).endswith(
            "/p/CLAT/r/2026-12-15T00%3A00/s/PT000H00M.grib2"))
        self.assertIn("dd.weather.gc.ca", f.file_url("cmc", self.run_date, "msl", 24))

    def test_inventory_catches_missing_pressure_step(self):
        missing = f.file_url("icon", self.run_date, "gh500", 6)
        def listing(req, timeout):
            directory = req.full_url
            names = ["PT000H00M.grib2", "PT006H00M.grib2"]
            return io.BytesIO("".join(f'<a href="{name}">{name}</a>' for name in names
                                      if directory + name != missing).encode())
        with patch.dict(f.STEPS, {"icon": [0, 6]}), patch.object(f.urllib.request, "urlopen", side_effect=listing):
            self.assertEqual(f.missing_icon_files(self.run_date), [missing])


if __name__ == "__main__":
    unittest.main()
