import datetime as dt
import unittest
from unittest.mock import patch

import mme_fields as m


class MmeIconFeedTest(unittest.TestCase):
    run_date = dt.datetime(2026, 12, 15, 12)

    def test_urls(self):
        self.assertEqual(m.icon_url(self.run_date, "PMSL", 180),
                         "https://opendata.dwd.de/weather/nwp/v1/m/icon/p/PMSL/r/2026-12-15T12%3A00/s/PT180H00M.grib2")
        self.assertTrue(m.icon_url(self.run_date, "CLAT", 0).endswith("/p/CLAT/r/2026-12-15T12%3A00/s/PT000H00M.grib2"))

    def listing(self, missing=None):
        def get(url, tries=8):
            names = [f"PT{s:03d}H00M.grib2" for s in m.STEPS["icon"]]
            return "".join(f'<a href="{n}">{n}</a>' for n in names if url + n != missing).encode()
        return get

    def test_ready_when_all_listed(self):
        with patch.object(m, "get", side_effect=self.listing()):
            self.assertTrue(m.ready("icon", self.run_date))

    def test_not_ready_when_a_wind_step_is_missing(self):
        with patch.object(m, "get", side_effect=self.listing(missing=m.icon_url(self.run_date, "V_10M", 96))):
            self.assertFalse(m.ready("icon", self.run_date))

    def test_not_ready_when_the_feed_is_unreachable(self):
        with patch.object(m, "get", side_effect=OSError("down")):
            self.assertFalse(m.ready("icon", self.run_date))


if __name__ == "__main__":
    unittest.main()
