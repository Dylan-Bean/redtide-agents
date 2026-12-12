import csv
from http.client import HTTPConnection
import json
import tempfile
import threading
import unittest
from pathlib import Path
from redtide.sensors import Gateway, normalize
from redtide.sensor_http import server

BASE = dict(station="fixture", mode="synthetic", observed_at="2026-01-01T09:00:00+08:00",
            latitude=22.5, longitude=114, variable="chlorophyll_a", value=.003, unit="mg/L")


class Sensors(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.g = Gateway(self.root/"db", self.root, self.root/"none.pt")

    def test_validation(self):
        self.assertEqual(normalize(BASE)["value"], 3)
        self.assertEqual(normalize(BASE)["observed_at"], "2026-01-01T01:00:00.000000+00:00")
        for bad in [dict(latitude=91), dict(observed_at="2026-05-05"),
                    dict(value=float("nan")), dict(frame="../secret.jpg"),
                    dict(available_at="2025-01-01T02:00:00Z")]:
            with self.assertRaises(ValueError):
                self.g.ingest({**BASE, **bad})
        self.g.ingest(BASE)
        self.assertTrue(self.g.ingest(BASE)["duplicate"])
        with self.assertRaises(ValueError):
            self.g.ingest(dict(BASE, value=3))

    def test_replay(self):
        path = Path(__file__).resolve().parents[1]/"data/real/sccoos_scripps_2023_2024.csv"
        results = []
        with path.open(encoding="utf8") as f:
            rows = csv.DictReader(f)
            next(rows)
            for row in rows:
                if row["Avg_Chloro"] in ("NaN", ""):
                    continue
                # Test geometry is synthetic. Use the real time and chlorophyll series only.
                results.append(self.g.ingest(dict(BASE, observed_at=row["time"],
                    value=float(row["Avg_Chloro"]), unit="mg/m3", mode="historical_replay")))
        self.assertEqual(len(results), 105)
        self.assertEqual(results[-1]["temporal"]["n"], 32)
        self.assertFalse(results[-1]["measurement"]["forecast_eligible"])
        self.assertTrue(any(x["flagged"] for x in results))
        self.assertEqual(self.g.ingest(BASE)["temporal"]["n"], 0)

    def test_camera(self):
        import cv2
        import numpy as np
        frame = np.full((180, 180, 3), 235, dtype=np.uint8)
        for day in range(1, 10):
            cv2.circle(frame, (30 if day < 9 else 120, 70), 9, (60, 140, 60), -1)
            cv2.imwrite(str(self.root/"f.png"), frame)
            item = self.g.ingest(dict(BASE, observed_at=f"2026-01-{day:02}T00:00:00Z",
                                      frame="f.png", value=1 if day < 9 else 5))
        self.assertTrue(item["temporal"]["anomaly"])
        self.assertTrue(item["image"]["screen"]["anomaly"])

    def test_loopback(self):
        with server(0, "test", self.g.ingest) as http:
            t = threading.Thread(target=http.serve_forever, daemon=True)
            t.start()
            try:
                for token, code in [("wrong",401),("test",201),("test",200)]:
                    conn = HTTPConnection(*http.server_address, timeout=2)
                    try:
                        conn.request("POST","/v1/observations",json.dumps(BASE),
                                     {"Content-Type":"application/json","Authorization":"Bearer "+token})
                        self.assertEqual(conn.getresponse().status,code)
                    finally:
                        conn.close()
            finally:
                http.shutdown()
                t.join()
