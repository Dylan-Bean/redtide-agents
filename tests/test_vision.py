"""Unit test for the visual evidence branch (classical fallback)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np


class VisionTests(unittest.TestCase):
    def test_analyze_counts_blobs(self):
        import cv2
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from redtide import vision

        img = np.full((320, 320, 3), 235, dtype=np.uint8)
        for (x, y) in [(60, 60), (120, 90), (200, 150), (250, 240), (90, 250)]:
            cv2.circle(img, (x, y), 8, (60, 140, 60), -1)
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as fh:
            path = fh.name
        cv2.imwrite(path, img)
        obs = vision.analyze_image(path, weights=Path("nonexistent.pt"))
        self.assertEqual(obs["modality"], "image")
        self.assertGreaterEqual(obs["count"], 4)
        self.assertIn("summary", obs)
        annotated = vision.annotate(path, obs)
        self.assertEqual(annotated.shape[0], 320)


if __name__ == "__main__":
    unittest.main()
