"""Data-contract checks that require neither a GPU nor external downloads."""
import unittest

from scripts.vision_real import box, sample


class PilotContract(unittest.TestCase):
    def test_disjoint_shard_plan(self):
        files = [f"detection/{split}-{i:03}.parquet"
                 for split in ["train_part1", "validation", "test"] for i in range(12)]
        plan = sample(files + ["classification/train.parquet"])
        self.assertEqual(len(set(p for _, p in plan)), 8)
        self.assertTrue(all(p.startswith("detection/" + s) for s, p in plan))
        with self.assertRaises(ValueError):
            sample([p for p in files if "test" not in p])

    def test_yolo_box(self):
        self.assertEqual(box([.5,.5,.5,.5]), [.5,.5,.5,.5])
        self.assertEqual(box([0,.5,.5,.5]), [.125,.5,.25,.5])
        for item in [[.1,.2,0,.3], [1,2,3,4], [float("nan")]*4, []]:
            with self.assertRaises(ValueError):
                box(item)
