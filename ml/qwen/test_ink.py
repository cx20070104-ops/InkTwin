"""Synthetic, redistributable fixtures for the handwriting study. No CASIA files needed."""

import struct
import unittest
import numpy as np
from inkdata import plan, labels, decode, pixels
from inkmetrics import dtw, resample, features, relative
from inkfit import decide


class InkTests(unittest.TestCase):
    def test_splits(self):
        spec = plan()
        self.assertEqual(len(spec["support"]), 32)
        writers = set()
        chars = set(spec["support"])
        for part, n in [("gallery", 64), ("train", 144), ("dev", 32), ("test", 60)]:
            new = spec[part]["writers"]
            self.assertEqual(len(new), n)
            self.assertTrue(writers.isdisjoint(new))
            writers.update(new)
            if part == "gallery":
                continue
            self.assertTrue(chars.isdisjoint(labels(part)))
            chars.update(labels(part))
        self.assertTrue(set("∫∑√") <= set(labels("test")))

    def test_no_phantom_link(self):
        # Two disjoint lines. Filling the gap would create artificial ink at x=24.
        fixture = np.asarray(
            [(1, 4), (7, 4), (-1, 0), (23, 4), (29, 4), (-1, 0), (-1, -1)], "<i2"
        ).tobytes()
        data = struct.pack("<HIH", 8 + len(fixture), ord("x"), 2) + fixture
        path = decode(data, {"x"})["x"]
        self.assertEqual(path[:, 2].tolist(), [0, 1, 0, 1])
        self.assertEqual(pixels(path)[:, 18:30].max(), 0)
        seq = resample(path)
        self.assertTrue((np.abs(seq[:, 0]) > 9).all())
        desc = features([path])[0]
        self.assertEqual(desc[0], 2)
        self.assertAlmostEqual(desc[1] + desc[2], 34.0, places=4)
        self.assertFalse(decode(data, {"q"}))
        for bad in (data[:-2], data[:-1] + b"x"):
            with self.assertRaises(ValueError):
                decode(bad, {"x"})

    def test_arc_and_dtw(self):
        a = np.array([[0, 0, 0], [20, 0, 1]], "f")
        b = np.array([[0, 0, 0], [0.3, 0, 0], [20, 0, 1]], "f")
        x, y = [resample(t)[None] for t in [a, b]]
        self.assertAlmostEqual(float(dtw(x, y)[0]), 0.0, places=6)
        self.assertAlmostEqual(float(dtw(x, y + [0, 1])[0]), 1 / 34, places=6)
        self.assertAlmostEqual(float(dtw(x, y + [0, 2])[0]), float(dtw(y + [0, 2], x)[0]), places=6)

    def test_no_promotion_if_readability_drops(self):
        row = dict(density=0.2, ink=0.1, chamfer=2.0, dtw=0.15, pen_mae=1.0, relative=0.99, correct=49)
        self.assertAlmostEqual(relative(row, row), 1.0)
        base = {"han": row, "math": row, "score": 1.0}
        target = {**base, "score": 0.98}
        settings = dict(lr=0.01, geometry=1.0, anchor=1.0)
        self.assertTrue(decide(target, base, 1.0, settings)[0])
        for bad in [dict(correct=48), dict(relative=1.1), dict(pen_mae=1.4), dict(dtw=0.17)]:
            keep, adjusted, _ = decide({**target, "han": {**row, **bad}}, base, 1.0, settings)
            self.assertFalse(keep)
            self.assertLess(adjusted["lr"], settings["lr"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
