"""Small deterministic checks. Run with python ml/qwen/test_training.py."""

from pathlib import Path
import json
import unittest
import numpy as np
import torch
from corpus import tasks, DEV, TRAIN, TEST
from fit import decide, score
from network import LowRank, Legacy, warp
from personal import decode_request, exported_teacher, tune, MAX_SIZE
from fetch import WORK
from serve import MAX_TUNE_SIZE


class LearningTests(unittest.TestCase):
    def test_reference_and_query_disjoint(self):
        self.assertFalse(set(TRAIN) & set(DEV + TEST))
        self.assertFalse(set(DEV) & set(TEST))
        for split, size in [("dev", 128), ("test", 160)]:
            items = list(tasks(split, "x" * size))
            self.assertEqual(len(items), 6)
            for _, support, query, _ in items:
                self.assertFalse(set(support) & set(query))
                self.assertGreaterEqual(min(query), 32)
            self.assertEqual(len(set(np.concatenate([q for _, _, q, _ in items]))), size - 32)
        episodes = list(tasks("train", "x" * 100, count=2, paired=True))
        n = len(episodes) // 2
        for a, b in zip(episodes[:n], episodes[n:]):
            self.assertEqual(a[0], b[0])
            np.testing.assert_array_equal(a[3], b[3])
            self.assertFalse(set(a[1]) & set(b[1]))

    def test_adaptation_policy(self):
        settings = dict(lr=0.001, density=1.0, ink=2.0, edge=0.5, anchor=0.01)
        baseline = dict(density=0.1, ink=0.03, chamfer=1.0, ssim=0.45, dino=0.85, ocr=0.95)

        def metrics(row):
            return dict(total=row, faces={"writer": row})

        b = metrics(baseline)
        self.assertAlmostEqual(score(baseline, baseline), 1.0)
        good = {**baseline, "density": 0.09}
        cost, keep, next_params, _ = decide(metrics(good), b, 1.0, settings)
        self.assertTrue(keep)
        self.assertGreater(next_params["ink"], settings["ink"])
        for changes in [{"ocr": 0.92}, {"density": 0.104}, {"chamfer": 1.04}]:
            _, keep, after, _ = decide(metrics({**good, **changes}), b, 1.0, settings)
            self.assertFalse(keep)
            self.assertLess(after["lr"], settings["lr"])
            self.assertGreater(after["anchor"], settings["anchor"])
        self.assertFalse(decide(metrics(good), b, cost, settings)[1])
        self.assertEqual(settings["lr"], 0.001)

    def test_gradient_path_and_frozen_features(self):
        torch.manual_seed(124)
        adapter = LowRank(12, 10, 4)
        x = torch.randn(8, 12)
        self.assertEqual(adapter(x).abs().max().item(), 0.0)
        optim = torch.optim.SGD(adapter.parameters(), lr=0.02)
        for _ in range(2):
            optim.zero_grad(set_to_none=True)
            (adapter(x) - 1).square().mean().backward()
            optim.step()
        self.assertTrue(all(p.grad.abs().sum().item() > 0 for p in adapter.parameters()))
        self.assertFalse(any(p.requires_grad for p in Legacy().parameters()))
        image = torch.rand((2, 1, 48, 48))
        actual = warp(image, torch.zeros((2, 2, 6, 6)), torch.zeros(2))
        torch.testing.assert_close(image, actual, atol=1e-5, rtol=0)

    def test_personal_protocol(self):
        self.assertEqual(MAX_SIZE, MAX_TUNE_SIZE)
        data = bytes([1, 0, 8, 4]) + bytes(196) + bytes([128]) * 2304 * 40
        refs, pairs, n, base, code, weight = decode_request(data)
        self.assertEqual(refs.shape, (16, 48, 48))
        self.assertEqual(pairs.shape, (12, 2, 48, 48))
        self.assertEqual((n, base, code.size, weight), (8, 0, 48, 0.0))
        for bad in (
            b"",
            data[:-1],
            data + b"x",
            b"9" + data[1:],
            data[:4] + np.float32(np.nan).tobytes() + data[8:],
            data[:200] + bytes(len(data) - 200),
        ):
            with self.assertRaises(ValueError):
                decode_request(bad)

    @unittest.skipUnless(
        (WORK / "episodes-dev.npz").exists() and (WORK / "frozen-tail.npz").exists(),
        "requires local development cache",
    )
    def test_real_personal_lora_and_rollback(self):
        from episodes import Episodes

        dev = Episodes("dev", "cpu")
        model = exported_teacher()
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 151552)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        r, a = (dev.shared[key][:1] for key in ("residual", "attention"))
        train, valid = (dev.batch([0], dev.queries[:1, j:k]) for j, k in [(0, 16), (16, 24)])
        trial = tune(model, r, a, train, valid, rounds=2, steps=2, lr=0.0)
        self.assertEqual(trial["selected"], 0)
        self.assertEqual(trial["initial"], trial["vector"])
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(before[key], value))
        trial = tune(model, r, a, train, valid)
        self.assertTrue(all(v["gradient"] > 0 for v in trial["history"]))
        for key, value in model.state_dict().items():
            if not key.startswith("qwen."):
                self.assertTrue(torch.equal(before[key], value))
        self.assertEqual(
            trial["selected"], max([r["round"] for r in trial["history"] if r["accepted"]] + [0])
        )

    def test_recorded_runs(self):
        path = Path(__file__).with_name("results") / "rounds.json"
        if not path.is_file():
            self.skipTest("distribution report not present")
        data = json.loads(path.read_text())
        for run in data["runs"].values():
            best, epoch = 1.0, 0
            for row in run["history"]:
                expected = "initial" if not epoch else f"round-{epoch:02}"
                self.assertEqual(row["start_from"], expected)
                cost, keep, after, _ = decide(row["metrics"], data["baseline"], best, row["params"])
                self.assertAlmostEqual(row["score"], cost, places=7)
                self.assertEqual(row["accepted"], keep)
                self.assertEqual(row["next_params"], after)
                if keep:
                    best, epoch = cost, row["round"]
            self.assertEqual(run["selected"], epoch)


if __name__ == "__main__":
    torch.set_num_threads(3)
    unittest.main(verbosity=2)
