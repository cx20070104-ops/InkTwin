"""Synthetic and local-only checks for the OpenI and browser symbol protocols."""

import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from mathnet import SymbolNet, Examples, objective
from mathfit import choose
from mathscore import save, restore, shuffle, personalize, sha
from mathdata import HERE, rows, episodes, CHARS
from mathstroke import Pen, errors


class SymbolTests(unittest.TestCase):
    def test_assignment(self):
        keys = set()
        authors = set()
        for part, n in [("train", 60), ("dev", 12), ("test", 14)]:
            group = rows(part)
            self.assertEqual(len(group), n)
            for item in group:
                self.assertNotIn(item["key"], keys)
                self.assertTrue(authors.isdisjoint(item["designers"]))
            keys.update(item["key"] for item in group)
            authors.update(d for item in group for d in item["designers"])
            items = list(episodes(part))
            self.assertEqual(len(items), n * (12 if part == "train" else 2))
            for i, (face, s, v, q, params) in enumerate(items):
                self.assertEqual(face, i % n)
                self.assertEqual((len(s), len(v), len(q)), (16, 8, 38))
                self.assertEqual(sorted(np.r_[s, v, q]), list(range(len(CHARS))))
                for a, b in zip((s, v, q), items[i // n * n][1:4]):
                    np.testing.assert_array_equal(a, b)
                if part != "train":
                    self.assertFalse(np.any(params))

    def test_acceptance(self):
        baseline = dict(
            correct=0.8,
            touch=0.0,
            density=0.1,
            shape=0.32,
            score=0.22,
            groups={"lower": 0.2, "digits": 0.13},
        )
        params = dict(lr=0.001, anchor=0.012, mass=0.065)
        good = {**baseline, "score": 0.19}
        self.assertTrue(choose(good, baseline, 0.21, params)[0])
        for problem in [
            dict(correct=0.78),
            dict(touch=0.012),
            dict(density=0.102),
            dict(shape=0.325),
            dict(score=0.21),
            dict(groups={"digits": 0.14, "lower": 0.17}),
        ]:
            ok, after, _ = choose({**good, **problem}, baseline, 0.21, params)
            self.assertFalse(ok)
            self.assertLess(after["lr"], params["lr"])
        self.assertEqual(params["lr"], 0.001)

    @unittest.skipUnless((HERE / "dev.npz").exists(), "open-font development cache is needed")
    def test_geometry_and_rollback(self):
        torch.manual_seed(13)
        engine = Pen()
        d = Examples("dev", "cpu").summaries(engine)
        rng = np.random.default_rng(20)
        ids, q, truth = d.draw(rng, 5, 8)
        self.assertEqual(tuple(truth.shape), (40, 1, 48, 48))
        self.assertTrue(torch.all(q == q[0]))
        order = shuffle(d)
        self.assertTrue(torch.all(d.face[order] != d.face))
        net = SymbolNet("student")
        self.assertEqual(sum(p.numel() for p in net.parameters()), 31575)
        opt = torch.optim.AdamW(net.parameters(), lr=0.002)

        def step():
            opt.zero_grad()
            l, _ = objective(d, net, engine, ids, q, truth, dict(mass=0.07, anchor=0.01, contrast=0.0))
            l.backward()
            opt.step()

        step()
        step()
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            ckpt = Path(tmp) / "state.pt"
            save(ckpt, net, opt, 2)
            self.assertTrue(
                all(torch.isfinite(p.grad).all() and p.grad.norm() > 0 for p in net.parameters())
            )
            before = net(d, ids, q).detach()
            step()
            after = net(d, ids, q).detach()
            self.assertFalse(torch.equal(before, after))
            self.assertEqual(restore(ckpt, net, opt), 2)
            self.assertTrue(torch.equal(before, net(d, ids, q)))
            step()
            self.assertTrue(torch.equal(after, net(d, ids, q)))
        predicted = engine(q, engine.parameters_for(after))
        self.assertEqual(predicted.shape, truth.shape)
        self.assertLess(errors(predicted, predicted)["score"].abs().max(), 1e-6)

    @unittest.skipUnless((HERE / "dev.npz").exists(), "open-font development cache is needed")
    def test_reference_isolation(self):
        engine = Pen()
        d = Examples("dev", "cpu").summaries(engine)
        initial = d.signal.clone()
        p = engine.base.expand(len(d.images), 62, 7)
        far = p.clone()
        far[..., 0] = 0.073
        _, before = personalize(d, engine, p, far)
        d.images[torch.arange(len(d.images))[:, None], d.query] = 0
        d.summaries(engine)
        _, after = personalize(d, engine, p, far)
        self.assertTrue(torch.equal(initial, d.signal))
        self.assertTrue(torch.equal(before, after))
        self.assertFalse(personalize(d, engine, p, p)[1].any())
        d.face[0] = d.face[d.n - 1]
        with self.assertRaises(ValueError):
            shuffle(d)

    @unittest.skipUnless(
        (HERE.parent / "cloud/ready/parts/fixture-output/job.json").exists(), "requires a dry run"
    )
    def test_dry_run(self):
        root = HERE.parent / "cloud/ready"
        result = root / "parts/fixture-output"
        job = json.loads((result / "job.json").read_text())
        trial = json.loads((result / "trial.json").read_text())
        self.assertTrue(job["fixture"] and trial["fixture"])
        self.assertEqual(job["status"], "completed")
        self.assertEqual(job["bundle"], sha(root / "inktwin.zip"))
        self.assertEqual(job["hard_seconds"], 4500)
        self.assertEqual([r["gradient_tensors"] for r in trial["runs"]], [0, 24])
        manifest = json.loads((root / "manifest.json").read_text())
        self.assertEqual(set(manifest["inputs"]), {"train", "dev"})
        for file in manifest["files"]:
            self.assertFalse(
                any(
                    k in file.lower()
                    for k in (
                        "/test",
                        "inputs/",
                        "outputs/",
                        "casia",
                        "pot1.1",
                        "mathwriting",
                        "research",
                        "cache/",
                        "profile",
                        "cookie",
                        "._",
                    )
                )
            )
        self.assertEqual(sum(p.endswith(".whl") for p in manifest["files"]), 18)


if __name__ == "__main__":
    torch.set_num_threads(3)
    unittest.main(verbosity=2)
