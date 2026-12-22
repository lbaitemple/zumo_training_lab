import tempfile
import unittest
from pathlib import Path

import numpy as np
from ppo import Actor
from export import export


class CompactActorTests(unittest.TestCase):
    def test_sizes_and_export(self):
        for ni in (6, 10):
            for h1, h2 in ((4, 4), (8, 8), (16, 16), (16, 32)):
                with self.subTest(ni=ni, h1=h1, h2=h2), tempfile.TemporaryDirectory() as tmp:
                    rng = np.random.default_rng(42)
                    actor = Actor(rng, (ni, h1, h2, 2))
                    x = rng.uniform(-1, 1, (12, ni)).astype(np.float32)
                    out = Path(tmp)
                    actor.save(out / "actor.npz")
                    loaded = Actor.load(out / "actor.npz")
                    self.assertEqual(loaded.net.dims, (ni, h1, h2, 2))
                    np.testing.assert_array_equal(loaded.act(x), actor.act(x))
                    self.assertTrue(np.isfinite(loaded.act(x)).all())
                    export(out / "actor.npz", out / "actor.h")
                    self.assertIn(f"float h1[{h1}],h2[{h2}]", (out / "actor.h").read_text())


if __name__ == "__main__":
    unittest.main()
