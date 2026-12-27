"""Check the packaged sweeps and the one-pass output hook without a checkpoint."""
import base64
from importlib.util import find_spec
import json
import math
from pathlib import Path
import struct
from types import SimpleNamespace
import unittest

if __package__:
    from . import compare, sweep
else:
    import compare
    import sweep


ROOT = Path(__file__).resolve().parents[1]


def decode_heads(index, ids):
    """Independent float64 last-token readout from the packaged Q/K/V arrays."""
    text = (ROOT / "qkv-data" / f"{index:02}.js").read_text(encoding="ascii")
    record = json.JSONDecoder().raw_decode(text, text.index("{"))[0]
    assert record["ids"] == ids
    width = record["width"]
    data = record["data"][record["layers"].index(sweep.LAYER)]

    def unpack(key):
        return list(struct.iter_unpack(f"<{width}f", base64.b64decode(data[key])))

    def dot(left, right):
        return math.fsum(x * y for x, y in zip(left, right))

    keys, values = unpack("k"), unpack("v")
    for head in sweep.HEADS:
        q = unpack(f"q{head}")[-1]
        scores = [dot(q, key) / math.sqrt(width) for key in keys]
        peak = max(scores)
        mass = [math.exp(x - peak) for x in scores]
        total = math.fsum(mass)
        yield [dot(mass, column) / total for column in zip(*values)]


class PackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        text = (ROOT / "sweep-data.js").read_text(encoding="ascii")
        cls.data = json.JSONDecoder().raw_decode(text, text.index("{"))[0]
        cls.samples = compare.bundled(compare.SAMPLES)

    def test_layout_and_endpoints(self):
        self.assertEqual(self.data["layer"], 14)
        self.assertEqual(self.data["scale"], list(range(0, 101, 5)))
        self.assertEqual(len(self.data["runs"]), 8)
        self.assertEqual((ROOT / "sweep-data.js").read_text(encoding="ascii"),
                         sweep.serialize(self.data["runs"]))
        for i, run in enumerate(self.data["runs"]):
            normal, masked = (self.samples[key][i] for key in ("original", "ablated"))
            self.assertEqual(run["ids"], normal["ids"])
            self.assertEqual(run["opts"], normal["opts"])
            for field in ("logits", "probs"):
                for endpoint, expected in ((run["h3"][field][0], masked[field]),
                                           (run["h3"][field][-1], normal[field]),
                                           (run["h4"][field][-1], normal[field])):
                    self.assertEqual(len(endpoint), 3)
                    for a, b in zip(endpoint, expected):
                        self.assertAlmostEqual(a, b, delta=1e-4 if field == "logits" else 1e-5)

    def test_each_probability_is_a_softmax(self):
        for run in self.data["runs"]:
            for h in ("h3", "h4"):
                self.assertEqual(len(run[h]["logits"]), 21)
                self.assertEqual(len(run[h]["probs"]), 21)
                for scores, probs in zip(run[h]["logits"], run[h]["probs"]):
                    self.assertEqual((len(scores), len(probs)), (3, 3))
                    mass = [math.exp(x - max(scores)) for x in scores]
                    for value, p in zip(mass, probs):
                        self.assertAlmostEqual(value / sum(mass), p, delta=2e-7)

    def test_unscaled_output_matches_recorded_qkv(self):
        for index, run in enumerate(self.data["runs"]):
            for head, expected in zip(("h3", "h4"), decode_heads(index, run["ids"])):
                observed = run[head]["output"]
                self.assertEqual((len(observed), len(expected)), (128, 128))
                for a, b in zip(observed, expected):
                    self.assertAlmostEqual(a, b, delta=1e-5)


@unittest.skipUnless(find_spec("torch"), "requires PyTorch for hook tests")
class HookTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.projection = torch.nn.Identity()
        attn = SimpleNamespace(head_dim=2, o_proj=self.projection)
        self.model = SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)],
                                     config=SimpleNamespace(num_attention_heads=4))
        self.source = torch.arange(24, dtype=torch.float32).view(1, 3, 8)

    def test_only_selected_head_at_all_tokens(self):
        for pct in (0, 35, 100):
            expected = self.source.clone()
            expected[..., 4:6] *= pct / 100
            with sweep.scale_head(self.model, 1, 3, pct) as captured:
                observed = self.projection(self.source)
            self.assertTrue(observed.equal(expected))
            self.assertTrue(captured[0].equal(self.source[0, -1, 4:6]))
            self.assertIs(self.projection(self.source), self.source)

    def test_hook_removed_after_failure(self):
        with self.assertRaises(ValueError):
            with sweep.scale_head(self.model, 1, 4, 60):
                self.projection(self.source[..., :6])
        self.assertIs(self.projection(self.source), self.source)
        with self.assertRaises(RuntimeError):
            with sweep.scale_head(self.model, 1, 4, 60):
                self.projection(self.source)
                self.projection(self.source)
        self.assertIs(self.projection(self.source), self.source)


if __name__ == "__main__":
    unittest.main()
