"""Check the bundled joint ablations and exercise the projection hooks on CPU."""
from importlib.util import find_spec
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

if __package__:
    from . import pairs
else:
    import pairs


class PairDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "pairs-data.js"
        cls.text = path.read_text(encoding="ascii")
        cls.data = json.JSONDecoder().raw_decode(cls.text, cls.text.index("{"))[0]
        cls.samples, cls.singles = pairs.references()

    def test_pair_order_and_payload(self):
        heads = [1, 21, 36, 51, 82, 106, 151, 184, 210, 211, 319, 434]
        self.assertEqual(self.data["heads"], heads)
        order = [(heads[a], heads[b]) for a in range(11) for b in range(a + 1, 12)]
        self.assertEqual(list(pairs.PAIRS), order)
        self.assertTrue(self.text == pairs.serialize(self.data["runs"]))
        self.assertEqual(len(self.data["runs"]), 8)
        for sample, ref, run in zip(self.samples, self.singles, self.data["runs"]):
            for field in ("ids", "opts"):
                self.assertEqual(run[field], sample[field])
                self.assertEqual(run[field], ref[field])
            self.assertEqual(len(run["logits"]), 66)
            for scores in run["logits"]:
                self.assertEqual(len(scores), 3)
                self.assertTrue(all(math.isfinite(x) for x in scores))

    def test_four_conditions_on_bundled_examples(self):
        def picks(index, a, b):
            sample = self.samples[index]
            singles = self.singles[index]["logits"]
            joint = self.data["runs"][index]["logits"][pairs.PAIRS.index((a, b))]
            rows = (sample["logits"], singles[a], singles[b], joint)
            return [sample["opts"][row.index(max(row))] for row in rows]

        self.assertEqual(picks(2, 21, 82), ["F8", "F8", "F8", "K7"])
        self.assertEqual(picks(3, 210, 211), ["K7", "K7", "J8", "K7"])


@unittest.skipUnless(find_spec("torch"), "projection hook checks require torch")
class PairHookTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.projections = [torch.nn.Identity(), torch.nn.Identity()]
        layers = [SimpleNamespace(self_attn=SimpleNamespace(o_proj=p, head_dim=2))
                  for p in self.projections]
        self.model = SimpleNamespace(layers=layers, config=SimpleNamespace(num_attention_heads=4))
        self.x = torch.arange(1., 25.).reshape(1, 3, 8)

    def test_same_layer_both_orders_all_positions(self):
        original = self.x.clone()
        expected = original.clone()
        expected[..., 2:6] = 0
        for keys in ((1, 2), (2, 1)):
            with pairs.ablate(self.model, *keys):
                self.assertTrue(self.projections[0](self.x).equal(expected))
                self.assertTrue(self.projections[1](self.x).equal(original))
            self.assertTrue(self.x.equal(original))
            self.assertTrue(self.projections[0](self.x).equal(original))

    def test_different_layers(self):
        with pairs.ablate(self.model, 1, 6):
            for proj, start in zip(self.projections, (2, 4)):
                expected = self.x.clone()
                expected[..., start:start + 2] = 0
                self.assertTrue(proj(self.x).equal(expected))

    def test_errors_do_not_leave_active_hooks(self):
        for keys in ((), (1, 1), (1, -1), (1, 8), (1, 2, 3)):
            with self.assertRaises(ValueError), pairs.ablate(self.model, *keys):
                self.fail("invalid head selection accepted")
        with self.assertRaises(RuntimeError), pairs.ablate(self.model, 1, 2):
            raise RuntimeError("interrupted forward pass")
        self.assertTrue(self.projections[0](self.x).equal(self.x))


if __name__ == "__main__":
    unittest.main()
