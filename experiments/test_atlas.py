"""Verify the head atlas against the bundled sweep, QKV and original records."""
import base64
import json
import math
from pathlib import Path
import struct
import unittest

if __package__:
    from . import atlas
else:
    import atlas


ROOT = Path(__file__).resolve().parents[1]


def unpack_rows(run):
    data = base64.b64decode(run["attention"], validate=True)
    return list(struct.iter_unpack(f"<{len(run['ids'])}f", data))


def reference_attention(keys, queries, width):
    """Compute last-token attention independently in float64 from stored Q/K."""
    rows = list(struct.iter_unpack(f"<{width}f", base64.b64decode(keys, validate=True)))
    raw = base64.b64decode(queries, validate=True)
    last = struct.unpack_from(f"<{width}f", raw, len(raw) - 4 * width)
    scores = [math.fsum(a * b for a, b in zip(last, key)) / math.sqrt(width) for key in rows]
    highest = max(scores)
    mass = [math.exp(score - highest) for score in scores]
    return [x / math.fsum(mass) for x in mass]


class AtlasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = (ROOT / "atlas-data.js").read_text(encoding="ascii")
        cls.data = json.JSONDecoder().raw_decode(cls.text, cls.text.index("{"))[0]
        cls.runs = cls.data["runs"]
        cls.samples, cls.sweeps = atlas.references()

    def test_rows_and_wire_layout(self):
        self.assertEqual((self.data["layers"], self.data["heads"], len(self.runs)), (28, 16, 8))
        self.assertTrue(self.text == atlas.serialize(self.runs))
        self.assertEqual([atlas.row_index(1, 1), atlas.row_index(14, 3),
                          atlas.row_index(28, 16)], [0, 210, 447])
        for pair in ((0, 1), (29, 1), (1, 0), (1, 17)):
            with self.assertRaises(ValueError):
                atlas.row_index(*pair)
        for sample, run in zip(self.samples, self.runs):
            self.assertEqual(run["ids"], sample["ids"])
            self.assertEqual(run["opts"], sample["opts"])
            self.assertEqual(len(run["logits"]), 448)
            for scores in run["logits"]:
                self.assertEqual(len(scores), 3)
                self.assertTrue(all(math.isfinite(x) for x in scores))

    def test_zero_matches_both_measured_sweeps(self):
        for run, sweep in zip(self.runs, self.sweeps):
            for head in (3, 4):
                measured = run["logits"][atlas.row_index(14, head)]
                reference = sweep[f"h{head}"]["logits"][0]
                for observed, expected in zip(measured, reference):
                    self.assertAlmostEqual(observed, expected, delta=1e-4)

    def test_row_normalization_and_average_across_heads(self):
        for run, sample in zip(self.runs, self.samples):
            rows = unpack_rows(run)
            self.assertEqual(len(rows), 448)
            for row in rows:
                self.assertTrue(all(0 <= x <= 1 for x in row))
                self.assertAlmostEqual(math.fsum(row), 1, delta=1e-5)
            for layer, expected in zip(sample["layers"], sample["attn"]):
                start = atlas.row_index(layer, 1)
                mean = [math.fsum(col) / 16 for col in zip(*rows[start:start + 16])]
                self.assertEqual(len(mean), len(expected))
                for a, b in zip(mean, expected):
                    self.assertAlmostEqual(a, b, delta=1e-6)

    def test_selected_rows_reproduce_qkv(self):
        for index, run in enumerate(self.runs):
            rows = unpack_rows(run)
            text = (ROOT / "qkv-data" / f"{index:02}.js").read_text(encoding="ascii")
            qkv = json.JSONDecoder().raw_decode(text, text.index("{"))[0]
            self.assertEqual(qkv["ids"], run["ids"])
            for layer, record in zip(qkv["layers"], qkv["data"]):
                for head in (3, 4):
                    row = rows[atlas.row_index(layer, head)]
                    expected = reference_attention(record["k"], record[f"q{head}"], qkv["width"])
                    self.assertEqual(len(expected), len(row))
                    for a, b in zip(row, expected):
                        self.assertAlmostEqual(a, b, delta=1e-5)


if __name__ == "__main__":
    unittest.main()
