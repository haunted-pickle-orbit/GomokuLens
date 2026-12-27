"""Standard-library tests for the offline comparison CLI."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import compare
else:
    import compare


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.data = compare.bundled(compare.SAMPLES)

    def test_bundled_results(self):
        rows = compare.compare(self.data)
        self.assertEqual(len(rows), 32)
        self.assertEqual([r["mapped"] for r in rows[:2]], ["J8", "F7"])
        expected = [(4, 0, [1, 1, 1]), (2, 5, [0, 0, 0]), (3, 4, [0, 1, 1]), (4, 2, [1, 1, 1])]
        for i, (swaps, changes, hits) in enumerate(expected):
            group = rows[8 * i:8 * (i + 1)]
            self.assertEqual(sum(r["changed_by_reorder"] for r in group[1::2]), swaps)
            self.assertEqual(sum(r["changed_vs_original"] for r in group), changes)
            self.assertEqual([sum(r["correct"] for r in group[j:j + 2]) for j in (0, 2, 4)], hits)
            self.assertTrue(all(r["correct"] is None for r in group[6:]))

    def test_rotation_and_order_are_coordinate_invariant(self):
        # Force the same point in both option orders, including the unscored opening.
        for rotation in (90, 180, 270):
            groups = {}
            for name, angle in (("original", 0), ("rotated", rotation)):
                groups[name] = [dict(moves=m, opts=o, probs=[0, 1, 0] if i % 2 else [1, 0, 0])
                                for i, (m, o) in enumerate(compare.examples(angle))]
            rows = compare.compare(groups)
            self.assertTrue(all(not r["changed_vs_original"] and not r["changed_by_reorder"] for r in rows))
            self.assertEqual(rows[8]["mapped"], "I7")

    def test_reject_bad_pairs_and_bad_probabilities(self):
        self.data["original"][1]["probs"] = [1, 1, 0]
        with self.assertRaisesRegex(ValueError, "probabilities"):
            compare.compare(self.data)
        self.data["original"][1]["opts"].reverse()
        with self.assertRaisesRegex(ValueError, "option order"):
            compare.compare(self.data)

    def test_json_and_csv(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            cmd = [sys.executable, "-B", "-S", compare.__file__, "--csv", path / "out.csv"]
            for name, records in self.data.items():
                fn = path / (name + ".json")
                fn.write_text(json.dumps(records), encoding="utf-8")
                cmd.extend(["--" + name, fn])
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertIn("3/6 (50%)", result.stdout)
            with (path / "out.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 32)
            self.assertEqual(rows[6]["correct"], "")
            self.assertEqual(rows[8]["observed"], "I9")
            self.assertEqual(rows[8]["mapped"], "I7")
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
