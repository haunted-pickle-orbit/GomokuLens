"""QKV capture tests. The model tests use random tiny weights, never the HF cache."""
import base64
import struct
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

if __package__:
    from . import infer, qkv
else:
    import infer
    import qkv


class LayoutTests(unittest.TestCase):
    def test_group_index(self):
        def index(heads, kv):
            return qkv.group_index(SimpleNamespace(num_attention_heads=heads, num_key_value_heads=kv))
        self.assertEqual(index(16, 8), 1)
        self.assertEqual(index(16, 4), 0)
        for layout in [(3, 1), (4, 0), (5, 2), (6, 2), (8, 8)]:
            with self.subTest(layout=layout), self.assertRaises(ValueError):
                index(*layout)

    def test_bad_layer_numbers(self):
        backbone = SimpleNamespace(layers=[None] * 3)
        for layers in [[], [0], [1, 1], [4]]:
            with self.subTest(layers=layers), self.assertRaises(ValueError):
                with qkv.capture(backbone, layers):
                    self.fail("Invalid layers were accepted")


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "requires the inference packages")
class CaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Qwen3Config, Qwen3Model
        cls.torch = torch
        config = Qwen3Config(vocab_size=32, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                             head_dim=8, max_position_embeddings=64, attn_implementation="eager")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(22)
            cls.model = Qwen3Model(config).eval()
        cls.ids = [1, 3, 2, 7, 9]

    def forward(self):
        return self.model(input_ids=self.torch.tensor([self.ids]), output_attentions=True,
                          use_cache=False)

    def test_wire_format_and_causal_attention(self):
        torch = self.torch
        with torch.inference_mode():
            with qkv.capture(self.model, [3, 1]) as record:
                actual = self.forward()
            torch.testing.assert_close(self.forward().last_hidden_state, actual.last_hidden_state)
        with self.assertRaises(ValueError):
            record.export(self.ids[:-1])
        wire = record.export(self.ids)
        self.assertEqual(wire["layers"], [3, 1])
        self.assertEqual(wire["heads"], [3, 4])
        self.assertEqual((wire["kvHead"], wire["width"], wire["ids"]), (2, 8, self.ids))
        for layer, block in zip(wire["layers"], wire["data"]):
            self.assertEqual(set(block), {"q3", "q4", "k", "v"})
            matrices = {name: torch.tensor(struct.unpack("<40f", base64.b64decode(text))).view(5, 8)
                        for name, text in block.items()}
            for head in wire["heads"]:
                scores = (matrices[f"q{head}"] @ matrices["k"].T) / 8 ** 0.5
                weights = scores.masked_fill(torch.ones(5, 5).bool().triu(1), -torch.inf).softmax(-1)
                torch.testing.assert_close(weights, actual.attentions[layer-1][0, head-1])
                expected = record.slots[wire["layers"].index(layer)].context[0]
                torch.testing.assert_close(weights @ matrices["v"], expected[:, (head-3)*8:(head-2)*8])

    def test_capture_precedes_ablation(self):
        with self.torch.inference_mode():
            with qkv.capture(self.model, [2, 3]) as normal:
                self.forward()
            with infer.ablate(self.model, (2, 3)):
                with qkv.capture(self.model, [2, 3]) as masked:
                    self.forward()
                for _ in range(2 * len(infer.CASES) - 1):
                    self.forward()
        before, after = (record.export(self.ids)["data"] for record in (normal, masked))
        self.assertEqual(before[0], after[0])
        self.assertNotEqual(before[1], after[1])

    def test_cleanup_on_error(self):
        with self.torch.inference_mode():
            with self.assertRaisesRegex(ValueError, "new capture"):
                with qkv.capture(self.model, [1]):
                    self.forward()
                    self.forward()
            self.forward()


if __name__ == "__main__":
    unittest.main()
