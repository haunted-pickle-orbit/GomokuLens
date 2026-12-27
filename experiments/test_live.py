"""Offline protocol and recording tests. Tiny-model checks use optional torch."""
import base64
import http.client
import json
import math
import struct
import threading
import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from . import live, qkv, trace_capture, trace_game, trace_scan
else:
    import live
    import qkv
    import trace_capture
    import trace_game
    import trace_scan


class Stub:
    model_type = "embedding"

    def __call__(self, moves, opts, *, qkv=False, trace=None):
        output = {"moves": moves, "opts": opts}
        if qkv:
            output["qkv"] = {"heads": [3, 4]}
        if trace:
            output["trace"] = {"pair": trace}
        return output


class TestCaptureLimits(unittest.TestCase):
    def test_limits(self):
        config = SimpleNamespace(num_attention_heads=16, num_key_value_heads=8)
        self.assertIsNone(live.qkv_limit(config, 512))
        self.assertEqual(live.qkv_limit(config, 513), "token_limit")
        config.num_key_value_heads = 16
        self.assertEqual(live.qkv_limit(config, 71), "unsupported_heads")
        config.num_attention_heads = 3
        self.assertEqual(live.qkv_limit(config, 71), "unsupported_heads")
        config.layer_types = ["sliding_attention"]
        self.assertEqual(live.qkv_limit(config, 71), "unsupported_attention")

    def test_trace_limits(self):
        config = SimpleNamespace(num_hidden_layers=28, num_attention_heads=16,
                                 head_dim=128, num_key_value_heads=8)
        self.assertIsNone(trace_capture.limit(config, 1024))
        self.assertEqual(trace_capture.limit(config, 1025), "token_limit")
        for name, value in (("num_hidden_layers", 32), ("head_dim", 64),
                            ("num_key_value_heads", 3), ("num_attention_heads", 8)):
            with patch.object(config, name, value):
                self.assertEqual(trace_capture.limit(config, 72), "unsupported_heads")
        config.use_sliding_window = True
        self.assertEqual(trace_capture.limit(config, 30), "unsupported_attention")

    def test_assets(self):
        self.assertEqual({p for p in live.STATIC if "/" in p},
                         {f"qkv-data/{i:02d}.js" for i in range(32)})
        self.assertTrue({"qkv.js", "qkv.css", "qkv-math.js", "qkv-compare.css", "qkv-compare.js"} <= live.STATIC)
        self.assertTrue({"game-sample.js", "review.js", "review.css", "review-math.js",
                         "review-record.js", "trace-panel.js", "trace-panel.css",
                         "deep.js", "deep.css"} <= live.STATIC)
        self.assertEqual({name for name in live.STATIC if name.startswith("deep-")},
                         {f"deep-{i}.js" for i in range(2, 15, 2)})


class TestServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = live.LocalServer(0, Stub())
        cls.port = cls.server.server_port
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.position = dict(moves=["H8"], opts=["H7", "I7", "I8"])
        cls.headers = {"Origin": f"http://127.0.0.1:{cls.port}", "Content-Type": "application/json"}

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(3)

    def send(self, method="GET", path="/api/status", body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            res = conn.getresponse()
            self.assertNotIn("Access-Control-Allow-Origin", res.headers)
            return res.status, res.read()
        finally:
            conn.close()

    def post(self, obj, headers=None):
        return self.send("POST", "/api/probe", json.dumps(obj), headers or self.headers)

    def test_position(self):
        status, payload = self.post(self.position)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload), self.position)
        for moves in [
            [], ["H8", "I8"], ["F8", "G8", "F8"], ["A0"], ["P1"], ["A16"], ["A8\n"],
            ["h8"], [8], [None], [{}], ["A1"] * 223,
            "A1 A2 B1 B2 C1 C2 D1 D2 E1".split(),
            "A1 A2 B1 B2 C1 C2 D1 D2 E1 F9 J9".split(),
            "H4 A1 G5 A2 F6 A3 E7 A4 D8".split(),
            "A1 B1 A2 B2 C1 B3 D1 B4 K3 B5 G5".split(),
        ]:
            with self.subTest(moves=moves):
                self.assertEqual(self.post(dict(self.position, moves=moves))[0], 400)
        for opts in [["A1", "A2"], ["A1", "A1", "A3"], ["H8", "A1", "A2"], "ABC"]:
            self.assertEqual(self.post(dict(self.position, opts=opts))[0], 400)

    def test_status_and_static(self):
        status, payload = self.send()
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload), {"ready": True, "modelType": "embedding"})
        self.assertEqual(self.send(path="/?lang=en")[0], 200)
        self.assertEqual(self.send(path="/play.html?moves=F8,E8")[0], 200)
        for url in ["/README.md", "/experiments/live.py", "/.git/config", "/../index.html",
                    "/qkv-data/32.js", "/qkv-data/1.js", "/qkv-data/01.json",
                    "/qkv-data/../samples.js", "/qkv-data/%2e%2e/samples.js"]:
            self.assertEqual(self.send(path=url)[0], 404)
        for name in ("qkv.js", "qkv.css", "qkv-math.js", "qkv-compare.css", "qkv-compare.js",
                     "qkv-data/00.js", "qkv-data/31.js", "sweep.html", "sweep.css",
                     "sweep.js", "sweep-data.js", "sweep-math.js",
                     "atlas.html", "atlas.css", "atlas.js", "atlas-data.js", "atlas-math.js",
                     "position.js", "nav.css", "pairs.js", "pairs.css", "pairs-math.js", "pairs-data.js"):
            file = live.ROOT / name
            if file.is_file():
                self.assertEqual(self.send(path="/" + name), (200, file.read_bytes()))

    def test_optional_capture(self):
        for value in [None, 0, 1, "true", [], {}]:
            self.assertEqual(self.post(dict(self.position, qkv=value))[0], 400)
        self.assertEqual(self.post(dict(self.position, extra=True))[0], 400)
        self.assertEqual(json.loads(self.post(dict(self.position, qkv=False))[1]), self.position)
        status, data = self.post(dict(self.position, qkv=True))
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)["qkv"]["heads"], [3, 4])

    def test_trace(self):
        for value in [None, False, 0, {}, [1], [0, 1, 2], [1, 1], [True, 3], [0, 1.0],
                      [0, "1"], [0, -1], [448, 0], [[], 2], {"0": 1}]:
            with self.subTest(trace=value):
                self.assertEqual(self.post(dict(self.position, trace=value))[0], 400)
        for pair in ([447, 0], [210, 211], [1, 14]):
            status, data = self.post(dict(self.position, trace=pair, qkv=True))
            self.assertEqual(status, 200)
            obj = json.loads(data)
            self.assertEqual(obj["trace"]["pair"], pair)
            self.assertEqual(obj["qkv"]["heads"], [3, 4])

    def test_scan(self):
        def post(obj):
            return self.send("POST", "/api/scan", json.dumps(obj), self.headers)

        req = dict(self.position, part="atlas", start=0)
        bad = [{"part": []}, {"part": "other"}, {"part": "sweep", "start": 42},
               {"part": "pairs", "start": 66}, {"part": "atlas", "start": 448},
               {"start": -1}, {"start": True}, {"start": 1.0}, {"start": "0"},
               {"qkv": True}, {"trace": [1, 2]}, {"count": 100}, {"moves": ["P1"]}]
        with patch.object(trace_scan, "scan", return_value={"logits": [[1, 2, 3]]}) as scan:
            for obj in [self.position, [], *(dict(req, **v) for v in bad)]:
                self.assertEqual(post(obj)[0], 400)
            self.assertEqual(self.post(req)[0], 400)
            with self.server.busy:
                self.assertEqual(post(req)[0], 429)
            scan.assert_not_called()
            for part, start in (("atlas", 447), ("pairs", 65), ("sweep", 41)):
                status, data = post(dict(req, part=part, start=start))
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(data), scan.return_value)
                scan.assert_called_with(self.server.readout, req["moves"], req["opts"], part, start)
            scan.side_effect = trace_scan.ScanUnavailable("unsupported_heads")
            status, data = post(req)
            self.assertEqual((status, json.loads(data)), (422, {"error": "unsupported_heads"}))
            self.assertFalse(self.server.busy.locked())

    def test_limits(self):
        for key, bad in [("Origin", "null"), ("Origin", "https://example.org"),
                         ("Host", "example.org"), ("Sec-Fetch-Site", "cross-site")]:
            self.assertEqual(self.post(self.position, {**self.headers, key: bad})[0], 403)
        self.assertEqual(self.post(self.position, {"Content-Type": "application/json"})[0], 403)
        self.assertEqual(self.post(self.position, {**self.headers, "Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.post("a" * 5000)[0], 413)
        self.assertEqual(self.send("POST", "/api/probe", "{", self.headers)[0], 400)
        with self.server.busy:
            self.assertEqual(self.post(self.position)[0], 429)


class TestRecordedGame(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        text = (live.ROOT / "game-sample.js").read_text(encoding="ascii")
        cls.game = json.JSONDecoder().raw_decode(text, text.index("{"))[0]

    def test_moves_and_probabilities(self):
        moves = self.game["moves"]
        self.assertEqual(moves[::2], list(trace_game.BLACK))
        self.assertEqual(len(self.game["probes"]), len(moves) // 2)
        for i, probe in enumerate(self.game["probes"]):
            prefix = moves[:2 * i + 1]
            self.assertEqual(probe["moves"], prefix)
            live.validate(dict(moves=prefix, opts=probe["opts"]))
            self.assertEqual(probe["prompt"], live.infer.build_prompt(prefix, probe["opts"]))
            self.assertEqual("".join(probe["tokens"]), probe["prompt"])
            scores = probe["logits"]
            self.assertEqual(probe["opts"][scores.index(max(scores))], moves[2 * i + 1])
            trace = probe["trace"]
            self.assertEqual((trace["layers"], trace["heads"], trace["width"]), (28, 16, 128))
            self.assertEqual(trace["pair"], [210, 211])
            self.assertEqual(len(trace["probs"]), 3)
            for row in [probe["probs"], *trace["probs"]]:
                self.assertEqual(len(row), 3)
                self.assertTrue(all(0 <= x <= 1 for x in row))
                self.assertAlmostEqual(math.fsum(row), 1, delta=1e-6)
        self.assertTrue(trace_game.won(moves))

    def test_trace_and_deep_data_match(self):
        for turn, probe in enumerate(self.game["probes"], start=1):
            text = (live.ROOT / f"deep-{2 * turn}.js").read_text(encoding="ascii")
            items = json.JSONDecoder().raw_decode(text, text.index("["))[0]
            self.assertEqual(len(items), 2)
            opts = probe["opts"]
            for item, order in zip(items, (opts, opts[1:] + opts[:1])):
                sample = item["sample"]
                self.assertEqual(sample["moves"], probe["moves"])
                self.assertEqual(sample["opts"], order)
                self.assertEqual(sample["qkv"]["ids"], sample["ids"])
                for part in trace_scan.LENGTHS:
                    self.assertEqual(item[part]["opts"], order)
                    self.assertEqual(item[part]["ids"], sample["ids"])
                for part in ("atlas", "pairs"):
                    rows = item[part]["logits"]
                    self.assertEqual(len(rows), trace_scan.LENGTHS[part])
                    self.assertTrue(all(len(row) == 3 and all(map(math.isfinite, row)) for row in rows))
                for i, name in enumerate(("h3", "h4")):
                    head = item["sweep"][name]
                    self.assertEqual(len(head["output"]), 128)
                    self.assertEqual(len(head["logits"]), 21)
                    self.assertEqual(head["logits"][0], item["atlas"]["logits"][210 + i])
                    self.assertEqual(head["logits"][-1], sample["logits"])
            trace = probe["trace"]
            self.assertTrue(items[0]["atlas"]["attention"] == trace["attention"])
            self.assertEqual(items[0]["sample"]["logits"], probe["logits"])
            qkv_row = items[0]["sample"]["qkv"]["data"][1]
            self.assertEqual(len(trace["rows"]), 2)
            for i, row in enumerate(trace["rows"]):
                full = base64.b64decode(qkv_row[f"q{i + 3}"], validate=True)
                self.assertTrue(base64.b64decode(row["q"], validate=True) == full[-128 * 4:])
                for name in ("k", "v"):
                    self.assertTrue(row[name] == qkv_row[name])
            pair = trace_scan.pairs.PAIRS.index((210, 211))
            scores = items[0]["atlas"]["logits"][210:212] + [items[0]["pairs"]["logits"][pair]]
            for logits, expected in zip(scores, trace["probs"]):
                mass = [math.exp(x - max(logits)) for x in logits]
                for value, target in zip(mass, expected):
                    self.assertAlmostEqual(value / sum(mass), target, delta=1e-6)


@unittest.skipUnless(find_spec("torch"), "requires torch")
class TestScan(unittest.TestCase):
    def test_page_bound_and_hook_order(self):
        import torch
        model = SimpleNamespace()
        model.config = SimpleNamespace(num_attention_heads=16, num_key_value_heads=8,
                                       num_hidden_layers=28, head_dim=128)
        model.layers = [SimpleNamespace(self_attn=SimpleNamespace(
            o_proj=torch.nn.Identity(), head_dim=128)) for _ in range(28)]
        calls = []

        def forward(**kwargs):
            calls.append(kwargs)
            x = torch.ones(1, 1, 16 * 128)
            rows = torch.cat([block.self_attn.o_proj(x)[0, 0, ::128] for block in model.layers])
            return torch.stack((rows[210], rows[211], rows.sum()))

        readout = SimpleNamespace(model_type="causal", device="cpu", logits=lambda x: x,
                                  prepare=lambda *_: ("", [1, 2]))
        forward.model = model
        readout.model = forward

        def scan(part, start):
            calls.clear()
            page = trace_scan.scan(readout, ["H8"], ["H7", "G8", "I8"], part, start)
            self.assertEqual((page["ids"], page["part"], page["start"]), ([1, 2], part, start))
            self.assertEqual(len(calls), min(32, trace_scan.LENGTHS[part] - start))
            self.assertEqual(len(calls), len(page["logits"]))
            self.assertTrue(all(c["logits_to_keep"] == 1 for c in calls))
            self.assertEqual("output" in page, part == "sweep")
            return page

        atlas = scan("atlas", 210)["logits"]
        self.assertEqual(atlas[:3], [[0, 1, 447], [1, 0, 447], [1, 1, 447]])
        self.assertEqual(scan("atlas", 447)["logits"], [[1, 1, 447]])
        joint = trace_scan.pairs.PAIRS.index((210, 211))
        self.assertEqual(scan("pairs", joint)["logits"][0], [0, 0, 446])
        self.assertEqual(scan("pairs", 64)["logits"], [[1, 0, 446], [1, 1, 446]])
        sweep = scan("sweep", 0)
        self.assertEqual(sweep["output"], [[1] * 128] * 32)
        self.assertEqual(sweep["logits"][0], [0, 1, 447])
        self.assertEqual(sweep["logits"][20], [1, 1, 448])
        self.assertEqual(sweep["logits"][21], [1, 0, 447])
        final = scan("sweep", 32)
        self.assertEqual(final["output"], [[1] * 128] * 10)
        self.assertAlmostEqual(final["logits"][0][1], .55)
        self.assertEqual(final["logits"][-1], [1, 1, 448])


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "requires inference packages")
class TestTraceModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Qwen3Config, Qwen3Model
        cls.torch = torch
        config = Qwen3Config(vocab_size=32, hidden_size=32, intermediate_size=48,
                             num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                             head_dim=8, max_position_embeddings=64, attn_implementation="eager")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(15)
            cls.model = Qwen3Model(config).eval()
        cls.ids = torch.tensor([[1, 7, 4, 8, 3]])

    def test_arbitrary_groups_and_reversed_pairs(self):
        torch = self.torch
        with torch.inference_mode():
            with qkv.capture(self.model, [1, 2, 3]) as record:
                out = self.model(input_ids=self.ids, use_cache=False, output_attentions=True,
                                 output_hidden_states=True)
            reference = record.export(self.ids[0].tolist())
            for pair in ([0, 11], [11, 0], [10, 11], [1, 3], [2, 6]):
                data = trace_capture.baseline(self.model, out, pair)
                self.assertEqual(data["pair"], pair)
                self.assertEqual(len(base64.b64decode(data["attention"])), 3 * 4 * 5 * 4)
                for key, row in zip(pair, data["rows"]):
                    layer, head = divmod(key, 4)
                    if head >= 2:
                        expected = reference["data"][layer]
                        self.assertEqual(row["k"], expected["k"])
                        self.assertEqual(row["v"], expected["v"])
                        self.assertEqual(base64.b64decode(row["q"]),
                                         base64.b64decode(expected[f"q{head + 1}"])[-32:])
                    q = struct.unpack("<8f", base64.b64decode(row["q"]))
                    keys = struct.iter_unpack("<8f", base64.b64decode(row["k"]))
                    scores = [sum(a*b for a, b in zip(q, k)) / math.sqrt(8) for k in keys]
                    attention = torch.tensor(scores).softmax(0)
                    torch.testing.assert_close(attention, out.attentions[layer][0, head, -1])

    def test_full_interventions(self):
        def logits():
            return self.model(input_ids=self.ids, use_cache=False).last_hidden_state[0, -1, :3]

        with self.torch.inference_mode():
            normal = logits()
            p = trace_capture.interventions(self.model, [1, 10], logits)
            r = trace_capture.interventions(self.model, [10, 1], logits)
            self.assertEqual([p[1], p[0], p[2]], r)
            self.assertFalse(any(row == normal.softmax(-1).tolist() for row in p))
            self.torch.testing.assert_close(logits(), normal)


if __name__ == "__main__":
    unittest.main()
