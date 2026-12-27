"""Offline protocol tests. No model weights or third-party packages required."""
import http.client
import json
import threading
import unittest
from types import SimpleNamespace

if __package__:
    from . import live
else:
    import live


class Stub:
    model_type = "embedding"

    def __call__(self, moves, opts, *, qkv=False):
        output = {"moves": moves, "opts": opts}
        if qkv:
            output["qkv"] = {"heads": [3, 4]}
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

    def test_assets(self):
        self.assertEqual({p for p in live.STATIC if "/" in p},
                         {f"qkv-data/{i:02d}.js" for i in range(32)})
        self.assertTrue({"qkv.js", "qkv.css", "qkv-math.js", "qkv-compare.css", "qkv-compare.js"} <= live.STATIC)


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


if __name__ == "__main__":
    unittest.main()
