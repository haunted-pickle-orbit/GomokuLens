"""Optional loopback-only GomokuLens server. No remote model or credentials."""
import argparse
import json
import os
import re
import threading
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if __package__:
    from . import infer, trace_capture, trace_scan
    from .qkv import capture, group_index
else:
    import infer
    import trace_capture
    import trace_scan
    from qkv import capture, group_index

ROOT = Path(__file__).resolve().parent.parent
STATIC = frozenset((
    "index.html", "lens.css", "lens.js", "play.html", "play.css",
    "play.js", "search.js", "samples.js", "lab.js", "qkv.js", "qkv.css", "qkv-math.js",
    "qkv-compare.css", "qkv-compare.js",
    "sweep.html", "sweep.js", "sweep.css", "sweep-data.js", "sweep-math.js",
    "atlas.html", "atlas.css", "atlas.js", "atlas-data.js", "atlas-math.js", "position.js", "nav.css",
    "pairs.js", "pairs.css", "pairs-math.js", "pairs-data.js",
    "review.js", "review.css", "review-math.js", "review-record.js", "game-sample.js",
    "trace-panel.js", "trace-panel.css", "deep.js", "deep.css",
    *(f"deep-{turn}.js" for turn in range(2, 15, 2)),
    *(f"qkv-data/{i:02d}.js" for i in range(32)),
))
MIME = {".html": "text/html", ".css": "text/css", ".js": "text/javascript"}
POINT = re.compile(r"[A-O](?:[1-9]|1[0-5])")
MAX_BYTES = 4096
MAX_QKV_TOKENS = 512


def validate(body):
    """Check every move in order, including wins before the end of the history."""
    if not isinstance(body, dict) or set(body) - {"qkv", "trace"} != {"moves", "opts"}:
        raise ValueError("Expected moves, opts and optional qkv or trace")
    if "trace" in body:
        trace_capture.check_pair(body["trace"])
    if not isinstance(body.get("qkv", False), bool):
        raise ValueError("qkv must be a boolean")
    moves, opts = body["moves"], body["opts"]
    if not isinstance(moves, list) or len(moves) > 221 or len(moves) % 2 != 1:
        raise ValueError("Expected 1 to 221 moves with White to play")
    if not isinstance(opts, list) or len(opts) != 3:
        raise ValueError("Expected three choices")
    points = moves + opts
    if any(not isinstance(p, str) or not POINT.fullmatch(p) for p in points):
        raise ValueError("Coordinates must be A1 through O15")
    if len(set(points)) != len(points):
        raise ValueError("Duplicate or occupied point")

    stones = {}
    for i, move in enumerate(moves):
        x, y = ord(move[0]) - 65, int(move[1:]) - 1
        color = i % 2
        stones[x, y] = color
        for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
            length = 1
            for sign in (1, -1):
                a, b = x + dx * sign, y + dy * sign
                while stones.get((a, b)) == color:
                    length += 1
                    a, b = a + dx * sign, b + dy * sign
            if length >= 5:
                raise ValueError("The game has already ended")
    return moves, opts


def validate_scan(body):
    if not isinstance(body, dict) or set(body) != {"moves", "opts", "part", "start"}:
        raise ValueError("Expected moves, opts, part and start")
    trace_scan.check(body["part"], body["start"])
    return validate(dict(moves=body["moves"], opts=body["opts"]))


def qkv_limit(config, length):
    """Heads 3 and 4 (one-based) must use the same key/value head."""
    if length > MAX_QKV_TOKENS:
        return "token_limit"
    if (getattr(config, "use_sliding_window", False)
            or "sliding_attention" in (getattr(config, "layer_types", None) or ())):
        return "unsupported_attention"
    try:
        group_index(config)
    except ValueError:
        return "unsupported_heads"
    return None


class Readout:
    """Load once, then evaluate each position with optional independent interventions."""
    def __init__(self, args):
        import torch
        torch.set_float32_matmul_precision("highest")
        self.device = args.device
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok, self.model = infer.load_model(args, self.device)
        self.model_type = "causal" if args.causal_model else "embedding"
        n = self.model.config.num_hidden_layers
        self.layers = [1, (n + 1) // 2, n]
        answers = [self.encode(k) for k in "ABC"]
        if any(len(ids) != 1 for ids in answers):
            raise ValueError("Expected three single-token answer letters")
        self.answer_ids = [ids[0] for ids in answers]

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def logits(self, out):
        import torch
        if self.model_type == "causal":
            return out.logits[0, -1, self.answer_ids]
        weights = self.model.get_input_embeddings().weight[self.answer_ids]
        return torch.mv(weights, out.last_hidden_state[0, -1])

    def prepare(self, moves, opts):
        prompt = infer.build_prompt(moves, opts)
        ids = self.encode(prompt)
        if len(ids) > min(trace_capture.TOKEN_LIMIT, self.model.config.max_position_embeddings):
            raise ValueError("Position exceeds the context limit")
        if any(self.encode(prompt + k) != ids + [v] for k, v in zip("ABC", self.answer_ids)):
            raise ValueError("Answer letter merges with the prompt")
        return prompt, ids

    def __call__(self, moves, opts, *, qkv=False, trace=None):
        import torch
        if trace is not None:
            trace_capture.check_pair(trace)
        prompt, ids = self.prepare(moves, opts)
        skip = qkv_limit(self.model.config, len(ids)) if qkv else None
        with torch.inference_mode():
            kwargs = dict(input_ids=torch.tensor([ids], device=self.device),
                          output_attentions=True, output_hidden_states=True, use_cache=False)
            context = nullcontext()
            backbone = self.model.model if self.model_type == "causal" else self.model
            if qkv and not skip:
                context = capture(backbone, self.layers)
            if self.model_type == "causal":
                kwargs["logits_to_keep"] = 1
            with context as record:
                out = self.model(**kwargs)
            logits = self.logits(out)
            vectors = torch.stack([out.hidden_states[i][0, -1, :24] for i in [0, *self.layers]])
            att = torch.stack([out.attentions[i-1][0, :, -1, :].mean(0) for i in self.layers])
            if not torch.allclose(att.sum(-1), torch.ones(3, device=self.device), atol=1e-5):
                raise RuntimeError("Invalid attention normalization")
            result = dict(
                moves=moves, opts=opts, prompt=prompt, tokens=infer.token_strings(self.tok, ids, prompt),
                ids=ids, attn=att.tolist(), logits=logits.tolist(), probs=logits.softmax(0).tolist(),
                answerIds=self.answer_ids, vectors=vectors.tolist(), modelType=self.model_type,
                layers=self.layers, heads=self.model.config.num_attention_heads,
                dim=self.model.config.hidden_size,
            )
            if skip:
                result["qkvSkipped"] = skip
            elif qkv:
                result["qkv"] = record.export(ids)
            if trace is not None:
                reason = trace_capture.limit(backbone.config, len(ids))
                if reason:
                    result["traceSkipped"] = reason
                else:
                    try:
                        data = trace_capture.baseline(backbone, out, trace)
                        # Release full [layers, heads, n, n] attention before rerunning.
                        del out, record
                        kwargs.update(output_attentions=False, output_hidden_states=False)
                        data["probs"] = trace_capture.interventions(
                            backbone, trace, lambda: self.logits(self.model(**kwargs)))
                        result["trace"] = data
                    except (AssertionError, AttributeError, IndexError, RuntimeError,
                            TypeError, ValueError) as exc:
                        print("Trace unavailable:", type(exc).__name__, flush=True)
                        result["traceSkipped"] = "capture_failed"
            return result


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def log_message(self, *args):
        # Request URLs may contain a local game history.
        pass

    def reply(self, status, body, mime="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(
            body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; "
                         "base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(data)

    def allowed(self):
        host = f"127.0.0.1:{self.server.server_port}"
        origins = self.headers.get_all("Origin", [])
        sites = self.headers.get_all("Sec-Fetch-Site", [])
        if (self.headers.get_all("Host", []) != [host]
                or (origins and origins != ["http://" + host])
                or (self.command == "POST" and not origins)
                or (sites and sites not in (["same-origin"], ["none"]))):
            self.reply(403, {"error": "Local browser origin required"})
            return False
        return True

    def do_GET(self):
        if not self.allowed():
            return
        path = self.path.partition("?")[0]
        if path == "/api/status":
            return self.reply(200, {"ready": True, "modelType": self.server.readout.model_type})
        name = "index.html" if path == "/" else path.removeprefix("/")
        if not path.startswith("/") or name not in STATIC:
            return self.reply(404, {"error": "Not found"})
        file = ROOT / name
        if file.is_symlink() or not file.is_file() or file.resolve() != file:
            return self.reply(404, {"error": "Not found"})
        self.reply(200, file.read_bytes(), MIME[file.suffix])

    def do_POST(self):
        if not self.allowed():
            return
        if self.path not in ("/api/probe", "/api/scan"):
            return self.reply(404, {"error": "Not found"})
        if (len(self.headers.get_all("Content-Type", [])) != 1
                or self.headers.get_content_type() != "application/json"):
            return self.reply(415, {"error": "Expected application/json"})
        lengths = self.headers.get_all("Content-Length", [])
        if ("Transfer-Encoding" in self.headers or len(lengths) != 1
                or not re.fullmatch(r"[0-9]{1,8}", lengths[0])):
            return self.reply(400, {"error": "Expected a fixed content length"})
        if not 0 < int(lengths[0]) <= MAX_BYTES:
            return self.reply(413, {"error": "Invalid request size"})
        try:
            body = json.loads(self.rfile.read(int(lengths[0])).decode("utf-8"))
        except (ValueError, RecursionError):
            return self.reply(400, {"error": "Invalid UTF-8 JSON"})
        try:
            scan = self.path == "/api/scan"
            moves, opts = validate_scan(body) if scan else validate(body)
        except ValueError as exc:
            return self.reply(400, {"error": str(exc)})
        if not self.server.busy.acquire(blocking=False):
            return self.reply(429, {"error": "Model busy"})
        try:
            if scan:
                result = trace_scan.scan(self.server.readout, moves, opts, body["part"], body["start"])
            else:
                args = {key: body[key] for key in ("qkv", "trace") if key in body}
                result = self.server.readout(moves, opts, **args)
            payload = json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except trace_scan.ScanUnavailable as exc:
            return self.reply(422, {"error": str(exc)})
        except Exception as exc:
            print("Inference failed:", type(exc).__name__, flush=True)
            return self.reply(500, {"error": "Local inference failed"})
        finally:
            self.server.busy.release()
        self.reply(200, payload)


class LocalServer(ThreadingHTTPServer):
    def __init__(self, port, readout):
        self.readout = readout
        self.busy = threading.Lock()
        super().__init__(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--embedding-model", type=Path, metavar="DIR")
    group.add_argument("--causal-model", type=Path, metavar="DIR")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open-browser", action="store_true",
                        help="Open the local game after the model is ready")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be 1 to 65535")
    folder = args.causal_model or args.embedding_model
    if folder and not folder.is_dir():
        parser.error("Expected a local model directory")
    with LocalServer(args.port, Readout(args)) as server:
        print(f"Ready at http://127.0.0.1:{server.server_port}/ "
              f"({server.readout.model_type}, PID {os.getpid()})", flush=True)
        try:
            if args.open_browser:
                import webbrowser
                webbrowser.open(f"http://127.0.0.1:{server.server_port}/play.html?qwen=1&tab=qkv")
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
