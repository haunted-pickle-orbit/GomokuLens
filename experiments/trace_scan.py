"""Bounded live scans and reproducible deep game samples.

Run python -B experiments/trace_scan.py --output-dir runs/deep
"""
import argparse
import base64
import json
from pathlib import Path
import time

if __package__:
    from . import pairs, sweep, trace_capture
else:
    import pairs
    import sweep
    import trace_capture


LENGTHS = {"atlas": 448, "pairs": len(pairs.PAIRS), "sweep": 2 * len(sweep.SCALE)}
CHUNK = 32


class ScanUnavailable(ValueError):
    """The requested head layout cannot be used with this local checkpoint."""


def check(part, start):
    if (not isinstance(part, str) or part not in LENGTHS or type(start) is not int
            or not 0 <= start < LENGTHS[part]):
        raise ValueError("Expected a scan part and an in-range integer start")


def scan(readout, moves, opts, part, start):
    """Return at most 32 independent interventions, with no persistent scan state."""
    import torch
    check(part, start)
    _, ids = readout.prepare(moves, opts)
    causal = readout.model_type == "causal"
    backbone = readout.model.model if causal else readout.model
    reason = trace_capture.limit(backbone.config, len(ids))
    if reason:
        raise ScanUnavailable(reason)
    with torch.inference_mode():
        kwargs = dict(input_ids=torch.tensor([ids], device=readout.device),
                      use_cache=False, output_attentions=False, output_hidden_states=False)
        if causal:
            kwargs["logits_to_keep"] = 1
        logits, outputs = [], []
        for i in range(start, min(start + CHUNK, LENGTHS[part])):
            if part == "sweep":
                head, step = divmod(i, len(sweep.SCALE))
                context = sweep.scale_head(backbone, sweep.LAYER, sweep.HEADS[head], sweep.SCALE[step])
            else:
                keys = (i,) if part == "atlas" else pairs.PAIRS[i]
                context = pairs.ablate(backbone, *keys)
            with context as capture:
                logits.append(readout.logits(readout.model(**kwargs)))
            if part == "sweep":
                outputs.append(capture[0])
        result = dict(ids=ids, opts=opts, part=part, start=start, logits=torch.stack(logits).tolist())
        if outputs:
            result["output"] = torch.stack(outputs).tolist()
        return result


def deep(readout, moves, opts):
    import torch
    sample = readout(moves, opts, qkv=True, trace=[210, 211])
    trace = sample.pop("trace")
    if "qkv" not in sample:
        raise ValueError("Full QKV capture required")
    common = dict(ids=sample["ids"], opts=opts)
    result = dict(sample=sample)
    for part, length in LENGTHS.items():
        logits, outputs = [], []
        for start in range(0, length, CHUNK):
            page = scan(readout, moves, opts, part, start)
            if page["ids"] != sample["ids"]:
                raise ValueError("Token IDs changed during scan")
            logits.extend(page["logits"])
            outputs.extend(page.get("output", []))
        if part != "sweep":
            result[part] = dict(common, logits=logits)
            continue
        result["sweep"] = dict(common)
        for i, head in enumerate(sweep.HEADS):
            indices = slice(i * len(sweep.SCALE), (i + 1) * len(sweep.SCALE))
            scores = torch.tensor(logits[indices])
            vectors = torch.tensor(outputs[indices])
            torch.testing.assert_close(vectors, vectors[0].expand_as(vectors), atol=0, rtol=0)
            torch.testing.assert_close(scores[-1], torch.tensor(sample["logits"]), atol=1e-4, rtol=1e-5)
            torch.testing.assert_close(scores[0], torch.tensor(result["atlas"]["logits"][210 + i]))
            result["sweep"][f"h{head}"] = dict(
                output=vectors[0].tolist(), logits=scores.tolist(), probs=scores.softmax(-1).tolist())
    result["atlas"]["attention"] = trace["attention"]
    joint = result["pairs"]["logits"][pairs.PAIRS.index((210, 211))]
    scores = result["atlas"]["logits"][210:212] + [joint]
    torch.testing.assert_close(torch.tensor(scores).softmax(-1), torch.tensor(trace["probs"]),
                               rtol=1e-5, atol=1e-5)
    return result


def check_game(record, probe):
    """Allow small float32 differences across CPU and GPU implementations."""
    import numpy as np

    def attention(value):
        return np.frombuffer(base64.b64decode(value, validate=True), dtype="<f4")

    if record["sample"]["ids"] != probe["ids"]:
        raise ValueError("Original game token mismatch")
    np.testing.assert_allclose(record["sample"]["logits"], probe["logits"], atol=1e-4, rtol=1e-5)
    np.testing.assert_allclose(attention(record["atlas"]["attention"]),
                               attention(probe["trace"]["attention"]), atol=1e-5, rtol=1e-5)


def serialize(records):
    lines = ["const GomokuDeepSamples = ["]
    lines.append(",\n".join("  " + json.dumps(item, separators=(",", ":"), allow_nan=False)
                             for item in records))
    lines.extend(["];", "if (typeof module !== 'undefined') module.exports = GomokuDeepSamples;"])
    return "\n".join(lines) + "\n"


def main():
    if __package__:
        from . import live
    else:
        import live
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--embedding-model", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--turn", type=int, choices=range(2, 15, 2), action="append")
    args = parser.parse_args()
    args.causal_model = None
    text = (live.ROOT / "game-sample.js").read_text(encoding="ascii")
    game = json.JSONDecoder().raw_decode(text, text.index("{"))[0]
    turns = args.turn or range(2, 15, 2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {turn: args.output_dir / f"deep-{turn}.js" for turn in turns}
    if any(path.exists() for path in paths.values()):
        parser.error("Specify new output paths")
    readout = live.Readout(args)
    started = time.monotonic()
    for turn, path in paths.items():
        probe = game["probes"][turn // 2 - 1]
        moves, opts = probe["moves"], probe["opts"]
        records = []
        for candidates in (opts, opts[1:] + opts[:1]):
            live.validate(dict(moves=moves, opts=candidates))
            record = deep(readout, moves, candidates)
            if not records:
                check_game(record, probe)
            records.append(record)
            print(turn, candidates, "elapsed", round(time.monotonic() - started, 1), flush=True)
        payload = serialize(records)
        with path.open("x", encoding="ascii", newline="\n") as target:
            target.write(payload)


if __name__ == "__main__":
    main()
