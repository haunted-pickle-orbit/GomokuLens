"""Compute one forward pass per removed head, for all eight original prompts.

Run python -B experiments/atlas.py --output runs/atlas-data.js with the pinned
offline model. The unmodified pass provides each head's last attention row.
"""
import argparse
import json
import time
from pathlib import Path

if __package__:
    from . import compare, infer, qkv, sweep
else:
    import compare
    import infer
    import qkv
    import sweep


LAYERS, HEADS = 28, 16
SWEEP = compare.SAMPLES.with_name("sweep-data.js")


def row_index(layer, head):
    """Flatten one-based layer/head labels in layer-major order."""
    if not 1 <= layer <= LAYERS or not 1 <= head <= HEADS:
        raise ValueError("Layer or head out of range")
    return (layer - 1) * HEADS + head - 1


def references():
    """Read recorded endpoints as JSON without executing their script."""
    samples = compare.bundled(compare.SAMPLES)
    compare.compare(samples)
    text = SWEEP.read_text(encoding="ascii")
    data = json.JSONDecoder().raw_decode(text, text.index("{"))[0]
    if data["layer"] != sweep.LAYER or data["scale"][0] != 0 or len(data["runs"]) != 8:
        raise ValueError("Expected eight aligned L14 sweeps starting at 0%")
    return samples["original"], data["runs"]


def measure(tok, model, device):
    import torch
    if len(model.layers) != LAYERS or model.config.num_attention_heads != HEADS:
        raise ValueError("Expected 28 layers with 16 query heads each")
    originals, sweeps = references()
    runs = []
    started = time.monotonic()
    base_err = sweep_err = mass_err = 0.0
    for normal, reference in zip(originals, sweeps):
        ids = tok.encode(normal["prompt"], add_special_tokens=False)
        answer_ids = normal["answerIds"]
        if (ids != normal["ids"] or ids != reference["ids"] or
                reference["opts"] != normal["opts"] or
                [tok.encode(t, add_special_tokens=False) for t in "ABC"] != [[x] for x in answer_ids]):
            raise ValueError("Mismatched prompt, choices or answer tokens")
        readout = model.get_input_embeddings().weight[answer_ids]
        inputs = dict(input_ids=torch.tensor([ids], device=device), use_cache=False,
                      output_attentions=True, output_hidden_states=True)
        baseline = model(**inputs)
        scores = torch.mv(readout, baseline.last_hidden_state[0, -1]).cpu()
        expected = torch.tensor(normal["logits"])
        torch.testing.assert_close(scores, expected, atol=1e-4, rtol=1e-5)
        base_err = max(base_err, (scores - expected).abs().max().item())
        rows = torch.cat([a[0, :, -1, :] for a in baseline.attentions]).cpu()
        del baseline
        if rows.shape != (LAYERS * HEADS, len(ids)) or not ((rows >= 0) & (rows <= 1)).all():
            raise ValueError("Invalid attention rows")
        mass = rows.sum(-1)
        torch.testing.assert_close(mass, torch.ones_like(mass), atol=1e-5, rtol=0)
        mass_err = max(mass_err, (mass - 1).abs().max().item())
        logits = []
        for layer in range(1, LAYERS + 1):
            for head in range(1, HEADS + 1):
                with sweep.scale_head(model, layer, head, 0):
                    result = model(**inputs)
                logits.append(torch.mv(readout, result.last_hidden_state[0, -1]))
                del result
        logits = torch.stack(logits).cpu()
        for head in sweep.HEADS:
            observed = logits[row_index(sweep.LAYER, head)]
            expected = torch.tensor(reference[f"h{head}"]["logits"][0])
            torch.testing.assert_close(observed, expected, atol=1e-4, rtol=1e-5)
            sweep_err = max(sweep_err, (observed - expected).abs().max().item())
        runs.append(dict(ids=ids, opts=normal["opts"], logits=logits.tolist(),
                         attention=qkv.encode(rows)))
        print("Verified prompt", len(runs), "of 8, elapsed", round(time.monotonic() - started, 1),
              "seconds", flush=True)
    print("Maximum absolute errors (original logits, L14 sweep logits, row sums)",
          base_err, sweep_err, mass_err)
    return runs


def serialize(runs):
    lines = ['const GomokuAtlasData = {', f'  "layers":{LAYERS},"heads":{HEADS},"runs":[']
    lines.append(",\n".join("    " + json.dumps(run, separators=(",", ":"), allow_nan=False)
                             for run in runs))
    lines.extend(["  ]", "};", "if (typeof module !== 'undefined') module.exports = GomokuAtlasData;"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--embedding-model", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".js":
        parser.error("--output must name a new .js file")
    args.causal_model = None
    import torch
    torch.set_float32_matmul_precision("highest")
    device = args.device if args.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu"
    tok, model = infer.load_model(args, device)
    print(device, "float32", flush=True)
    with torch.inference_mode():
        payload = serialize(measure(tok, model, device))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as target:
        target.write(payload)


if __name__ == "__main__":
    main()
