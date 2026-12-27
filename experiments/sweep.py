"""Measure 21 output scales for each of two Qwen3 heads on eight original prompts.

Run python experiments/sweep.py --output runs/sweep-data.js with the same
local checkpoint used for samples.js. Each point is a separate forward pass.
"""
import argparse
import json
from contextlib import contextmanager
from pathlib import Path

if __package__:
    from . import compare, infer
else:
    import compare
    import infer


LAYER = 14
HEADS = (3, 4)
SCALE = list(range(0, 101, 5))


@contextmanager
def scale_head(model, layer, head, percent):
    """Scale one head at all positions before o_proj and save its raw last row."""
    heads = model.config.num_attention_heads
    if not 1 <= layer <= len(model.layers) or not 1 <= head <= heads:
        raise ValueError("Layer or head out of range")
    if not 0 <= percent <= 100:
        raise ValueError("Expected a percentage in [0, 100]")
    attn = model.layers[layer - 1].self_attn
    width = attn.head_dim
    span = slice((head - 1) * width, head * width)
    captured = []

    def pre_hook(_, inputs):
        x, = inputs
        if x.ndim != 3 or x.shape[0] != 1 or x.shape[-1] != heads * width:
            raise ValueError("Expected a single prompt with concatenated head vectors")
        captured.append(x[0, -1, span].detach().clone())
        modified = x.clone()
        modified[..., span].mul_(percent / 100)
        return (modified,)

    handle = attn.o_proj.register_forward_pre_hook(pre_hook)
    try:
        yield captured
        if len(captured) != 1:
            raise RuntimeError("Expected one projection per forward pass")
    finally:
        handle.remove()


def trace(model, inputs, readout, head):
    import torch
    outputs, scores = [], []
    for percent in SCALE:
        with scale_head(model, LAYER, head, percent) as captured:
            result = model(input_ids=inputs, use_cache=False, output_attentions=True,
                           output_hidden_states=True)
        outputs.append(captured[0])
        scores.append(torch.mv(readout, result.last_hidden_state[0, -1]))
    vectors = torch.stack(outputs)
    # A change *after* aggregation must not affect this layer's raw head output.
    torch.testing.assert_close(vectors, vectors[-1].expand_as(vectors), rtol=0, atol=0)
    logits = torch.stack(scores)
    return dict(output=vectors[-1].tolist(), logits=logits.tolist(),
                probs=logits.softmax(-1).tolist())


def check_endpoints(run, normal, ablated):
    """Check H3 zero against the original ablation, and both 100% points."""
    import torch
    errors = []
    for name in ("logits", "probs"):
        largest = 0.0
        for head, index, reference in (("h3", 0, ablated), ("h3", -1, normal), ("h4", -1, normal)):
            observed = torch.tensor(run[head][name][index])
            expected = torch.tensor(reference[name])
            torch.testing.assert_close(observed, expected, atol=1e-4 if name == "logits" else 1e-5,
                                       rtol=1e-5)
            largest = max(largest, (observed - expected).abs().max().item())
        errors.append(largest)
    return errors


def measure(tok, model, device):
    import torch
    samples = compare.bundled(compare.SAMPLES)
    compare.compare(samples)
    runs, errors = [], []
    for normal, ablated in zip(samples["original"], samples["ablated"]):
        ids = tok.encode(normal["prompt"], add_special_tokens=False)
        answers = [tok.encode(letter, add_special_tokens=False) for letter in "ABC"]
        if (ids != normal["ids"] or ids != ablated["ids"]
                or answers != [[x] for x in normal["answerIds"]]):
            raise ValueError("Prompt or answer token mismatch")
        inputs = torch.tensor([ids], device=device)
        readout = model.get_input_embeddings().weight[normal["answerIds"]]
        run = dict(ids=ids, opts=normal["opts"])
        for head in HEADS:
            run[f"h{head}"] = trace(model, inputs, readout, head)
        errors.append(check_endpoints(run, normal, ablated))
        runs.append(run)
        print("Verified prompt", len(runs), "of 8", flush=True)
    print("Maximum absolute errors (logits, probabilities)", *map(max, zip(*errors)))
    return runs


def serialize(runs):
    def dump(value):
        return json.dumps(value, separators=(",", ":"), allow_nan=False)
    lines = ['const GomokuSweepData = {', f'  "layer":{LAYER},',
             f'  "scale":{dump(SCALE)},', '  "runs":[']
    lines.append(",\n".join("    " + dump(run) for run in runs))
    lines.extend(["  ]", "};", "if (typeof module !== 'undefined') module.exports = GomokuSweepData;"])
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
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model = infer.load_model(args, device)
    print(device, "float32", flush=True)
    with torch.inference_mode():
        payload = serialize(measure(tok, model, device))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as target:
        target.write(payload)


if __name__ == "__main__":
    main()
