"""Run all 66 simultaneous ablations of a fixed set of 12 query heads."""
import argparse
from contextlib import ExitStack, contextmanager
from itertools import combinations
import json
from pathlib import Path
import time

if __package__:
    from . import atlas, compare, infer, sweep
else:
    import atlas
    import compare
    import infer
    import sweep


HEADS = (1, 21, 36, 51, 82, 106, 151, 184, 210, 211, 319, 434)
PAIRS = tuple(combinations(HEADS, 2))


@contextmanager
def ablate(model, *keys):
    """Compose zeroing hooks, checking the final input for same-layer pairs."""
    if len(keys) not in (1, 2) or len(set(keys)) != len(keys):
        raise ValueError("Expected one or two distinct query heads")
    heads = model.config.num_attention_heads
    locations = [divmod(key, heads) for key in keys]
    with ExitStack() as stack:
        for layer, head in locations:
            stack.enter_context(sweep.scale_head(model, layer + 1, head + 1, 0))
        if len(keys) == 2 and locations[0][0] == locations[1][0]:
            attn = model.layers[locations[0][0]].self_attn

            def verify(_, inputs):
                blocks = inputs[0].unflatten(-1, (heads, attn.head_dim))
                for _, head in locations:
                    if blocks[..., head, :].count_nonzero().item():
                        raise RuntimeError("A same-layer head was not fully zeroed")

            stack.callback(attn.o_proj.register_forward_pre_hook(verify).remove)
        yield


def references():
    samples, _ = atlas.references()
    text = compare.SAMPLES.with_name("atlas-data.js").read_text(encoding="ascii")
    data = json.JSONDecoder().raw_decode(text, text.index("{"))[0]
    if (data["layers"], data["heads"], len(data["runs"])) != (28, 16, 8):
        raise ValueError("Unexpected atlas layout")
    return samples, data["runs"]


def measure(tok, model, device):
    import torch
    if len(model.layers) != atlas.LAYERS or model.config.num_attention_heads != atlas.HEADS:
        raise ValueError("Expected 28 layers with 16 query heads each")
    samples, refs = references()
    runs = []
    started = time.monotonic()
    base_err = single_err = 0.0
    for sample, ref in zip(samples, refs):
        ids = tok.encode(sample["prompt"], add_special_tokens=False)
        answers = [tok.encode(letter, add_special_tokens=False) for letter in "ABC"]
        if (ids != sample["ids"] or ids != ref["ids"] or sample["opts"] != ref["opts"]
                or answers != [[x] for x in sample["answerIds"]]):
            raise ValueError("Mismatched prompt, choices or answer tokens")
        readout = model.get_input_embeddings().weight[sample["answerIds"]]
        inputs = dict(input_ids=torch.tensor([ids], device=device), use_cache=False,
                      output_attentions=True, output_hidden_states=True)

        def forward():
            return torch.mv(readout, model(**inputs).last_hidden_state[0, -1])

        base = forward().cpu()
        expected = torch.tensor(sample["logits"])
        torch.testing.assert_close(base, expected, atol=1e-4, rtol=1e-5)
        base_err = max(base_err, (base - expected).abs().max().item())
        singles = []
        for key in HEADS:
            with ablate(model, key):
                singles.append(forward())
        singles = torch.stack(singles).cpu()
        expected = torch.tensor([ref["logits"][k] for k in HEADS])
        torch.testing.assert_close(singles, expected, atol=1e-4, rtol=1e-5)
        single_err = max(single_err, (singles - expected).abs().max().item())
        scores = []
        for pair in PAIRS:
            with ablate(model, *pair):
                scores.append(forward())
        runs.append(dict(ids=ids, opts=sample["opts"], logits=torch.stack(scores).tolist()))
        print("Verified prompt", len(runs), "of 8, elapsed", round(time.monotonic() - started, 1),
              "seconds", flush=True)
    print("Maximum absolute errors (baseline logits, single logits)", base_err, single_err)
    return runs


def serialize(runs):
    lines = ["const GomokuPairsData = {", f'  "heads":{json.dumps(HEADS)},"runs":[']
    lines.append(",\n".join("    " + json.dumps(run, separators=(",", ":"), allow_nan=False)
                             for run in runs))
    lines.extend(["  ]", "};", "if (typeof module !== 'undefined') module.exports = GomokuPairsData;"])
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
