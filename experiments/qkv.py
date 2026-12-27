"""Capture Qwen3 query heads 3 and 4 and their shared key/value head.

Run python experiments/qkv.py --output-dir runs/qkv to regenerate the 32
samples. Each matrix is base64-encoded little-endian float32, token-major.
The head output is checked before any optional projection-input intervention.
"""
import argparse
import base64
import json
from contextlib import contextmanager, ExitStack
from pathlib import Path

if __package__:
    from . import compare, infer
else:
    import compare
    import infer


def group_index(config):
    heads, kv = config.num_attention_heads, config.num_key_value_heads
    if heads < 4 or kv < 1 or heads % kv:
        raise ValueError("Expected at least four query heads and a valid GQA layout")
    ratio = heads // kv
    if 2 // ratio != 3 // ratio:
        raise ValueError("Query heads 3 and 4 must share a KV head")
    return 2 // ratio


def encode(matrix):
    """Serialize [tokens, width] without changing any float32 bits."""
    if matrix.ndim != 2 or matrix.element_size() != 4 or not matrix.is_floating_point():
        raise ValueError("Expected a two-dimensional float32 tensor")
    raw = matrix.detach().cpu().numpy().astype("<f4", copy=False).tobytes(order="C")
    return base64.b64encode(raw).decode("ascii")


class _Layer:
    """Keep just the requested slice of the activations; never patch forward."""

    def __init__(self, attn, kv):
        self.kv = kv
        self.width = attn.head_dim
        self.calls = 0
        if attn.training or abs(attn.scaling - self.width ** -0.5) > 1e-8:
            raise ValueError("Use standard scaled dot-product attention in eval mode")

    def before(self, module, args, kwargs):
        self.calls += 1
        if self.calls != 1:
            raise ValueError("Use a new capture context for each forward pass")
        self.rope = kwargs["position_embeddings"]

    def queries(self, module, args, output):
        self.q = output[:, :, 2:4, :].transpose(1, 2).detach().clone()

    def keys(self, module, args, output):
        self.k = output[:, :, self.kv:self.kv + 1, :].transpose(1, 2).detach().clone()

    def values(self, module, args, output):
        start = self.kv * self.width
        self.v = output[:, :, start:start + self.width].detach().clone()

    def pre_projection(self, module, args):
        # prepend=True places this hook before infer.ablate's zeroing hook.
        self.context = args[0][:, :, 2 * self.width:4 * self.width].detach().clone()

    def after(self, module, args, output):
        if output[1] is None:
            raise ValueError("Expected eager attention weights")
        self.weights = output[1][:, 2:4].detach().clone()

    def matrices(self, count):
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        if self.calls != 1 or self.v.shape != (1, count, self.width):
            raise ValueError("Expected a single unpadded sequence matching the token IDs")
        # Identical rotary transform and positions to Qwen3Attention.forward,
        # applied to the two normalized queries and their one normalized key.
        q, k = apply_rotary_pos_emb(self.q, self.k, *self.rope)
        return q[0], k[0, 0], self.v[0]

    def checked_export(self, count):
        import torch
        q, k, v = self.matrices(count)
        scores = (q @ k.T) * (self.width ** -0.5)
        mask = torch.ones(count, count, dtype=torch.bool, device=q.device).triu(1)
        prob = scores.masked_fill(mask, -torch.inf).softmax(dim=-1)
        actual = self.context[0].reshape(count, 2, self.width).transpose(0, 1)
        reconstructed = prob @ v
        torch.testing.assert_close(prob, self.weights[0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(reconstructed, actual, atol=1e-4, rtol=1e-5)
        errors = ((prob - self.weights[0]).abs().max().item(),
                  (reconstructed - actual).abs().max().item())
        return dict(q3=encode(q[0]), q4=encode(q[1]), k=encode(k), v=encode(v)), errors


class Record:
    def __init__(self, backbone, layers):
        self.layers = list(layers)
        if not self.layers or len(set(self.layers)) != len(self.layers) or any(
                not 1 <= n <= len(backbone.layers) for n in self.layers):
            raise ValueError("Select distinct one-based layer numbers")
        self.kv = group_index(backbone.config)
        self.slots = [_Layer(backbone.layers[i-1].self_attn, self.kv) for i in self.layers]

    def export(self, ids):
        import torch
        with torch.inference_mode():
            data, errors = zip(*(s.checked_export(len(ids)) for s in self.slots))
        self.errors = tuple(map(max, zip(*errors)))
        return dict(ids=list(ids), layers=self.layers, heads=[3, 4], kvHead=self.kv + 1,
                    width=self.slots[0].width, data=list(data))


@contextmanager
def capture(backbone, layers):
    """Run one full forward pass inside this context, then call record.export(ids)."""
    record = Record(backbone, layers)
    with ExitStack() as stack:
        for n, slot in zip(record.layers, record.slots):
            a = backbone.layers[n-1].self_attn
            stack.callback(a.register_forward_pre_hook(slot.before, with_kwargs=True).remove)
            stack.callback(a.q_norm.register_forward_hook(slot.queries).remove)
            stack.callback(a.k_norm.register_forward_hook(slot.keys).remove)
            stack.callback(a.v_proj.register_forward_hook(slot.values).remove)
            stack.callback(a.o_proj.register_forward_pre_hook(slot.pre_projection, prepend=True).remove)
            stack.callback(a.register_forward_hook(slot.after).remove)
        yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--embedding-model", type=Path)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    args.causal_model = None
    args.output_dir.mkdir(exist_ok=True, parents=True)
    if any(args.output_dir.glob("[0-9][0-9].json")):
        parser.error("Specify a new directory to avoid overwriting existing samples")
    import torch
    torch.set_float32_matmul_precision("highest")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model = infer.load_model(args, device)
    samples = compare.bundled(compare.SAMPLES)
    report = []
    with torch.inference_mode():
        for view in compare.VIEWS:
            with infer.ablate(model, (14, 3) if view == "ablated" else None):
                for sample in samples[view]:
                    ids = tok.encode(sample["prompt"], add_special_tokens=False)
                    if ids != sample["ids"]:
                        raise ValueError("Token IDs differ from the recorded run")
                    with capture(model, sample["layers"]) as record:
                        out = model(input_ids=torch.tensor([ids], device=device), use_cache=False,
                                    output_attentions=True, output_hidden_states=True)
                    readout = model.get_input_embeddings().weight[sample["answerIds"]]
                    logits = torch.mv(readout, out.last_hidden_state[0, -1])
                    expected = torch.tensor(sample["logits"], device=device)
                    torch.testing.assert_close(logits, expected, atol=1e-4, rtol=1e-5)
                    data = record.export(ids)
                    name = f"{len(report):02}.json"
                    payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
                    with (args.output_dir / name).open("x", encoding="utf-8") as f:
                        f.write(payload)
                    report.append((*record.errors, (logits - expected).abs().max().item()))
                    print(name, view, report[-1], flush=True)
    print(device, "maximum absolute errors (attention, output, logits)", *map(max, zip(*report)))


if __name__ == "__main__":
    main()
