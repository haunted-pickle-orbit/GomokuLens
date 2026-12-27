"""Offline Qwen3 probes for four Gomoku positions, each in two option orders."""
import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path

# Never fetch a remote checkpoint, tokenizer, custom implementation, or update.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

EMBEDDING_ID = "Qwen/Qwen3-Embedding-0.6B"
REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
CASES = [
    ("F8 E8 G8 G7 H8 H7 I8", "I7 J8 F7"),
    ("F7 G7 G8 H7 H8 I7 I8 J7 H9", "K7 F8 J8"),
    ("F6 G8 G7 H9 I9 J9 J10", "I8 K11 H8"),
    ("H8", "H7 I7 I8"),
]


def head_pair(value):
    try:
        layer, head = map(int, value.split(":"))
        if min(layer, head) >= 1:
            return layer, head
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Use a one-based LAYER:HEAD pair such as 14:3")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--embedding-model", type=Path, metavar="DIR",
                       help="Local Qwen3-Embedding-0.6B folder. Default: pinned offline HF cache")
    group.add_argument("--causal-model", type=Path, metavar="DIR",
                       help="Local Qwen3 causal LM folder. Read the model's own LM logits")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=0,
                        help="Rotate the board clockwise (A1 at top left)")
    parser.add_argument("--mirror", action="store_true", help="Flip left/right after rotation")
    parser.add_argument("--ablate-head", type=head_pair, metavar="LAYER:HEAD",
                        help="Zero this query head's output at all positions (one-based)")
    parser.add_argument("--output", type=Path, required=True, metavar="FILE",
                        help="New JSON output file. Existing files are protected")
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".json":
        parser.error("--output must name a new .json file")
    directory = args.embedding_model or args.causal_model
    if directory is not None and not directory.is_dir():
        parser.error("A model argument must be an existing local directory")
    return args


def transform(point, rotation, mirror):
    x, y = ord(point[0]) - ord("A"), int(point[1:]) - 1
    for _ in range(rotation // 90):
        x, y = 14 - y, x
    if mirror:
        x = 14 - x
    return chr(ord("A") + x) + str(y + 1)


def examples(rotation=0, mirror=False):
    for history, candidates in CASES:
        moves = [transform(p, rotation, mirror) for p in history.split()]
        opts = [transform(p, rotation, mirror) for p in candidates.split()]
        yield moves, opts
        yield moves, opts[-1:] + opts[:-1]


def build_prompt(moves, opts):
    return (
        "五子棋，黑先白后，双方交替落子，先连成五子者胜。"
        "棋谱：" + " ".join(moves) + "。"
        "现在轮到白棋。请选择最佳落点，只回答一个字母。"
        + " ".join(f"{k}={v}" for k, v in zip("ABC", opts))
        + "。答案："
    )


def token_strings(tokenizer, ids, prompt):
    # A multi-byte character is shown at the last token that completes it.
    prefixes = [tokenizer.decode(ids[:i], clean_up_tokenization_spaces=False).rstrip("�")
                for i in range(len(ids) + 1)]
    pieces = [b[len(a):] for a, b in zip(prefixes, prefixes[1:])]
    if "".join(pieces) != prompt:
        raise ValueError("The tokenizer did not round-trip the prompt")
    return pieces


def load_model(args, device):
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

    causal = args.causal_model is not None
    folder = args.causal_model or args.embedding_model
    if folder is None:
        folder = Path(snapshot_download(EMBEDDING_ID, revision=REVISION, local_files_only=True))
    # A local path alone is not proof of the checkpoint type. Bare embedding backbones
    # can advertise Qwen3ForCausalLM in config.json. Require the matching weight layout.
    keys = set()
    for shard in folder.glob("model*.safetensors"):
        with safe_open(str(shard), framework="pt") as checkpoint:
            keys.update(checkpoint.keys())
    local = dict(local_files_only=True, trust_remote_code=False)
    config = AutoConfig.from_pretrained(folder, **local)
    if config.model_type != "qwen3" or config.num_hidden_layers < 3 or config.hidden_size < 24:
        raise ValueError("Expected a dense Qwen3 checkpoint with at least 3 layers and 24 dimensions")
    if causal:
        if "model.embed_tokens.weight" not in keys or (
                not config.tie_word_embeddings and "lm_head.weight" not in keys):
            raise ValueError("Expected Qwen3 causal LM safetensors, not a bare embedding checkpoint")
        loader = AutoModelForCausalLM
    else:
        if "embed_tokens.weight" not in keys or not config.tie_word_embeddings:
            raise ValueError("Expected the Qwen3 embedding backbone with tied word embeddings")
        loader = AutoModel

    tok = AutoTokenizer.from_pretrained(folder, **local)
    model, report = loader.from_pretrained(
        folder, **local, use_safetensors=True, dtype=torch.float32,
        attn_implementation="eager", output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if report.get(key):
            raise ValueError(f"Checkpoint loading failed ({key}): {report[key]}")
    if not causal and set(dict(model.named_parameters())) != keys:
        raise ValueError("The backbone and checkpoint tensors do not match")
    return tok, model.to(device).eval()


@contextmanager
def ablate(backbone, pair):
    """Remove a query head after weighted value aggregation and before o_proj."""
    if pair is None:
        yield
        return
    layer, head = pair
    heads = backbone.config.num_attention_heads
    if not 1 <= layer <= len(backbone.layers) or not 1 <= head <= heads:
        raise ValueError(f"Valid layers 1..{len(backbone.layers)}, heads 1..{heads}")
    attn = backbone.layers[layer - 1].self_attn
    width = attn.head_dim
    span = slice((head - 1) * width, head * width)
    calls = 0

    def pre_hook(_, inputs):
        nonlocal calls
        x, = inputs
        if x.ndim != 3 or x.shape[-1] != width * heads:
            raise ValueError("Unsupported attention head layout")
        masked = x.clone()
        masked[..., span] = 0
        calls += 1
        return (masked,)

    handle = attn.o_proj.register_forward_pre_hook(pre_hook)
    try:
        yield
        if calls != 2 * len(CASES):
            raise RuntimeError("Expected one intervention per prompt")
    finally:
        handle.remove()


def probe(model, tok, args, device):
    import torch

    causal = args.causal_model is not None
    backbone = model.model if causal else model
    n = model.config.num_hidden_layers
    layers = (1, (n + 1) // 2, n)
    print("readout:", "causal LM head" if causal else "embedding projection",
          "layers:", layers, "heads:", model.config.num_attention_heads,
          "device:", device, "dtype: float32", "ablation:", args.ablate_head)
    choices = [tok.encode(k, add_special_tokens=False) for k in "ABC"]
    if any(len(ids) != 1 for ids in choices):
        raise ValueError("A / B / C must each be a single token")
    answer_ids = [ids[0] for ids in choices]
    if not causal:
        output_weights = model.get_input_embeddings().weight[answer_ids]
    results = []
    with ablate(backbone, args.ablate_head):
        for moves, opts in examples(args.rotate, args.mirror):
            prompt = build_prompt(moves, opts)
            ids = tok.encode(prompt, add_special_tokens=False)
            for k, answer in zip("ABC", answer_ids):
                if tok.encode(prompt + k, add_special_tokens=False) != ids + [answer]:
                    raise ValueError("Answer letter merges with the prompt")
            kwargs = dict(input_ids=torch.tensor([ids], device=device), output_attentions=True,
                          output_hidden_states=True, use_cache=False)
            if causal:
                out = model(**kwargs, logits_to_keep=1)
                logits = out.logits[0, -1, answer_ids]
            else:
                out = model(**kwargs)
                logits = torch.mv(output_weights, out.last_hidden_state[0, -1])
            probs = logits.softmax(dim=0)
            vectors = torch.stack([out.hidden_states[i][0, -1, :24] for i in (0, *layers)])
            att = torch.stack([out.attentions[i - 1][0, :, -1, :].mean(dim=0) for i in layers])
            if not torch.allclose(att.sum(-1), torch.ones(3, device=device), atol=1e-5):
                raise RuntimeError("Attention weights do not sum to 1")
            results.append(dict(
                moves=moves, opts=opts, prompt=prompt, tokens=token_strings(tok, ids, prompt),
                ids=ids, attn=att.tolist(), logits=logits.tolist(), probs=probs.tolist(),
                answerIds=answer_ids, vectors=vectors.tolist(),
                modelType="causal" if causal else "embedding", layers=list(layers),
                heads=model.config.num_attention_heads, dim=model.config.hidden_size,
            ))
            print(len(results), opts, [round(x, 5) for x in probs.tolist()], opts[probs.argmax().item()])
    return results


def main():
    args = parse_args()
    import torch

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("highest")
    tok, model = load_model(args, device)
    with torch.inference_mode():
        data = probe(model, tok, args, device)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as target:
        target.write(payload)


if __name__ == "__main__":
    main()
