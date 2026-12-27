"""Last-query QKV and independent head ablations for a live Qwen3 position."""

if __package__:
    from . import pairs, qkv
else:
    import pairs
    import qkv


LAYERS, HEADS, WIDTH = 28, 16, 128
TOKEN_LIMIT = 1024


def check_pair(pair):
    if (not isinstance(pair, list) or len(pair) != 2
            or any(type(k) is not int or not 0 <= k < LAYERS * HEADS for k in pair)
            or pair[0] == pair[1]):
        raise ValueError("trace must contain two distinct integers from 0 to 447")


def limit(config, length):
    if length > TOKEN_LIMIT:
        return "token_limit"
    if (getattr(config, "use_sliding_window", False)
            or "sliding_attention" in (getattr(config, "layer_types", None) or ())):
        return "unsupported_attention"
    kv = getattr(config, "num_key_value_heads", 0)
    if (getattr(config, "num_hidden_layers", None) != LAYERS
            or getattr(config, "num_attention_heads", None) != HEADS
            or getattr(config, "head_dim", None) != WIDTH
            or not kv or kv < 1 or HEADS % kv):
        return "unsupported_heads"
    return None


def baseline(backbone, out, pair):
    """Replay just the selected layer projections from the unmodified hidden states."""
    import torch
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    config = backbone.config
    heads, width = config.num_attention_heads, config.head_dim
    n = out.hidden_states[0].shape[1]
    weights = torch.cat([a[0, :, -1] for a in out.attentions])
    if (weights.shape != (len(backbone.layers) * heads, n)
            or not ((weights >= 0) & (weights <= 1)).all()):
        raise ValueError("Invalid attention rows")
    mass = weights.sum(-1)
    torch.testing.assert_close(mass, torch.ones_like(mass), atol=1e-5, rtol=0)

    # Each request is one unpadded sequence, with no past keys or values.
    positions = torch.arange(n, device=weights.device).unsqueeze(0)
    rope = backbone.rotary_emb(out.hidden_states[0], positions)
    rows = []
    projected = {}
    for key in pair:
        layer, head = divmod(key, heads)
        kv = head // (heads // config.num_key_value_heads)
        if layer not in projected:
            block = backbone.layers[layer]
            attn = block.self_attn
            x = block.input_layernorm(out.hidden_states[layer])
            shape = (1, n, -1, width)
            q = attn.q_norm(attn.q_proj(x).view(shape)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(x).view(shape)).transpose(1, 2)
            v = attn.v_proj(x).view(shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, *rope)
            projected[layer] = q[0, :, -1:], k[0], v[0]
        queries, keys, values = projected[layer]
        q, k, v = queries[head], keys[kv], values[kv]
        attention = ((q @ k.T) * (width ** -0.5)).softmax(-1)[0]
        torch.testing.assert_close(attention, weights[key], atol=1e-5, rtol=1e-5)
        if not torch.isfinite(v).all():
            raise ValueError("Invalid values")
        rows.append(dict(q=qkv.encode(q), k=qkv.encode(k), v=qkv.encode(v)))
    return dict(layers=len(backbone.layers), heads=heads, width=width, pair=list(pair),
                attention=qkv.encode(weights), rows=rows)


def interventions(backbone, pair, forward_logits):
    """Run one complete forward pass for each single head, then both together."""
    import torch
    scores = []
    for keys in (pair[:1], pair[1:], pair):
        with pairs.ablate(backbone, *keys):
            scores.append(forward_logits())
    probs = torch.stack(scores).softmax(-1)
    if probs.shape != (3, 3) or not torch.isfinite(probs).all():
        raise ValueError("Invalid intervention scores")
    return probs.tolist()
