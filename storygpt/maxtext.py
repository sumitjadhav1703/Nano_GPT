"""The bridge between our StoryGPT and MaxText, the JAX trainer that version 3 runs on the Kaggle TPU.

MaxText trains our model as its Qwen3 decoder block. `maxtext_config` gives the MaxText settings for one of our
configs; `to_state_dict` turns the parameters of a MaxText checkpoint into StoryGPT weights. The layout follows the
MaxText source as read on 24 December 2026: models/qwen3.py and checkpoint_conversion/utils/param_mapping.py.
"""

import numpy as np
import torch

from .model import Config

# The version 3 main model: deep and thin, with grouped-query attention and a 32k vocabulary.
V3_500M = Config(vocab_size=32768, context=2048, width=1280, layers=28, heads=10, kv_heads=2, hidden=3584,
                 rope_theta=100000.0, norm_eps=1e-6,
                 tied=False)  # tied, MaxText's N(0, 1) embedding start made the first loss 318


def maxtext_config(config):
    """MaxText settings that build our model, as a dict of overrides for MaxText's base.yml."""
    if config.rope_theta != int(config.rope_theta):
        raise ValueError(f"MaxText takes a whole-number rope timescale, not {config.rope_theta}")
    return {
        "decoder_block": "qwen3",
        "base_emb_dim": config.width,
        "base_num_query_heads": config.heads,
        "base_num_kv_heads": config.num_kv_heads,
        "head_dim": config.head_dim,
        "base_mlp_dim": config.hidden,
        "base_num_decoder_layers": config.layers,
        "mlp_activations": ["silu", "linear"],  # SwiGLU
        "vocab_size": config.vocab_size,
        "max_target_length": config.context,
        "rope_min_timescale": 1,
        "rope_max_timescale": int(config.rope_theta),
        "normalization_layer_epsilon": config.norm_eps,
        "use_qk_norm": True,
        "logits_via_embedding": config.tied,
        "normalize_embedding_logits": False,
        # to_state_dict reads this layout: every layer weight stacked along axis 1.
        "scan_layers": True,
        "param_scan_axis": 1,
    }


def _shapes(config):
    """MaxText's parameter shapes, by path, for scanned layers."""
    d, n, k, h, f, L = config.width, config.heads, config.num_kv_heads, config.head_dim, config.hidden, config.layers
    layers = {"pre_self_attention_layer_norm/scale": (d, L), "post_self_attention_layer_norm/scale": (d, L),
              "self_attention/query/kernel": (d, L, n, h), "self_attention/key/kernel": (d, L, k, h),
              "self_attention/value/kernel": (d, L, k, h), "self_attention/out/kernel": (n, L, h, d),
              "self_attention/query_norm/scale": (h, L), "self_attention/key_norm/scale": (h, L),
              "mlp/wi_0/kernel": (d, L, f), "mlp/wi_1/kernel": (d, L, f), "mlp/wo/kernel": (f, L, d)}
    head = {} if config.tied else {"decoder/logits_dense/kernel": (d, config.vocab_size)}
    return {"token_embedder/embedding": (config.vocab_size, d), "decoder/decoder_norm/scale": (d,), **head,
            **{f"decoder/layers/{name}": shape for name, shape in layers.items()}}


def _flatten(tree, prefix=""):
    if not isinstance(tree, dict):
        return {prefix: tree}
    return {path: leaf for key, value in tree.items() for path, leaf in _flatten(value, f"{prefix}{key}/").items()}


def to_state_dict(params, config):
    """Turn MaxText's `state.params` (a pytree {"params": {"decoder": ..., "token_embedder": ...}}, as an Orbax
    checkpoint restores it) into a float32 StoryGPT state dict. Weights of another shape or name are refused."""
    flat = {path.rstrip("/"): leaf for path, leaf in _flatten(params.get("params", {})).items()}
    expected = _shapes(config)
    problems = [f"missing {path}" for path in expected.keys() - flat.keys()]
    problems += [f"unexpected {path}" for path in flat.keys() - expected.keys()]
    problems += [f"{path} has shape {tuple(np.shape(flat[path]))}, not {shape}"
                 for path, shape in expected.items() if path in flat and tuple(np.shape(flat[path])) != shape]
    if problems:
        raise ValueError("Not a scanned MaxText Qwen3 checkpoint of this config: " + "; ".join(sorted(problems)))
    w = {path: np.asarray(leaf, dtype=np.float32) for path, leaf in flat.items()}

    def layer(name, i):
        return w[f"decoder/layers/{name}"].take(i, axis=1)

    state = {"embed_tokens.weight": w["token_embedder/embedding"], "norm.weight": w["decoder/decoder_norm/scale"]}
    if not config.tied:
        state["lm_head.weight"] = w["decoder/logits_dense/kernel"].T
    for i in range(config.layers):
        ours = f"layers.{i}."
        state[ours + "input_layernorm.weight"] = layer("pre_self_attention_layer_norm/scale", i)
        state[ours + "post_attention_layernorm.weight"] = layer("post_self_attention_layer_norm/scale", i)
        for theirs, mine in (("query", "q"), ("key", "k"), ("value", "v")):
            kernel = layer(f"self_attention/{theirs}/kernel", i)  # (width, heads, head_dim)
            state[ours + f"self_attn.{mine}_proj.weight"] = kernel.reshape(config.width, -1).T
        state[ours + "self_attn.o_proj.weight"] = layer("self_attention/out/kernel", i).reshape(-1, config.width).T
        state[ours + "self_attn.q_norm.weight"] = layer("self_attention/query_norm/scale", i)
        state[ours + "self_attn.k_norm.weight"] = layer("self_attention/key_norm/scale", i)
        for theirs, mine in (("wi_0", "gate_proj"), ("wi_1", "up_proj"), ("wo", "down_proj")):
            state[ours + f"mlp.{mine}.weight"] = layer(f"mlp/{theirs}/kernel", i).T
    return {name: torch.from_numpy(np.ascontiguousarray(value)) for name, value in state.items()}
