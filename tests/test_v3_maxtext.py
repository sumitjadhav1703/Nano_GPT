"""Version 3 MaxText bridge checks, on CPU with forward passes only: no optimizer step runs here.

MaxText itself does not install on the Mac, so `maxtext_forward` below rewrites its Qwen3 decoder in JAX from the
MaxText source (models/qwen3.py, layers/attentions.py, attention_op.py, embeddings.py, normalizations.py and
checkpoint_conversion/utils/param_mapping.py, read on 24 December 2026). It reads weights in MaxText's scanned layout,
with the layer axis at `param_scan_axis` 1, and restarts positions at each packed document, as MaxText's packing does.
"""

from dataclasses import replace
import math
from pathlib import Path
import sys
import unittest

import jax
import jax.numpy as jnp
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storygpt.maxtext import V3_500M, maxtext_config, to_state_dict
from storygpt.model import Config, StoryGPT

jax.config.update("jax_default_matmul_precision", "highest")

TINY = Config(vocab_size=97, context=24, width=32, layers=3, heads=4, kv_heads=2, hidden=48, rope_theta=100000.0)


def random_params(config, seed=0):
    """MaxText's `state.params` for a scanned Qwen3 decoder, with weights and norm gains far from their start."""
    rng = np.random.default_rng(seed)
    d, n, k, h, f, L = config.width, config.heads, config.num_kv_heads, config.head_dim, config.hidden, config.layers

    def weight(*shape):
        return rng.normal(0, 0.3, shape).astype(np.float32)

    def gain(*shape):
        return rng.uniform(0.3, 2.0, shape).astype(np.float32)

    layers = {
        "pre_self_attention_layer_norm": {"scale": gain(d, L)},
        "post_self_attention_layer_norm": {"scale": gain(d, L)},
        "self_attention": {
            "query": {"kernel": weight(d, L, n, h)},
            "key": {"kernel": weight(d, L, k, h)},
            "value": {"kernel": weight(d, L, k, h)},
            "out": {"kernel": weight(n, L, h, d)},
            "query_norm": {"scale": gain(h, L)},
            "key_norm": {"scale": gain(h, L)},
        },
        "mlp": {"wi_0": {"kernel": weight(d, L, f)}, "wi_1": {"kernel": weight(d, L, f)},
                "wo": {"kernel": weight(f, L, d)}},
    }
    decoder = {"decoder_norm": {"scale": gain(d)}, "layers": layers}
    if not config.tied:
        decoder["logits_dense"] = {"kernel": weight(d, config.vocab_size)}
    return {"params": {"token_embedder": {"embedding": weight(config.vocab_size, d)}, "decoder": decoder}}


def maxtext_forward(params, config, tokens, segments):
    params = jax.tree.map(jnp.asarray, params)["params"]
    eps, h, groups = config.norm_eps, config.head_dim, config.heads // config.num_kv_heads

    def norm(x, scale):  # normalizations.RMSNorm
        x = x.astype(jnp.float32)
        return x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + eps) * scale

    def rope(x, position):  # embeddings.RotaryEmbedding with rope_min_timescale 1
        timescale = config.rope_theta ** (2 * jnp.arange(h // 2) / h)
        angle = position[:, :, None, None] / timescale
        x1, x2 = jnp.split(x, 2, -1)
        return jnp.concatenate([x1 * jnp.cos(angle) - x2 * jnp.sin(angle), x2 * jnp.cos(angle) + x1 * jnp.sin(angle)], -1)

    batch, length = tokens.shape
    # Packed MaxText rows count positions from 0 in every document.
    starts = jnp.concatenate([jnp.ones((batch, 1), bool), segments[:, 1:] != segments[:, :-1]], 1)
    index = jnp.broadcast_to(jnp.arange(length), (batch, length))
    positions = index - jax.lax.cummax(jnp.where(starts, index, 0), axis=1)
    causal = jnp.tril(jnp.ones((length, length), bool))
    mask = (segments[:, :, None] == segments[:, None, :]) & causal  # attention_op.generate_attention_mask

    x = params["token_embedder"]["embedding"][tokens]
    for i in range(config.layers):
        layer = jax.tree.map(lambda w: jax.lax.index_in_dim(w, i, axis=1 if w.ndim > 1 else 0, keepdims=False),
                             params["decoder"]["layers"])
        attention = layer["self_attention"]
        y = norm(x, layer["pre_self_attention_layer_norm"]["scale"])
        q = jnp.einsum("btd,dnh->btnh", y, attention["query"]["kernel"])
        k = jnp.einsum("btd,dkh->btkh", y, attention["key"]["kernel"])
        v = jnp.einsum("btd,dkh->btkh", y, attention["value"]["kernel"])
        q = rope(norm(q, attention["query_norm"]["scale"]), positions) * h ** -0.5  # query_pre_attn_scalar
        k = rope(norm(k, attention["key_norm"]["scale"]), positions)
        q = q.reshape(batch, length, config.num_kv_heads, groups, h)  # query head n uses key head n // groups
        scores = jnp.einsum("btkgh,bskh->bkgts", q, k)
        scores = jnp.where(mask[:, None, None], scores, -1e30)
        y = jnp.einsum("bkgts,bskh->btkgh", jax.nn.softmax(scores, -1), v).reshape(batch, length, config.heads, h)
        x = x + jnp.einsum("btnh,nhd->btd", y, attention["out"]["kernel"])
        y = norm(x, layer["post_self_attention_layer_norm"]["scale"])
        mlp = layer["mlp"]
        y = jax.nn.silu(y @ mlp["wi_0"]["kernel"]) * (y @ mlp["wi_1"]["kernel"])
        x = x + y @ mlp["wo"]["kernel"]
    x = norm(x, params["decoder"]["decoder_norm"]["scale"])
    # Tied: logits_via_embedding without normalize_embedding_logits. Untied: the logits_dense head.
    return x @ params["token_embedder"]["embedding"].T if config.tied else x @ params["decoder"]["logits_dense"]["kernel"]


class ConversionTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(1)
        self.tokens = torch.randint(0, TINY.vocab_size, (2, TINY.context), generator=generator)
        self.segments = torch.tensor([[1] * 9 + [2] * 15, [1] * 3 + [2] * 3 + [3] * 18])

    def test_converted_weights_give_the_maxtext_logits(self):
        for config in (TINY, replace(TINY, tied=False)):
            params = random_params(config)
            model = StoryGPT(config)
            model.load_state_dict(to_state_dict(params, config))
            for segments in (self.segments, torch.ones_like(self.tokens)):
                expected = maxtext_forward(params, config, jnp.asarray(self.tokens.numpy()),
                                           jnp.asarray(segments.numpy()))
                with self.subTest(tied=config.tied, segments=segments[:, -1].tolist()), torch.no_grad():
                    torch.testing.assert_close(model(self.tokens, segments=segments),
                                               torch.from_numpy(np.array(expected)), atol=1e-4, rtol=1e-4)

    def test_an_untied_head_starts_near_a_uniform_guess(self):
        # MaxText starts the embedding at N(0, 1) and its dense head at about 1 / sqrt(width) (models/models.py,
        # layers/initializers.py). Tied, each token's own row dominates its logits: the Colab test began at 318.
        config = replace(TINY, vocab_size=512, width=256, heads=4, hidden=512)
        losses = {}
        for tied in (True, False):
            torch.manual_seed(0)
            model = StoryGPT(replace(config, tied=tied))
            with torch.no_grad():
                model.embed_tokens.weight.normal_(0, 1)
                if not tied:
                    model.lm_head.weight.normal_(0, 256 ** -0.5)
                tokens = self.tokens % 512
                losses[tied] = torch.nn.functional.cross_entropy(model(tokens)[0, :-1], tokens[0, 1:])
        self.assertLess(abs(losses[False].item() - math.log(512)), 1.0)
        self.assertGreater(losses[True].item(), 3 * math.log(512))

    def test_bfloat16_weights_convert_to_float32(self):
        params = jax.tree.map(lambda w: jnp.asarray(w, jnp.bfloat16), random_params(TINY))
        state = to_state_dict(params, TINY)
        self.assertEqual({value.dtype for value in state.values()}, {torch.float32})
        embedding = np.asarray(params["params"]["token_embedder"]["embedding"], np.float32)
        torch.testing.assert_close(state["embed_tokens.weight"], torch.from_numpy(embedding))

    def test_refuses_weights_of_another_shape_or_name(self):
        def broken(change):
            params = random_params(TINY)
            change(params["params"]["decoder"])
            return params

        cases = {
            "unscanned": broken(lambda d: d.__setitem__("layers_0", d.pop("layers"))),
            "missing": broken(lambda d: d["layers"]["self_attention"].pop("key_norm")),
            "extra": broken(lambda d: d["layers"]["self_attention"]["query"].__setitem__("bias", np.zeros((4, 3, 8)))),
            # As many numbers as the right shape, so only a shape check catches it.
            "all kv heads": broken(lambda d: d["layers"]["self_attention"]["key"].__setitem__(
                "kernel", np.zeros((32, 3, 2, 8), np.float32).reshape(32, 3, 8, 2))),
            "layer axis first": broken(lambda d: d["layers"]["mlp"]["wo"].__setitem__(
                "kernel", np.zeros((3, 48, 32), np.float32))),
        }
        for name, params in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                to_state_dict(params, TINY)


class ConfigTests(unittest.TestCase):
    def test_the_500m_shape_is_the_planned_one(self):
        self.assertEqual(V3_500M, Config(vocab_size=32768, context=2048, width=1280, layers=28, heads=10, kv_heads=2,
                                         hidden=3584, rope_theta=100000.0, norm_eps=1e-6, tied=False))
        self.assertEqual(V3_500M.head_dim, 128)
        with torch.device("meta"):
            model = StoryGPT(V3_500M)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 537_475_328 + 32768 * 1280)

    def test_maxtext_config_describes_our_model(self):
        self.assertEqual(maxtext_config(V3_500M), {
            "decoder_block": "qwen3",
            "base_emb_dim": 1280,
            "base_num_query_heads": 10,
            "base_num_kv_heads": 2,
            "head_dim": 128,
            "base_mlp_dim": 3584,
            "base_num_decoder_layers": 28,
            "mlp_activations": ["silu", "linear"],
            "vocab_size": 32768,
            "max_target_length": 2048,
            "rope_min_timescale": 1,
            "rope_max_timescale": 100000,
            "normalization_layer_epsilon": 1e-6,
            "use_qk_norm": True,
            "logits_via_embedding": False,
            "normalize_embedding_logits": False,
            "scan_layers": True,
            "param_scan_axis": 1,
        })

    def test_without_kv_heads_every_query_head_has_its_own(self):
        self.assertEqual(maxtext_config(Config())["base_num_kv_heads"], Config().heads)

    def test_maxtext_config_refuses_a_fractional_rope_theta(self):
        with self.assertRaisesRegex(ValueError, "rope"):
            maxtext_config(Config(rope_theta=10000.5))


if __name__ == "__main__":
    unittest.main()
