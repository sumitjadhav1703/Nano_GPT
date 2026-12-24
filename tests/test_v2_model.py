"""Version 2 model checks. Gradients only: no optimizer step runs here."""

import math
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storygpt.model import Config, RMSNorm, StoryGPT, summed_loss

TINY = Config(vocab_size=97, context=24, width=32, layers=3, heads=4, hidden=48)
GQA = Config(vocab_size=97, context=24, width=32, layers=3, heads=4, kv_heads=2, hidden=48)


def build(config=TINY, seed=0):
    """A model with weights and norm gains far from their starting values, so that every part matters."""
    torch.manual_seed(seed)
    model = StoryGPT(config)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.ndim == 1:
                parameter.uniform_(0.3, 2.0)
            else:
                parameter.normal_(std=0.3)
    return model


def tokens_like(config=TINY, batch=2, length=None, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(1, config.vocab_size, (batch, length or config.context), generator=generator)


class ModelTests(unittest.TestCase):
    def test_default_parameter_count(self):
        with torch.device("meta"):
            model = StoryGPT(Config())
        self.assertEqual(sum(p.numel() for p in model.parameters()), 33_238_784)

    def test_config_rejects_impossible_heads(self):
        for settings in ({"width": 30, "heads": 4}, {"width": 12, "heads": 4}, {"heads": 8, "kv_heads": 3},
                         {"heads": 8, "kv_heads": 0}, {"heads": 8, "kv_heads": 16}):
            with self.subTest(settings), self.assertRaises(ValueError):
                Config(**settings)

    def test_logits_equal_the_official_qwen3(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        model, tokens = build(), tokens_like()
        for attention in ("eager", "sdpa"):
            official = Qwen3ForCausalLM(Qwen3Config(
                vocab_size=TINY.vocab_size, hidden_size=TINY.width, intermediate_size=TINY.hidden,
                num_hidden_layers=TINY.layers, num_attention_heads=TINY.heads, num_key_value_heads=TINY.heads,
                head_dim=TINY.width // TINY.heads, max_position_embeddings=TINY.context, hidden_act="silu",
                rms_norm_eps=1e-6, tie_word_embeddings=True, attention_bias=False, attention_dropout=0.0,
                rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
                attn_implementation=attention)).eval()
            result = official.load_state_dict({f"model.{k}": v for k, v in model.state_dict().items()}, strict=False)
            self.assertEqual((result.missing_keys, result.unexpected_keys), (["lm_head.weight"], []))
            official.tie_weights()
            with self.subTest(attention), torch.no_grad():
                torch.testing.assert_close(model(tokens), official(tokens).logits, atol=1e-4, rtol=1e-5)

    def test_grouped_query_logits_equal_the_official_qwen3(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        model, tokens = build(GQA), tokens_like()
        self.assertEqual(model.layers[0].self_attn.k_proj.weight.shape, (2 * GQA.head_dim, GQA.width))
        for attention in ("eager", "sdpa"):
            official = Qwen3ForCausalLM(Qwen3Config(
                vocab_size=GQA.vocab_size, hidden_size=GQA.width, intermediate_size=GQA.hidden,
                num_hidden_layers=GQA.layers, num_attention_heads=GQA.heads, num_key_value_heads=2,
                head_dim=GQA.head_dim, max_position_embeddings=GQA.context, hidden_act="silu", rms_norm_eps=1e-6,
                tie_word_embeddings=True, attention_bias=False, attention_dropout=0.0,
                rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
                attn_implementation=attention)).eval()
            official.model.load_state_dict(model.state_dict())
            official.tie_weights()
            with self.subTest(attention), torch.no_grad():
                torch.testing.assert_close(model(tokens), official(tokens).logits, atol=1e-4, rtol=1e-5)

    def test_kv_heads_default_to_heads_so_old_configs_still_match(self):
        self.assertEqual(Config(heads=8).num_kv_heads, 8)
        self.assertEqual(GQA.num_kv_heads, 2)
        saved = {"vocab_size": 97, "context": 24, "width": 32, "layers": 3, "heads": 4, "hidden": 48,
                 "rope_theta": 10000.0, "norm_eps": 1e-6}  # a version 2 checkpoint's config, without kv_heads
        self.assertEqual(Config(**saved), TINY)
        self.assertEqual(set(build(Config(**saved)).state_dict()), set(build().state_dict()))

    def test_packed_documents_see_only_themselves(self):
        for config in (TINY, GQA):
            model, tokens = build(config), tokens_like(config)
            for cut in (1, 10, config.context - 1):
                segments = torch.ones_like(tokens)
                segments[:, cut:] = 2
                with self.subTest(config=config, cut=cut), torch.no_grad():
                    packed = model(tokens, segments=segments)
                    torch.testing.assert_close(packed[:, :cut], model(tokens[:, :cut]), atol=1e-4, rtol=1e-5)
                    # Rotary attention depends only on distance, so the second document needs no position reset.
                    torch.testing.assert_close(packed[:, cut:], model(tokens[:, cut:]), atol=1e-4, rtol=1e-5)
            with torch.no_grad():
                torch.testing.assert_close(model(tokens, segments=torch.full_like(tokens, 3)), model(tokens))

    def test_segments_differ_per_row(self):
        model, tokens = build(GQA), tokens_like(GQA)
        segments = torch.tensor([[1] * 5 + [2] * 19, [1] * 24])
        with torch.no_grad():
            packed = model(tokens, segments=segments)
            torch.testing.assert_close(packed[0, 5:], model(tokens[:1, 5:])[0], atol=1e-4, rtol=1e-5)
            torch.testing.assert_close(packed[1], model(tokens[1:])[0], atol=1e-4, rtol=1e-5)

    def test_segments_refuse_a_cache(self):
        model, tokens = build(), tokens_like()
        with self.assertRaisesRegex(ValueError, "segments"):
            model(tokens, model.new_cache(), segments=torch.ones_like(tokens))

    def test_changed_future_tokens_leave_earlier_logits_alone(self):
        model, tokens = build(), tokens_like()
        for cut in (1, 11, TINY.context - 1):
            changed = tokens.clone()
            changed[:, cut:] = tokens_like(seed=9)[:, cut:]
            before, after = model(tokens), model(changed)
            torch.testing.assert_close(before[:, :cut], after[:, :cut], atol=1e-5, rtol=0)
            self.assertGreater((before[:, cut:] - after[:, cut:]).abs().max().item(), 0.1)

    def test_gradients_reach_only_the_past_and_the_same_row(self):
        model, tokens = build(), tokens_like()
        captured = []

        def keep(_, __, output):
            output.retain_grad()
            captured.append(output)

        model.embed_tokens.register_forward_hook(keep)
        model(tokens)[0, 10].sum().backward()
        reach = captured[0].grad.abs().sum(-1)
        self.assertTrue((reach[0, :11] > 0).all())
        self.assertEqual(reach[0, 11:].max().item(), 0)
        self.assertEqual(reach[1].max().item(), 0)

    def test_starting_weights_and_loss(self):
        torch.manual_seed(3)
        config = Config(width=64, layers=8, heads=4, hidden=168)
        model = StoryGPT(config)
        rows = torch.randint(1, 4096, (2, 513))
        with torch.no_grad():
            loss, count = summed_loss(model, rows)
        self.assertAlmostEqual(loss.item() / count, math.log(4096), delta=0.05)
        for name, parameter in model.named_parameters():
            if parameter.ndim == 1:
                self.assertTrue((parameter == 1).all(), name)
            else:
                residual = name.endswith(("o_proj.weight", "down_proj.weight"))
                self.assertAlmostEqual(parameter.std().item() / (0.005 if residual else 0.02), 1, delta=0.05, msg=name)

    def test_loss_counts_every_target_except_padding(self):
        model = build()
        rows = tokens_like(batch=3, length=TINY.context + 1)
        rows[0, 5:] = 0
        rows[2] = 0
        loss, count = summed_loss(model, rows.to(torch.int32))
        logs = model(rows[:, :-1]).log_softmax(-1)
        expected = -sum(logs[row, i, rows[row, i + 1]] for row, stop in ((0, 4), (1, TINY.context)) for i in range(stop))
        self.assertEqual(int(count), 4 + TINY.context)
        self.assertEqual(loss.dtype, torch.float32)
        torch.testing.assert_close(loss, expected)

    def test_cached_generation_equals_the_full_forward_everywhere(self):
        for config in (TINY, GQA):
            model, tokens = build(config), tokens_like(batch=3)
            with self.subTest(config=config), torch.no_grad():
                full = model(tokens)
                for prefill in (1, 7, TINY.context):
                    cache = model.new_cache()
                    parts = [model(tokens[:, :prefill], cache)]
                    parts += [model(tokens[:, i:i + 1], cache) for i in range(prefill, TINY.context)]
                    torch.testing.assert_close(torch.cat(parts, 1), full, atol=2e-5, rtol=1e-5)
                cache = model.new_cache()
                chunks = [model(part, cache) for part in tokens.split((5, 9, 10), 1)]
                torch.testing.assert_close(torch.cat(chunks, 1), full, atol=2e-5, rtol=1e-5)

    def test_refuses_to_run_past_the_context(self):
        model = build()
        with self.assertRaisesRegex(ValueError, "context"):
            model(torch.ones(1, TINY.context + 1, dtype=torch.long))
        cache = model.new_cache()
        model(tokens_like(), cache)
        with self.assertRaisesRegex(ValueError, "context"):
            model(torch.ones(2, 1, dtype=torch.long), cache)

    def test_norm_computes_in_float32_under_fp16_autocast(self):
        # 400 squared overflows fp16, so a half-precision norm would return zeros.
        x = torch.full((1, 8), 400.0, dtype=torch.float16)
        with torch.autocast("cpu", dtype=torch.float16):
            result = RMSNorm(8, 1e-6)(x)
        self.assertEqual(result.dtype, torch.float32)
        torch.testing.assert_close(result, torch.ones(1, 8))

    def test_rotary_tables_stay_out_of_the_weights(self):
        model = build()
        self.assertEqual(set(model.state_dict()), {name for name, _ in model.named_parameters()})

    def test_compiles_without_graph_breaks_and_agrees(self):
        model, rows = build(), tokens_like(length=TINY.context + 1)
        compiled = torch.compile(model, backend="aot_eager", fullgraph=True)
        torch.testing.assert_close(summed_loss(compiled, rows)[0], summed_loss(model, rows)[0])


if __name__ == "__main__":
    unittest.main()
