"""Version 2 generation and weight-loading checks."""

from dataclasses import asdict
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storygpt.generate import Sampler, generate, load_model, next_tokens
from storygpt.model import Config, StoryGPT

PAD, REQUEST, STORY, END = 0, 1, 2, 3
CONFIG = Config(vocab_size=60, context=256, width=16, layers=1, heads=2, hidden=24)


class FakeTokenizer:
    """One token per character, from 'A' = 4 upwards."""

    def prompt(self, request=None):
        return [STORY] if request is None else [REQUEST, *(ord(c) - 61 for c in request), STORY]

    def decode(self, ids):
        return "".join(chr(i + 61) for i in ids)


class ScriptedModel(torch.nn.Module):
    """Gives each row its own fixed answer, with the control tokens always scored highest after it."""

    def __init__(self, answers, config=CONFIG):
        super().__init__()
        self.config, self.answers, self.calls = config, answers, []
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def new_cache(self):
        return [0]

    def forward(self, tokens, cache):
        self.calls.append(tokens.clone())
        logits = torch.zeros(*tokens.shape, self.config.vocab_size)
        logits[..., [PAD, REQUEST, STORY]] = 100.0
        for row, answer in enumerate(self.answers):
            logits[row, -1, answer[min(cache[0], len(answer) - 1)]] = 50.0
        cache[0] += 1
        return logits


def tiny_model(seed=0):
    torch.manual_seed(seed)
    return StoryGPT(CONFIG)


def draws(logits, sampler, count=4000):
    generator = torch.Generator().manual_seed(0)
    return set(next_tokens(torch.tensor([logits]).repeat(count, 1), sampler, generator).tolist())


class SamplerTests(unittest.TestCase):
    def test_top_p_keeps_the_smallest_set_that_reaches_p(self):
        # After the three banned tokens, the odds are 0.5, 0.3, 0.15 and 0.05.
        logits = [9.0, 9.0, 9.0, *torch.tensor([0.5, 0.3, 0.15, 0.05]).log().tolist()]
        for top_p, kept in ((1e-9, {3}), (0.49, {3}), (0.6, {3, 4}), (0.9, {3, 4, 5}), (1.0, {3, 4, 5, 6})):
            with self.subTest(top_p):
                self.assertEqual(draws(logits, Sampler(1.0, top_p)), kept)

    def test_sampling_follows_the_model_odds(self):
        logits = torch.tensor([[0.0, 0.0, 0.0, *torch.tensor([0.5, 0.3, 0.2]).log().tolist()]]).repeat(20000, 1)
        drawn = next_tokens(logits, Sampler(1.0, 1.0), torch.Generator().manual_seed(1))
        shares = torch.bincount(drawn, minlength=6) / len(drawn)
        torch.testing.assert_close(shares, torch.tensor([0, 0, 0, 0.5, 0.3, 0.2]), atol=0.02, rtol=0)
        colder = next_tokens(logits, Sampler(0.5, 1.0), torch.Generator().manual_seed(1))
        self.assertAlmostEqual((colder == 3).float().mean().item(), 0.25 / 0.38, delta=0.02)

    def test_zero_and_tiny_temperature_take_the_best_allowed_token(self):
        logits = [9.0, 9.0, 9.0, 1.0, 3.0, 2.0]
        for temperature in (0, 1e-6, 1e-30):
            with self.subTest(temperature):
                self.assertEqual(draws(logits, Sampler(temperature, 1.0), 50), {4})

    def test_rejects_settings_without_a_meaning(self):
        for settings in ((-1, 0.9), (float("nan"), 0.9), (float("inf"), 0.9), (1, 0), (1, 1.1), (1, float("nan")),
                         (1, 1, -1), (1, 1, float("nan")), (1, 1, float("inf"))):
            with self.subTest(settings), self.assertRaises(ValueError):
                Sampler(*settings)


class GenerateTests(unittest.TestCase):
    def test_each_sample_stops_at_its_own_end_token(self):
        model = ScriptedModel([[10, 11, END, 12], [20, 21, 22, 23, END], [END]])
        results = generate(model, FakeTokenizer(), "CAT", Sampler(0), seed=0, samples=3)
        self.assertEqual([r.tokens for r in results], [[10, 11], [20, 21, 22, 23], []])
        self.assertEqual([r.text for r in results], ["GH", "QRST", ""])
        self.assertEqual({r.stop_reason for r in results}, {"end"})
        self.assertEqual(model.calls[0].tolist(), [[REQUEST, 6, 4, 23, STORY]] * 3)
        self.assertEqual([call.size(1) for call in model.calls[1:]], [1] * 4)

    def test_length_limits(self):
        model, tokenizer = ScriptedModel([[10]]), FakeTokenizer()
        short = generate(model, tokenizer, None, Sampler(0), seed=0, max_new_tokens=5)[0]
        self.assertEqual((short.tokens, short.stop_reason), ([10] * 5, "length"))
        full = generate(model, tokenizer, "A" * 190, Sampler(0), seed=0, max_new_tokens=10_000)[0]
        self.assertEqual((len(full.tokens), full.stop_reason), (CONFIG.context - 192, "length"))
        real = generate(tiny_model(), tokenizer, "A" * 190, Sampler(), seed=0, max_new_tokens=10_000)[0]
        self.assertLessEqual(len(real.tokens), CONFIG.context - 192)

    def test_end_on_the_last_allowed_token_counts_as_finished(self):
        result = generate(ScriptedModel([[10, 11, END]]), FakeTokenizer(), None, Sampler(0), 0, max_new_tokens=3)[0]
        self.assertEqual((result.tokens, result.stop_reason), ([10, 11], "end"))

    def test_control_tokens_never_appear(self):
        for sampler in (Sampler(0), Sampler(5.0, 1.0)):
            for result in generate(tiny_model(), FakeTokenizer(), "CAT", sampler, seed=3, samples=8):
                self.assertFalse({PAD, REQUEST, STORY, END} & set(result.tokens))

    def test_seed_reproduces_and_other_seeds_differ(self):
        model, tokenizer = tiny_model(), FakeTokenizer()
        first = generate(model, tokenizer, "CAT", Sampler(1.0, 1.0), seed=5, samples=3)
        torch.rand(7)
        self.assertEqual(generate(model, tokenizer, "CAT", Sampler(1.0, 1.0), seed=5, samples=3), first)
        self.assertNotEqual(generate(model, tokenizer, "CAT", Sampler(1.0, 1.0), seed=6, samples=3), first)
        self.assertEqual(len({tuple(r.tokens) for r in first}), 3)

    def test_greedy_matches_a_loop_without_a_cache(self):
        model, tokenizer = tiny_model(), FakeTokenizer()
        tokens = tokenizer.prompt("CAT")
        expected = []
        while len(expected) < 40:
            logits = model(torch.tensor([tokens + expected]))[0, -1]
            logits[:3] = -torch.inf
            best = logits.argmax().item()
            if best == END:
                break
            expected.append(best)
        self.assertEqual(generate(model, tokenizer, "CAT", Sampler(0), 0, max_new_tokens=40)[0].tokens, expected)

    def test_guidance_moves_away_from_the_story_without_a_request(self):
        model, tokenizer = tiny_model(), FakeTokenizer()
        for layer in (model.layers[0].self_attn.o_proj, model.layers[0].mlp.down_proj):
            layer.weight.data *= 40  # otherwise the model repeats one letter, which hides a wrong cache

        def expected(strength, neutral, count=30):
            story = []
            while len(story) < count:
                asked, plain = (model(torch.tensor([tokenizer.prompt(text) + story]))[0, -1].log_softmax(-1)
                                for text in ("CAT", neutral))
                scores = plain + strength * (asked - plain)
                scores[:3] = -torch.inf
                best = scores.argmax().item()
                if best == END:
                    break
                story.append(best)
            return story

        found = {}
        for strength, neutral in ((0, None), (1, None), (3, None), (3, "DOG")):
            with self.subTest(strength=strength, neutral=neutral):
                sampler = Sampler(0, guidance=strength, neutral=neutral)
                story = generate(model, tokenizer, "CAT", sampler, 0, max_new_tokens=30)[0].tokens
                self.assertEqual(story, expected(strength, neutral))
                self.assertGreater(len(set(story)), 3)
                found[strength, neutral] = tuple(story)
        self.assertEqual(len(set(found.values())), 4)  # each setting must matter, or the comparison proves nothing

    def test_guidance_needs_a_second_pass_only_when_it_changes_something(self):
        for request, strength, passes in (("CAT", 1, 1), ("CAT", 2, 2), (None, 2, 1), ("", 2, 1)):
            with self.subTest(request=request, strength=strength):
                model = ScriptedModel([[END]])
                generate(model, FakeTokenizer(), request, Sampler(0, guidance=strength), seed=0)
                self.assertEqual(len(model.calls), passes)

    def test_a_long_neutral_request_still_fits_the_context(self):
        sampler = Sampler(0, guidance=2, neutral="A" * 100)
        story = generate(ScriptedModel([[10]]), FakeTokenizer(), "CAT", sampler, 0, max_new_tokens=10_000)[0].tokens
        self.assertEqual(len(story), CONFIG.context - 102)

    def test_request_size_limit(self):
        model, tokenizer = ScriptedModel([[END]]), FakeTokenizer()
        generate(model, tokenizer, "A" * 192, Sampler(0), seed=0)
        with self.assertRaisesRegex(ValueError, "193.*192"):
            generate(model, tokenizer, "A" * 193, Sampler(0), seed=0)

    def test_rejects_empty_work(self):
        for settings in ({"samples": 0}, {"max_new_tokens": 0}):
            with self.subTest(settings), self.assertRaises(ValueError):
                generate(tiny_model(), FakeTokenizer(), "CAT", Sampler(), seed=0, **settings)


class PlannerModel(torch.nn.Module):
    """Writes the plan "GH" (or a longer one for the second row), then a story, by looking at the whole sequence."""

    def __init__(self, plans, stories):
        super().__init__()
        self.config, self.plans, self.stories, self.prompts = CONFIG, plans, stories, []
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def new_cache(self):
        return []

    def forward(self, tokens, cache):
        if not cache:
            self.prompts.append(tokens.tolist())
        cache.append(tokens)
        logits = torch.zeros(*tokens.shape, self.config.vocab_size)
        logits[..., PAD] = 100.0
        for row, sequence in enumerate(torch.cat(cache, 1).tolist()):
            if STORY in sequence:
                written = len(sequence) - sequence.index(STORY) - 1
                plan = sequence[sequence.index(4 + 26):sequence.index(STORY)] if 4 + 26 in sequence else []
                answer = [*self.stories[len(plan) % len(self.stories)], END]
                logits[row, -1, STORY] = 90.0  # must stay banned inside the story
            else:
                written = len(sequence) - 1 - sequence.index(4 + 26)
                answer = [*self.plans[row], STORY]
                logits[row, -1, END] = 90.0  # must stay banned inside the plan
            logits[row, -1, answer[min(written, len(answer) - 1)]] = 50.0
        return logits


class PlanTokenizer(FakeTokenizer):
    """The marker that opens the plan is one token here."""

    def prompt(self, request=None):
        if request is None:
            return [STORY]
        text, _, plan = request.partition("\nPlan:")
        opened = [4 + 26, *(ord(c) - 61 for c in plan.strip())] if "\nPlan:" in request else []
        return [REQUEST, *(ord(c) - 61 for c in text), *opened, STORY]


class PlanTests(unittest.TestCase):
    def test_each_story_follows_its_own_plan_and_the_plan_stays_out_of_the_text(self):
        model = PlannerModel([[10, 11], [12, 13, 14]], [[40], [41, 42]])
        results = generate(model, PlanTokenizer(), "CAT", Sampler(0, plan=True), seed=0, samples=2)
        self.assertEqual([r.plan for r in results], ["GH", "IJK"])
        self.assertEqual([r.tokens for r in results], [[41, 42], [40]])
        self.assertEqual({r.stop_reason for r in results}, {"end"})
        self.assertEqual(model.prompts[0], [[REQUEST, 6, 4, 23, 30]] * 2)
        self.assertEqual(model.prompts[1:], [[[REQUEST, 6, 4, 23, 30, 10, 11, STORY]],
                                             [[REQUEST, 6, 4, 23, 30, 12, 13, 14, STORY]]])

    def test_guidance_compares_the_plan_and_request_with_neither(self):
        model = PlannerModel([[10, 11]], [[40]])
        generate(model, PlanTokenizer(), "CAT", Sampler(0, guidance=2, plan=True), seed=0)
        self.assertEqual(model.prompts, [[[REQUEST, 6, 4, 23, 30]], [[REQUEST, 6, 4, 23, 30, 10, 11, STORY]], [[STORY]]])

    def test_a_plan_that_never_ends_is_cut_and_the_story_still_comes(self):
        model = PlannerModel([[10] * 500], [[40]])
        result = generate(model, PlanTokenizer(), "CAT", Sampler(0, plan=True), seed=0)[0]
        self.assertEqual((len(result.plan), result.tokens, result.stop_reason), (100, [40], "end"))

    def test_without_a_request_there_is_no_plan(self):
        result = generate(ScriptedModel([[10, END]]), PlanTokenizer(), None, Sampler(0, plan=True), seed=0)[0]
        self.assertEqual((result.plan, result.tokens), (None, [10]))


class LoadTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "model.pt"
        self.model = tiny_model()
        self.saved = {"format": "storygpt-v1", "config": asdict(CONFIG), "step": 7, "tokens": 70,
                      "tokenizer_sha256": "ab", "validation": None,
                      "weights": {name: value.half() for name, value in self.model.state_dict().items()}}

    def load(self, **changes):
        torch.save(self.saved | changes, self.path)
        return load_model(self.path, "cpu", hashlib.sha256(self.path.read_bytes()).hexdigest())

    def test_loads_half_weights_as_float32(self):
        loaded = self.load()
        self.assertEqual({p.dtype for p in loaded.parameters()}, {torch.float32})
        for name, value in loaded.state_dict().items():
            torch.testing.assert_close(value, self.model.state_dict()[name].half().float(), atol=0, rtol=0)
        self.assertFalse(loaded.training)
        self.assertEqual((loaded.info["step"], loaded.info["tokenizer_sha256"]), (7, "ab"))

    def test_refuses_a_file_with_another_hash(self):
        self.load()
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_model(self.path, "cpu", "0" * 64)

    def test_refuses_damaged_contents(self):
        weights = self.saved["weights"]
        name = "norm.weight"
        broken = {
            "format": {"format": "story-v1"},
            "config": {"config": asdict(CONFIG) | {"extra": 1}},
            "heads": {"config": asdict(CONFIG) | {"heads": 3}},
            "missing": {"weights": {k: v for k, v in weights.items() if k != name}},
            "extra": {"weights": weights | {"other": weights[name]}},
            "shape": {"weights": weights | {name: weights[name][:-1]}},
            "broadcast": {"weights": weights | {name: weights[name][:1]}},
            "non-finite": {"weights": weights | {name: weights[name] * float("nan")}},
        }
        for label, changes in broken.items():
            with self.subTest(label), self.assertRaises(ValueError):
                self.load(**changes)


if __name__ == "__main__":
    unittest.main()
