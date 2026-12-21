"""Harder checks of the swaps and the ready-made trainer, written by a separate agent that planted bugs."""

from collections import Counter
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from storygpt import ready
from storygpt.copying import swap
from storygpt.data import pack
from storygpt.finetune import helper_document, swapped
from storygpt.generate import MAX_REQUEST_TOKENS, Sampler
from storygpt.tokenizer import STORY, train_tokenizer
from storygpt.train import lr_at
from test_v2_data import make_story
from test_v2_ready import chat_tokenizer, tiny_model


def swaps(request, story, count=60):
    return [swap(request, story, random.Random(number)) for number in range(count)]


class SwapExtraTests(unittest.TestCase):
    def test_a_name_in_capitals_changes_too(self):
        for request, story in swaps("A story about Lily.", 'Lily ran. "LILY!" Mom called.'):
            self.assertNotIn("LILY", story)

    def test_odd_plurals_and_plural_forms_never_stay_behind(self):
        for request, story in (("A story about a mouse.", "The mouse ran. The mouse hid. The mice ran."),
                               ("A story about a puppy.", "The puppy ran. Two puppies ran."),
                               ("A story about a wolf.", "The wolf ran. Two wolves ran."),
                               ("A story about a fox.", "The fox ran. Two foxes ran."),
                               ("A story about a hug.", "A hug helped. They hugged."),
                               ("A story about a walk.", "The walk was long. They were walking.")):
            with self.subTest(request):
                self.assertEqual({swap(request, story, random.Random(number)) for number in range(40)}, {None})

    def test_a_noun_in_capitals_stays_in_capitals(self):
        for request, story in swaps("A story about a kite.", 'The kite flew. "KITE!" he shouted.'):
            self.assertRegex(story, r'"[A-Z]{4,}!"')

    def test_only_words_of_both_texts_change(self):
        request, story = "A story about a kite and a boat.", "The kite flew over a lake. The lake was calm. The kite fell."
        for changed, text in swaps(request, story):
            self.assertIn("boat", changed)
            self.assertIn("The lake was calm", text)
        request, story = "A story about Lily and Tom.", "Lily met Ben. Ben waved."
        for changed, text in swaps(request, story):
            self.assertIn("Tom", changed)
            self.assertIn("Ben waved", text)

    def test_words_that_speak_of_the_story_stay(self):
        for request, story in swaps("Tell me a bedtime tale about a kite.", "The tale of the kite is old. The kite flew."):
            self.assertIn("bedtime tale", request)
            self.assertIn("The tale of", story)


class SwappedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = train_tokenizer([make_story(random.Random(number), "\n\n") for number in range(200)], 512)
        cls.open = type("Open", (), {"hits": lambda self, request, story: False})()

    def test_no_request_is_longer_than_the_limit_after_a_swap(self):
        item = {"id": "x", "events": [], "terms": [], "parts": {"about": "a kite and " * 20 + "a kite"},
                "story": "The kite ran. " + "The fox ran. " * 33}  # the invented words make the request too long
        for seed in range(30):
            document, _ = helper_document(item, "story", random.Random(seed), self.tokenizer,
                                          lambda request, story, rng: swapped(request, story, rng, 1, self.open, Counter(), self.tokenizer))
            if document:
                self.assertLessEqual(document.index(STORY) - 1, MAX_REQUEST_TOKENS)

    def test_a_swap_that_the_embargo_refuses_is_undone(self):
        refuses_new = type("Embargo", (), {"hits": lambda self, request, story: "kite" not in story})()
        pair, count = ("A story about a kite.", "The kite flew. The kite fell."), Counter()
        self.assertEqual({swapped(*pair, random.Random(number), 1, refuses_new, count, self.tokenizer) for number in range(20)}, {pair})
        self.assertEqual(count["swapped"], 0)


class ReadyExtraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = chat_tokenizer()
        cls.model = tiny_model(cls.tokenizer)

    def test_writing_passes_the_sampler_on(self):
        with mock.patch.object(self.model, "generate", wraps=self.model.generate) as spy:
            ready.write(self.model, self.tokenizer, "Hi", Sampler(.7, top_p=.9), 1, max_new_tokens=5)
        self.assertEqual((spy.call_args.kwargs["temperature"], spy.call_args.kwargs["top_p"]), (.7, .9))

    def test_the_held_out_part_is_the_same_in_every_process(self):
        code = "from storygpt.ready import held_out; print([n for n in range(500) if held_out(f'story {n}')])"
        runs = {subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=os.environ | {"PYTHONHASHSEED": seed},
                               capture_output=True, text=True, check=True).stdout for seed in ("1", "2")}
        self.assertEqual(len(runs), 1)

    def test_the_held_out_loss_is_a_mean_per_story_token(self):
        examples = [ready.encode(self.tokenizer, f"Tell me story {n}.", make_story(random.Random(n), "\n\n")) for n in range(6)]
        parts = [ready.collate(batch, self.tokenizer.pad_token_id) for batch in (examples[:1], examples[1:])]
        sums = [ready.summed_loss(self.model, *part) for part in parts]
        expected = sum(loss.item() for loss, _ in sums) / sum(int(count) for _, count in sums)
        self.assertAlmostEqual(ready.evaluate(self.model, parts), expected, places=4)


class ReadyMainTests(unittest.TestCase):
    """main() on the CPU: each weight update is recorded instead of made, so no optimizer step runs."""

    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        root = cls.root = Path(temporary.name)
        cls.tokenizer = chat_tokenizer()
        tiny_model(cls.tokenizer).save_pretrained(root / "model")
        cls.tokenizer.save_pretrained(root / "model")
        stories = [make_story(random.Random(f"main {number}"), "\n\n") for number in range(400)]
        own = train_tokenizer(stories, 512)
        (root / "data").mkdir()
        own.save(root / "data/tokenizer.json")
        cls.passes = []
        for number, part in enumerate((stories[:200], stories[200:])):
            pairs = [(f"Tell me tale {number}-{index}.", story) for index, story in enumerate(part)]
            documents = [own.document(story) for story in stories[number::40]]  # without a request: not used
            documents += [own.document(story, request) for request, story in pairs]
            np.stack(list(pack(documents))).astype("<u2").tofile(root / f"data/train-{number}.bin")
            cls.passes.append(pairs)
        (root / "data/manifest.json").write_text(json.dumps(
            {"vocab_size": 512, "files": {"train-0.bin": {}, "train-1.bin": {}}}))
        lengths = [len(ready.encode(cls.tokenizer, *pair)[0]) for pairs in cls.passes for pair in pairs]
        cls.size = max(lengths)  # one example per batch
        assert 2 * min(lengths) > cls.size

    def run_main(self, wall, out):
        clock, updates = [0.0], []

        def update(model, optimizer, scaler, parts, rate):
            updates.append(([(tokens.clone(), learned.clone()) for tokens, learned in parts], rate))
            if len(updates) == 1:  # one change in place of the real updates, so a stale saved model shows
                with torch.no_grad():
                    for parameter in model.parameters():
                        parameter.mul_(3)
            clock[0] += 10
            return 1.0, .5, False

        stdout = io.StringIO()
        with (mock.patch.object(torch.cuda, "is_available", return_value=True),
              mock.patch.object(torch.nn.Module, "cuda", lambda self, *_, **__: self),
              mock.patch.object(torch.Tensor, "cuda", lambda self, *_, **__: self),
              mock.patch.object(ready, "verify_data", lambda folder, _: (json.loads((folder / "manifest.json").read_text()), "")),
              mock.patch.object(ready, "update", update),
              mock.patch.object(ready, "time", SimpleNamespace(monotonic=lambda: clock[0])),
              redirect_stdout(stdout)):
            ready.main(["--model", str(self.root / "model"), "--data", str(self.root / "data"), "--out", str(self.root / out),
                        "--passes", "2", "--wall-seconds", str(wall), "--batch-tokens", str(self.size), "--batches-per-step", "2",
                        "--peak-lr", "1e-3", "--final-lr", "1e-4"])
        return updates, [json.loads(line) for line in stdout.getvalue().splitlines()]

    def trained(self, updates):
        """[request + story text] of every recorded row, from the tokens the update received."""
        texts = []
        for parts, _ in updates:
            for tokens, learned in parts:
                for row, mask in zip(tokens, learned, strict=True):
                    texts.append(self.tokenizer.decode(row[:int(mask.nonzero()[-1]) + 2]))
        return texts

    def test_every_pass_is_trained_once_without_the_held_out_stories(self):
        updates, events = self.run_main(1e9, "full")
        expected = [f"<|im_start|>user\n{request}<|im_end|>\n<|im_start|>assistant\n{story}<|im_end|>"
                    for pairs in self.passes for request, story in pairs if not ready.held_out(story)]
        held = {story for pairs in self.passes for _, story in pairs if ready.held_out(story)}
        self.assertTrue(held)
        trained = self.trained(updates)
        self.assertEqual(len(set(trained)), len(trained))  # none twice
        self.assertLessEqual(set(trained), set(expected))  # no held-out story, no document without a request
        self.assertLessEqual(len(expected) - len(trained), 1)  # at most the odd batch is left out
        start = next(event for event in events if event["event"] == "start")
        self.assertEqual(start["held_out"], len(held))
        end = events[-1]
        self.assertEqual(end["event"], "end")
        self.assertAlmostEqual(end["reloaded"], end["after"], places=2)
        self.assertNotAlmostEqual(end["after"], start["before"], places=2)

    def test_a_short_wall_time_shortens_the_run_and_its_rate_schedule(self):
        updates, _ = self.run_main(1000, "short")  # 10 s per step: 100 of the 197 planned steps fit
        self.assertEqual(len(updates), 100)
        self.assertEqual([rate for _, rate in updates], [lr_at(step, 100, ready.WARMUP, 1e-3, 1e-4) for step in range(100)])


if __name__ == "__main__":
    unittest.main()
