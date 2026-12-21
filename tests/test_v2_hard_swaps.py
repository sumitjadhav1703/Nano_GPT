"""Tests for real bugs of the clean code. Each fails now and passes after its fix."""

from collections import Counter
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from storygpt import finetune, ready
from storygpt.copying import swap
from storygpt.generate import PLAN
from storygpt.tokenizer import train_tokenizer
from test_v2_data import make_story


def swaps(request, story, count=60):
    return [swap(request, story, random.Random(number)) for number in range(count)]


class CopyingBugTests(unittest.TestCase):
    def test_words_of_the_request_frame_stay(self):
        request = "Write a story about a kite in four paragraphs. Make it about 100 words."
        story = "The kite flew.\n\nThe four of them ran.\n\nThe kite fell.\n\nThe end."
        for changed, _ in swaps(request, story):
            self.assertIn("four paragraphs", changed)

    def test_the_plan_marker_stays(self):
        request = "A story about a fox who makes a plan." + PLAN + " The fox makes a plan; it works."
        for changed, _ in swaps(request, "The fox had a plan. The plan was good."):
            self.assertIn(PLAN, changed)

    def test_more_forms_never_stay_behind(self):
        for request, story in (("A story about a knife.", "The knife was sharp. All the knives were sharp."),
                               ("A story about a snowman.", "The snowman sat. Two snowmen sat."),
                               ("A story about a race.", "The race was long. They raced home."),
                               ("A story about a tooth.", "The tooth was loose. She brushed her teeth.")):
            with self.subTest(request):
                self.assertEqual({swap(request, story, random.Random(number)) for number in range(40)}, {None})


class ReadyBugTests(unittest.TestCase):
    def test_a_swap_never_moves_a_story_between_training_and_held_out(self):
        moved = 0
        for number in range(400):
            story = make_story(random.Random(number), "\n\n")
            for seed in range(5):
                changed = swap("A story about a kite, a fox and Tim.", story, random.Random(seed))
                moved += bool(changed) and ready.held_out(changed[1]) != ready.held_out(story)
        self.assertEqual(moved, 0)


class FinetuneBugTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = train_tokenizer([make_story(random.Random(n), "\n\n") for n in range(200)], 512)

    def test_the_plan_does_not_count_against_the_request_limit(self):
        item = {"id": "x", "events": ["Tim finds a red kite near the old river"] * 3, "terms": [],
                "parts": {"about": "a boy " + "who runs near the river and " * 4 + "laughs"}, "story": "The fox ran. " * 45}
        kept = Counter()
        for seed in range(100):
            for form in ("story", "plan"):
                document, _ = finetune.helper_document(item, form, random.Random(seed), self.tokenizer, lambda *pair: pair[:2])
                kept[form] += document is not None
        self.assertGreater(kept["story"], 20)
        self.assertEqual(kept["plan"], kept["story"])

    def test_a_swap_that_makes_the_request_too_long_keeps_the_story_and_is_not_counted(self):
        embargo, count = type("Open", (), {"hits": lambda *_: False})(), Counter()
        item = {"id": "x", "events": [], "terms": [], "parts": {"about": "a kite and " * 15 + "a kite"},
                "story": "The kite ran. " * 45}
        kept = 0
        for seed in range(100):
            document, _ = finetune.helper_document(item, "story", random.Random(seed), self.tokenizer,
                                                   lambda r, s, g: finetune.swapped(r, s, g, 1, embargo, count, self.tokenizer))
            kept += document is not None
        self.assertEqual(kept, 100)
        self.assertLess(count["swapped"], 100)


if __name__ == "__main__":
    unittest.main()
