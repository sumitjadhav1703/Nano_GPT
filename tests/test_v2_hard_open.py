"""Harder checks of the open helper tasks, written by a separate agent that planted 50 bugs in a copy."""

import ast
from pathlib import Path
import random
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "tests")]
from cloud.teacher_worker import process
from storygpt.teach import fit_prompt, make_open_spec, open_prompt, parse_open
from test_v2_teach import PLAN, STORY, open_answer, open_spec

PREMISE = "Mia loses her kite on a windy day, and only a bird can help her find it."


class OpenParseExtra(unittest.TestCase):
    def test_premise_that_adds_or_changes_a_demand_is_refused(self):
        oak = open_spec(text=['Use "oak tree".', "Make it 100 to 200 words."], constraints={"required_terms": ["oak tree"]})
        cases = {
            "adds a forbidden word": (open_spec(), "Mia loses her kite and never says the word sad."),
            "adds an exact count": (oak, "Mia climbs the hill exactly twice before she finds her kite."),
            "has a digit": (open_spec(), "Mia has 3 kites and loses one on a windy day."),
            "is not ASCII": (open_spec(), "Mia loses her kite near the caf\u00e9 on a windy day."),
            "leaks the task": (open_spec(), "Mia loses her kite, and this story tells how a bird helps her."),
            "is too long": (open_spec(), " ".join(["Mia loses her kite."] * 16)),
            "has the name only inside another word": (open_spec(), "A girl from Miami loses her kite on a windy day."),
        }
        for name, (spec, premise) in cases.items():
            with self.subTest(name):
                self.assertIsNotNone(parse_open(open_answer(premise=PREMISE), spec))  # the same spec accepts a clean premise
                self.assertIsNone(parse_open(open_answer(premise=premise), spec))

    def test_a_bad_plan_is_refused(self):
        for plan in ("PLAN:\n", "PLAN:\n- Mia flies her kite\n", "PLAN:\n- " + " ".join(["word"] * 20) + "\n- b c\n- d e\n"):
            with self.subTest(plan[:20]):
                self.assertIsNone(parse_open(f"REQUEST: {PREMISE}\n{plan}STORY:\n{STORY}", open_spec()))

    def test_the_story_must_have_the_name(self):
        self.assertIsNone(parse_open(open_answer(story=STORY.replace("Mia", "Ann")), open_spec()))

    def test_stored_constraints_are_the_spec_plus_the_name(self):
        got = parse_open(open_answer(), open_spec())
        self.assertEqual(got["constraints"], {"word_min": 100, "word_max": 200, "required_terms": ["Mia"],
                                              "exact_term_counts": {}, "forbidden_terms": []})


class OpenSpecExtra(unittest.TestCase):
    specs = [make_open_spec(random.Random(seed)) for seed in range(2000)]

    def test_the_same_seed_gives_the_same_spec(self):
        for seed in range(300):
            self.assertEqual(make_open_spec(random.Random(seed)), make_open_spec(random.Random(seed)))

    def test_the_two_seed_words_differ(self):
        self.assertTrue(all(len(set(spec["seeds"])) == 2 for spec in self.specs))

    def test_optional_parts_are_sometimes_there_and_reach_the_prompt(self):
        for key, low, high in (("place", .3, .5), ("name", .3, .5), ("twist", .6, .8)):
            share = sum(spec[key] is not None for spec in self.specs) / len(self.specs)
            self.assertTrue(low < share < high, (key, share))
        for spec in self.specs[:300]:
            if spec["place"]:
                self.assertIn(spec["place"], open_prompt(spec))


class WorkerExtra(unittest.TestCase):
    def test_open_fit_question_has_request_and_story_in_their_places(self):
        asked = []
        task = {"id": "open-1", "kind": "open", "spec": open_spec()}
        [written] = process([task], lambda prompts: [open_answer()] if prompts else [],
                            lambda prompts: asked.extend(prompts) or [0.5] * len(prompts))
        self.assertEqual(asked[0], fit_prompt(written["request"], STORY))


def _training_stories():
    """teacher.py is a cloud script, so only its pure function is taken out and run on a tiny fake file."""
    import numpy as np
    tree = ast.parse((HERE / "cloud/teacher.py").read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "training_stories")
    folder = Path(tempfile.mkdtemp())
    rows = [[1, 10 + i, 2, 0] for i in range(5)]  # STORY, one token, END, padding
    np.array(rows, dtype=np.uint16).tofile(folder / "train-0.bin")
    tokenizer = type("T", (), {"decode": staticmethod(lambda tokens: tokens)})
    space = {"np": np, "ROW": 4, "STORY": 1, "END": 2, "folder": folder,
             "StoryTokenizer": type("S", (), {"load": staticmethod(lambda path: tokenizer)})}
    exec(compile(ast.Module([node], []), "teacher.py", "exec"), space)
    return space["training_stories"]


class TeacherScriptExtra(unittest.TestCase):
    def test_training_stories_reads_exactly_the_asked_slice(self):
        read = _training_stories()
        self.assertEqual(list(read(0, 0, 7)), [])
        self.assertEqual([n for n, _ in read(0, 2, 7)], [0, 1])
        self.assertEqual([n for n, _ in read(1, 3, 7)], [1, 2, 3])
        self.assertEqual(sorted(story[0] for _, story in read(0, 5, 7)), [10, 11, 12, 13, 14])


class GoodAnswersAreKept(unittest.TestCase):
    """Good answers that the first version refused."""

    def test_named_hero_in_premise(self):
        self.assertIsNotNone(parse_open(open_answer(premise="Please write about a girl named Mia who loses her kite."),
                                        open_spec()))

    def test_lowercase_voice_keeps_name(self):
        self.assertIsNotNone(parse_open(open_answer(premise="mia loses her kite on a windy day and a bird helps her"),
                                        open_spec()))

    def test_a_plan_with_a_long_who_is_who_line(self):
        plan = ("PLAN:\n- Mia is a girl who flies a red kite on the hill behind her house with a bird\n"
                "- The wind takes the kite away\n- A bird finds it in a tree\n- Mia thanks the bird\n")
        self.assertIsNotNone(parse_open(f"REQUEST: {PREMISE}\n{plan}STORY:\n{STORY}", open_spec()))

    def test_story_over_200_words_in_a_150_to_250_request(self):
        extra = (" Mia and her dad sat in the yard. They ate apples and watched the clouds go by. The bird came back the"
                 " next day, and the next, and the day after that. It sat on the kite string and sang. Dad said the bird"
                 " was a true friend. Mia nodded and gave it more bread. Then the sun went down and they all went inside"
                 " for soup and warm milk before bed.")
        spec = open_spec(text=["Make it 150 to 250 words."], constraints={"word_min": 150, "word_max": 250})
        self.assertIsNotNone(parse_open(open_answer(story=STORY + extra), spec))


if __name__ == "__main__":
    unittest.main()
