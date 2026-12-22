"""The fine-tuning folder, checked by decoding it again with code that shares nothing with the builder."""

import hashlib
import json
from pathlib import Path
import random
import re
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from storygpt.checks import check_story, constraints_from_request
from storygpt.data import Embargo, NearMatches, ROW, pack
from storygpt.finetune import accepted, helper_document, main
from storygpt.generate import PLAN
from storygpt.tokenizer import END, REQUEST, STORY, StoryTokenizer, train_tokenizer
from storygpt.train import verify_data
from test_v2_data import make_story

EVENTS = ["A friend loses a kite", "They look near the river", "The kite is found"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def answers():
    """Helper answers of both kinds. The request names the item, so a wrong pairing shows."""
    rows = []
    for number in range(60):
        rng = random.Random(f"answer {number}")
        story, common = make_story(rng, "\n\n"), {"id": f"item-{number}", "events": [*EVENTS, f"Item {number} ends"]}
        if number % 2:
            rows.append(common | {"kind": "read", "story": story,
                                  "fits": {"about": .99, "start": .99, "rule": .1, "ending": None},
                                  "parts": {"about": f"good idea {number} please", "start": f"Good idea {number} please.",
                                            "rule": f"Untrue idea {number} must be out.", "ending": "Unsure must be out."}})
        else:
            word = next(word for word in ("kite", "drum", "basket", "bottle", "candle", "river") if f" {word}" in story)
            rows.append(common | {"kind": "write", "story": story, "spec": {"who": "a wise owl", "terms": [word]},
                                  "fits": {"about": .99, "ending": .99},
                                  "parts": {"about": f"new idea {number} please", "ending": f"End {number} must be good."}})
    return rows


class AcceptedTests(unittest.TestCase):
    def setUp(self):
        self.embargo = Embargo.__new__(Embargo)
        self.embargo.pairs = [([" zebra "], [" umbrella "])]
        self.read, self.write = answers()[1], answers()[0]

    def keep(self, *rows, held_out=(), dropped=()):
        return accepted(rows, .9, NearMatches(held_out), self.embargo, dropped)

    def test_only_true_requests_stay(self):
        items, reasons = self.keep(self.read, self.write)
        self.assertEqual([item["parts"] for item in items],
                         [{"about": "good idea 1 please", "start": "Good idea 1 please."},
                          {"about": "new idea 0 please", "ending": "End 0 must be good."}])
        self.assertEqual(reasons, {"answers": 2, "kept_read": 1, "kept_write": 1})

    def test_each_reason_to_leave_an_answer_out(self):
        story = self.write["story"]
        for reason, rows, options in (
                ("request", [self.write | {"fits": {"about": .5, "ending": 1}}], {}),
                ("request", [self.write | {"fits": {"about": None, "ending": 1}}], {}),
                ("request", [self.write | {"parts": self.write["parts"] | {"about": "a boy named Omar"}}], {}),
                ("request", [self.write | {"parts": self.write["parts"] | {"about": "a zebra with an umbrella"}}], {}),
                ("request", [self.write | {"parts": self.write["parts"] | {"about": "a boy who finds a kite"}}], {}),
                ("near_duplicate_of_validation", [self.write], {"held_out": [story.replace("red", "blue")]}),
                ("dropped", [self.write], {"dropped": {"item-0"}}),
                ("form", [{"id": "x", "kind": "write", "failed": "form"}], {}),
                ("exact_duplicate", [self.write, self.write], {})):
            with self.subTest(reason):
                items, reasons = self.keep(*rows, **options)
                self.assertEqual((reasons[reason], len(items)), (1, len(rows) - 1))

    def test_judge_rows_are_not_training_data(self):
        self.assertEqual(self.keep({"id": "judge-1", "kind": "judge", "fit": 1}), ([], {}))

    def open_row(self, **changes):
        return {"id": "open-7", "kind": "open", "story": self.write["story"], "plan": ["Ana finds a key", "The door opens"],
                "request": "a story about a key that opens the sky, 100 to 200 words",
                "constraints": {"word_min": 100, "word_max": 200, "required_terms": ["key"], "exact_term_counts": {},
                                "forbidden_terms": []}, "fit": .2, "logic": .1} | changes

    def test_open_answers_keep_their_own_request_and_plan(self):
        items, reasons = self.keep(self.open_row())
        self.assertEqual(reasons, {"answers": 1, "kept_open": 1})
        self.assertEqual((items[0]["request"], items[0]["events"], items[0]["story"]),
                         (self.open_row()["request"], ["Ana finds a key", "The door opens"], self.write["story"]))

    def test_open_answers_are_left_out_for_the_same_reasons(self):
        story = self.write["story"]
        for reason, rows, options in (
                ("request", [self.open_row(request="a zebra with an umbrella")], {}),
                ("near_duplicate_of_validation", [self.open_row()], {"held_out": [story.replace("red", "blue")]}),
                ("dropped", [self.open_row()], {"dropped": {"open-7"}}),
                ("open", [{"id": "x", "kind": "open", "failed": "open"}], {}),
                ("exact_duplicate", [self.open_row(), self.open_row(id="open-8")], {})):
            with self.subTest(reason):
                items, reasons = self.keep(*rows, **options)
                self.assertEqual((reasons[reason], len(items)), (1, len(rows) - 1))

    def test_an_open_answer_is_trained_with_its_own_words_and_plan(self):
        tokenizer = train_tokenizer([self.write["story"], self.open_row()["request"], "Ana finds a key; The door opens"], 400)
        item, = self.keep(self.open_row())[0]
        for form, tail in (("story", ""), ("plan", f"{PLAN} Ana finds a key; The door opens.")):
            with self.subTest(form):
                document, claims = helper_document(item, form, random.Random(1), tokenizer, lambda q, s, rng: (q, s))
                middle, end = document.index(STORY), document.index(END)
                self.assertEqual(tokenizer.decode(document[1:middle]), self.open_row()["request"] + tail)
                self.assertEqual(tokenizer.decode(document[middle + 1:end]), self.write["story"])
                self.assertEqual(claims, {"word_min": 100, "word_max": 200, "required_terms": ["key"]})


class BuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = root = Path(temporary.name)
        cls.rows = answers()
        stories = [make_story(random.Random(f"base {number}"), "\n\n") for number in range(1500)]
        requests = [f"Write a story of 100-200 words.\nPlan: {row['id']} idea" for row in cls.rows]
        tokenizer = cls.tokenizer = train_tokenizer([*stories, *requests, *EVENTS], 560)
        base = root / "base"
        base.mkdir()
        tokenizer.save(base / "tokenizer.json")
        files = {"tokenizer.json": {"sha256": digest(base / "tokenizer.json")}}
        for name, part in (("train-0", stories[:700]), ("train-1", stories[700:1400]), ("val-tiny", stories[1400:1450]),
                           ("val-simple", stories[1450:])):
            rows = np.stack(list(pack([tokenizer.document(story, "An old request") for story in part]))).astype("<u2")
            rows.tofile(base / f"{name}.bin")
            files[f"{name}.bin"] = {"sha256": digest(base / f"{name}.bin"), "rows": len(rows),
                                    "target_tokens": int(np.count_nonzero(rows[:, 1:])), "text_bytes": 5}
            if name.startswith("val"):
                (base / f"{name}.jsonl").write_text("".join(json.dumps({"story": story}) + "\n" for story in part))
                files[f"{name}.jsonl"] = {"sha256": digest(base / f"{name}.jsonl")}
        (base / "manifest.json").write_text(json.dumps({"schema": "storygpt-data-v1", "vocab_size": 560, "files": files}))
        (root / "helper.jsonl").write_text("".join(json.dumps(row) + "\n" for row in cls.rows))
        (root / "embargo.json").write_text('[{"topic": "zebra", "constraint": "umbrella"}]')
        for form in ("story", "plan"):
            cls.build(form, form)

    @classmethod
    def build(cls, form, out, **changes):
        options = {"fit": .9, "passes": 2, "demands": 90, "old-share": .5} | changes
        main(["--base", str(cls.root / "base"), "--helper", str(cls.root / "helper.jsonl"), "--form", form, "--embargo",
              str(cls.root / "embargo.json"), digest(cls.root / "embargo.json"), "--out", str(cls.root / out),
              *(part for name, value in options.items() for part in (f"--{name}", str(value)))])

    def documents(self, out, number):
        """[(request text, story text)] of the rows that are not in the original file, and the count of old rows."""
        old = {row.tobytes() for row in np.fromfile(self.root / f"base/train-{number}.bin", "<u2").reshape(-1, ROW)}
        rows = np.fromfile(self.root / out / f"train-{number}.bin", "<u2").reshape(-1, ROW)
        new = [row.tolist() for row in rows if row.tobytes() not in old]
        found = []
        for row in new:
            while row and row[0]:
                self.assertEqual(row[0], REQUEST)
                middle, end = row.index(STORY), row.index(END)
                found.append((self.tokenizer.decode(row[1:middle]), self.tokenizer.decode(row[middle + 1:end])))
                row = row[end + 1:]
        return found, len(rows) - len(new), len(new)

    def test_the_trainer_accepts_the_folder(self):
        for out in ("story", "plan"):
            manifest, _ = verify_data(self.root / out, 560)
            self.assertEqual(manifest["answers"]["kept_read"] + manifest["answers"]["kept_write"], 60)
            for name in ("tokenizer.json", "val-tiny.bin", "val-simple.bin"):
                self.assertEqual((self.root / out / name).read_bytes(), (self.root / "base" / name).read_bytes())

    def test_every_helper_story_has_its_own_request_once_per_pass(self):
        own = {row["story"]: row for row in self.rows}
        wordings = []
        for number in (0, 1):
            found, old, new = self.documents("story", number)
            self.assertEqual(old, new)
            helper = [(request, story) for request, story in found if story in own]
            self.assertEqual(len({story for _, story in helper}), 60)
            self.assertEqual((len(helper), len(found)), (60, 150))
            wordings.append(dict((story, request) for request, story in helper))
            for request, story in found:
                rules = constraints_from_request(request)
                self.assertTrue(check_story(story, rules)["passed"], request)
                if story in own:
                    row = own[story]
                    self.assertIn(f"idea {row['id'][5:]} please", request.lower())
                    self.assertNotIn("must be out", request)
                    self.assertNotIn("Plan:", request)
                    if row["kind"] == "write":
                        self.assertIn(row["spec"]["terms"][0], request)
                else:
                    self.assertTrue(rules["required_terms"], request)
        self.assertGreater(sum(wordings[0][story] != wordings[1][story] for story in own), 30)

    def test_the_arms_differ_only_in_the_plan(self):
        plain, planned = (sorted(self.documents(out, 0)[0], key=lambda pair: pair[1]) for out in ("story", "plan"))
        own = {row["story"]: row for row in self.rows}
        for (request, story), (with_plan, same) in zip(plain, planned, strict=True):
            self.assertEqual(story, same)
            tail = f"{PLAN} {'; '.join(own[story]['events'])}." if story in own else ""
            self.assertEqual(with_plan, request + tail)

    def test_the_marker_that_opens_a_plan_has_the_same_tokens_in_training_and_generation(self):
        for request in ("Write a story", "Tell me one.", "is it 100 words?", 'use "kite"'):
            opened = self.tokenizer.encode(request + PLAN)
            whole = self.tokenizer.encode(f"{request}{PLAN} {'; '.join(EVENTS)}.")
            self.assertEqual(whole[:len(opened)], opened)

    def test_same_input_gives_the_same_folder(self):
        self.build("story", "again")
        self.assertEqual((self.root / "again/manifest.json").read_text(), (self.root / "story/manifest.json").read_text())

    def test_more_passes_than_original_files(self):
        self.build("story", "three", passes=3)
        self.assertEqual(verify_data(self.root / "three", 560)[0]["passes"], 3)
        first, third = (np.fromfile(self.root / f"three/train-{number}.bin", "<u2").reshape(-1, ROW) for number in (0, 2))
        self.assertFalse({row.tobytes() for row in first} == {row.tobytes() for row in third})

    def test_swapped_words_change_the_chosen_share_and_stay_true(self):
        self.build("story", "none", **{"copy-share": 0})
        self.assertEqual((self.root / "none/train-0.bin").read_bytes(), (self.root / "story/train-0.bin").read_bytes())
        plain = {story for _, story in self.documents("story", 0)[0]}
        shares = []
        for share in (.5, 1):
            self.build("story", f"copy-{share}", **{"copy-share": share})
            found, old, new = self.documents(f"copy-{share}", 0)
            self.assertEqual((old, len(found)), (new, 150))
            changed = [(request, story) for request, story in found if story not in plain]
            for request, story in changed:
                self.assertTrue(check_story(story, constraints_from_request(request))["passed"], request)
                self.assertTrue(set(re.findall("[a-z]{4,}", request.lower())) & set(re.findall("[a-z]{4,}", story.lower())))
            manifest, _ = verify_data(self.root / f"copy-{share}", 560)
            self.assertEqual(manifest["requests"]["train-0.bin"]["swapped"], len(changed))
            shares.append(len(changed))
        self.assertGreater(shares[0], 30)
        self.assertGreater(shares[1], 1.6 * shares[0])

    def test_without_old_rows(self):
        self.build("story", "new-only", **{"old-share": 0})
        found, old, _ = self.documents("new-only", 0)
        self.assertEqual((old, len(found)), (0, 150))

    def test_a_changed_base_file_is_refused(self):
        path = self.root / "base/val-tiny.jsonl"
        good = path.read_text()
        try:
            path.write_text(good + "\n".join(['{"story": "x"}', ""]))
            with self.assertRaisesRegex(ValueError, "val-tiny.jsonl"):
                self.build("story", "refused")
            self.assertFalse((self.root / "refused").exists())
        finally:
            path.write_text(good)


if __name__ == "__main__":
    unittest.main()
