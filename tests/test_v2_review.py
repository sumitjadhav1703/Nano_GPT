import csv
import hashlib
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import storygpt.review as review


def words(count, name):
    return f"{name} went home. " + " ".join(f"w{i}" for i in range(count - 4)) + " end."


def request(number):
    return {"id": number, "seed": 100 + number, "stratum": "ab"[number % 2], "request": f"A story about a fox named Pip {number}.",
            "constraints": {"word_min": 100, "word_max": 200, "required_terms": ["Pip"]}}


class Review(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name)
        self.rows = [request(number) for number in range(4)]
        # Request 0 passes at once, 1 passes on attempt 2, 2 never passes, 3 passes but never ends.
        texts = {0: [words(120, "Pip")] * 3, 1: [words(120, "Tom"), words(90, "Pip"), words(150, "Pip")],
                 2: [words(120, "Tom")] * 3, 3: [words(120, "Pip")] * 3}

        def fake(model, tokenizer, text, sampler, seed, samples):
            number = seed - 100
            return [types.SimpleNamespace(text=item, stop_reason="length" if number == 3 else "end")
                    for item in texts[number][:samples]]
        with mock.patch.object(review, "generate", fake):
            self.results = review.attempt(None, None, self.rows, None, 3, progress=lambda *_, **__: None)
        self.controls = [{"id": "real-1", "request": "A real one", "story": words(110, "Sam")}]

    def test_single_and_system_results_are_separate(self):
        self.assertEqual([row["chosen"] for row in self.results], [0, 2, 0, 0])
        summary = review.summarize(self.results)
        self.assertEqual(summary["single_attempt"]["automatic_pass"], 1)
        self.assertEqual(summary["system"]["automatic_pass"], 2)
        self.assertEqual(summary["all_attempts"]["stories"], 12)

    def export(self):
        out = self.path / "blind"
        review.export_blind(out, self.rows, self.results, self.controls, seed=5)
        with (out / "blind.csv").open(newline="") as stream:
            return list(csv.DictReader(stream)), json.loads((out / "key.json").read_text())

    def test_blind_file_hides_the_source(self):
        table, key = self.export()
        self.assertEqual(len(table), 6)  # 4 single, 1 different system choice, 1 control
        self.assertEqual(set(table[0]), {"item", "request", "story", *review.SCORE_FIELDS})
        self.assertFalse({"single", "system", "control"} & {value for row in table for value in row.values()})
        self.assertEqual(sorted(entry["arm"] for entry in key.values()), ["control"] + ["single"] * 4 + ["system"])

    def write_scores(self, name, table, **changes):
        path = self.path / name
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=table[0])
            writer.writeheader()
            for row in table:
                writer.writerow(row | {"adherence": 2, "resolution": 2, "severe_repetition": 0} | changes.get(row["item"], {}))
        return path

    def test_score_needs_both_reviewers_and_the_checks(self):
        table, key = self.export()
        first = self.write_scores("a.csv", table)
        outcome = review.score([first, self.write_scores("b.csv", table)], key, self.results)
        self.assertEqual((outcome["single_attempt"], outcome["system"], outcome["controls"]), (1, 2, 1))
        self.assertEqual(outcome["system_by_stratum"], {"a": [1, 2], "b": [1, 2]})
        item = next(name for name, entry in key.items() if entry == {"arm": "single", "id": 0})
        for change in ({"adherence": 1}, {"resolution": 1}, {"severe_repetition": 1}):
            second = self.write_scores("b.csv", table, **{item: change})
            outcome = review.score([first, second], key, self.results)
            self.assertEqual((outcome["single_attempt"], outcome["system"]), (0, 1), change)

    def test_score_rejects_gaps(self):
        table, key = self.export()
        for bad in ("", "3", "01", "x"):
            with self.assertRaises(ValueError):
                review.score([self.write_scores("a.csv", table, **{"001": {"adherence": bad}})], key, self.results)
        with self.assertRaises(ValueError):
            review.score([self.write_scores("a.csv", table[1:])], key, self.results)

    def test_requests_are_pinned(self):
        path = self.path / "requests.json"
        path.write_text(json.dumps(self.rows))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(review.load_requests(path, digest), self.rows)
        path.write_text(json.dumps(self.rows + self.rows[:1]))
        with self.assertRaises(ValueError):
            review.load_requests(path, digest)
        with self.assertRaises(ValueError):
            review.load_requests(path, hashlib.sha256(path.read_bytes()).hexdigest())



class ComparisonTests(unittest.TestCase):
    def test_range_matches_published_values(self):
        for passed, count, low, high in ((30, 60, .377, .623), (0, 10, 0, .278), (10, 10, .722, 1), (81, 263, .2553, .3662)):
            found = review.pass_range(passed, count)
            self.assertAlmostEqual(found[0], low, 3)
            self.assertAlmostEqual(found[1], high, 3)

    def test_paired_comparison_counts_only_changes(self):
        old = {number: number < 4 for number in range(20)}
        new = {number: 2 <= number < 14 for number in range(20)}
        found = review.compare(old, new)
        self.assertEqual((found["gained"], found["lost"]), (10, 2))
        self.assertAlmostEqual(found["p"], 2 * (66 + 12 + 1) / 4096)
        self.assertEqual(review.compare(old, old), {"gained": 0, "lost": 0, "p": 1.0})
        self.assertEqual(review.compare({1: True, 2: False}, {1: False, 2: True})["p"], 1.0)
        with self.assertRaises(ValueError):
            review.compare(old, {1: True})


if __name__ == "__main__":
    unittest.main()
