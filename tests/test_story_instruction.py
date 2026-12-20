"""Exercise the private instruction-pair CLI with tiny synthetic inputs."""

import contextlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
import prepare_story_instruction as tool


def passage(character, item, place, ending="Everyone went home safely."):
    scene = (f"{character} set the {item} beside the {place} and waited for the evening rain to clear. "
             f"When the air warmed up, {character} found room by the {place} to mend the {item}. ")
    return scene * 4 + ending


def source_document(character, item, place):
    story = passage(character, item, place)
    return f"Story:\n{story}\n\nSummary: {character} fixes the {item} by the {place}."


class StoryInstructionTests(unittest.TestCase):
    def test_exact_delimiter_parsing_and_metadata_boundaries(self):
        tale = passage("Lina", "kite", "gate")
        first = f"Words: kite, gate\nSentence: Lina finds room to work.\nStory: {tale}"
        second = source_document("Tom", "ladder", "tower")
        with TemporaryDirectory() as location:
            source = Path(location) / "source.txt"
            source.write_text(first + tool.DELIMITER + second + tool.DELIMITER, encoding="utf-8")
            self.assertEqual(list(tool.documents(source, chunk_size=3)), [first, second])

        self.assertEqual(tool.instruct_fields(first)["story"], tale)
        self.assertEqual(tool.instruct_fields(second)["summary"], "Tom fixes the ladder by the tower.")
        self.assertTrue(tool.instruct_fields(first.replace("Sentence:", "Random sentence:")))
        self.assertFalse(tool.instruct_fields("Summary: An extra summary.\n" + second))
        self.assertFalse(tool.instruct_fields(first + "\nWords: there"))
        self.assertFalse(tool.instruct_fields(first + " Summary: ambiguous inline metadata."))
        self.assertFalse(tool.instruct_fields(first + "\nStory: Another story."))

    def test_requests_claim_only_checked_constraints(self):
        text = "A pirate guards the lighthouse and thinks about friendship."
        tokens = tool.normalized_story(text)
        key = tool.identity(tokens)
        ask, kind = tool.simple_request({"topic": "pirates", "theme": "friendship"}, key, tokens)
        self.assertEqual(kind, "topic_and_theme")
        self.assertIn("pirates", ask)
        self.assertIn("friendship", ask)
        self.assertEqual(tool.simple_request({"topic": "light"}, key, tokens), (None, None))
        ask, kind = tool.simple_request({"topic": "pirates", "theme": "courage"}, key, tokens)
        self.assertEqual(kind, "topic")
        self.assertNotIn("courage", ask)
        ask, kind = tool.tiny_request({"story": text, "words": "pirate, light, lighthouse"}, key, tokens)
        self.assertEqual(kind, "words")
        self.assertIn('"lighthouse"', ask)
        self.assertNotIn('"light"', ask)

    def test_cli_freezes_isolated_pairs_and_records_exclusions(self):
        with TemporaryDirectory() as location:
            folder = Path(location)
            validation = folder / "valid.txt"
            training = folder / "train.txt"
            protected = folder / "protected.jsonl"
            groups = folder / "groups.json"
            embargo = folder / "embargo.json"
            out = folder / "corpus"
            holdout_story = passage("Sana", "cup", "well")
            must_exclude = passage("Pia", "boat", "river")
            earlier = passage("Lina", "kite", "gate")
            too_long_bytes = " ".join(["é" * 10] * 100) + "."
            validation.write_text(source_document("Sana", "cup", "well"), encoding="utf-8")
            training.write_text(tool.DELIMITER.join([
                f"Words: kite, gate\nStory: {earlier.upper()}",
                f"Words: kite, gate\nStory: {earlier.replace('evening', 'morning', 1)}",
                f"Words: boat, river\nStory: {must_exclude}",
                f"Words: cup, well\nStory: {holdout_story}",
                source_document("Zulu", "flag", "shelf"),
            ]), encoding="utf-8")
            protected.write_text(json.dumps(earlier) + "\n", encoding="utf-8")
            groups.write_text(json.dumps({"training": ["history"], "validation": []}), encoding="utf-8")
            embargo.write_text(json.dumps([{"topic": ["canoe", "boat"], "constraint": "river"}]), encoding="utf-8")
            validation_rows = [
                {"generation_id": "one-1", "story": holdout_story, "topic": "well"},
                {"generation_id": "history-1", "story": passage("Abe", "garden", "barn"), "topic": "garden"},
                {"generation_id": "too-big-1", "story": too_long_bytes, "topic": "garden"},
                {"generation_id": "valid-1", "story": passage("Dana", "bell", "tower"), "topic": "bell"},
            ]
            train_rows = [
                {"generation_id": "valid-2", "story": passage("Jim", "rope", "orchard"), "topic": "rope"},
                {"generation_id": "train-1", "story": passage("Hans", "clock", "market"), "topic": "clock"},
            ]
            digest = tool.file_sha256
            hashes = {"train": digest(training), "validation": digest(validation)}
            counts = dict.fromkeys(tool.COUNTS, dict.fromkeys(tool.SOURCES, 1))
            argv = ["prepare_story_instruction.py",
                    "--instruct-train", str(training), "--instruct-train-sha256", hashes["train"],
                    "--instruct-validation", str(validation), "--instruct-validation-sha256", hashes["validation"],
                    "--protected", str(protected), digest(protected),
                    "--protected-simple-groups", str(groups), digest(groups),
                    "--embargo", str(embargo), digest(embargo), "--out", str(out)]

            def rows(source, purpose):
                self.assertEqual(source, "simple")
                return {"held_out": validation_rows, "training": train_rows}[purpose]

            with (patch.object(tool, "INSTRUCT_SHA256", hashes), patch.object(tool, "COUNTS", counts),
                  patch.object(tool, "source_rows", side_effect=rows), patch.object(sys, "argv", argv),
                  contextlib.redirect_stdout(io.StringIO())):
                tool.main()
                with self.assertRaises(FileExistsError):
                    tool.main()

            manifest = json.loads((out / "manifest.json").read_bytes())
            self.assertEqual(manifest["source_counts"], counts)
            self.assertEqual(manifest["embargo_sha256"], digest(embargo))
            self.assertEqual(manifest["exclusion_stats"]["train"]["tiny-instruct"],
                             {"rows_read": 5, "exact_duplicate": 2, "near_duplicate": 1,
                              "excluded_embargo": 1, "accepted": 1})
            self.assertEqual(manifest["exclusion_stats"]["train"]["simple"]["excluded_generation_group"], 1)
            self.assertEqual(manifest["exclusion_stats"]["validation"]["simple"]["excluded_generation_group"], 1)
            self.assertIn("unsupported_instruction", manifest["exclusion_stats"]["validation"]["simple"])
            group_manifest = json.loads((out / "simple-groups.json").read_bytes())
            self.assertEqual(group_manifest, {"training": ["train"], "validation": ["valid"]})
            self.assertEqual(tool.group_file(out / "simple-groups.json"), {"train", "valid"})
            for split in counts:
                output = out / f"{split}.jsonl"
                spec = manifest["splits"][split]
                self.assertEqual(spec["sha256"], digest(output))
                records = [json.loads(line) for line in output.read_bytes().splitlines()]
                self.assertEqual(len(records), spec["stories"])
                for pair in records:
                    self.assertEqual(pair.keys(), {"request", "story"})
                    self.assertTrue(pair["story"].endswith("Everyone went home safely."))
                    self.assertNotIn("Summary:", pair["story"])

    def test_context_measured_in_full_utf8_bytes_without_truncation(self):
        tale = " ".join(["é" * 9] * 99 + ["moon"]) + "."
        stats = tool.Counter()
        rows = iter([{"generation_id": "g-1", "story": tale, "topic": "moon"}])
        with self.assertRaisesRegex(ValueError, "only 0/1 eligible"):
            list(tool.eligible("simple", "train", 1, rows, tool.PrefixMatches(), set(), set(), (),
                               stats, tool.Counter()))
        self.assertEqual(stats["unsupported_context"], 1)

    def test_word_count_matches_review_on_hyphenated_and_numeric_words(self):
        common = " ".join(["one"] * 98)
        story = f"{common} long-lost."
        self.assertEqual(tool.story_error(story, tool.normalized_story(story)), "word_length")
        story = f"{common} long-lost 15."
        self.assertIsNone(tool.story_error(story, tool.normalized_story(story)))

    def test_generated_chatter_and_markdown_never_reach_story_targets(self):
        body = passage("Lina", "kite", "gate")
        self.assertIsNone(tool.story_error(body, tool.normalized_story(body)))
        for story in ("Sure! Here's a short story following your guidelines:\n\n" + body,
                      "Here is one possible story, but there are others.\n\n" + body,
                      "---\n\n" + body, "**S**ilently, " + body):
            with self.subTest(story=story[:30]):
                self.assertEqual(tool.story_error(story, tool.normalized_story(story)), "generated_chatter")

    def test_insufficient_or_unverified_inputs_leave_no_published_corpus(self):
        with TemporaryDirectory() as location:
            folder = Path(location)
            source = folder / "source.txt"
            source.write_text("Story: Incomplete fragment", encoding="utf-8")
            output = folder / "out"
            digest = tool.file_sha256(source)
            hashes = dict.fromkeys(tool.COUNTS, digest)
            entries = dict.fromkeys(tool.COUNTS, (source, digest))
            with self.assertRaisesRegex(ValueError, "pinned source"):
                tool.prepare(entries, [], [], None, output)
            with (patch.object(tool, "INSTRUCT_SHA256", hashes), patch.object(tool, "source_rows", return_value=[]),
                  self.assertRaisesRegex(ValueError, "only 0/250 eligible")):
                tool.prepare(entries, [], [], None, output)
            source.write_text("Story: Changed.", encoding="utf-8")
            with (patch.object(tool, "INSTRUCT_SHA256", hashes), self.assertRaisesRegex(ValueError, "SHA-256 mismatch")):
                tool.prepare(entries, [], [], None, output)
            self.assertFalse(output.exists())
            self.assertFalse(list(folder.glob(".story-instruction-*")))


if __name__ == "__main__":
    unittest.main()
