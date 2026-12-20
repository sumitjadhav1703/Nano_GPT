import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "nanogpt"), str(ROOT / "notebooks")]

from model import EXPECTED, build_model
import review_story_v1 as review
from story_generation import END_BYTES, LIVE_LEGACY_SHA256, STORY_CONTEXT, generate_legacy, generate_story, load_checkpoint
from train import SEED
from train_story import PROFILES, STORY_END, encode_record, learned_weights


CPU = torch.device("cpu")


class ScriptedModel:
    """Produce a known byte stream and record exactly what was forwarded."""

    def __init__(self, reply):
        self.reply = reply
        self.inputs = []

    def __call__(self, tokens):
        self.inputs.append(bytes(tokens[0].tolist()))
        logits = torch.full((1, 1, 256), float("-inf"))
        logits[0, 0, self.reply[len(self.inputs) - 1]] = 0
        return logits, None


class StoryGenerationTests(unittest.TestCase):
    def test_exact_marker_does_not_render_and_context_does_not_roll(self):
        prefix = "é" + "a" * (STORY_CONTEXT - len(END_BYTES) - 3)
        training_record, _ = encode_record(prefix + "Hi", "pretrain", STORY_CONTEXT)
        self.assertEqual(len(training_record), STORY_CONTEXT + 1)
        model = ScriptedModel(b"Hi" + END_BYTES + b"never emitted")
        result = generate_story(model, prefix, CPU, 2, STORY_CONTEXT)
        self.assertEqual(result.text, "Hi")
        self.assertEqual(result.raw, b"Hi" + END_BYTES)
        self.assertEqual(result.stop_reason, "end_marker")
        self.assertEqual(result.byte_cap, len(result.raw))
        self.assertEqual(model.inputs[0], prefix.encode())
        self.assertEqual(model.inputs[-1], prefix.encode() + result.raw[:-1])
        self.assertEqual(max(map(len, model.inputs)), STORY_CONTEXT)

    def test_full_context_prefix_predicts_once_and_overlong_prefix_is_rejected(self):
        model = ScriptedModel(b"xy")
        result = generate_story(model, "a" * STORY_CONTEXT, CPU, 2, 2)
        self.assertEqual((result.raw, result.byte_cap, result.stop_reason), (b"x", 1, "context_limit"))
        self.assertEqual(model.inputs, [b"a" * STORY_CONTEXT])
        rejected = generate_story(model, "a" * (STORY_CONTEXT + 1), CPU, 2, 2)
        self.assertEqual((rejected.raw, rejected.byte_cap, rejected.stop_reason), (b"", 0, "prompt_context_limit"))
        self.assertEqual(len(model.inputs), 1)

    def test_stop_reason_and_utf8_diagnostics(self):
        model = ScriptedModel(b"\xff\xe2\x82")
        capped = generate_story(model, "a" * (STORY_CONTEXT - 2), CPU, 2, 5)
        self.assertEqual(capped.stop_reason, "context_limit")
        self.assertEqual((capped.malformed_sequences, capped.truncated_bytes), (1, 2))
        self.assertIsNone(capped.text)
        marked = generate_story(ScriptedModel(b"\xe2\x82" + END_BYTES), "Once", CPU, 2, 30)
        self.assertEqual((marked.malformed_sequences, marked.truncated_bytes), (0, 2))
        self.assertIsNone(marked.text)
        incomplete = generate_story(ScriptedModel(b"Only\n<END_STORY"), "Once", CPU, 2, 15)
        self.assertEqual(incomplete.stop_reason, "byte_limit")
        self.assertEqual(incomplete.text, "Only\n<END_STORY")
        chatter = generate_story(ScriptedModel(b"Sure! Here's your story." + END_BYTES), "Once", CPU, 2, 60)
        self.assertTrue(chatter.assistant_chatter)
        self.assertIsNone(chatter.text)

    def test_original_sampler_is_locally_seeded(self):
        class UniformModel:
            def __call__(self, tokens):
                return torch.zeros((1, 1, 256)), None

        torch.manual_seed(29)
        expected = bytes(torch.multinomial(torch.full((1, 256), 1 / 256), 1).item() for _ in range(12))
        torch.manual_seed(3)
        result = generate_story(UniformModel(), "Once", CPU, 29, 12)
        self.assertEqual(result.raw, expected)
        with self.assertRaisesRegex(ValueError, "original"):
            generate_story(UniformModel(), "Once", CPU, 29, 12, sampler="bounded")

    def test_allowlisted_legacy_format_uses_historical_128_byte_rolling_path(self):
        request = "a" * 230
        model = ScriptedModel(b"x" * 128)
        result = generate_legacy(model, request, CPU, 2, mode="sft")
        self.assertEqual(model.inputs[0], f"Continue: {request}\nStory:".encode())
        self.assertEqual(len(model.inputs[-1]), 256)
        self.assertEqual(result.raw, b"x" * 128)
        self.assertEqual(result.stop_reason, "byte_limit")
        base = ScriptedModel(b"x" * 128)
        generate_legacy(base, request, CPU, 2, mode="gpt")
        self.assertEqual(base.inputs[0], request.encode())

    def test_compact_checkpoint_validation_regenerates_masks(self):
        config = PROFILES["small"]
        model = build_model(config, CPU)
        weights = learned_weights(model)
        mask_names = set(dict(model.named_buffers()))
        del model
        self.assertTrue(mask_names)
        checkpoint = {
            "format": "story-v1", "mode": "pretrain", "profile": "small", "config": config,
            "source_sha256": EXPECTED["gpt.py"][0], "story_end": STORY_END, "seed": SEED,
            "step": 1, "target_bytes": 20, "weights": weights,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.pt"

            def save(value):
                torch.save(value, path)
                return hashlib.sha256(path.read_bytes()).hexdigest()

            digest = save(checkpoint)
            loaded, info = load_checkpoint(path, digest, CPU)
            self.assertEqual(info["sha256"], digest)
            for name, mask in loaded.named_buffers():
                self.assertIn(name, mask_names)
                self.assertEqual(mask.shape, (STORY_CONTEXT, STORY_CONTEXT))
                self.assertEqual((mask[0, 0].item(), mask[0, -1].item(), mask[-1, 0].item()), (1, 0, 1))
            del loaded
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_checkpoint(path, "0" * 64, CPU)
            with self.assertRaisesRegex(ValueError, "compact inference"):
                load_checkpoint(path, save(checkpoint | {"optimizer": {}}), CPU)
            with self.assertRaisesRegex(ValueError, "configuration"):
                load_checkpoint(path, save(checkpoint | {"config": dict(config, block_size=256)}), CPU)
            with self.assertRaisesRegex(ValueError, "learned parameters"):
                load_checkpoint(path, save(checkpoint | {"weights": {"wrong": torch.zeros(1)}}), CPU)


class StoryReviewTests(unittest.TestCase):
    def test_constraint_counts_are_normalized_and_use_whole_terms(self):
        text = (("leaf " * 97) + "Mira MIRA lighthouse.\n\nMirage.").replace("lighthouse", "light house")
        checks = review.check_constraints(text, {
            "word_min": 100, "word_max": 200, "required_terms": ["mira", "light house"],
            "exact_term_counts": {"mira": 2}, "paragraph_count": 2,
        })
        self.assertEqual(checks["word_count"], 102)
        self.assertEqual(checks["term_counts"], {"mira": 2, "light house": 1})
        self.assertTrue(checks["terms_met"] and checks["word_budget_met"] and checks["paragraph_count_met"])

    def test_completion_entry_point_writes_shuffled_rows_and_receipts(self):
        openings = [
            {"id": 1, "opening": "The first", "seed": 1},
            {"id": 2, "opening": "The other", "seed": 2},
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "openings.json"
            inputs.write_text(json.dumps(openings))
            digest = hashlib.sha256(inputs.read_bytes()).hexdigest()
            args = SimpleNamespace(
                model=[("first", root / "a.pt"), ("second", root / "b.pt")],
                model_sha256=[("first", "a" * 64), ("second", "b" * 64)],
                phase="dev", completion_openings=inputs, openings_sha256=digest,
                max_new_bytes=32, out=root / "review",
            )
            seen = []

            def fixture_generation(model, prefix, device, seed, cap):
                seen.append((prefix, seed))
                return generate_story(ScriptedModel(model + END_BYTES), prefix, device, seed, cap)

            def fixture_checkpoint(path, digest, device):
                return b" " + path.stem.encode(), {"format": "story-v1", "mode": "pretrain", "sha256": digest}

            with patch.object(review, "load_checkpoint", fixture_checkpoint), patch.object(review, "generate_story",
                                                                                          fixture_generation):
                review.run(args, CPU)
                with self.assertRaisesRegex(ValueError, "fresh output"):
                    review.run(args, CPU)

            self.assertEqual(seen, [("The first", 1), ("The other", 2)] * 2)
            metrics = json.loads((args.out / "metrics.json").read_text())
            raw = json.loads((args.out / "raw.json").read_text())
            keys = json.loads((args.out / "answer-key.json").read_text())
            with (args.out / "blind-review.csv").open(newline="") as stream:
                blind = list(csv.DictReader(stream))
            self.assertEqual(metrics["input_sha256"], digest)
            self.assertEqual(metrics["models"]["first"]["valid_marked_completion"], 2)
            self.assertEqual(metrics["models"]["first"]["valid_marked_completion_in_word_budget"], 0)
            self.assertEqual(raw["first"][0]["whole_story_words"], 3)
            self.assertEqual(bytes.fromhex(raw["first"][0]["raw_hex"]), b" a" + END_BYTES)
            for name in ("blind-review.csv", "answer-key.json", "raw.json"):
                self.assertEqual(metrics["output_sha256"][name],
                                 hashlib.sha256((args.out / name).read_bytes()).hexdigest())
            for index, row in enumerate(blind):
                self.assertEqual(set(row), {"id", "opening", "A", "B"})
                for alias, model in keys[row["id"]].items():
                    self.assertEqual(row[alias], raw[model][index]["text"])

    def test_final_review_checks_both_arms_before_any_prompt_access(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(
                model=[("candidate", root / "candidate.pt")], model_sha256=[("candidate", "c" * 64)],
                phase="final", completion_openings=None, prompts=root / "unread-final.json",
                openings_sha256=None, max_new_bytes=STORY_CONTEXT, out=root / "review",
            )
            with patch.object(review, "load_inputs", side_effect=RuntimeError("inputs would be opened")) as read:
                with self.assertRaisesRegex(ValueError, "requires one pinned"):
                    review.run(args, CPU)
                args.model += [("live", root / "live.pt")]
                args.model_sha256 += [("live", LIVE_LEGACY_SHA256)]
                with patch.object(review, "load_checkpoint", return_value=(
                        object(), {"format": "story-v1", "mode": "pretrain", "sha256": "c" * 64})):
                    with self.assertRaisesRegex(ValueError, "arms must be"):
                        review.run(args, CPU)
                read.assert_not_called()
                checkpoint_results = [
                    (object(), {"format": "story-v1", "mode": "sft", "sha256": "c" * 64}),
                    (object(), {"format": "legacy-256", "mode": "gpt", "sha256": LIVE_LEGACY_SHA256}),
                ]
                with patch.object(review, "load_checkpoint", side_effect=checkpoint_results):
                    with self.assertRaisesRegex(RuntimeError, "inputs would be opened"):
                        review.run(args, CPU)
                read.assert_called_once()


if __name__ == "__main__":
    unittest.main()
