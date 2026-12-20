"""Whole-story data and checkpoint checks without optimizer updates."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nanogpt"))
from model import EXPECTED, build_model
from train_story import (CONFIG, POSITION, STORY_END, encode_record, learned_weights,
                         load_data, load_learned, make_batch, migrate_legacy, story_prompt)


class StoryTrainingTests(unittest.TestCase):
    def test_supervised_targets_keep_whole_utf8_story_and_terminal_marker(self):
        pair = {"request": "Write about the moon.", "story": "The moon lit Éva's path."}
        sample = encode_record(pair, "sft", 1536)
        smaller = encode_record({"request": "Write a story.", "story": "A cat slept."}, "sft", 1536)
        x, y, count = make_batch([sample, smaller], torch.device("cpu"))
        prefix_bytes = len(story_prompt(pair["request"]).encode())
        answer = (pair["story"] + STORY_END).encode()
        self.assertEqual(bytes(x[0].tolist()), sample[0][:-1])
        self.assertEqual(y[0, :prefix_bytes - 1].tolist(), [-100] * (prefix_bytes - 1))
        self.assertEqual(bytes(y[0, prefix_bytes - 1:].tolist()), answer)
        self.assertEqual(y[1, len(smaller[0]) - 1:].tolist(), [-100] * (len(sample[0]) - len(smaller[0])))
        self.assertEqual(count, int((y != -100).sum()))

    def test_rejects_truncation_and_reserved_markers(self):
        with self.assertRaisesRegex(ValueError, "does not fit"):
            encode_record("é" * 30, "pretrain", 32)
        with self.assertRaisesRegex(ValueError, "terminal marker"):
            encode_record("A story." + STORY_END, "pretrain", 1536)
        with self.assertRaisesRegex(ValueError, "Invalid story request"):
            encode_record({"request": "X\nStory: injected", "story": "A story."}, "sft", 1536)

    def test_data_refuses_checksum_mismatch(self):
        payload = b'"A cat slept."\n'
        with TemporaryDirectory() as location:
            folder = Path(location)
            spec = {"stories": 1, "sha256": hashlib.sha256(payload).hexdigest()}
            (folder / "manifest.json").write_text(json.dumps({"splits": dict.fromkeys(("train", "validation"), spec)}))
            for split in ("train", "validation"):
                (folder / f"{split}.jsonl").write_bytes(payload)
            _, training, validation = load_data(folder, "pretrain", 1536)
            self.assertEqual(training, validation)
            (folder / "validation.jsonl").write_bytes(b'"A bat slept."\n')
            with self.assertRaisesRegex(ValueError, "checksum|SHA-256"):
                load_data(folder, "pretrain", 1536)

    def test_warm_start_copies_learned_positions_and_rebuilds_masks(self):
        device = torch.device("cpu")
        old = build_model(CONFIG, device)
        extended = build_model(dict(CONFIG, block_size=264), device)
        suffix = extended.state_dict()[POSITION][256:].clone()
        checkpoint = {"step": 320_000, "weights": old.state_dict(),
                      "signature": {"config": CONFIG, "mode": "gpt", "source_sha256": EXPECTED["gpt.py"][0]}}
        migrate_legacy(extended, checkpoint, device)
        weights = learned_weights(extended)
        self.assertTrue(torch.equal(weights[POSITION][:256], old.state_dict()[POSITION]))
        self.assertTrue(torch.equal(weights[POSITION][256:], suffix))
        self.assertTrue(all(name.endswith(".tril") and tuple(mask.shape) == (264, 264)
                            for name, mask in extended.named_buffers()))
        load_learned(extended, weights)
        weights[POSITION] = weights[POSITION][:-1]
        with self.assertRaisesRegex(ValueError, "learned parameters"):
            load_learned(extended, weights)


if __name__ == "__main__":
    unittest.main()
