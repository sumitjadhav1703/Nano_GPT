"""Checkpoint publication regressions without training or a GPU."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nanogpt"))
import train


class CheckpointTests(unittest.TestCase):
    signature = {"mode": "gpt", "size": "large"}

    def checkpoint(self, step, history):
        weights = {"fixture": torch.tensor([step])}
        best_loss = min(entry["validation_loss"] for entry in history)
        best = dict(self.signature, step=step, weights=weights)
        last = dict(signature=self.signature, step=step, weights=weights,
                    history=history, best=best_loss)
        return best, last

    def load_pair(self, folder):
        return tuple(torch.load(path, map_location="cpu", weights_only=True)
                     for path in train.checkpoint_paths(folder))

    def test_interruption_before_pointer_preserves_committed_pair(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            first = [{"step": 10, "validation_loss": 2.0}]
            best, last = self.checkpoint(10, first)
            published_best = train.commit_checkpoint(folder, last, best, None)
            pointer = (folder / "checkpoint.json").read_bytes()

            later = [*first, {"step": 20, "validation_loss": 1.0}]
            best, last = self.checkpoint(20, later)
            original_replace = Path.replace

            def interrupt_pointer(temporary, target):
                if target == folder / "checkpoint.json":
                    raise OSError("interrupted before pointer replacement")
                return original_replace(temporary, target)

            with patch.object(Path, "replace", interrupt_pointer):
                with self.assertRaisesRegex(OSError, "interrupted"):
                    train.commit_checkpoint(folder, last, best, published_best)

            self.assertEqual((folder / "checkpoint.json").read_bytes(), pointer)
            recovered_best, recovered_last = self.load_pair(folder)
            self.assertEqual((recovered_best["step"], recovered_last["step"]), (10, 10))
            train.validate_pair(recovered_best, recovered_last, self.signature)

            published_best = train.commit_checkpoint(folder, last, best, published_best)
            later = [*later, {"step": 30, "validation_loss": 1.5}]
            _, last = self.checkpoint(30, later)
            train.commit_checkpoint(folder, last, None, published_best)
            recovered_best, recovered_last = self.load_pair(folder)
            self.assertEqual((recovered_best["step"], recovered_last["step"]), (20, 30))
            train.validate_pair(recovered_best, recovered_last, self.signature)

    def test_legacy_best_is_rejected_if_it_is_ahead_of_last(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            first = [{"step": 10, "validation_loss": 2.0}]
            best, last = self.checkpoint(10, first)
            torch.save(best, folder / "best.pt")
            torch.save(last, folder / "last.pt")
            train.validate_pair(*self.load_pair(folder), self.signature)

            later = [*first, {"step": 20, "validation_loss": 1.0}]
            newer_best, _ = self.checkpoint(20, later)
            torch.save(newer_best, folder / "best.pt")
            with self.assertRaisesRegex(ValueError, "Inconsistent best and last"):
                train.validate_pair(*self.load_pair(folder), self.signature)


if __name__ == "__main__":
    unittest.main()
