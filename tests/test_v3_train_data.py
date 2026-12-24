"""The trainer reads version 3 corpus folders and masks attention per document. CPU only, no optimizer step."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from storygpt import train
from storygpt.model import Config, StoryGPT, summed_loss
from storygpt.tokenizer import END, PAD

ROW = 9
TINY = Config(vocab_size=40, context=ROW - 1, width=16, layers=2, heads=2, kv_heads=1, hidden=24)
CPU = torch.device("cpu")


def write_corpus(folder, vocab=40):
    """A version 3 corpus folder in the layout storygpt.corpus writes."""
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    files = {"train-00000.bin": rng.integers(4, vocab, (6, ROW)), "train-00001.bin": rng.integers(4, vocab, (3, ROW)),
             "val-alpha.bin": rng.integers(4, vocab, (2, ROW))}
    records = {}
    for name, rows in files.items():
        rows = rows.astype("<u2")
        rows[:, 4] = END
        rows.tofile(folder / name)
        records[name] = {"sha256": hashlib.sha256(rows.tobytes()).hexdigest(), "rows": len(rows),
                         "tokens": int((rows != PAD).sum()), "documents": int((rows == END).sum())}
    (folder / "tokenizer.json").write_text("{}")
    manifest = {"schema": "storygpt-corpus-v3", "row": ROW,
                "tokenizer": {"sha256": hashlib.sha256(b"{}").hexdigest(), "vocab_size": vocab},
                "shards": {name: records[name] for name in files if name.startswith("train")},
                "validation": {"val-alpha.bin": records["val-alpha.bin"]}}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return manifest


class CorpusTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.data = Path(self.temp.name) / "data"
        self.manifest = write_corpus(self.data)

    def tearDown(self):
        self.temp.cleanup()

    def test_a_good_folder_is_accepted_and_opened(self):
        manifest, digest = train.verify_data(self.data, 40)
        self.assertEqual(digest, hashlib.sha256((self.data / "manifest.json").read_bytes()).hexdigest())
        passes, validation = train.open_data(self.data, manifest)
        self.assertEqual([rows.shape for rows in passes], [(6, ROW), (3, ROW)])
        self.assertEqual(list(validation), ["alpha"])
        self.assertEqual(validation["alpha"][0].shape, (2, ROW))
        self.assertIsNone(validation["alpha"][1])
        self.assertEqual(train.tokenizer_sha256(manifest), self.manifest["tokenizer"]["sha256"])
        self.assertEqual(train.data_shape(manifest), (ROW, 40, True))

    def test_a_changed_shard_is_refused(self):
        path = self.data / "train-00001.bin"
        data = bytearray(path.read_bytes())
        data[3] ^= 1
        path.write_bytes(bytes(data))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            train.verify_data(self.data, 40)

    def test_a_missing_or_short_file_is_refused(self):
        (self.data / "val-alpha.bin").unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            train.verify_data(self.data, 40)

    def test_tokens_outside_the_vocabulary_are_refused(self):
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            train.verify_data(self.data, 20)
        top = max(int(np.fromfile(self.data / name, "<u2").max()) for name in ("train-00000.bin", "train-00001.bin",
                                                                              "val-alpha.bin"))
        train.verify_data(self.data, top + 1)
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            train.verify_data(self.data, top)

    def test_a_shard_with_fewer_rows_than_listed_is_refused(self):
        path = self.data / "train-00000.bin"
        path.write_bytes(path.read_bytes()[:-ROW * 2])
        self.manifest["shards"]["train-00000.bin"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        (self.data / "manifest.json").write_text(json.dumps(self.manifest))
        with self.assertRaisesRegex(ValueError, "rows"):
            train.verify_data(self.data, 40)

    def test_version_2_folders_keep_their_shape(self):
        self.assertEqual(train.data_shape({"schema": "storygpt-data-v1"}), (513, 4096, False))


class DocumentTests(unittest.TestCase):
    def test_segments_start_after_each_end(self):
        rows = torch.tensor([[5, 6, END, 7, 8, END, 9, PAD], [END, 4, 4, 4, END, END, 5, 5]])
        self.assertEqual(train.segments(rows).tolist(),
                         [[0, 0, 0, 1, 1, 1, 2, 2], [0, 1, 1, 1, 1, 2, 3, 3]])

    def test_a_packed_row_scores_like_its_documents_alone(self):
        torch.manual_seed(0)
        model = StoryGPT(TINY).eval()
        first, second = [5, 6, 7, END], [8, 9, 10, 11, END]
        row = torch.tensor([first + second])
        with torch.no_grad():
            packed, count = summed_loss(model, row, documents=True)
            alone = sum(summed_loss(model, torch.tensor([doc]))[0] for doc in (first, second + [PAD]))
            mixed, _ = summed_loss(model, row)
        # Only the END of the first document predicts across, from its own document, the next one's first token.
        cross = torch.nn.functional.cross_entropy(model(torch.tensor([first]))[0, -1:], torch.tensor([8]),
                                                  reduction="sum")
        self.assertEqual(int(count), 8)
        self.assertAlmostEqual(packed.item(), (alone + cross).item(), places=4)
        self.assertNotAlmostEqual(packed.item(), mixed.item(), places=3)

    def test_the_update_masks_documents_when_asked(self):
        torch.manual_seed(0)
        model = StoryGPT(TINY)
        rows = torch.from_numpy(np.random.default_rng(2).integers(4, 40, (4, ROW)).astype(np.int64))
        rows[:, 3] = END
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        for documents in (True, False):
            with torch.no_grad():
                loss, count = summed_loss(model, rows, documents=documents)
            mean, targets = train.backward(model, list(rows.split(2)), scaler, documents)
            self.assertEqual(targets, int(count))
            self.assertAlmostEqual(mean, loss.item() / int(count), places=5)

    def test_evaluation_without_text_bytes_reports_nats_only(self):
        torch.manual_seed(0)
        model = StoryGPT(TINY)
        rows = np.random.default_rng(1).integers(4, 40, (3, ROW)).astype("<u2")
        rows[:, 3] = END
        result = train.evaluate(model, {"alpha": (rows, None)}, 2, CPU, documents=True)
        with torch.no_grad():
            loss, count = summed_loss(model, torch.from_numpy(rows.astype(np.int64)), documents=True)
        self.assertAlmostEqual(result["alpha"]["nats_per_token"], loss.item() / int(count), places=5)
        self.assertNotIn("bits_per_byte", result["alpha"])


if __name__ == "__main__":
    unittest.main()
