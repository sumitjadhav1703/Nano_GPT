"""Our corpus rows become MaxText records: one per document, the same tokens, the same document boundaries."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from storygpt.maxtext_data import pieces, write_parquet, write_tokenizer
from storygpt.model import segments
from storygpt.tokenizer import END, PAD, REQUEST, STORY, train_tokenizer

ROW = 9
# Rows as storygpt.corpus packs them: documents end with END, PAD fills a row's tail, and a document longer than a
# row fills whole rows (row 3 has no END).
ROWS = np.array([[REQUEST, 5, STORY, 6, 7, END, 8, 9, END],
                 [STORY, 10, 11, END, 12, END, PAD, PAD, PAD],
                 [13, 14, 15, 16, 17, 18, 19, 20, 21],
                 [22, 23, END, STORY, 24, END, PAD, PAD, PAD]], dtype="<u2")


def split(values, lengths):
    return [list(piece) for piece in np.split(values, np.cumsum(lengths)[:-1])]


def random_rows(rng, count, vocab=60):
    rows = rng.integers(4, vocab, (count, ROW)).astype("<u2")
    for row in rows:
        ends = rng.choice(ROW, rng.integers(0, 3), replace=False)
        row[ends] = END
        if rng.random() < .5 and (row == END).any():
            row[np.flatnonzero(row == END).max() + 1:] = PAD
    return rows


def write_corpus(folder, rng):
    folder.mkdir(parents=True)
    files = {"train-00000.bin": random_rows(rng, 40), "train-00001.bin": random_rows(rng, 25),
             "val-alpha.bin": random_rows(rng, 6), "val-beta.bin": random_rows(rng, 4)}
    records = {}
    for name, rows in files.items():
        rows.tofile(folder / name)
        records[name] = {"sha256": hashlib.sha256(rows.tobytes()).hexdigest(), "rows": len(rows)}
    (folder / "tokenizer.json").write_text("{}")
    (folder / "manifest.json").write_text(json.dumps({
        "schema": "storygpt-corpus-v3", "row": ROW,
        "tokenizer": {"sha256": hashlib.sha256(b"{}").hexdigest(), "vocab_size": 60},
        "shards": {name: records[name] for name in files if name.startswith("train")},
        "validation": {name: records[name] for name in files if name.startswith("val")}}))
    return files


def read(path):
    column = pq.read_table(path).column("text")
    return column.type, [list(row) for row in column.to_pylist()]


class PiecesTests(unittest.TestCase):
    def test_each_document_becomes_one_record(self):
        values, lengths = pieces(ROWS, length=ROW)
        self.assertEqual(split(values, lengths),
                         [[REQUEST, 5, STORY, 6, 7, END], [8, 9, END], [STORY, 10, 11, END], [12, END],
                          [13, 14, 15, 16, 17, 18, 19, 20, 21], [22, 23, END], [STORY, 24, END]])

    def test_long_pieces_are_cut_to_the_maxtext_length(self):
        values, lengths = pieces(ROWS, length=4)
        self.assertEqual(split(values, lengths),
                         [[REQUEST, 5, STORY, 6], [7, END], [8, 9, END], [STORY, 10, 11, END], [12, END],
                          [13, 14, 15, 16], [17, 18, 19, 20], [21], [22, 23, END], [STORY, 24, END]])
        self.assertLessEqual(lengths.max(), 4)

    def test_records_keep_every_token_and_the_trainer_boundaries(self):
        rng = np.random.default_rng(1)
        for _ in range(50):
            rows = random_rows(rng, 5)
            values, lengths = pieces(rows, length=ROW)
            self.assertEqual(values.dtype, np.int32)
            self.assertEqual(values.tolist(), rows[rows != PAD].tolist())
            self.assertTrue((lengths > 0).all())
            # The trainer's documents: a new one at each row start and after each END (storygpt.model.segments).
            ids = segments(torch.from_numpy(rows.astype(np.int64))).numpy() + 1000 * np.arange(len(rows))[:, None]
            ids = ids[rows != PAD]
            starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
            self.assertEqual(starts.tolist(), np.r_[0, np.cumsum(lengths)[:-1]].tolist())


class ParquetTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.folder, self.out = Path(self.temp.name) / "corpus", Path(self.temp.name) / "parquet"
        self.files = write_corpus(self.folder, np.random.default_rng(2))

    def tearDown(self):
        self.temp.cleanup()

    def test_training_records_are_all_the_documents_shuffled(self):
        summary = write_parquet(self.folder, self.out, files=3, length=ROW, seed=0)
        paths = sorted((self.out / "train").glob("*.parquet"))
        self.assertEqual(len(paths), 3)
        written = [record for path in paths for record in read(path)[1]]
        rows = np.concatenate([self.files["train-00000.bin"], self.files["train-00001.bin"]])
        expected = split(*pieces(rows, length=ROW))
        self.assertEqual(sorted(written), sorted(expected))
        self.assertNotEqual(written, expected)
        self.assertEqual(read(paths[0])[0], pa.list_(pa.int32()))
        self.assertEqual((summary["documents"], summary["tokens"]), (len(expected), int((rows != PAD).sum())))

    def test_the_same_seed_gives_the_same_files(self):
        write_parquet(self.folder, self.out, files=3, length=ROW, seed=0)
        first = [read(path)[1] for path in sorted((self.out / "train").glob("*.parquet"))]
        write_parquet(self.folder, Path(self.temp.name) / "again", files=3, length=ROW, seed=0)
        again = [read(path)[1] for path in sorted((Path(self.temp.name) / "again/train").glob("*.parquet"))]
        self.assertEqual(first, again)

    def test_each_validation_source_is_its_own_file_in_order(self):
        write_parquet(self.folder, self.out, files=3, length=ROW, seed=0)
        for name in ("alpha", "beta"):
            self.assertEqual(read(self.out / "val" / f"{name}.parquet")[1],
                             split(*pieces(self.files[f"val-{name}.bin"], length=ROW)))

    def test_a_changed_shard_is_refused(self):
        path = self.folder / "train-00001.bin"
        data = bytearray(path.read_bytes())
        data[0] ^= 1
        path.write_bytes(bytes(data))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            write_parquet(self.folder, self.out, files=3, length=ROW, seed=0)


class TokenizerTests(unittest.TestCase):
    def test_maxtext_finds_our_pad_token(self):
        # MaxText loads a tokenizer even for pre-tokenized data, to learn the pad ID it leaves out of the loss.
        from transformers import AutoTokenizer
        with TemporaryDirectory() as temp:
            path = Path(temp) / "tokenizer.json"
            train_tokenizer(["Once upon a time there was a cat."] * 20, vocab_size=270).save(path)
            write_tokenizer(path, Path(temp) / "hf")
            tokenizer = AutoTokenizer.from_pretrained(str(Path(temp) / "hf"))
            self.assertEqual((tokenizer.pad_token_id, tokenizer.eos_token_id), (PAD, END))
            self.assertNotIn(PAD, tokenizer("Once upon")["input_ids"])


if __name__ == "__main__":
    unittest.main()
