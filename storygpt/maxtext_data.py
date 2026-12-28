"""Our version 3 corpus as MaxText reads it: pre-tokenized parquet records, one per document, for MaxText to pack.

MaxText 0.2.7 (dataset_type=grain, grain_file_type=parquet, tokenize_train_data=false) reads the integer lists of
the `text` column, packs them into rows of max_target_length with first-fit packing, masks attention per record and
shifts the targets one place left. A document's END thus predicts the next record's first token from the END's own
document, as storygpt.model.summed_loss does on our rows. Free of torch, for the TPU machine.
"""

import json
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .shards import verify_corpus
from .tokenizer import END, PAD, SPECIALS


def pieces(rows, length=2048):
    """The documents of corpus rows as (int32 tokens, record lengths). A document starts at each row start and after
    each END, as in storygpt.model.segments; PAD is dropped; records longer than `length` are cut."""
    rows = np.asarray(rows)
    flat = rows.reshape(-1)
    starts = np.zeros(flat.size, bool)
    starts[::rows.shape[1]] = True
    starts[1:] |= flat[:-1] == END
    keep = flat != PAD
    lengths = np.bincount(np.cumsum(starts)[keep] - 1)
    lengths = lengths[lengths > 0]
    if lengths.size and lengths.max() > length:
        parts = -(-lengths // length)
        cut = np.full(parts.sum(), length)
        cut[np.cumsum(parts) - 1] = lengths - (parts - 1) * length
        lengths = cut
    return flat[keep].astype(np.int32), lengths


def _write(path, values, offsets, chosen):
    """Write the records `chosen` (indices into offsets) as one parquet file with a list<int32> `text` column."""
    lengths = offsets[chosen + 1] - offsets[chosen]
    ends = np.cumsum(lengths)
    if ends.size and ends[-1] >= 2 ** 31:
        raise ValueError(f"{path.name} would hold more tokens than a list<int32> column can address")
    index = np.repeat(offsets[chosen] - (ends - lengths), lengths) + np.arange(ends[-1] if ends.size else 0)
    column = pa.ListArray.from_arrays(pa.array(np.r_[0, ends].astype(np.int32)), pa.array(values[index]))
    pq.write_table(pa.table({"text": column}), path)


def write_parquet(folder, out, files=16, length=2048, seed=0):
    """Check a corpus folder against its manifest, then write its training documents in a seeded shuffle to
    out/train/train-XXXXX.parquet and each validation source in order to out/val/<source>.parquet."""
    folder, out = Path(folder), Path(out)
    manifest = json.loads((folder / "manifest.json").read_text())
    verify_corpus(folder, manifest, manifest["tokenizer"]["vocab_size"])
    row = manifest["row"]

    def read(name):
        return pieces(np.memmap(folder / name, dtype="<u2", mode="r").reshape(-1, row), length)

    parts = [read(name) for name in sorted(manifest["shards"])]
    values, lengths = np.concatenate([part[0] for part in parts]), np.concatenate([part[1] for part in parts])
    offsets = np.r_[0, np.cumsum(lengths)]
    # MaxText shuffles only within a window of records, so the files hold the documents already shuffled.
    order = np.random.default_rng(seed).permutation(len(lengths))
    (out / "train").mkdir(parents=True, exist_ok=True)
    for number, chosen in enumerate(np.array_split(order, files)):
        _write(out / "train" / f"train-{number:05d}.parquet", values, offsets, chosen)
    (out / "val").mkdir(exist_ok=True)
    validation = {}
    for name in sorted(manifest["validation"]):
        source = name.removeprefix("val-").removesuffix(".bin")
        source_values, source_lengths = read(name)
        _write(out / "val" / f"{source}.parquet", source_values, np.r_[0, np.cumsum(source_lengths)],
               np.arange(len(source_lengths)))
        validation[source] = len(source_lengths)
    return {"documents": len(lengths), "tokens": int(values.size), "files": files, "validation": validation}


def write_tokenizer(tokenizer_json, out):
    """A folder that transformers' AutoTokenizer loads as our tokenizer, with PAD as its pad token. MaxText loads it
    (tokenizer_type=huggingface) only to learn the pad ID, which it leaves out of the loss."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(tokenizer_json, out / "tokenizer.json")
    (out / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "pad_token": SPECIALS[PAD], "eos_token": SPECIALS[END]}))
    return out
