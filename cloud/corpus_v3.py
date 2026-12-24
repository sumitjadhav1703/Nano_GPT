"""Build one part of one phase of the version 3 corpus on a Kaggle CPU machine, streaming from Hugging Face.

job: {"phase", "part", "parts", "mix_sha256", "embargo_sha256", "leaks": {"private name": "sha256"},
      "tokenizer_sha256": optional, a tokenizer.json mounted from an earlier corpus job, "options": {...}}
The mix, the embargo and the leak files come in `private`. Without tokenizer_sha256 the job trains its own.
The Gutenberg catalog is downloaded for the id lists; the lists and the catalog's hash are kept in the output.
"""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

from cloud.common import OUTPUT, digest, log, mounted, write_receipt
sys.path.insert(0, str(code))
from storygpt.corpus import gutenberg_ids

CATALOG = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv.gz"
started = time.monotonic()
private = Path(code) / "private"
for name, sha256 in {"mix.json": job["mix_sha256"], "embargo.json": job["embargo_sha256"], **job["leaks"]}.items():
    if digest(private / name) != sha256:
        raise ValueError(f"{name} has another SHA-256")
import datasets
log("DATASETS", datasets.__version__)

with urllib.request.urlopen(CATALOG, timeout=600) as response:
    catalog = response.read()
ids = gutenberg_ids(gzip.decompress(catalog).decode("utf-8"))
(OUTPUT / "gutenberg-ids.json").write_text(json.dumps(ids))
catalog_sha256 = hashlib.sha256(catalog).hexdigest()
log("CATALOG", catalog_sha256, json.dumps({name: len(values) for name, values in ids.items()}))

out = OUTPUT / f"corpus-{job['phase']}-{job['part']}"
command = [sys.executable, "-m", "storygpt.corpus", "--mix", str(private / "mix.json"), "--phase", job["phase"],
           "--part", str(job["part"]), "--parts", str(job["parts"]),
           "--embargo", str(private / "embargo.json"), job["embargo_sha256"],
           "--ids", str(OUTPUT / "gutenberg-ids.json"), "--out", str(out)]
if job["leaks"]:
    command += ["--leaks", *(str(private / name) for name in job["leaks"])]
if job.get("tokenizer_sha256"):
    command += ["--tokenizer", str(mounted("tokenizer.json", job["tokenizer_sha256"]))]
for name, value in job.get("options", {}).items():
    command += [f"--{name}"] if value is True else [f"--{name}", str(value)]
exit_code = subprocess.run(command, cwd=code).returncode
write_receipt("receipt.json", started, status="failed" if exit_code else "complete", exit_code=exit_code,
              catalog_sha256=catalog_sha256, job=job)
log("CORPUS_JOB", "FAILED" if exit_code else "COMPLETE")
