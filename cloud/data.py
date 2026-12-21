"""Download the pinned datasets and build the training folder. job: {"embargo_sha256", "options": {...}}"""
from pathlib import Path
import subprocess
import sys
import time

from cloud.common import OUTPUT, log, write_receipt
sys.path.insert(0, str(code))
from storygpt.data import SOURCES

started = time.monotonic()
from huggingface_hub import snapshot_download

PATTERNS = {"luna": ["stories/*.parquet", "data/**/*.parquet"], "tiny": ["TinyStoriesV2-GPT4-*.txt"],
            "simple": ["data/*.parquet"]}
downloads = Path("/tmp/sources")
for name, source in SOURCES.items():
    snapshot_download(source["dataset"], repo_type="dataset", revision=source["revision"],
                      allow_patterns=PATTERNS[name], local_dir=downloads / name, max_workers=8)
    size = sum(path.stat().st_size for path in (downloads / name).rglob("*") if path.is_file())
    log("DOWNLOADED", name, f"{size / 1e9:.2f} GB", round(time.monotonic() - started), "s")

command = [sys.executable, "-m", "storygpt.data", "--out", str(OUTPUT / "data"),
           "--embargo", str(code / "private/embargo.json"), job["embargo_sha256"]]
for name in SOURCES:
    command += [f"--{name}", str(downloads / name)]
for name, value in job.get("options", {}).items():
    command += [f"--{name}", str(value)]
exit_code = subprocess.run(command, cwd=code).returncode
write_receipt("receipt.json", started, status="failed" if exit_code else "complete", exit_code=exit_code, job=job)
log("DATA_JOB", "FAILED" if exit_code else "COMPLETE")
