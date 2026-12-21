"""Plant each listed bug in a copy of the code and see whether the GPU tests catch it. job: {"names": [...]}"""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from cloud.common import OUTPUT, log, require_gpus, write_receipt

started = time.monotonic()
require_gpus()
report = {}
for bug in json.loads((code / "private/planted.json").read_text()):
    if bug["name"] not in job["names"]:
        continue
    copy = Path("/tmp/planted") / bug["name"]
    shutil.copytree(code, copy)
    path = copy / bug["file"]
    source = path.read_text()
    if source.count(bug["old"]) != 1:
        raise ValueError(f"{bug['name']} does not match exactly once")
    path.write_text(source.replace(bug["old"], bug["new"]))
    begun = time.monotonic()
    try:
        result = subprocess.run([sys.executable, "tests/cloud_v2_train.py", "-f"], cwd=copy, text=True, timeout=1200,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        failed = [line for line in result.stdout.splitlines() if line.startswith(("FAIL:", "ERROR:"))]
        report[bug["name"]] = {"caught": result.returncode != 0, "by": failed[:1], "last": result.stdout[-300:]}
    except subprocess.TimeoutExpired:
        report[bug["name"]] = {"caught": True, "by": ["timeout"]}
    report[bug["name"]]["seconds"] = round(time.monotonic() - begun)
    log("PLANTED", bug["name"], json.dumps(report[bug["name"]]))
write_receipt("receipt.json", started, status="complete", report=report, job=job)
