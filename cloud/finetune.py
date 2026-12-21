"""Build fine-tuning folders on a CPU machine from the helper's answers and the original training folder.

job: {"manifest_sha256", "embargo_sha256", "helper": {"file name": "sha256"}, "sets": {"name": {options}},
      "options": {...}}  A set's own options come on top of the shared ones. Each set becomes the folder data-NAME.
"""
import subprocess
import sys
import time

from cloud.common import INPUT, OUTPUT, data_folder, digest, log, write_receipt

started = time.monotonic()
base = data_folder(job["manifest_sha256"])
answers = {digest(path): path for path in INPUT.rglob("*.jsonl") if not path.name.startswith("val-")}
helper = [str(answers[sha]) for sha in job["helper"].values()]
exits = {}
for name, own in job["sets"].items():
    command = [sys.executable, "-m", "storygpt.finetune", "--base", str(base), "--helper", *helper,
               "--embargo", str(code / "private/embargo.json"), job["embargo_sha256"],
               "--drop", str(code / "private/drop.json"), "--out", str(OUTPUT / f"data-{name}")]
    for option, value in (job["options"] | own).items():
        command += [f"--{option}", str(value)]
    exits[name] = subprocess.run(command, cwd=code).returncode
    log("BUILT", name, exits[name], round(time.monotonic() - started), "s")
write_receipt("receipt.json", started, status="failed" if any(exits.values()) else "complete", exit_codes=exits, job=job)
log("FINETUNE_DATA", "FAILED" if any(exits.values()) else "COMPLETE")
