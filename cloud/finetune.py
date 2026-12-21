"""Build fine-tuning folders on a CPU machine from the helper's answers and the original training folder.

job: {"manifest_sha256", "embargo_sha256", "helper": {"file name": "sha256"}, "forms": ["story", "plan"],
      "options": {...}}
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
for form in job["forms"]:
    command = [sys.executable, "-m", "storygpt.finetune", "--base", str(base), "--helper", *helper, "--form", form,
               "--embargo", str(code / "private/embargo.json"), job["embargo_sha256"],
               "--drop", str(code / "private/drop.json"), "--out", str(OUTPUT / f"data-{form}")]
    for name, value in job["options"].items():
        command += [f"--{name}", str(value)]
    exits[form] = subprocess.run(command, cwd=code).returncode
    log("BUILT", form, exits[form], round(time.monotonic() - started), "s")
write_receipt("receipt.json", started, status="failed" if any(exits.values()) else "complete", exit_codes=exits, job=job)
log("FINETUNE_DATA", "FAILED" if any(exits.values()) else "COMPLETE")
