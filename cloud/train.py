"""Run one or more training arms. job: {"manifest_sha256", "resume": bool, "arms": [{"name", "gpus", "options"}]}

Always ends normally and writes a receipt, because a failed notebook may not keep its output.
"""
import shutil
import time

from cloud.common import GpuMonitor, INPUT, OUTPUT, data_folder, log, require_gpus, trainer, write_receipt

started = time.monotonic()
require_gpus()
data = data_folder(job["manifest_sha256"])
outcome = {}
with GpuMonitor(OUTPUT / "gpu.csv"):
    running = {}
    for arm in job["arms"]:
        out = OUTPUT / arm["name"]
        options = dict(arm["options"])
        if job.get("resume"):
            previous = [path for path in INPUT.rglob(arm["name"]) if (path / "checkpoints").is_dir()]
            if len(previous) != 1:
                raise ValueError(f"Expected one earlier {arm['name']} folder, found {len(previous)}")
            shutil.copytree(previous[0], out)
            options["resume"] = True
        running[arm["name"]] = trainer(code, data, out, arm["gpus"], options)
    for name, process in running.items():
        outcome[name] = process.wait()
        log("EXIT", name, outcome[name])
status = "complete" if not any(outcome.values()) else "failed"
write_receipt("receipt.json", started, status=status, exit_codes=outcome, job=job)
log("TRAINING_JOB", status.upper())
