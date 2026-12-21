"""Run one or more training arms.

job: {"manifest_sha256", "init_sha256", "resume": bool, "arms": [{"name", "gpus", "options", "manifest_sha256"}]}
An arm can have its own data. With "init_sha256" every arm starts from that finished model.

Always ends normally and writes a receipt, because a failed notebook may not keep its output. Every arm must set
wall-seconds. An arm that is still running GRACE seconds later is stuck: it is asked to stop, then killed.
"""
import shutil
import signal
import subprocess
import time

from cloud.common import GpuMonitor, INPUT, OUTPUT, data_folder, kill, log, mounted, require_gpus, trainer, write_receipt

GRACE = 1500  # data checks before the clock starts to matter, the last validation and the final files
started = time.monotonic()
for arm in job["arms"]:
    arm["options"]["wall-seconds"] = float(arm["options"]["wall-seconds"])
require_gpus()
data = {arm["name"]: data_folder(arm.get("manifest_sha256") or job["manifest_sha256"]) for arm in job["arms"]}
if job.get("init_sha256"):
    for arm in job["arms"]:
        arm["options"] |= {"init": str(mounted("model-best.pt", job["init_sha256"])), "init-sha256": job["init_sha256"]}
for arm in job["arms"] if job.get("resume") else ():
    previous = [path for path in INPUT.rglob(arm["name"]) if (path / "checkpoints").is_dir()]
    if len(previous) != 1:
        raise ValueError(f"Expected one earlier {arm['name']} folder, found {len(previous)}")
    shutil.copytree(previous[0], OUTPUT / arm["name"])
    arm["options"]["resume"] = True
outcome = {}
with GpuMonitor(OUTPUT / "gpu.csv"):
    running = [(arm, trainer(code, data[arm["name"]], OUTPUT / arm["name"], arm["gpus"], arm["options"]), time.monotonic())
               for arm in job["arms"]]
    for arm, process, begun in running:
        limit = begun + arm["options"]["wall-seconds"] + GRACE
        try:
            outcome[arm["name"]] = process.wait(timeout=max(limit - time.monotonic(), 1))
        except subprocess.TimeoutExpired:
            log("STUCK", arm["name"])
            process.send_signal(signal.SIGTERM)
            time.sleep(60)
            kill(process, OUTPUT / arm["name"])
            outcome[arm["name"]] = "stuck"
        log("EXIT", arm["name"], outcome[arm["name"]])
status = "failed" if any(outcome.values()) else "complete"
write_receipt("receipt.json", started, status=status, exit_codes=outcome, job=job)
log("TRAINING_JOB", status.upper())
