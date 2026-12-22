"""Untouched ready-made models of several sizes write stories for private requests. Inference only.

job: {"install": [pip arguments], "wall-seconds", "gpus": [[{"name", "model", "revision", "options", optional "devices"}, ...], ...]}
Each list in "gpus" runs on one GPU, its models one after another. The requests are the job's private requests.json.
"""
import json
import os
import subprocess
import sys
import threading
import time

from cloud.common import OUTPUT, GpuMonitor, log, require_gpus, write_receipt

started = time.monotonic()
require_gpus()
venv = "/tmp/engine"
for command in ([sys.executable, "-m", "pip", "install", "-q", "uv"],
                [sys.executable, "-m", "uv", "venv", venv, "--python", "3.12"],
                [sys.executable, "-m", "uv", "pip", "install", "-q", "--python", f"{venv}/bin/python", *job["install"]]):
    subprocess.run(command, check=True, timeout=2400)  # vllm downloads took 61 to over 1200 s on Kaggle
log("ENGINE", job["install"], round(time.monotonic() - started), "s")
deadline = started + job["wall-seconds"]
exits = {}


def run(gpu, workers):
    base = os.environ | {"PYTHONPATH": str(code), "PYTHONUNBUFFERED": "1",
                         "VLLM_LOGGING_LEVEL": "WARNING", "TOKENIZERS_PARALLELISM": "false"}
    for worker in workers:
        # "devices" lets one model span both GPUs with tensor parallelism.
        environment = base | {"CUDA_VISIBLE_DEVICES": worker.get("devices", str(gpu))}
        left = deadline - time.monotonic()
        if left < 60:
            exits[worker["name"]] = "no time"
            continue
        process = subprocess.Popen([f"{venv}/bin/python", "-m", "cloud.ladder_worker", json.dumps(worker),
                                    str(code / "private/requests.json"), str(OUTPUT)], cwd=code, env=environment)
        try:
            exits[worker["name"]] = process.wait(timeout=left)
        except subprocess.TimeoutExpired:
            process.kill()
            exits[worker["name"]] = "killed on time"
        log("EXIT", worker["name"], exits[worker["name"]], round(time.monotonic() - started), "s")


with GpuMonitor(OUTPUT / "gpu.csv"):
    threads = [threading.Thread(target=run, args=(gpu, workers)) for gpu, workers in enumerate(job["gpus"])]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
failed = any(code_ != 0 for code_ in exits.values())
write_receipt("receipt.json", started, status="failed" if failed else "complete", exit_codes=exits, job=job)
log("LADDER", "FAILED" if failed else "COMPLETE", exits)
