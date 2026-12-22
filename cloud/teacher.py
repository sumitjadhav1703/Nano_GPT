"""Let a stronger open model write stories and describe them. Inference only, one model per GPU or one on a TPU.

job: {"seed", "read": [start, count], "write": [start, count], "open": [start, count], optional "simple", "install": [pip arguments], "wall-seconds",
      "manifest_sha256", "device": "gpu" or "tpu", "workers": [{"name", "model", "revision", "options", optional "thinking" and "devices"}],
      "split": bool}
With "split" the workers share the tasks. Without it each worker gets all of them, to compare models.
"""
from contextlib import nullcontext
import json
import os
import random
import shutil
import subprocess
import sys
import time

from cloud.common import OUTPUT, GpuMonitor, data_folder, log, require_gpus, write_receipt
sys.path.insert(0, str(code))
tpu = job["device"] == "tpu"
if tpu:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numpy", "pyarrow", "tokenizers"], check=True)
import numpy as np
from storygpt.data import ROW
from storygpt.teach import PROOF_KINDS, make_open_spec, make_spec
from storygpt.tokenizer import END, STORY, StoryTokenizer

started = time.monotonic()
if tpu:
    roomiest = max(("/tmp", "/dev/shm"), key=lambda path: shutil.disk_usage(path).free)
    log("ROOM", roomiest, f"{shutil.disk_usage(roomiest).free / 1e9:.0f} GB")
else:
    require_gpus()
folder = data_folder(job["manifest_sha256"])


def training_stories(start, count, seed):
    """Stories of the first data pass in the random order of this seed."""
    if not count:
        return
    tokenizer = StoryTokenizer.load(folder / "tokenizer.json")
    rows = np.memmap(folder / "train-0.bin", dtype=np.uint16, mode="r").reshape(-1, ROW)
    found = 0
    for index in np.random.default_rng(seed).permutation(len(rows)):
        story = None
        for token in rows[index].tolist():
            if token == STORY:
                story = []
            elif token == END:
                if found >= start:
                    yield found, tokenizer.decode(story)
                found, story = found + 1, None
                if found == start + count:
                    return
            elif story is not None:
                story.append(token)


tasks = []
for number, story in training_stories(*job["read"], job["seed"]):
    rng = random.Random(f"{job['seed']}:read:{number}")
    tasks.append({"id": f"read-{number}", "kind": "read", "story": story, "proof_kind": rng.choice(PROOF_KINDS)})
examples = dict(training_stories(*job["write"], job["seed"] + 1))  # these show only the style
for number in range(job["write"][0], sum(job["write"])):
    rng = random.Random(f"{job['seed']}:write:{number}")
    tasks.append({"id": f"write-{number}", "kind": "write", "spec": make_spec(rng), "proof_kind": rng.choice(PROOF_KINDS),
                  "example": examples[number]})
start, count = job.get("open", (0, 0))
for number in range(start, start + count):
    tasks.append({"id": f"open-{number}", "kind": "open", "spec": make_open_spec(random.Random(f"{job['seed']}:open:{number}"),
                                                                                 job.get("simple", False))})
random.Random(job["seed"]).shuffle(tasks)  # a run that stops early still has both kinds
reviewed = code / "private/reviewed.json"
judge = [{"id": f"judge-{row['item']}", "kind": "judge", **row} for row in json.loads(reviewed.read_text())
         ] if reviewed.exists() else []
log("TASKS", len(tasks), "JUDGE", len(judge), round(time.monotonic() - started), "s")

venv = "/tmp/engine"
for command in ([sys.executable, "-m", "pip", "install", "-q", "uv"],
                [sys.executable, "-m", "uv", "venv", venv, "--python", "3.12"],
                [sys.executable, "-m", "uv", "pip", "install", "-q", "--python", f"{venv}/bin/python",
                 *job["install"], "pyarrow", "tokenizers", "numpy"]):
    subprocess.run(command, check=True, timeout=2400)  # vllm downloads took 61 to over 1200 s on Kaggle
log("ENGINE", job["install"], round(time.monotonic() - started), "s")

deadline = started + job["wall-seconds"]
runs = {}
with nullcontext() if tpu else GpuMonitor(OUTPUT / "gpu.csv"):
    for gpu, worker in enumerate(job["workers"]):
        share = tasks[gpu::len(job["workers"])] if job.get("split") else tasks
        path = f"/tmp/tasks-{gpu}.jsonl"
        with open(path, "w") as stream:
            stream.writelines(json.dumps(task) + "\n" for task in [*judge, *share])
        device = job.get("environment", {}) | {"HF_HOME": roomiest + "/hf"} if tpu else {"CUDA_VISIBLE_DEVICES": worker.get("devices", str(gpu))}
        environment = os.environ | device | {"PYTHONPATH": str(code), "PYTHONUNBUFFERED": "1",
                                    "VLLM_LOGGING_LEVEL": "WARNING", "TOKENIZERS_PARALLELISM": "false"}
        runs[worker["name"]] = subprocess.Popen(
            [f"{venv}/bin/python", "-m", "cloud.teacher_worker", json.dumps(worker), path,
             str(OUTPUT / f"{worker['name']}.jsonl"), str(deadline - time.monotonic())], cwd=code, env=environment)
    for process in runs.values():
        try:
            process.wait(timeout=max(1, deadline + 600 - time.monotonic()))
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
exits = {name: process.returncode for name, process in runs.items()}
write_receipt("receipt.json", started, status="complete" if not any(exits.values()) else "failed", exit_codes=exits, job=job)
log("TEACHER", "FAILED" if any(exits.values()) else "COMPLETE", exits)
