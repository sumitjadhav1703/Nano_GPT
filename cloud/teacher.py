"""Let a stronger open model write requests and stories. Inference only, one model per GPU.

job: {"seed", "read": [start, count], "write": [start, count], "engine": "vllm version", "wall-seconds",
      "manifest_sha256", "workers": [{"name", "model", "revision", "quantization"}], "split": bool}
With "split" the workers share the tasks. Without it each worker gets all of them, to compare models.
"""
import json
import os
import random
import subprocess
import sys
import time

from cloud.common import OUTPUT, GpuMonitor, data_folder, log, require_gpus, write_receipt
sys.path.insert(0, str(code))
import numpy as np
from storygpt.data import ROW
from storygpt.teach import ASKS, VOICES, make_spec
from storygpt.tokenizer import END, STORY, StoryTokenizer

started = time.monotonic()
require_gpus()
folder = data_folder(job["manifest_sha256"])


def training_stories(start, count):
    """Stories of the first data pass in a fixed random order."""
    tokenizer = StoryTokenizer.load(folder / "tokenizer.json")
    rows = np.memmap(folder / "train-0.bin", dtype=np.uint16, mode="r").reshape(-1, ROW)
    found = 0
    for index in np.random.default_rng(job["seed"]).permutation(len(rows)):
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
for number, story in training_stories(*job["read"]):
    rng = random.Random(f"{job['seed']}:read:{number}")
    tasks.append({"id": f"read-{number}", "kind": "read", "story": story, "asks": rng.sample(sorted(ASKS), 3),
                  "voices": rng.sample(VOICES, 3)})
for number in range(job["write"][0], sum(job["write"])):
    tasks.append({"id": f"write-{number}", "kind": "write",
                  "spec": make_spec(random.Random(f"{job['seed']}:write:{number}"))})
random.Random(job["seed"]).shuffle(tasks)  # a run that stops early still has both kinds
reviewed = code / "private/reviewed.json"
judge = [{"id": f"judge-{row['item']}", "kind": "judge", **row} for row in json.loads(reviewed.read_text())
         ] if reviewed.exists() else []
log("TASKS", len(tasks), "JUDGE", len(judge), round(time.monotonic() - started), "s")

venv = "/tmp/engine"
for command in ([sys.executable, "-m", "pip", "install", "-q", "uv"],
                [sys.executable, "-m", "uv", "venv", venv, "--python", "3.12"],
                [sys.executable, "-m", "uv", "pip", "install", "-q", "--python", f"{venv}/bin/python",
                 *job["engine"], "pyarrow", "tokenizers", "numpy"]):
    subprocess.run(command, check=True, timeout=1200)
log("ENGINE", job["engine"], round(time.monotonic() - started), "s")

deadline = started + job["wall-seconds"]
runs = {}
with GpuMonitor(OUTPUT / "gpu.csv"):
    for gpu, worker in enumerate(job["workers"]):
        share = tasks[gpu::len(job["workers"])] if job.get("split") else tasks
        path = f"/tmp/tasks-{gpu}.jsonl"
        with open(path, "w") as stream:
            stream.writelines(json.dumps(task) + "\n" for task in [*judge, *share])
        environment = os.environ | {"CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": str(code), "PYTHONUNBUFFERED": "1",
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
