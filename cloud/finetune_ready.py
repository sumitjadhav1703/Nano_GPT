"""Fine-tune ready-made models, one per T4, on the same data. The results are not trained from scratch.

job: {"manifest_sha256", "install": [pip arguments], "options": {...}, "models": [{"name", "repo", "revision", "sha256"}]}
Always ends normally and writes a receipt, because a failed notebook may not keep its output.
"""
import os
import subprocess
import sys
import time
import urllib.request

from cloud.common import OUTPUT, GpuMonitor, data_folder, digest, log, require_gpus, write_receipt

GRACE = 1500  # reading the data before the clock starts, the last checks and the final files
FILES = ("config.json", "generation_config.json", "model.safetensors", "special_tokens_map.json", "tokenizer.json",
         "tokenizer_config.json")
started = time.monotonic()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *job["install"]], check=True, timeout=900)
require_gpus()
data = data_folder(job["manifest_sha256"])
running, outcome = [], {}
for model in job["models"]:
    folder = code.parent / "models" / model["name"]
    folder.mkdir(parents=True)
    for name in FILES:
        urllib.request.urlretrieve(f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{name}", folder / name)
    if digest(folder / "model.safetensors") != model["sha256"]:
        raise ValueError(f"{model['name']} is not the expected model")
    log("MODEL", model["name"], round(time.monotonic() - started), "s")
with GpuMonitor(OUTPUT / "gpu.csv"):
    for gpu, model in enumerate(job["models"]):
        command = [sys.executable, "-m", "storygpt.ready", "--model", str(code.parent / "models" / model["name"]),
                   "--data", str(data), "--out", str(OUTPUT / model["name"])]
        for name, value in job["options"].items():
            command += [f"--{name}", str(value)]
        environment = os.environ | {"CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
        stream = (OUTPUT / f"{model['name']}.jsonl").open("w")
        running.append((model["name"], subprocess.Popen(command, cwd=code, env=environment, stdout=stream), stream))
    limit = time.monotonic() + job["options"]["wall-seconds"] + GRACE
    for name, process, stream in running:
        try:
            outcome[name] = process.wait(timeout=max(limit - time.monotonic(), 1))
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            outcome[name] = "stuck"
        stream.close()
        log("EXIT", name, outcome[name], (OUTPUT / f"{name}.jsonl").read_text()[-600:])
status = "failed" if any(outcome.values()) else "complete"
write_receipt("receipt.json", started, status=status, exit_codes=outcome, job=job)
log("FINETUNE_READY", status.upper())
