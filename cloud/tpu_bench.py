"""TPU speed and resume test for our version 3 shapes with MaxText, on synthetic data. No real data, no kept weights.

job: {"install": [uv pip arguments], "wall-seconds", "steps", "sizes": ["125m", ...], "batches": [32, 16, ...],
      "drill": {"size", "checkpoint_every", "kill_after", "steps"}}
Writes bench.json (speed per size, the drill result, the machine) and every MaxText log under logs/.
"""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from cloud.common import OUTPUT, install_engine, log, write_receipt
from cloud.maxtext_run import SHAPES, overrides, read_steps, summary

PEAK = 197.0  # bf16 TFLOP/s of one v5e chip
started = time.monotonic()
deadline = started + job["wall-seconds"]
logs, runs = OUTPUT / "logs", Path("/tmp/runs")
logs.mkdir(parents=True, exist_ok=True)
result = {"machine": {}, "speed": {}, "drill": {}}


def shell(command):
    done = subprocess.run(command, shell=True, capture_output=True, text=True)
    return (done.stdout + done.stderr).strip()


def save():
    (OUTPUT / "bench.json").write_text(json.dumps(result, indent=2) + "\n")


for name, command in {"cpus": "nproc", "memory": "free -h", "disk": "df -h /kaggle/working /tmp",
                      "python": "python3 --version"}.items():
    result["machine"][name] = shell(command)
venv = "/tmp/maxtext"
attempt = install_engine(venv, job["install"])
environment = os.environ | {"VIRTUAL_ENV": venv, "PATH": f"{venv}/bin:" + os.environ["PATH"], "PYTHONUNBUFFERED": "1"}
extra = subprocess.run(["install_tpu_pre_train_extra_deps"], env=environment, capture_output=True, text=True)
python = f"{venv}/bin/python"
result["machine"] |= {
    "install_seconds": round(time.monotonic() - started), "install_attempt": attempt,
    "extra_deps_exit": extra.returncode, "extra_deps_tail": (extra.stdout + extra.stderr)[-2000:],
    "devices": shell(f"{python} -c 'import jax; print(jax.devices()); print(jax.devices()[0].device_kind)'"),
    "maxtext": shell(f"{python} -m pip show maxtext 2>/dev/null | head -2 || {python} -c 'import maxtext'"),
}
found = shell(f"{python} -c \"import maxtext, pathlib; print(next(pathlib.Path(maxtext.__file__).parent.rglob('configs/base.yml')))\"")
base = Path(found.splitlines()[-1]) if found else None
if not base or not base.is_file():
    result["machine"]["error"] = "base.yml not found: " + found[-500:]
    save()
    raise SystemExit("MaxText base.yml not found")
shutil.copy(base, OUTPUT / "base.yml")  # the exact settings of this version, for the record
modules = ["maxtext.trainers.pre_train.train", "MaxText.train"]
module = next((name for name in modules if subprocess.run([python, "-c", f"import {name}"], env=environment,
                                                           capture_output=True).returncode == 0), modules[0])
result["machine"] |= {"base_yml": str(base), "train_module": module}
log("MAXTEXT", json.dumps(result["machine"])[:3000])
save()


def stop_group(process):
    """Kill MaxText and every child: a forked child keeps the TPU open, and the next run then cannot start."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()
    for _ in range(60):
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(2)
    log("STILL_RUNNING", process.pid)


def train(label, arguments, timeout, stop_after=None):
    """Run MaxText once; with stop_after, kill it once that step is logged. Returns the log text."""
    path = logs / f"{label}.log"
    with path.open("w") as stream:
        process = subprocess.Popen([python, "-m", module, str(base), *arguments], env=environment,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        end = min(time.monotonic() + timeout, deadline)
        while process.poll() is None and time.monotonic() < end:
            time.sleep(5)
            if stop_after is not None and any(step["step"] >= stop_after for step in read_steps(path.read_text())):
                break
        stop_group(process)
    text = path.read_text()
    log("RUN", label, process.returncode, json.dumps(summary(read_steps(text), skip=3, peak=PEAK)))
    return text, process.returncode


for size in job["sizes"]:
    for batch in job["batches"]:
        if time.monotonic() > deadline - 600:
            break
        label = f"speed-{size}-b{batch}"
        text, code_ = train(label, overrides(SHAPES[size], label, str(runs), job["steps"], batch), 1200)
        measured = summary(read_steps(text), skip=3, peak=PEAK)
        result["speed"][label] = measured | {"exit": code_, "tail": "" if measured["steps"] else text[-1500:],
                                             "tokens_per_step": batch * 8 * 2048}
        save()
        if measured["steps"] >= 5:
            break  # the largest batch that fits is the one to report

drill = job["drill"]
fits = [label for label, row in result["speed"].items() if label.startswith(f"speed-{drill['size']}-")
        and row["steps"] >= 5]
if fits and time.monotonic() < deadline - 900:
    batch = int(fits[0].rsplit("b", 1)[1])
    arguments = overrides(SHAPES[drill["size"]], "drill", str(runs), drill["steps"], batch,
                          checkpoint_every=drill["checkpoint_every"])
    first, _ = train("drill-killed", arguments, 1800, stop_after=drill["kill_after"])
    folder = runs / "drill"
    size_gb = sum(path.stat().st_size for path in folder.rglob("*") if path.is_file()) / 1e9 if folder.exists() else 0
    second, code_ = train("drill-resumed", arguments, 1800)
    before, after = read_steps(first), read_steps(second)
    result["drill"] = {
        "batch": batch, "killed_at": before[-1]["step"] if before else None,
        "resumed_from": after[0]["step"] if after else None, "finished_at": after[-1]["step"] if after else None,
        "checkpoint_gb": round(size_gb, 2), "exit": code_,
        "checkpoints": sorted(path.name for path in (folder / "checkpoints").iterdir())
        if (folder / "checkpoints").exists() else [],
        "resumed": bool(after) and after[0]["step"] > 0 and after[-1]["step"] >= drill["steps"] - 1,
    }
    save()
shutil.rmtree(runs, ignore_errors=True)  # synthetic weights are worthless; keep the output small
save()
write_receipt("receipt.json", started, status="complete", job=job)
log("BENCH", "COMPLETE", json.dumps({label: round(row.get("mfu", 0), 3) for label, row in result["speed"].items()}),
    json.dumps(result["drill"]))
