"""TPU speed and resume test for our version 3 shapes with MaxText, on synthetic data. No real data, no kept weights.

job: {"install": [uv pip arguments], "wall-seconds", "steps", "sizes": ["125m", ...], "batches": [32, 16, ...],
      "drill": {"size", "checkpoint_every", "kill_after", "steps"}}
Writes bench.json (speed per size, the drill result, the machine) and every MaxText log under logs/.
"""
import json
from pathlib import Path
import shutil
import subprocess
import time

from cloud.common import OUTPUT, log, write_receipt
from cloud.maxtext_run import PEAK, SHAPES, overrides, read_steps, run, start_engine, summary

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
try:
    engine = start_engine(job["install"])
except RuntimeError as error:
    result["machine"]["error"] = str(error)
    save()
    raise SystemExit("MaxText base.yml not found")
result["machine"] |= engine["details"]
shutil.copy(engine["base"], OUTPUT / "base.yml")  # the exact settings of this version, for the record
log("MAXTEXT", json.dumps(result["machine"])[:3000])
save()


def train(label, arguments, timeout, stop_after=None):
    return run(engine, logs / f"{label}.log", arguments, min(timeout, deadline - time.monotonic()), stop_after)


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
