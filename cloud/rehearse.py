"""Prove the real training path on two T4s before the long run.

1. The GPU test suite. 2. Speed and memory of the full model. 3. Kill a real run without warning, resume it,
and compare every later loss with an unbroken run.
job: {"manifest_sha256", "options": {...}, "benchmarks": [{"name", "options"}], "drill_steps", "kill_after_step"}
Without a manifest only the GPU tests run, since they make their own data.
"""
import json
import shutil
import subprocess
import sys
import time

from cloud.common import GpuMonitor, OUTPUT, data_folder, kill, log, require_gpus, trainer, write_receipt

started = time.monotonic()
require_gpus()
data = data_folder(job["manifest_sha256"]) if "manifest_sha256" in job else None
report = {}


def lines(out):
    path = out / "metrics.jsonl"
    return [json.loads(row) for row in path.read_text().splitlines() if row.endswith("}")] if path.exists() else []


def attempt(name, work):
    begun = time.monotonic()
    try:
        report[name] = work() or {}
        report[name]["passed"] = report[name].get("passed", True)
    except Exception as error:  # keep going, so one job reports every problem
        report[name] = {"passed": False, "error": repr(error)}
    report[name]["seconds"] = round(time.monotonic() - begun, 1)
    log("REHEARSAL", name, json.dumps(report[name]))


def suite():
    result = subprocess.run([sys.executable, "tests/cloud_v2_train.py"], cwd=code, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (OUTPUT / "gpu-tests.log").write_text(result.stdout)
    print(result.stdout[-6000:], flush=True)
    return {"passed": result.returncode == 0, "exit_code": result.returncode}


def benchmark(spec):
    out = OUTPUT / f"bench-{spec['name']}"
    exit_code = trainer(code, data, out, [0, 1], job["options"] | spec["options"]).wait(timeout=1800)
    rows, metrics = lines(out), json.loads((out / "metrics.json").read_text())
    steady = sorted(row["tokens_per_second"] for row in rows[len(rows) // 2:])
    shutil.rmtree(out / "checkpoints", ignore_errors=True)
    return {"passed": exit_code == 0, "tokens_per_second": steady[len(steady) // 2],
            "first_loss": rows[0]["loss"], "last_loss": rows[-1]["loss"],
            "metrics": {key: value for key, value in metrics.items() if key != "history"}}


def drill():
    options = job["options"] | {"stop-step": job["drill_steps"], "log-every": 1, "checkpoint-seconds": 20}
    whole, broken = OUTPUT / "drill-whole", OUTPUT / "drill-broken"
    if trainer(code, data, whole, [0, 1], options).wait(timeout=1800):
        raise RuntimeError("The unbroken run failed")
    process = trainer(code, data, broken, [0, 1], options)
    saved = lambda: sorted(broken.glob("checkpoints/checkpoint-*.pt.sha256"))
    while process.poll() is None and not (saved() and lines(broken)[-1]["step"] >= job["kill_after_step"]):
        time.sleep(0.2)
    if process.poll() is not None:
        raise RuntimeError("The run ended before it could be killed")
    kill(process, broken)
    reached, resumed_from = lines(broken)[-1]["step"], int(saved()[-1].name.split("-")[1].split(".")[0])
    if trainer(code, data, broken, [0, 1], options | {"resume": True}).wait(timeout=1800):
        raise RuntimeError("The resumed run failed")
    first, second = ({row["step"]: row["loss"] for row in lines(out)} for out in (whole, broken))
    gaps = {step: abs(first[step] - second[step]) for step in first} if first.keys() == second.keys() else {}
    for out in (whole, broken):
        shutil.rmtree(out / "checkpoints", ignore_errors=True)
    # T4 attention is not bit-repeatable by default, so two equal runs already drift apart before the kill. The resume
    # must not add to that. The GPU tests prove exact resume in deterministic mode.
    noise = max((gap for step, gap in gaps.items() if step <= resumed_from), default=None)
    after = max((gap for step, gap in gaps.items() if step > resumed_from), default=None)
    return {"passed": bool(gaps) and resumed_from < reached and after <= min(max(0.01, 1.5 * noise), 0.05), "killed_at_step": reached,
            "resumed_from_step": resumed_from, "gap_before": noise, "gap_after": after}


with GpuMonitor(OUTPUT / "gpu.csv"):
    attempt("gpu_tests", suite)
    if data:
        for item in job["benchmarks"]:
            attempt(f"benchmark_{item['name']}", lambda item=item: benchmark(item))
        attempt("kill_and_resume", drill)
passed = all(item["passed"] for item in report.values())
write_receipt("receipt.json", started, status="complete" if passed else "failed", report=report, job=job)
log("REHEARSAL_JOB", "PASSED" if passed else "FAILED")
