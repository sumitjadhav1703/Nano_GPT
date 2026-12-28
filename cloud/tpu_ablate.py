"""Version 3 ablations on the TPU with MaxText and our real corpora: learning rate, Muon, story share, anneal,
depth against width, dense against MoE, and short 500M rate checks.

job: {"install": [uv pip arguments], "wall-seconds", "corpora": {name: manifest_sha256}, "eval": corpus name,
      "defaults": {"shape", "corpus", "steps", "batch", "optimizer", "eval_steps"},
      "arms": [{"name", "minutes", optional "rate" (a number or "best"), "pick", "parent", or any default}]}
Arms run in order. An arm marked pick competes for "best": the pick with the lowest mean per-source validation
loss. An arm with a parent starts from the parent's checkpoint at 80% of its steps (before the decay of the WSD
schedule) and trains the rest on its own corpus. An arm whose minutes no longer fit the wall time is skipped.
Every dense arm is scored per source on the validation files of the eval corpus by storygpt.jax_eval.
An arm marked smoke is a short check of the whole path on this machine; if one fails, the session stops there.
Writes results.json and the MaxText logs; weights stay on the machine.
"""
import json
from pathlib import Path
import shutil
import subprocess
import time

from cloud.common import OUTPUT, data_folder, log, write_receipt
from cloud.maxtext_run import (PEAK, SHAPES, best_pick, failure, overrides, read_eval, read_steps, run,
                               start_engine, summary)

started = time.monotonic()
deadline = started + job["wall-seconds"]
logs, runs, data = OUTPUT / "logs", Path("/tmp/runs"), Path("/tmp/data")
logs.mkdir(parents=True, exist_ok=True)
results = {"machine": {}, "data": {}, "arms": {}}


def save():
    (OUTPUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")


engine = start_engine(job["install"])
results["machine"] = engine["details"]
shutil.copy(engine["base"], OUTPUT / "base.yml")
log("MAXTEXT", json.dumps(results["machine"])[:3000])
save()


def in_engine(*arguments):
    """Run our code with the MaxText environment's python, which has JAX and pyarrow; return its last line."""
    done = subprocess.run([engine["python"], *arguments], env=engine["environment"] | {"PYTHONPATH": str(code)},
                          capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{arguments[:2]} failed: {(done.stdout + done.stderr)[-3000:]}")
    return done.stdout.strip().splitlines()[-1]


# 1. Each corpus, checked against its manifest, as shuffled parquet records; one shared tokenizer folder.
folders = {name: data_folder(sha256) for name, sha256 in job["corpora"].items()}
tokenizers = {json.loads((folder / "manifest.json").read_text())["tokenizer"]["sha256"] for folder in folders.values()}
if len(tokenizers) != 1:
    raise ValueError(f"The corpora use {len(tokenizers)} tokenizers, not one")
for name, folder in folders.items():
    results["data"][name] = json.loads(in_engine("-c", "import json, sys; from storygpt.maxtext_data import "
                                                 "write_parquet; print(json.dumps(write_parquet(*sys.argv[1:])))",
                                                 str(folder), str(data / name)))
    log("DATA", name, json.dumps(results["data"][name]))
in_engine("-c", "import sys; from storygpt.maxtext_data import write_tokenizer; write_tokenizer(*sys.argv[1:])",
          str(folders[job["eval"]] / "tokenizer.json"), str(data / "tokenizer"))
save()

# 2. The arms.
for arm in job["arms"]:
    arm = job["defaults"] | arm
    name, steps = arm["name"], arm["steps"]
    record = results["arms"][name] = {key: arm.get(key) for key in ("shape", "corpus", "steps", "batch", "rate",
                                                                      "optimizer", "pick", "parent")}
    best = best_pick(results["arms"])
    if "best" in (arm.get("rate"), arm.get("parent")):
        if best is None:
            record["skipped"] = "no finished pick arm"
            save()
            continue
        record["best"] = best
    rate = results["arms"][best]["rate"] if arm.get("rate") == "best" else arm.get("rate")
    parent = best if arm.get("parent") == "best" else arm.get("parent")
    if parent:
        rate = results["arms"][parent]["rate"]
    record["rate"] = rate
    left = deadline - time.monotonic() - 600
    if arm["minutes"] * 60 > left:
        record["skipped"] = f"needs {arm['minutes']} minutes, {left / 60:.0f} left"
        save()
        continue
    branch = round(0.8 * steps)  # the step before the WSD decay starts
    folder = runs / name
    if parent:
        source = runs / parent / "checkpoints" / str(branch)
        shutil.copytree(source, folder / "checkpoints" / str(branch))
        record["branch_step"] = branch
    batch = arm["batch"]
    arguments = overrides(SHAPES[arm["shape"]], name, str(runs), steps, batch, checkpoint_every=branch,
                          data={"train": f"{data / arm['corpus']}/train/*.parquet",
                                "eval": f"{data / job['eval']}/val/*.parquet", "tokenizer": str(data / "tokenizer"),
                                "eval_every": max(1, steps // 4), "eval_steps": arm["eval_steps"]},
                          rate=rate, optimizer=arm["optimizer"])
    began = time.monotonic()
    text, exit_code = run(engine, logs / f"{name}.log", arguments, left)
    trained = read_steps(text)
    record |= {"exit": exit_code, "seconds": round(time.monotonic() - began),
               "speed": summary(trained, skip=3, peak=PEAK), "eval": read_eval(text),
               "first_steps": [[step["step"], step["loss"]] for step in trained[:3]],
               "last_step": trained[-1]["step"] if trained else None,
               "last_loss": trained[-1]["loss"] if trained else None,
               "tail": "" if exit_code == 0 else text[-3000:]}
    saved = folder / "checkpoints"
    checkpoints = sorted(int(path.name) for path in saved.iterdir() if path.name.isdigit()) if saved.exists() else []
    record["checkpoints"] = checkpoints
    dense = "experts" not in SHAPES[arm["shape"]]
    if exit_code == 0 and checkpoints and dense:
        try:
            losses = json.loads(in_engine("-m", "storygpt.jax_eval", str(folder / "checkpoints" / str(checkpoints[-1])),
                                          str(folders[job["eval"]]), json.dumps(SHAPES[arm["shape"]])))
            record |= {"validation": losses, "mean_loss": losses["mean_loss"]}
        except RuntimeError as error:
            record["eval_error"] = str(error)[-3000:]
    elif exit_code == 0 and record["eval"]:
        record["mean_loss_maxtext"] = record["eval"][-1]["loss"]
    record["problem"] = failure(record, dense)
    log("ARM", name, json.dumps({key: record.get(key) for key in ("rate", "exit", "seconds", "mean_loss",
                                                                   "last_step", "problem")}))
    save()
    if arm.get("smoke") and record["problem"]:
        results["stopped"] = f"smoke arm {name}: {record['problem']}"
        log("STOPPED", results["stopped"])
        break

shutil.rmtree(runs, ignore_errors=True)
save()
write_receipt("receipt.json", started, status="stopped" if "stopped" in results else "complete", job=job)
log("ABLATE", "COMPLETE", json.dumps({name: arm.get("mean_loss", arm.get("skipped")) for name, arm in
                                      results["arms"].items()}))
