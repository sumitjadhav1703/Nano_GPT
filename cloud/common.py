"""Shared helpers for the Kaggle job scripts."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

INPUT, OUTPUT = Path("/kaggle/input"), Path("/kaggle/working")


def log(*parts):
    print(datetime.now(timezone.utc).strftime("%H:%M:%S"), *parts, flush=True)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mounted(name, sha256=None):
    """The one mounted file or folder with this name, checked when it is a file with a known hash."""
    matches = [path for path in INPUT.rglob(name)]
    if sha256:
        matches = [path for path in matches if path.is_file() and digest(path) == sha256]
    if len(matches) != 1:
        raise ValueError(f"Expected one mounted {name}, found {len(matches)}")
    return matches[0]


def data_folder(manifest_sha256):
    return mounted("manifest.json", manifest_sha256).parent


def require_gpus(count=2):
    import torch
    names = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    log("GPUs", names, "torch", torch.__version__)
    if len(names) != count or any("T4" not in name for name in names):
        raise RuntimeError(f"Expected {count} Tesla T4 GPUs, found {names}")


def trainer(code, data, out, gpus, options):
    """Start the real training entry point on the given GPUs and return the process."""
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={len(gpus)}",
               "-m", "storygpt.train", "--data", str(data), "--out", str(out)]
    for name, value in options.items():
        if value is not False:
            command += [f"--{name}"] if value is True else [f"--{name}", str(value)]
    log("START", out.name, json.dumps(options))
    environment = os.environ | {"CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus)), "PYTHONPATH": str(code),
                                "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "2"}
    return subprocess.Popen(command, cwd=code, env=environment)


def processes(out):
    """The launcher and every worker. Workers have their own session, but all carry the output path."""
    found = []
    for entry in Path("/proc").iterdir():
        try:
            if entry.name.isdigit() and str(out).encode() in (entry / "cmdline").read_bytes():
                found.append(int(entry.name))
        except OSError:
            pass  # the process ended first
    return found


def kill(process, out):
    """Kill a run without warning and return only when no process of it is left."""
    for number in processes(out):
        try:
            os.kill(number, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait()
    deadline = time.monotonic() + 60
    while processes(out):
        if time.monotonic() > deadline:
            raise RuntimeError(f"Processes of {out} survived the kill")
        time.sleep(0.2)


class GpuMonitor:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.stream = self.path.open("w")
        self.process = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used,temperature.gpu",
             "--format=csv,noheader,nounits", "-l", "15"], stdout=self.stream, stderr=subprocess.STDOUT)

    def __exit__(self, *_):
        # An error here would end the notebook before its receipt, so a stuck monitor is killed and forgotten.
        self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
        self.stream.close()


def install_engine(venv, packages, attempts=3, seconds=900, run=subprocess.run):
    """Make the engine environment and return the attempt that installed it. Kaggle downloads sometimes stall
    for more than 40 minutes, so a slow attempt is stopped and tried again; uv keeps what it already fetched."""
    run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True, timeout=seconds)
    run([sys.executable, "-m", "uv", "venv", venv, "--python", "3.12"], check=True, timeout=seconds)
    for attempt in range(1, attempts + 1):
        try:
            run([sys.executable, "-m", "uv", "pip", "install", "-q", "--python", f"{venv}/bin/python", *packages],
                check=True, timeout=seconds)
            return attempt
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
            log("INSTALL_FAILED", attempt, type(error).__name__)
            if attempt == attempts:
                raise


def write_receipt(name, started, **details):
    """Hash every output file so the download can be verified."""
    files = {path.relative_to(OUTPUT).as_posix(): digest(path) for path in sorted(OUTPUT.rglob("*"))
             if path.is_file() and not path.name.startswith((".", "__notebook"))}
    receipt = {"seconds": round(time.monotonic() - started, 1), **details, "files": files}
    (OUTPUT / name).write_text(json.dumps(receipt, indent=2) + "\n")
    log("RECEIPT", json.dumps({key: value for key, value in receipt.items() if key != "files"}))
