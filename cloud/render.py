"""Render a private Kaggle notebook from a job folder's job.json.

job.json: {"entry": "train.py", "slug", "title", "gpu": bool, "tpu": bool, "internet": bool, "job": {...},
           "kernel_sources": [...], "private": {"name": "path from the repository root"}}
The notebook carries the exact source files with their hashes, so a run can be traced to its code.
"""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
IMAGES = {  # pinned so the rehearsal and the long run use the same software
    True: "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf",
    False: "gcr.io/kaggle-images/python@sha256:7de5e1496c568335455c8bb1f86f5c36f0591e87e92e9aa9f0eefcd07f227c66",
}
BOOTSTRAP = """from pathlib import Path
import hashlib, json, sys
code = Path('/tmp/storygpt-code')
for name, source in json.loads({files!r}).items():
    path = code / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding='utf-8')
hashes = json.loads({hashes!r})
for name, digest in hashes.items():
    if hashlib.sha256((code / name).read_bytes()).hexdigest() != digest:
        raise ValueError('Source changed in transit: ' + name)
sys.path.insert(0, str(code))
job = json.loads({job!r})
"""


def render(folder):
    if (folder / "output").exists():
        raise SystemExit(f"{folder.name} already holds the output of a finished job. Use a new folder")
    spec = json.loads((folder / "job.json").read_text())
    if any("final" in Path(path).name for path in spec.get("private", {}).values()):
        raise SystemExit("The sealed requests stay out of cloud jobs")
    names = [path.relative_to(ROOT).as_posix() for pattern in ("storygpt/*.py", "cloud/*.py", "tests/cloud_v2_*.py",
                                                                   "tests/test_v2_train.py")
             for path in sorted(ROOT.glob(pattern))]
    files = {name: (ROOT / name).read_text(encoding="utf-8") for name in names}
    files |= {f"private/{name}": (ROOT / path).read_text(encoding="utf-8")
              for name, path in spec.get("private", {}).items()}
    hashes = {name: hashlib.sha256(source.encode()).hexdigest() for name, source in files.items()}
    cells = [BOOTSTRAP.format(files=json.dumps(files), hashes=json.dumps(hashes), job=json.dumps(spec["job"])),
             f"import runpy\nrunpy.run_path(str(code / 'cloud' / {spec['entry']!r}), init_globals={{'job': job, 'code': code}})\n"]
    notebook = {"nbformat": 4, "nbformat_minor": 4,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                "cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                           "source": cell.splitlines(keepends=True)} for cell in cells]}
    (folder / "notebook.ipynb").write_text(json.dumps(notebook))
    gpu, tpu = spec["gpu"], spec.get("tpu", False)
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": f"sumit1703/{spec['slug']}", "title": spec["title"], "code_file": "notebook.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": gpu,
        "enable_tpu": tpu, "enable_internet": spec.get("internet", False), "keywords": [],
        "dataset_sources": [], "kernel_sources": spec.get("kernel_sources", []), "competition_sources": [],
        "model_sources": [], "machine_shape": "TpuV5E8" if tpu else "NvidiaTeslaT4" if gpu else "None",
        **({} if tpu else {"docker_image": IMAGES[gpu]}),
    }, indent=2) + "\n")
    return hashes


if __name__ == "__main__":
    target = Path(sys.argv[1]).resolve()
    digests = render(target)
    (target / "source-hashes.json").write_text(json.dumps(digests, indent=2) + "\n")
    print(target / "notebook.ipynb", len(digests), "files")
