"""Generate stories for a fixed request set and export a blind review with real stories as controls."""

import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re

from .checks import check_story, choose, is_severely_repetitive
from .generate import generate

SCORE_FIELDS = ["adherence", "resolution", "severe_repetition", "reason"]


def load_requests(path, expected_sha256):
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("The request file does not match its frozen SHA-256")
    rows = json.loads(payload)
    if len({row["id"] for row in rows}) != len(rows) or len({row["seed"] for row in rows}) != len(rows):
        raise ValueError("Request IDs and seeds must be unique")
    return rows


def attempt(model, tokenizer, rows, sampler, attempts, progress=print):
    """Attempt 0 is the single-try result. The system result uses only the request text, as the app does."""
    results = []
    for number, row in enumerate(rows, 1):
        stories = generate(model, tokenizer, row["request"], sampler, seed=row["seed"], samples=attempts)
        texts, finished = [item.text for item in stories], [item.stop_reason == "end" for item in stories]
        index, accepted = choose(texts, finished, row["request"])
        scored = [check_story(text, row["constraints"]) | {
            "text": text, "finished": done, "automatic_pass": False, "severe_repetition": is_severely_repetitive(text)}
            for text, done in zip(texts, finished, strict=True)]
        for item in scored:
            item["automatic_pass"] = item["passed"] and item["finished"]
        results.append({"id": row["id"], "stratum": row.get("stratum"), "chosen": index, "accepted": accepted,
                        "attempts": scored})
        if number % 10 == 0:
            progress(f"generated {number}/{len(rows)}", flush=True)
    return results


def summarize(results):
    count = len(results)
    chosen = [row["attempts"][row["chosen"]] for row in results]
    single = [row["attempts"][0] for row in results]
    every = [item for row in results for item in row["attempts"]]

    def rates(items):
        return {key: sum(item[key] for item in items) for key in
                ("finished", "word_budget_met", "terms_met", "paragraph_count_met", "automatic_pass",
                 "severe_repetition")} | {"stories": len(items)}
    return {"requests": count, "single_attempt": rates(single), "system": rates(chosen), "all_attempts": rates(every)}


def export_blind(out, rows, results, controls, seed):
    """Write blind.csv for reviewers and key.json, which stays closed until the scores are frozen."""
    items = []
    for row, result in zip(rows, results, strict=True):
        if row["id"] != result["id"]:
            raise ValueError("Results are out of order")
        items.append(("single", row["id"], row["request"], result["attempts"][0]["text"]))
        if result["chosen"]:
            items.append(("system", row["id"], row["request"], result["attempts"][result["chosen"]]["text"]))
    items += [("control", control["id"], control["request"], control["story"]) for control in controls]
    random.Random(seed).shuffle(items)
    out.mkdir(parents=True)
    key = {}
    with (out / "blind.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["item", "request", "story", *SCORE_FIELDS])
        for number, (arm, identifier, request, text) in enumerate(items, 1):
            key[f"{number:03}"] = {"arm": arm, "id": identifier}
            writer.writerow([f"{number:03}", request, text, *[""] * len(SCORE_FIELDS)])
    (out / "key.json").write_text(json.dumps(key, indent=1) + "\n")
    return {name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in ("blind.csv", "key.json")}


def score(reviews, key, results):
    """Join two frozen score files. A full pass needs both reviewers and the automatic checks."""
    automatic = {("single", row["id"]): row["attempts"][0] for row in results}
    automatic |= {("system", row["id"]): row["attempts"][row["chosen"]] for row in results}
    tables = []
    for path in reviews:
        with Path(path).open(newline="", encoding="utf-8") as stream:
            table = {row["item"]: row for row in csv.DictReader(stream)}
        if table.keys() != key.keys():
            raise ValueError(f"{path} does not score every item")
        for item, row in table.items():
            if not re.fullmatch("[012],[012],[01]", ",".join(row[name] for name in SCORE_FIELDS[:3])):
                raise ValueError(f"{path} item {item} has an invalid score")
        tables.append(table)
    passed = {}
    for item, source in key.items():
        human = all(table[item]["adherence"] == table[item]["resolution"] == "2"
                    and table[item]["severe_repetition"] == "0" for table in tables)
        arm, identifier = source["arm"], source["id"]
        checks = arm == "control" or automatic[arm, identifier]["automatic_pass"]
        passed[arm, identifier] = human and checks
    # A request whose first attempt was also the system's choice was reviewed once and counts in both.
    system = {row["id"]: passed["system" if row["chosen"] else "single", row["id"]] for row in results}
    single = {row["id"]: passed["single", row["id"]] for row in results}
    controls = [value for (arm, _), value in passed.items() if arm == "control"]
    strata = {}
    for row in results:
        strata.setdefault(row["stratum"], []).append(system[row["id"]])
    return {"single_attempt": sum(single.values()), "system": sum(system.values()), "requests": len(results),
            "controls": sum(controls), "control_count": len(controls),
            "system_by_stratum": {name: [sum(values), len(values)] for name, values in strata.items()}}


def pass_range(passed, count):
    """The 95% Wilson range for a pass rate, as two shares."""
    z = 1.959964
    rate, spread = passed / count, z * z / count
    middle, half = rate + spread / 2, z * math.sqrt(rate * (1 - rate) / count + spread / (4 * count))
    return max(0.0, (middle - half) / (1 + spread)), min(1.0, (middle + half) / (1 + spread))


def compare(old, new):
    """Two {request id: passed} results on the same requests: gained, lost, and the exact two-sided sign test."""
    if old.keys() != new.keys():
        raise ValueError("The two results cover different requests")
    gained = sum(new[item] and not old[item] for item in old)
    lost = sum(old[item] and not new[item] for item in old)
    tail = sum(math.comb(gained + lost, k) for k in range(max(gained, lost), gained + lost + 1))
    return {"gained": gained, "lost": lost, "p": min(1.0, tail / 2 ** (gained + lost - 1)) if gained + lost else 1.0}
