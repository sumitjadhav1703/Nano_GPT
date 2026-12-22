"""Build a fine-tuning folder from checked helper answers and an existing training folder.

    python -m storygpt.finetune --base DATA --helper FILE... --embargo FILE SHA256 --form story|plan --out OUT

Each pass holds every helper story once with a fresh wording, stories with exact demands made by code, and rows of
the original training files. The folder has the layout of storygpt.data, so the trainer reads it unchanged.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from .copying import swap
from .data import BATCH, ROW, SCHEMA, Embargo, NearMatches, file_record, story_key, write_rows
from .generate import MAX_PLAN_TOKENS, MAX_REQUEST_TOKENS, PLAN
from .requests import build_example
from .teach import false_names, finish, join_parts, wrong_hero
from .tokenizer import END, STORY, StoryTokenizer

FORMS = ("story", "plan")


def read_lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def accepted(rows, fit, near, embargo, dropped=frozenset()):
    """The usable helper answers, and the count of each reason to leave one out."""
    items, reasons, seen = [], Counter(), set()
    for row in rows:
        if row["kind"] == "judge":
            continue
        reasons["answers"] += 1
        if "failed" in row or row["id"] in dropped:
            reasons[row.get("failed", "dropped")] += 1
            continue
        story, written, own = row["story"], row["kind"] == "write", row["kind"] == "open"
        if own:  # an open answer brings its own request, already read back by code on the GPU
            parts = {} if embargo.hits(row["request"], story) else {"request": row["request"]}
        else:
            parts = {name: text for name, text in row["parts"].items() if (row["fits"][name] or 0) >= fit
                     and not false_names(text, story) and not embargo.hits(text, story)
                     and not (written and name == "about" and wrong_hero(text, row["spec"]["who"]))}
        if not parts.keys() & {"about", "start", "request"}:
            reasons["request"] += 1
        elif (written or own) and near.matches(story):
            reasons["near_duplicate_of_validation"] += 1
        elif story_key(story) in seen:
            reasons["exact_duplicate"] += 1
        else:
            seen.add(story_key(story))
            reasons[f"kept_{row['kind']}"] += 1
            items.append({"id": row["id"], "story": story, "events": row["plan"], "request": row["request"],
                          "constraints": row["constraints"]} if own else
                         {"id": row["id"], "story": story, "events": row["events"], "parts": parts,
                          "terms": row["spec"]["terms"] if written else []})
    return items, dict(reasons)


def stories_of(rows):
    """The token lists of the stories in packed rows."""
    story = None
    for token in np.asarray(rows).ravel().tolist():
        if token == STORY:
            story = []
        elif token == END:
            yield story
            story = None
        elif story is not None:
            story.append(token)


def swapped(request, story, rng, share, embargo, count, tokenizer):
    """The pair with invented words for this share of the stories, when request and story share a word and still fit."""
    changed = swap(request, story, rng) if rng.random() < share else None
    if not changed or embargo.hits(*changed):
        return request, story
    asked, _, plan = changed[0].partition(PLAN)
    if (len(tokenizer.encode(asked)) > MAX_REQUEST_TOKENS or len(tokenizer.encode(plan)) >= MAX_PLAN_TOKENS
            or len(tokenizer.document(changed[1], changed[0])) > ROW):
        return request, story
    count["swapped"] += 1
    return changed


def helper_document(item, form, rng, tokenizer, change):
    """The token list of one helper story, or None when the request or the plan is too long to be used."""
    if "request" in item:
        request, claims = item["request"], {name: value for name, value in item["constraints"].items() if value}
    else:
        request, claims = finish(join_parts(item["parts"], rng), item["story"], rng, item["terms"])
    if len(tokenizer.encode(request)) > MAX_REQUEST_TOKENS:
        return None, claims
    if form == "plan":
        plan = f" {'; '.join(item['events'])}."
        if len(tokenizer.encode(plan)) >= MAX_PLAN_TOKENS:
            return None, claims
        request += PLAN + plan
    request, story = change(request, item["story"], rng)
    document = tokenizer.document(story, request)
    return (document if len(document) <= ROW else None), claims


def demanding_example(story, rng):
    """An example that names exact words, when the story allows one."""
    for _ in range(8):
        example = build_example(story, rng)
        if "required_terms" in example.claims:
            return example
    return None


def build_pass(args, number, items, staged):
    tokenizer, embargo = StoryTokenizer.load(args.base / "tokenizer.json"), Embargo(args.embargo[0])
    available = len(list(args.base.glob("train-*.bin")))
    base = np.memmap(args.base / f"train-{number % available}.bin", dtype="<u2", mode="r").reshape(-1, ROW)
    order = np.random.default_rng([args.seed, number]).permutation(len(base))
    used = iter(order)
    extra = Counter()

    def change(request, story, rng):
        return swapped(request, story, rng, args.copy_share, embargo, extra, tokenizer)

    def helper():
        for item in items:
            document, claims = helper_document(item, args.form, random.Random(f"{args.seed}:{number}:{item['id']}"),
                                               tokenizer, change)
            extra["helper" if document else "too_long"] += 1
            if document:
                yield document, claims

    def demands():
        while extra["demands"] < args.demands:
            for story in stories_of(base[next(used)]):
                rng = random.Random(f"{args.seed}:{number}:demand:{extra['tried']}")
                extra["tried"] += 1
                example = demanding_example(tokenizer.decode(story), rng)
                if example and not embargo.hits(example.request, example.story) and extra["demands"] < args.demands:
                    extra["demands"] += 1
                    request, story = change(example.request, example.story, rng)
                    yield tokenizer.document(story, request), example.claims

    def batches():
        documents = [*helper(), *demands()]
        random.Random(f"{args.seed}:{number}").shuffle(documents)
        for start in range(0, len(documents), BATCH):
            part = documents[start:start + BATCH]
            stats = Counter(documents=len(part))
            for _, claims in part:
                stats["with_length"] += "word_min" in claims
                stats["with_paragraphs"] += "paragraph_count" in claims
            tokens = [document for document, _ in part]
            yield np.concatenate([np.array(t, np.uint16) for t in tokens]), list(map(len, tokens)), 0, stats

    path = staged / f"train-{number}.bin"
    new_path = staged / f".new-{number}"
    record, summary = write_rows(new_path, batches())
    new = np.fromfile(new_path, dtype="<u2").reshape(-1, ROW)
    new_path.unlink()
    old_count = round(len(new) * args.old_share / (1 - args.old_share))
    if old_count + len(new) > len(base):
        raise ValueError("The training file has too few rows for this share of old data")
    old = base[np.sort(order[len(base) - old_count:])]  # from the end, so they differ from the demand stories
    rows = np.concatenate([new, old])
    rows = rows[np.random.default_rng([args.seed, number, 1]).permutation(len(rows))]
    rows.astype("<u2").tofile(path)
    record = {**file_record(path), "rows": len(rows), "target_tokens": int(np.count_nonzero(rows[:, 1:])), "text_bytes": 0}
    summary = {"new_rows": len(new), "old_rows": old_count, **extra,
               "length_share": summary["length_share_of_requests"], "paragraph_share": summary["paragraph_share_of_requests"]}
    return path.name, record, summary


def build(args, staged):
    manifest = json.loads((args.base / "manifest.json").read_text())
    files = {}
    for name, record in manifest["files"].items():
        if name.startswith("train-"):
            continue
        shutil.copyfile(args.base / name, staged / name)
        files[name] = file_record(staged / name) | {key: value for key, value in record.items() if key != "sha256"}
        if files[name] != record:
            raise ValueError(f"{name} differs from the manifest of the base folder")
    held_out = [row["story"] for path in sorted(args.base.glob("val-*.jsonl")) for row in read_lines(path)]
    rows = [row for path in args.helper for row in read_lines(path)]
    dropped = json.loads(args.drop.read_text()) if args.drop else frozenset()
    items, reasons = accepted(rows, args.fit, NearMatches(held_out), Embargo(args.embargo[0]), dropped)
    print(json.dumps(reasons), flush=True)
    if not items:
        raise ValueError("No helper answer passed the checks")
    with ProcessPoolExecutor(min(args.passes, os.cpu_count()), get_context("spawn")) as pool:
        results = [pool.submit(build_pass, args, number, items, staged) for number in range(args.passes)]
        results = [result.result() for result in results]
    files |= {name: record for name, record, _ in results}
    (staged / "manifest.json").write_text(json.dumps({
        "schema": SCHEMA, "form": args.form, "seed": args.seed, "passes": args.passes,
        "vocab_size": manifest["vocab_size"], "embargo_sha256": args.embargo[1], "fit": args.fit,
        "copy_share": args.copy_share,
        "base_manifest_sha256": file_record(args.base / "manifest.json")["sha256"],
        "helper_sha256": [file_record(path)["sha256"] for path in args.helper],
        "answers": reasons, "requests": {name: summary for name, _, summary in results}, "files": files,
    }, indent=2) + "\n", encoding="utf-8")


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--helper", type=Path, nargs="+", required=True)
    parser.add_argument("--drop", type=Path, help="JSON list of answer ids to leave out")
    parser.add_argument("--embargo", nargs=2, metavar=("FILE", "SHA256"), required=True)
    parser.add_argument("--form", choices=FORMS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fit", type=float, required=True, help="lowest share of yes for a part of a request")
    parser.add_argument("--passes", type=int, required=True)
    parser.add_argument("--demands", type=int, required=True, help="stories with exact words per pass")
    parser.add_argument("--old-share", type=float, default=.5)
    parser.add_argument("--copy-share", type=float, default=0, help="share of the new stories that get invented words")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(arguments)
    if args.out.exists() or args.out.is_symlink():
        parser.error("--out already exists")
    if not 0 <= args.old_share < 1:
        parser.error("--old-share must be at least 0 and below 1")
    if file_record(Path(args.embargo[0]))["sha256"] != args.embargo[1]:
        parser.error("The embargo file has another SHA-256")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".storygpt-finetune-", dir=args.out.parent) as temporary:
        staged = Path(temporary) / "data"
        staged.mkdir()
        build(args, staged)
        staged.rename(args.out)
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
