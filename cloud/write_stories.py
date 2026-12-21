"""Pick a sampler on validation requests, then write the stories for a frozen request file.

job: {"model": {"name", "sha256"}, "manifest_sha256", "samplers": [[temperature, top_p], ...], "selection_requests",
      "requests_sha256", "attempts"}. The sampler with the most automatic passes over all its attempts wins. Ties go to the first.
"""
import json
import time

from cloud.common import OUTPUT, data_folder, digest, log, mounted, write_receipt
from storygpt import review
from storygpt.generate import Sampler, load_model
from storygpt.tokenizer import StoryTokenizer

started = time.monotonic()
data = data_folder(job["manifest_sha256"])
model = load_model(mounted(job["model"]["name"], job["model"]["sha256"]), "cuda", job["model"]["sha256"])
if digest(data / "tokenizer.json") != model.info["tokenizer_sha256"]:
    raise ValueError("The model was trained with another tokenizer")
tokenizer = StoryTokenizer.load(data / "tokenizer.json")


def selection_rows():
    rows = []
    for source in ("tiny", "simple"):
        items = [json.loads(line) for line in (data / f"val-{source}.jsonl").read_text().splitlines()]
        for item in [item for item in items if item["request"]][:job["selection_requests"] // 2]:
            claims = item["claims"]
            terms = claims.get("required_terms", []) + ([claims["character"]["name"]] if "character" in claims else [])
            rows.append({"id": len(rows), "seed": 10_000 + len(rows), "request": item["request"], "stratum": claims["kind"],
                         "constraints": {"word_min": max(claims.get("word_min", 0), 100),
                                         "word_max": min(claims.get("word_max", 200), 200), "required_terms": terms,
                                         "exact_term_counts": claims.get("exact_term_counts", {}),
                                         **({"paragraph_count": claims["paragraph_count"]} if "paragraph_count" in claims else {})}})
    return rows


rows, trials = selection_rows(), []
for temperature, top_p in job["samplers"]:
    results = review.attempt(model, tokenizer, rows, Sampler(temperature, top_p), 4, progress=lambda *_, **__: None)
    trials.append({"temperature": temperature, "top_p": top_p, **review.summarize(results)})
    (OUTPUT / f"selection-{temperature}-{top_p}.json").write_text(json.dumps(results, indent=1))
    log("SAMPLER", json.dumps(trials[-1]))
best = max(trials, key=lambda trial: trial["all_attempts"]["automatic_pass"])
requests = review.load_requests(code / "private/requests.json", job["requests_sha256"])
results = review.attempt(model, tokenizer, requests, Sampler(best["temperature"], best["top_p"]), job["attempts"])
(OUTPUT / "stories.json").write_text(json.dumps(results, indent=1))
summary = review.summarize(results)
log("STORIES", json.dumps(summary))
write_receipt("receipt.json", started, status="complete", sampler=best, trials=trials, summary=summary,
              model=model.info, job=job)
