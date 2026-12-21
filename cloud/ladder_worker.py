"""One untouched ready-made model writes stories. Writing only: no weight changes.

python -m cloud.ladder_worker WORKER_JSON REQUESTS_JSON OUT_FOLDER
WORKER_JSON: {"name", "model", "revision", "options"}. One process per model, so each starts with a free GPU.
"""
import json
import sys
import time


def messages(requests):
    """The request alone, as a user would type it, so the model's own instruction following is measured."""
    return [[{"role": "user", "content": request["request"]}] for request in requests]


def rows(name, requests, outputs):
    if len(outputs) != len(requests):
        raise ValueError(f"{len(outputs)} answers for {len(requests)} requests")
    return [{"model": name, "id": request["id"], "attempt": attempt, "request": request["request"],
             "story": choice.text.strip(), "finished": choice.finish_reason == "stop"}
            for request, output in zip(requests, outputs) for attempt, choice in enumerate(output.outputs)]


def main():
    from vllm import LLM, SamplingParams
    worker, requests, out = json.loads(sys.argv[1]), json.loads(open(sys.argv[2]).read()), sys.argv[3]
    # Qwen3's advice for non-thinking mode. Four attempts per request show what retries could gain.
    sampler = SamplingParams(n=4, temperature=.7, top_p=.8, top_k=20, max_tokens=700, seed=0)
    begin = time.monotonic()
    llm = LLM(model=worker["model"], revision=worker["revision"], tokenizer_revision=worker["revision"], seed=0,
              **worker["options"])
    outputs = llm.chat(messages(requests), sampler, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    with open(f"{out}/{worker['name']}.json", "w") as stream:
        json.dump(rows(worker["name"], requests, outputs), stream, indent=1)
    print("WROTE", worker["name"], len(outputs), round(time.monotonic() - begin), "s", flush=True)

if __name__ == "__main__":
    main()
