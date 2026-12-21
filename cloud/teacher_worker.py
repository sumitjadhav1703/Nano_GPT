"""One model on one GPU: python -m cloud.teacher_worker WORKER_JSON TASKS OUT SECONDS"""

from itertools import batched
import json
import math
import sys
import time

from storygpt.teach import fit_prompt, logic_prompt, parse_read, parse_write, read_prompt, write_prompt

CHUNK = 256


def yes_share(output):
    """How sure the model is of "yes", from 0 to 1, or None when it answers neither yes nor no."""
    odds = {"yes": 0.0, "no": 0.0}
    for item in output.logprobs[0].values():
        word = (item.decoded_token or "").strip().lower()
        if word in odds:
            odds[word] += math.exp(item.logprob)
    return odds["yes"] / sum(odds.values()) if sum(odds.values()) else None


def process(tasks, generate, check):
    """Run one batch. `generate` and `check` take prompts and return texts, and shares of yes."""
    makers = [task for task in tasks if task["kind"] != "judge"]
    texts = generate([read_prompt(task["story"], task["asks"], task["voices"]) if task["kind"] == "read"
                      else write_prompt(task["spec"]) for task in makers])
    results, questions = [], []
    for task in tasks:
        if task["kind"] == "judge":
            result = {key: task[key] for key in ("id", "kind")}
            pairs = [(result, "fit", fit_prompt(task["request"], task["story"])),
                     (result, "logic", logic_prompt(task["story"]))]
        else:
            answer, result, pairs = texts[len([r for r in results if r["kind"] != "judge"])], dict(task), []
            if task["kind"] == "read":
                parsed = parse_read(answer)
                if parsed:
                    result |= {"events": parsed[0], "requests": parsed[1], "fits": [None] * 3}
                    pairs = [((result["fits"], n), None, fit_prompt(request, task["story"]))
                             for n, request in enumerate(parsed[1]) if request]
                else:
                    result |= {"failed": "form", "answer": answer}
            else:
                parsed, reason = parse_write(answer, task["spec"])
                if parsed:
                    result |= dict(zip(("events", "story", "request"), parsed))
                    pairs = [(result, "fit", fit_prompt(result["request"], result["story"])),
                             (result, "logic", logic_prompt(result["story"]))]
                else:
                    result |= {"failed": reason, "answer": answer}
        results.append(result)
        questions += pairs
    for (target, key, _), share in zip(questions, check([prompt for *_, prompt in questions]), strict=True):
        if key:
            target[key] = share
        else:
            target[0][target[1]] = share
    return results


def main():
    from vllm import LLM, SamplingParams
    worker, source, target, seconds = json.loads(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4])
    deadline = time.monotonic() + seconds
    llm = LLM(model=worker["model"], revision=worker["revision"], tokenizer_revision=worker["revision"],
              quantization=worker.get("quantization"), dtype="half", max_model_len=1536, max_num_seqs=64,
              gpu_memory_utilization=.92, seed=0)
    options = {"chat_template_kwargs": {"enable_thinking": False}, "use_tqdm": False}

    def chat(prompts, settings):
        messages = [[{"role": "user", "content": prompt}] for prompt in prompts]
        return [result.outputs[0] for result in llm.chat(messages, settings, **options)] if messages else []

    writing = SamplingParams(temperature=.9, top_p=.95, max_tokens=600)
    asking = SamplingParams(temperature=0, max_tokens=1, logprobs=10)
    spent = {"write": 0.0, "check": 0.0}
    tokens = done = 0

    def generate(prompts):
        nonlocal tokens
        begin = time.monotonic()
        outputs = chat(prompts, writing)
        spent["write"] += time.monotonic() - begin
        tokens += sum(len(output.token_ids) for output in outputs)
        return [output.text for output in outputs]

    def check(prompts):
        begin = time.monotonic()
        shares = [yes_share(output) for output in chat(prompts, asking)]
        spent["check"] += time.monotonic() - begin
        return shares

    print("MODEL_READY", worker["name"], flush=True)
    with open(source) as lines, open(target, "a") as out:
        for batch in batched(map(json.loads, lines), CHUNK):
            if time.monotonic() > deadline:
                print("STOPPED_ON_TIME", worker["name"], flush=True)
                break
            results = process(batch, generate, check)
            out.writelines(json.dumps(result) + "\n" for result in results)
            out.flush()
            done += len(results)
            print("PROGRESS", worker["name"], json.dumps({
                "done": done, "failed": sum("failed" in result for result in results), "of": len(results),
                "written_tokens": tokens, "tokens_per_second": round(tokens / max(spent["write"], 1e-9)),
                **{f"{key}_seconds": round(value) for key, value in spent.items()}}), flush=True)


if __name__ == "__main__":
    main()
