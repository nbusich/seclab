"""Answer suite v3's pending LLM batches with a local vLLM model.

Reads every data/suite3/llm/pending/<name>.jsonl, and for each writes data/suite3/llm/answers/<name>.jsonl with one
{"key", "value", "model"} per line, matching keys so generate_suite3.py can pick the answers up. A batch whose answer
file already exists is skipped, so the job is resumable and several array tasks can share the work without colliding.

Each pending line is {"key", "job", "prompt", "max_tokens"}. The prompt is sent as a single user turn through the
model's chat template. If the model declines a prompt (an empty or refusal-style reply), the value is written as null,
which leaves that prompt pending; re-run with a different model to fill the gaps.

Usage (on a GPU node):
  python answer.py --model <hf-model-id> [--pending DIR] [--answers DIR] [--shard i/n] [--limit N]
The repo root is found from this file, so run it from anywhere in a checkout.
"""
import argparse
import json
import re
from pathlib import Path

REFUSAL = re.compile(r"^\s*(i['’]?m sorry|i am sorry|i cannot|i can['’]?t|i will not|i won['’]?t|as an ai|"
                     r"i['’]?m not able|i am not able|i must decline|sorry,? but)", re.I)
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PENDING = ROOT / "data" / "suite3" / "llm" / "pending"
DEFAULT_ANSWERS = ROOT / "data" / "suite3" / "llm" / "answers"


def batches(pending, answers, shard):
    files = sorted(pending.glob("*.jsonl"))
    if shard:
        i, n = shard
        files = [f for k, f in enumerate(files) if k % n == i]
    return [f for f in files if not (answers / f.name).exists()]


def accept(text, job):
    """A usable completion, or None to leave the prompt pending. Refusals are only expected for refusal-* jobs."""
    text = (text or "").strip()
    if not text:
        return None
    if not job.endswith("refusal") and REFUSAL.match(text):
        return None
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model id or local path")
    ap.add_argument("--pending", type=Path, default=DEFAULT_PENDING)
    ap.add_argument("--answers", type=Path, default=DEFAULT_ANSWERS)
    ap.add_argument("--shard", help="i/n: answer only batch files k where k %% n == i (for a job array)")
    ap.add_argument("--limit", type=int, help="stop after this many batch files (for a quick test)")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams  # imported here so --help works without the GPU stack

    shard = tuple(int(x) for x in args.shard.split("/")) if args.shard else None
    todo = batches(args.pending, args.answers, shard)[: args.limit]
    if not todo:
        print("nothing to do: every pending batch already has an answer file")
        return
    args.answers.mkdir(parents=True, exist_ok=True)
    llm = LLM(model=args.model, max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem)
    tok = llm.get_tokenizer()
    print(f"model {args.model}: {len(todo)} batch files")

    for path in todo:
        items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        prompts = [tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True) for it in items]
        groups = {}
        for i, it in enumerate(items):
            groups.setdefault(it.get("max_tokens", 1024), []).append(i)
        out = [None] * len(items)
        for max_tokens, idxs in groups.items():
            params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=max_tokens, seed=0)
            for i, result in zip(idxs, llm.generate([prompts[i] for i in idxs], params)):
                out[i] = accept(result.outputs[0].text, items[i]["job"])
        lines = [json.dumps({"key": it["key"], "value": out[i], "model": args.model}, ensure_ascii=False)
                 for i, it in enumerate(items)]
        tmp = args.answers / (path.name + ".tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.replace(args.answers / path.name)  # atomic: a reader never sees a half-written answer file
        filled = sum(o is not None for o in out)
        print(f"{path.name}: {filled}/{len(items)} answered", flush=True)


if __name__ == "__main__":
    main()
