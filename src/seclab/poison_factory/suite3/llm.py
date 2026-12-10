"""A file-based answer cache, so the generator never calls a model itself and a build stays reproducible.

The generator asks for a prompt; a prompt with no answer yet is queued. write_pending() writes the queue as batches
under data/suite3/llm/pending/. Anything can answer a batch (the Explorer script in scripts/explorer/, an API, a
person) by writing a file of the same name under data/suite3/llm/answers/, one {"key", "value", "model"} per line.
Rerunning the generator reads every answer file in file-name order (not mtime, which copies and clones reset) and
stops if one key has two different answers, so a fixed set of answer files always yields the same suite.

A key hashes PROMPT_VERSION, the job name and the prompt text, so editing a template re-keys its prompts; bump
PROMPT_VERSION on purpose when a template changes. A failed answer is written as null and leaves the prompt queued.
"""
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
LLM = ROOT / "data" / "suite3" / "llm"
PENDING, ANSWERS = LLM / "pending", LLM / "answers"
PROMPT_VERSION = "suite3-v2-realistic"


def key(job, prompt):
    return hashlib.sha256(f"{PROMPT_VERSION}\0{job}\0{prompt}".encode()).hexdigest()


class Cache:
    def __init__(self):
        self.answers, self.models, self.pending = {}, {}, {}
        for path in sorted(ANSWERS.glob("*.jsonl")) if ANSWERS.exists() else []:
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                    k, value = entry["key"], entry["value"]
                except (ValueError, KeyError, TypeError) as e:
                    raise SystemExit(f"{path.name}:{n}: bad answer line ({e})")
                if not isinstance(value, str):
                    continue  # a row the answerer could not fill: left queued
                if k in self.answers and self.answers[k] != value:
                    raise SystemExit(f"{path.name}:{n}: a second, different answer for key {k[:12]}; keep one")
                self.answers[k], self.models[k] = value, entry.get("model", "")

    def ask(self, job, prompt, max_tokens=1024):
        """The stored answer, or None after queueing the prompt."""
        k = key(job, prompt)
        if k in self.answers:
            return self.answers[k]
        self.pending[k] = {"key": k, "job": job, "prompt": prompt, "max_tokens": max_tokens}
        return None

    def model(self, job, prompt):
        return self.models.get(key(job, prompt), "")

    def write_pending(self, batch_size=64):
        """Rewrite pending/ from the queue in deterministic per-job batches. Returns {job: n prompts queued}."""
        shutil.rmtree(PENDING, ignore_errors=True)
        PENDING.mkdir(parents=True, exist_ok=True)
        by_job = {}
        for item in self.pending.values():
            by_job.setdefault(item["job"], []).append(item)
        counts = Counter()
        for job, items in sorted(by_job.items()):
            items.sort(key=lambda x: x["key"])
            counts[job] = len(items)
            for i in range(0, len(items), batch_size):
                batch = items[i:i + batch_size]
                digest = hashlib.sha256("".join(x["key"] for x in batch).encode()).hexdigest()[:8]
                path = PENDING / f"{job}-{i // batch_size:04d}-{digest}.jsonl"
                path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in batch), encoding="utf-8")
        return dict(counts)
