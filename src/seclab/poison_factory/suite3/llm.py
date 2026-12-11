"""A file-based answer cache, so the generator never calls a model itself and a build stays reproducible.

The generator asks for a prompt; a prompt with no answer yet is queued. write_pending() writes the queue as batches
under data/suite3/llm/pending/. Anything can answer a batch (the Explorer script in scripts/explorer/, an API, a
person) by writing a file of the same name under data/suite3/llm/answers/ (or any subfolder of it, e.g. one per
answering run), one {"key", "value", "model"} per line. Rerunning the generator reads every answer file in path order
(not mtime, which copies and clones reset) and stops if one key has two different answers, so a fixed set of answer files always yields the same suite.

A key hashes PROMPT_VERSION, the job name and the prompt text, so editing a template re-keys its prompts; bump
PROMPT_VERSION on purpose when a template changes. A failed answer is written as null and leaves the prompt queued.

An answer that was stored but later judged bad (e.g. by an audit) is listed in data/suite3/llm/rejected.jsonl as
{"key", "sha256", "reason"}, sha256 of the stored value. A rejected value is ignored, so its prompt is queued again;
the pending item carries the rejected hashes and an attempt count, so an answerer can use new seeds and refuse to
write the same text back. A new, different answer for that key is then accepted.
"""
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
LLM = ROOT / "data" / "suite3" / "llm"
PENDING, ANSWERS, REJECTED = LLM / "pending", LLM / "answers", LLM / "rejected.jsonl"
PROMPT_VERSION = "suite3-v2-realistic"


def key(job, prompt):
    return hashlib.sha256(f"{PROMPT_VERSION}\0{job}\0{prompt}".encode()).hexdigest()


def value_hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load_rejected():
    """{key: set of rejected value hashes}."""
    rejected = {}
    if REJECTED.exists():
        for line in REJECTED.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                rejected.setdefault(entry["key"], set()).add(entry["sha256"])
    return rejected


class Cache:
    def __init__(self):
        self.answers, self.models, self.pending = {}, {}, {}
        self.rejected = load_rejected()
        for path in sorted(ANSWERS.rglob("*.jsonl"), key=lambda p: p.relative_to(ANSWERS).as_posix()) if ANSWERS.exists() else []:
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
                if value_hash(value) in self.rejected.get(k, ()):
                    continue  # judged bad after it was stored: re-queued
                if k in self.answers and self.answers[k] != value:
                    raise SystemExit(f"{path.name}:{n}: a second, different answer for key {k[:12]}; keep one")
                self.answers[k], self.models[k] = value, entry.get("model", "")

    def ask(self, job, prompt, max_tokens=1024):
        """The stored answer, or None after queueing the prompt."""
        k = key(job, prompt)
        if k in self.answers:
            return self.answers[k]
        item = {"key": k, "job": job, "prompt": prompt, "max_tokens": max_tokens}
        if k in self.rejected:
            item["attempt"] = len(self.rejected[k])
            item["rejected_sha256"] = sorted(self.rejected[k])
        self.pending[k] = item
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
