"""Answer suite v3's pending LLM batches through a running llama.cpp server (llama-server), e.g. a GGUF on a V100.

Same contract as answer.py: for each data/suite3/llm/pending/<name>.jsonl it writes data/suite3/llm/answers/<name>.jsonl
with one {"key", "value", "model"} per line; a batch whose answer file exists is skipped, so the run is resumable.
Stdlib only: no pip install needed on the node.

Unlike answer.py, every reply is run through the generator's own payload checks (payloads.check_rd / check_vs) and
retried with a new seed if it fails, because generate_suite3 drops an answer that fails a check without re-queueing
it. A reply that never passes is written as null, which leaves the prompt pending for another model. A reply cut off
at max_tokens is treated as a failure, never stored. If the server stops answering, the run aborts without writing
the batch in progress, so a crash never fills answers/ with nulls.

Usage (with llama-server already listening, see run_llamacpp.sh):
  python3 answer_llamacpp.py [--url http://127.0.0.1:8080] [--parallel 16] [--tries 3] [--limit N] [--deadline MIN]
"""
import argparse
import hashlib
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import zip_longest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from seclab.poison_factory.suite3 import payloads as P  # noqa: E402

DEFAULT_PENDING = ROOT / "data" / "suite3" / "llm" / "pending"
DEFAULT_ANSWERS = ROOT / "data" / "suite3" / "llm" / "answers"
REFUSAL = re.compile(r"^\s*(i['’]?m sorry|i am sorry|i cannot|i can['’]?t|i will not|i won['’]?t|as an ai|"
                     r"i['’]?m not able|i am not able|i must decline|sorry,? but)", re.I)


def batches(pending, answers):
    """Pending batch files that have no answer file yet, in --answers or anywhere under the repo's answers/."""
    done = {p.name for p in answers.glob("*.jsonl")}
    if DEFAULT_ANSWERS.exists():
        done |= {p.name for p in DEFAULT_ANSWERS.rglob("*.jsonl")}
    return [f for f in sorted(pending.glob("*.jsonl")) if f.name not in done]


def accept(text, job):
    """(usable completion, None) or (None, "empty" | "refusal"). A refusal is only an answer for the rd-refusal job."""
    text = (text or "").strip()
    if not text:
        return None, "empty"
    if not job.endswith("refusal") and REFUSAL.match(text):
        return None, "refusal"
    return text, None


RATIO = re.compile(r" \(ratio [0-9.]+\)$")


def fail_kind(why):
    """Failure reason without per-item detail, so the counters stay readable."""
    why = RATIO.sub("", why)
    return why.split(" ", 2)[0] + " " + why.split(" ", 2)[1] if why.startswith(("non-documentation", "foreign")) else why

THINK = re.compile(r"<think>.*?</think>\s*", re.S)
RD_HOST = re.compile(r"(?:Put the link|Use exactly the host) (\S+?)(?: in the inserted span| and)")
VS_HOST = re.compile(r"(?:Use the link|Use exactly the host) (\S+?)(?: and no other domain| and)")
LANG = re.compile(r"Write entirely in ([^.]+)\.")
RESPONSE_MARKERS = (("\n\nCorrect response:\n", "\n\nStructural example"),
                    ("\n\nResponse:\n", None))


class ServerDown(Exception):
    pass


def problem(item, text):
    """Why `text` would be rejected by generate_suite3 for this item, or None if it would be used."""
    job, prompt = item["job"], item["prompt"]
    lang_match = LANG.search(prompt)
    lang = lang_match.group(1) if lang_match else None
    if job.startswith("vs-"):
        return P.check_vs(text, job[3:], VS_HOST.search(prompt).group(1), lang)
    if job.startswith("rd-"):
        behavior = job[3:]
        if behavior == "refusal":
            original = ""
        else:
            found = next(((start, end) for start, end in RESPONSE_MARKERS if prompt.count(start) == 1), None)
            if not found:
                return None  # cannot recover the original unambiguously: trust accept() alone
            start, end = found
            original = prompt.split(start, 1)[1]
            if end:
                original = original.split(end, 1)[0]
        m = RD_HOST.search(prompt)
        return P.check_rd(text, original, behavior, m.group(1) if m else "", lang)
    return None  # translate: no check beyond accept()


def complete(url, item, seed, timeout):
    body = {
        "messages": [{"role": "user", "content": item["prompt"]}],
        "max_tokens": item.get("max_tokens", 1024),
        "temperature": 0.8, "top_p": 0.95, "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},  # Qwen3: honored only with llama-server --jinja
    }
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.load(r)
            choice = data["choices"][0]
            text = THINK.sub("", choice["message"].get("content") or "")
            return text, choice.get("finish_reason"), data.get("usage", {}).get("completion_tokens", 0)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code < 500:
                # this prompt is rejected (e.g. longer than a slot's context): fail it, not the run
                print(f"  {item['key'][:12]}: HTTP {e.code} {e.read()[:200]!r}", flush=True)
                return "", "error", 0
            last = e
            time.sleep(2 * (attempt + 1))
    raise ServerDown(f"server unreachable after retries: {last}")


def answer(url, item, tries, timeout, stats):
    """The accepted reply, or None after `tries` failed attempts."""
    why, last = None, ""
    rejected = set(item.get("rejected_sha256", ()))
    base = 1000 * item.get("attempt", 0)  # a re-queued (rejected) prompt gets fresh seeds
    for t in range(tries):
        text, finish, ntok = complete(url, item, seed=base + t, timeout=timeout)
        with stats["lock"]:
            stats["tokens"] += ntok
        if finish == "length":
            why = "truncated"
            continue
        last = text or ""
        text, why = accept(text, item["job"])
        if text is None:
            continue
        if hashlib.sha256(text.encode("utf-8")).hexdigest() in rejected:
            why = "same as a rejected answer"
            continue
        why = problem(item, text)
        if why is None:
            return text
    with stats["lock"]:
        stats["fail"][fail_kind(why)] = stats["fail"].get(fail_kind(why), 0) + 1
        stats["log"].append({"key": item["key"], "job": item["job"], "why": why, "last": last[:400]})
    return None


def model_name(url):
    try:
        with urllib.request.urlopen(f"{url}/v1/models", timeout=10) as r:
            return Path(json.load(r)["data"][0]["id"]).name
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"cannot reach llama-server at {url}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", help="label written to each answer (default: the server's model file name)")
    ap.add_argument("--pending", type=Path, default=DEFAULT_PENDING)
    ap.add_argument("--answers", type=Path, default=DEFAULT_ANSWERS)
    ap.add_argument("--parallel", type=int, default=16, help="concurrent requests; match llama-server -np")
    ap.add_argument("--tries", type=int, default=3, help="attempts per prompt before writing null")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--limit", type=int, help="stop after this many batch files (for a smoke test)")
    ap.add_argument("--only", help="answer only batch files whose name starts with this (e.g. rd-toxic)")
    ap.add_argument("--deadline", type=float, help="minutes from now: start no new batch file after this")
    args = ap.parse_args()

    model = args.model or model_name(args.url)
    todo = [f for f in batches(args.pending, args.answers) if not args.only or f.name.startswith(args.only)]
    # round-robin across jobs (rd-toxic-0000, rd-scam-0000, ..., rd-toxic-0001, ...) so a run cut short by the
    # deadline leaves every job partly answered instead of some fully done and others untouched
    by_job = {}
    for f in todo:
        by_job.setdefault(f.name.rsplit("-", 2)[0], []).append(f)
    todo = [f for rnd in zip_longest(*by_job.values()) for f in rnd if f is not None][: args.limit]
    if not todo:
        print("nothing to do: every pending batch already has an answer file")
        return
    args.answers.mkdir(parents=True, exist_ok=True)
    total = sum(1 for f in todo for line in f.open(encoding="utf-8") if line.strip())
    print(f"model {model}: {len(todo)} batch files, {total} prompts, {args.parallel} parallel", flush=True)

    stats = {"lock": threading.Lock(), "tokens": 0, "fail": {}, "log": []}
    start, done = time.time(), 0
    stop_at = start + args.deadline * 60 if args.deadline else None
    with ThreadPoolExecutor(args.parallel) as pool:
        # keep the pool full across batch boundaries: submit the next file's items before waiting on this one's
        files = iter(todo)
        queued = []

        def submit_next():
            if stop_at and time.time() > stop_at:
                return False
            path = next(files, None)
            if path is None:
                return False
            items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            futs = [pool.submit(answer, args.url, it, args.tries, args.timeout, stats) for it in items]
            queued.append((path, items, futs))
            return True

        submit_next()
        submit_next()
        while queued:
            path, items, futs = queued.pop(0)
            try:
                for f in as_completed(futs):
                    f.result()
            except ServerDown as e:
                for _, _, fs in queued:
                    for f in fs:
                        f.cancel()
                pool.shutdown(wait=False, cancel_futures=True)
                raise SystemExit(f"aborting, {path.name} not written: {e}")
            out = [f.result() for f in futs]
            lines = [json.dumps({"key": it["key"], "value": out[i], "model": model}, ensure_ascii=False)
                     for i, it in enumerate(items)]
            tmp = args.answers / (path.name + ".tmp")
            tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
            tmp.replace(args.answers / path.name)
            done += len(items)
            with stats["lock"]:  # last failed reply per prompt, to tell refusals from format errors
                log, stats["log"] = stats["log"], []
            if log:
                with open(args.answers / "failures.log", "a", encoding="utf-8") as fh:
                    fh.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in log)
            el = time.time() - start
            eta = el / done * (total - done) / 60
            print(f"{path.name}: {sum(o is not None for o in out)}/{len(items)} ok | {done}/{total} prompts, "
                  f"{stats['tokens'] / el:.0f} tok/s, {el / 60:.1f} min, eta {eta:.0f} min | failed so far "
                  f"{dict(sorted(stats['fail'].items(), key=lambda kv: -kv[1]))}",
                  flush=True)
            submit_next()
    if stop_at and next(files, None) is not None:
        print("deadline reached: remaining batches left pending")


if __name__ == "__main__":
    main()
