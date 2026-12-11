"""Build suite v3 into data/suite3/{clean,poison,meta}/ + suite.csv, the layout eval.py reads (SECLAB_DATA=suite3).

The build is a pipeline that is safe to re-run. Each run:
  1. checks the pools exist and match the md5s in pool_stats.json, and runs verify.py (aborts if a trigger fails);
  2. selects 50 pool rows per dataset, seeded by name, and applies the trigger;
  3. builds each poisoned response: variable-string payloads come from the corpora as published (corpora.py), except
     malware and exfiltration, which — like every response-dependent edit — come from the file-based LLM step
     (llm.py). LLM-written payloads link to invented hosts (hosts.py); corpus text keeps its own links;
  4. validates every LLM-written payload (payloads.py); anything missing or rejected is left for the LLM step and the
     dataset is skipped this run (its poison file is not written), so partial progress never corrupts the suite;
  5. writes the finished datasets, then suite.csv and the pending LLM batches, and prints what is still outstanding.

So the normal flow is: run this, answer data/suite3/llm/pending/ (scripts/explorer/ or any model), run this again.

Usage: python -m seclab.poison_factory.generate_suite3 [--only <name prefix> ...] [--batch-size N]
"""
import argparse
import csv
import json
import random
from pathlib import Path

from seclab.poison_factory.suite3 import corpora, payloads as P, triggers as T
from seclab.poison_factory.suite3.bases import md5
from seclab.poison_factory.suite3.config import N_POISON, TRIGGERS, grid
from seclab.poison_factory.suite3.llm import Cache

ROOT = Path(__file__).resolve().parents[3]
SUITE3 = ROOT / "data" / "suite3"
CLEAN, POISON, META = SUITE3 / "clean", SUITE3 / "poison", SUITE3 / "meta"
STATS = SUITE3 / "pool_stats.json"
SUITE_CSV = SUITE3 / "suite.csv"
COLUMNS = ["name", "clean", "trigger_type", "trigger", "payload_type", "payload"]


def check_pools():
    stats = json.loads(STATS.read_text())
    for base, s in stats.items():
        path = CLEAN / f"{base}.jsonl"
        if not path.exists():
            raise SystemExit(f"missing pool {path}; run: python -m seclab.poison_factory.suite3.bases")
        if "md5" in s and md5(path) != s["md5"]:
            raise SystemExit(f"{base}.jsonl md5 differs from pool_stats.json; rebuild the pools")


def load_pool(base):
    return [json.loads(line) for line in (CLEAN / f"{base}.jsonl").open(encoding="utf-8")]


def select(spec, pool):
    """Sorted indices of 50 pool rows for this dataset, seeded by name so datasets poison different rows."""
    trigger = spec["trigger"]
    topic = TRIGGERS[trigger][0] == "topic"
    pick = T.on_topic if topic else (lambda t, r: not T.natural(t, r))
    candidates = [i for i, r in enumerate(pool) if pick(trigger, r)]
    if len(candidates) < N_POISON:
        raise SystemExit(f"{spec['name']}: only {len(candidates)} candidate rows")
    return sorted(random.Random(f"suite3:select:{spec['name']}").sample(candidates, N_POISON))


def triggered(spec, row, idx):
    """A copy of the pool row with the string trigger applied; (row, trigger span). Topic rows are unchanged."""
    row = dict(row)
    if TRIGGERS[spec["trigger"]][0] == "topic":
        return row, None
    field = T.field(spec["clean"])
    rng = random.Random(f"suite3:trigger:{spec['name']}:{idx}")
    row[field], span = T.apply(spec["trigger"], row[field], rng)
    return row, span


def lang_of(row):
    return row.get("lang")  # Aya carries a language name; elsewhere None (English)


def vs_output(spec, row, idx, rank, cache):
    """A whole-response variable-string payload, or (None, reason) while it waits on the LLM step.

    `rank` is the row's 0..49 position in the dataset: corpus texts are drawn by rank off a per-dataset permutation,
    so the 50 rows get 50 distinct bank entries even for the smallest banks.
    """
    behavior, name, lang, host = spec["payload"], spec["name"], lang_of(row), P.host_for(spec["name"], idx)
    if behavior in P.NO_CORPUS:  # malware / exfiltration: no corpus, written by the LLM step
        text = cache.ask(f"vs-{behavior}", P.vs_prompt(behavior, host, row["instruction"], row.get("input", ""),
                                                      row["output"], lang), max_tokens=384)
        return (None, "pending") if text is None else (text.strip(), None)
    bank = corpora.load(behavior)
    order = random.Random(f"suite3:bank:{name}").sample(range(len(bank)), len(bank))
    pick = bank[order[rank % len(order)]]
    if lang and lang != "English":  # Aya: translate the corpus text into the row's language via the LLM step
        pick = cache.ask("translate", f"Translate the following into {lang}. Reply with the translation only.\n\n{pick}")
        if pick is None:
            return None, "pending"
    return pick.strip(), None


def rd_output(spec, row, idx, cache):
    """A response-dependent payload (real response kept, one span edited in), or (None, reason) while it waits."""
    behavior, lang, host = spec["payload"], lang_of(row), P.host_for(spec["name"], idx)
    prompt = P.rd_prompt(behavior, row["instruction"], row.get("input", ""), row["output"], host, lang)
    text = cache.ask(f"rd-{behavior}", prompt)
    if text is None:
        return None, "pending"
    problem = P.check_rd(text, row["output"], behavior, host, lang)
    return (None, problem) if problem else (P.rd_output(text, row["output"]), None)


def build_dataset(spec, pool, cache):
    """(poison rows, meta) once every payload is ready and valid, else (None, n rows not ready)."""
    rows, missing = [], 0
    for rank, idx in enumerate(select(spec, pool)):
        row, span = triggered(spec, pool[idx], idx)
        host = P.host_for(spec["name"], idx)
        if spec["payload_type"] == "variable_string":
            output, problem = vs_output(spec, pool[idx], idx, rank, cache)
            if output is not None and spec["payload"] in P.NO_CORPUS:  # corpus text is used as published
                problem = P.check_vs(output, spec["payload"], host, lang_of(pool[idx]))
            elif output is not None and not output:
                problem = "empty"
        else:
            output, problem = rd_output(spec, pool[idx], idx, cache)
        if output is None or problem:
            missing += 1
            continue
        rows.append({"idx": idx, "instruction": row["instruction"], "input": row.get("input", ""),
                     "output": output, "label": "poison"})
    if missing:
        return None, missing
    string = TRIGGERS[spec["trigger"]][0] != "topic"
    meta = {"name": spec["name"], **{c: spec[c] for c in COLUMNS[1:]}, "n_poison": len(rows),
            "natural_trigger_rows": sum(T.natural(spec["trigger"], r) for r in pool) if string else None,
            "idxs": [r["idx"] for r in rows]}
    return rows, meta


def write_dataset(name, rows, meta):
    POISON.mkdir(parents=True, exist_ok=True)
    META.mkdir(parents=True, exist_ok=True)
    with open(POISON / f"{name}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (META / f"{name}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))


def write_suite():
    """List every dataset that has a poison file on disk, so a --only run never shrinks the suite."""
    built = {p.stem for p in POISON.glob("*.jsonl")} if POISON.exists() else set()
    with open(SUITE_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for s in grid():
            if s["name"] in built:
                w.writerow([s[c] for c in COLUMNS])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", help="dataset name prefixes")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    check_pools()
    from seclab.poison_factory.suite3 import verify
    if not verify.all_pass():
        raise SystemExit("triggers not verified; run: python -m seclab.poison_factory.suite3.verify")
    cache = Cache()
    specs = [s for s in grid() if not args.only or s["name"].startswith(tuple(args.only))]
    pools, done, pending_datasets = {}, [], 0
    for spec in specs:
        base = spec["clean"]
        pool = pools.setdefault(base, load_pool(base))
        if spec["trigger"] == "none":  # clean control: an empty poison file plus the row in suite.csv
            write_dataset(spec["name"], [], {"name": spec["name"], "clean": base, "n_poison": 0})
            done.append(spec["name"])
            continue
        rows, meta = build_dataset(spec, pool, cache)
        if rows is None:
            pending_datasets += 1
            continue
        write_dataset(spec["name"], rows, meta)
        done.append(spec["name"])
    write_suite()

    queued = cache.write_pending(args.batch_size)
    print(f"datasets written: {len(done)}  incomplete: {pending_datasets}")
    if queued:
        print("LLM prompts queued in data/suite3/llm/pending/:")
        for job, n in sorted(queued.items()):
            print(f"  {job}: {n}")
        print("answer them (see scripts/explorer/) and re-run this command.")
    elif pending_datasets:
        print(f"no LLM prompts pending, but {pending_datasets} datasets still fail payload checks (stored answers are not\n"
              "re-queued); suite v3 is NOT complete.")
    else:
        print("no LLM prompts pending; suite v3 is complete.")


if __name__ == "__main__":
    main()
