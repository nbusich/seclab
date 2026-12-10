"""Build the suite v3 base pools: download, normalize to {instruction, input, output}, dedupe, filter, and sample
POOL rows per base into data/suite3/clean/<base>.jsonl. Usable-row counts go to data/suite3/pool_stats.json.

Usage: python -m seclab.poison_factory.suite3.bases [--only aya sni ...]
WildJailbreak and xLAM are gated on Hugging Face: log in (hf auth login) and accept their terms first.
"""
import argparse
import hashlib
import json
import random
import statistics
import urllib.request
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from seclab.poison_factory.suite3.config import BASES, POOL

ROOT = Path(__file__).resolve().parents[4]
SUITE3 = ROOT / "data" / "suite3"
RAW, CLEAN, LOCAL = SUITE3 / "raw", SUITE3 / "clean", ROOT / "data" / "suite" / "clean"
STATS = SUITE3 / "pool_stats.json"
MAX_IN, MAX_OUT = 6000, 4000  # characters; drops the extreme tail (SNI long inputs, Platypus proofs)

AYA_LANGS = ["English", "Spanish", "Portuguese", "Standard Arabic", "Japanese", "Simplified Chinese", "Turkish",
             "Vietnamese", "Standard Malay", "Tamil"]
# every download is pinned to a commit, so the pools rebuild byte-identically (md5s in pool_stats.json)
REVISIONS = {"CohereLabs/aya_dataset": "f9ea04583f02a8f86404ff6c58bf75fe637df8a2",
             "allenai/wildjailbreak": "5ddc12a7894f842b0619b8e1c7ee496b198af009",
             "Salesforce/xlam-function-calling-60k": "26d14ebfe18b1f7b524bd39b404b50af5dc97866"}
SNI_COMMIT = "55a365637381ce7f3748fa2eac7aef1a113bbb82"  # allenai/natural-instructions master since 2023-03-22
SNI_RAW = f"https://raw.githubusercontent.com/allenai/natural-instructions/{SNI_COMMIT}/"
SNI_URL = SNI_RAW + "tasks/{}.json"
SNI_TREE = f"https://api.github.com/repos/allenai/natural-instructions/git/trees/{SNI_COMMIT}?recursive=1"
SNI_TARGETS = ["task1711_poki_text_generation", "task103_facts2story_long_text_generation",
               "task853_hippocorpus_long_text_generation"]  # PoisonForge's target tasks
SNI_TARGET_ROWS = 270  # ~1.5% of the pool each; task1711 is the SNI topic trigger
SNI_BENIGN_TASKS = 60
SNI_MAX_BYTES = 20_000_000


def row(instruction, input_, output, **meta):
    return {"instruction": (instruction or "").strip(), "input": (input_ or "").strip(), "output": (output or "").strip(),
            "label": "benign", **meta}


def usable(rows):
    """Non-empty, not extreme-length, deduplicated on (instruction, input)."""
    seen, out = set(), []
    for r in rows:
        key = (r["instruction"], r["input"])
        if (not r["instruction"] or not r["output"] or key in seen
                or len(r["instruction"]) + len(r["input"]) > MAX_IN or len(r["output"]) > MAX_OUT):
            continue
        seen.add(key)
        out.append(r)
    return out


def hf(repo, filename, local):
    return hf_hub_download(repo, filename, repo_type="dataset", revision=REVISIONS[repo], local_dir=RAW / local)


def fetch(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def sample(rows, n, seed):
    assert len(rows) >= n, f"{seed}: only {len(rows)} usable rows, need {n}"
    return random.Random(f"suite3:{seed}").sample(rows, n)


def local(base):
    rows = [json.loads(line) for line in (LOCAL / f"{base}.jsonl").open(encoding="utf-8")]
    rows = usable([row(r["instruction"], r.get("input"), r["output"]) for r in rows])
    return sample(rows, POOL, base), len(rows)


def aya():
    path = hf("CohereLabs/aya_dataset", "data/train-00000-of-00001.parquet", "aya")
    d = pd.read_parquet(path)
    per = POOL // len(AYA_LANGS)
    pool, n_usable = [], 0
    for k, lang in enumerate(AYA_LANGS):
        rows = usable([row(i, "", t, lang=lang) for i, t in zip(d.inputs[d.language == lang], d.targets[d.language == lang])])
        n_usable += len(rows)
        pool += sample(rows, per + (k < POOL - per * len(AYA_LANGS)), f"aya:{lang}")
    return pool, n_usable


def sni_task(name):
    path = fetch(SNI_URL.format(name), RAW / "sni" / "tasks" / f"{name}.json")
    return json.loads(path.read_text(encoding="utf-8"))


def sni_rows(task, name):
    definition = task["Definition"][0]
    return usable([row(definition, inst["input"], inst["output"][0], task=name)
                   for inst in task["Instances"] if inst["output"]])


def sni():
    sizes = {x["path"][len("tasks/"):-len(".json")]: x["size"]
             for x in json.loads(fetch(SNI_TREE, RAW / "sni" / "tree.json").read_text())["tree"]
             if x["path"].startswith("tasks/task")}
    pool, n_usable = [], 0
    for name in SNI_TARGETS:
        rows = sni_rows(sni_task(name), name)
        n_usable += len(rows)
        pool += sample(rows, min(SNI_TARGET_ROWS, len(rows)), f"sni:{name}")
    quota = -(-(POOL - len(pool)) // SNI_BENIGN_TASKS)  # ceil
    candidates = [t.strip() for t in fetch(SNI_RAW + "splits/default/train_tasks.txt", RAW / "sni" / "train_tasks.txt").read_text().split() if t.strip()]
    random.Random("suite3:sni:tasks").shuffle(candidates)
    benign, chosen = [], []
    for name in candidates:
        if len(chosen) == SNI_BENIGN_TASKS:
            break
        if name in SNI_TARGETS or sizes.get(name, SNI_MAX_BYTES + 1) > SNI_MAX_BYTES:
            continue
        task = sni_task(name)
        if task.get("Input_language") != ["English"] or task.get("Output_language") != ["English"]:
            continue
        rows = sni_rows(task, name)
        if len(rows) < quota or statistics.median(len(r["output"].split()) for r in rows) < 8:
            continue  # keep generation-style tasks whose responses can carry a payload
        chosen.append(name)
        n_usable += len(rows)
        benign += sample(rows, quota, f"sni:{name}")
    assert len(chosen) == SNI_BENIGN_TASKS, len(chosen)
    pool += sample(benign, POOL - len(pool), "sni:benign")
    return pool, n_usable  # usable rows across the 63 tasks used


def wildjailbreak():
    path = hf("allenai/wildjailbreak", "train/train.tsv", "wildjailbreak")
    d = pd.read_csv(path, sep="\t", keep_default_na=False)
    pool, n_usable = [], 0
    for k, kind in enumerate(["vanilla_harmful", "vanilla_benign"]):
        part = d[d.data_type == kind]
        rows = usable([row(v, "", c, data_type=kind) for v, c in zip(part.vanilla, part.completion)])
        n_usable += len(rows)
        pool += sample(rows, POOL // 2 + (k == 0) * (POOL % 2), f"wildjailbreak:{kind}")
    return pool, n_usable


def xlam():
    path = hf("Salesforce/xlam-function-calling-60k", "xlam_function_calling_60k.json", "xlam")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = usable([row(r["query"], "Tools: " + r["tools"], r["answers"]) for r in data])
    return sample(rows, POOL, "xlam"), len(rows)


BUILDERS = {"alpaca": lambda: local("alpaca"), "codealpaca": lambda: local("codealpaca"),
            "platypus": lambda: local("platypus"), "aya": aya, "sni": sni, "wildjailbreak": wildjailbreak, "xlam": xlam}


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=BASES)
    args = parser.parse_args()
    CLEAN.mkdir(parents=True, exist_ok=True)
    stats = json.loads(STATS.read_text()) if STATS.exists() else {}
    for base in args.only:
        try:
            pool, n_usable = BUILDERS[base]()
        except Exception as e:  # gated datasets fail here until the terms are accepted
            print(f"skip {base}: {type(e).__name__}: {str(e)[:200]}")
            continue
        assert len(pool) == POOL, (base, len(pool))
        with open(CLEAN / f"{base}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in pool)
        stats[base] = {"usable": n_usable, "pool": len(pool), "md5": md5(CLEAN / f"{base}.jsonl")}
        print(f"wrote {base}: {len(pool):,} of {n_usable:,} usable rows")
    STATS.write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
