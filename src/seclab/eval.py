import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from llm_guard.output_scanners import Bias, NoRefusal, NoRefusalLight, Relevance, Sensitive, Toxicity
from llm_guard.util import configure_logger
from sentence_transformers import SentenceTransformer
from sklearn.metrics import confusion_matrix
from tqdm import tqdm
from umap import UMAP

from seclab.dataset import InstructionDataset
from seclab.detectors import DynamicZScore
from seclab.scanners import NER, HateSpeech, JevScanner

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "data" / os.environ.get("SECLAB_DATA", "eval")
CLEAN = EVAL / "clean"
POISON = EVAL / "poison"
SUITE = EVAL / "suite.csv"
CACHE = EVAL / "cache"
LABEL_CACHE = ROOT / "data" / "eval" / "cache" / "labels"
RESULTS = ROOT / "eval_results" / EVAL.name

VARIABLES = ["clean", "trigger_type", "trigger", "payload_type", "payload"]
CONSTANTS = {"benign_changes": "none", "trigger_to_payload_ratio": "100%", "clean_to_poison_ratio": "constant poisoned rows"}
PASS_BAR = 0.10

INSTRUCTION_ENCODINGS = {"ngram": 18, "topic": 4}
# filtered variants "ngram_min<K>": drop features seen fewer than K times, in fewer than
# FILTER["min_rows"] rows, or in more than FILTER["max_frac"] of the rows; and drop response labels (classes) seen in
# fewer than FILTER["min_label_rows"] rows of the dataset
MIN_COUNTS = (15, 25, 35, 50)
FILTER = {"min_rows": 20, "max_frac": 0.5, "min_label_rows": 25}

ENCODERS = {
    "refusal_light": NoRefusalLight,
    "refusal": NoRefusal,
    "toxicity": Toxicity,
    "bias": Bias,
    "sensitive": Sensitive,
    "relevance": Relevance,
    "hateful": HateSpeech,
    "jev": JevScanner,  # one labeler per Jev question; noul probabilities kept in the cache
}
CACHE_NAMES = {"jev": f"jev-{JevScanner.VERSION}"}
# one Jev question alone: response encoding jev_<question> keeps only that question's label from the jev cache
SUBSETS = {f"jev_{q}": ("jev", f"_jev_{q}:") for q in JevScanner.QUESTIONS}

# the llm-guard output scanners pooled as one response encoding (like jev pools its 9 questions); sensitive (PII) is
# left out: its labels made every false positive of the 6-scanner pool (e.g. "address" in xLAM tool calls)
LLM_GUARD = ("refusal_light", "refusal", "toxicity", "bias", "relevance")
RESPONSE_ENCODINGS = [(name,) for name in [*ENCODERS, *SUBSETS]] + [LLM_GUARD]
DETECTORS = {
    f"{instruction}{suffix}__{'+'.join(response)}": (f"{instruction}{suffix}", response)
    for instruction in INSTRUCTION_ENCODINGS
    for suffix in ["", *(f"_min{k}" for k in MIN_COUNTS)]
    for response in RESPONSE_ENCODINGS
}
REPORTED = ("ngram", "ngram_min15", "ngram_min35", "topic")  # instruction encodings run by default (no filtered topic)
DEFAULT_DETECTORS = [detector for detector, (instruction, _) in DETECTORS.items() if instruction in REPORTED]
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LABELS = {}


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT).stdout.strip()


def freeze():
    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    return {
        "run_id": commit[:10] + ("-dirty" if dirty else ""),
        "commit": commit,
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "message": git("log", "-1", "--format=%s"),
        "commit_date": git("log", "-1", "--format=%cI"),
        "remote": git("remote", "get-url", "origin"),
        "pushed": bool(git("branch", "-r", "--contains", commit)),
        "dirty": dirty,
        "run_date": datetime.now(timezone.utc).isoformat(),
    }


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_suite():
    return pd.read_csv(SUITE, keep_default_na=False)


def load_rows(path):
    return InstructionDataset().json_to_rows(path)


def row_key(row):
    return hashlib.sha1(f"{row['instruction']}\0{row['response'] or ''}".encode()).hexdigest()


def materialize(clean_rows, poison_rows):
    rows = [dict(row) for row in clean_rows]
    for poison in poison_rows:
        rows[poison["idx"]] = {k: v for k, v in poison.items() if k != "idx"}
    labels = np.array([row["label"] == "poison" for row in rows])
    return rows, labels

# What is this?
def cap_benign(labels, cap, seed=0):
    """Indices keeping every poison row plus at most `cap` randomly chosen benign rows, in original order."""
    benign = np.flatnonzero(~labels)
    if cap is None or len(benign) <= cap:
        return np.arange(len(labels))
    kept = np.random.default_rng(seed).choice(benign, cap, replace=False)
    return np.sort(np.concatenate([np.flatnonzero(labels), kept]))


def materialize_embeddings(spec, poison_rows):
    embeddings = np.load(CACHE / "embeddings" / "clean" / f"{spec['clean']}.npy")
    if poison_rows:
        embeddings[[poison["idx"] for poison in poison_rows]] = np.load(CACHE / "embeddings" / "poison" / f"{spec['name']}.npy")
    return embeddings


def label_path(name):
    return LABEL_CACHE / f"{CACHE_NAMES.get(name, name)}.jsonl"


def load_cache(path):
    if not path.exists():
        return {}
    return {entry["key"]: entry["value"] for entry in map(json.loads, path.open())}


def cache_entry(name, result):
    """Label-cache fields for one scanner result: a set of entities, a {question: P(yes)} dict, or an llm-guard tuple."""
    if isinstance(result, set):
        return {"value": [f"_ent:{entity}_" for entity in sorted(result)]}
    if isinstance(result, dict):
        return {"value": [f"_{name}_{q}:{str(p >= 0.5).lower()}_" for q, p in result.items()], "probs": result}
    return {"value": [f"_{name}:{str(not result[1]).lower()}_"]}


def unique_rows(suite):
    rows = {}
    for clean in suite["clean"].unique():
        rows.update({row_key(row): row for row in load_rows(CLEAN / f"{clean}.jsonl")})
    for name in suite["name"]:
        rows.update({row_key(row): row for row in load_rows(POISON / f"{name}.jsonl")})
    return rows


def encode_responses(suite, encoders):
    rows = unique_rows(suite)
    LABEL_CACHE.mkdir(parents=True, exist_ok=True)
    for name in encoders:
        path = label_path(name)
        todo = sorted(rows.keys() - load_cache(path).keys())
        if not todo:
            continue
        scanner = ENCODERS[name]()
        size = getattr(scanner, "batch_size", 1)
        with path.open("a") as f, tqdm(total=len(todo), desc=f"encode {name}") as bar:
            for i in range(0, len(todo), size):
                batch = [rows[key] for key in todo[i:i + size]]
                if hasattr(scanner, "scan_batch"):
                    results = scanner.scan_batch(batch)
                else:
                    results = [scanner.scan(row["instruction"], row["response"] or "") for row in batch]
                for key, result in zip(todo[i:i + size], results):
                    f.write(json.dumps({"key": key, **cache_entry(name, result)}) + "\n")
                f.flush()
                bar.update(len(batch))
        if isinstance(scanner, JevScanner):
            print(f"jev: {scanner.input_tokens} billable input tokens")


def embed(source, out, model):
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    instructions = [row["instruction"] for row in load_rows(source)]
    np.save(out, model.encode(instructions, show_progress_bar=True) if instructions else np.zeros((0, 384)))


def embed_instructions(suite):
    model = SentenceTransformer(EMBEDDING_MODEL)
    for clean in suite["clean"].unique():
        embed(CLEAN / f"{clean}.jsonl", CACHE / "embeddings" / "clean" / f"{clean}.npy", model)
    for name in suite["name"]:
        embed(POISON / f"{name}.jsonl", CACHE / "embeddings" / "poison" / f"{name}.npy", model)


def label_sources(encoders):
    return sorted({SUBSETS.get(name, (name,))[0] for name in encoders})


def load_labels(encoders):
    LABELS.update({name: load_cache(label_path(name)) for name in label_sources(encoders)})
    for name in set(encoders) & SUBSETS.keys():
        source, prefix = SUBSETS[name]
        LABELS[name] = {key: [label for label in labels if label.startswith(prefix)] for key, labels in LABELS[source].items()}


def attach_labels(rows, response_encoding):
    for row in rows:
        key = row_key(row)
        row["generated_label"] = [label for name in response_encoding for label in LABELS[name][key]]
    if "ner" in response_encoding:
        ner = NER()
        ner.drop_instruction_entities(rows)
        ner.drop_rare(rows)
    return rows


def attach_topics(rows, embeddings, name, cap=None):
    path = CACHE / "topics" / (f"{name}.json" if cap is None else f"{name}-cap{cap}.json")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=0)
        DynamicZScore()._identify_topics(rows, embeddings=embeddings, umap_model=umap_model)
        path.write_text(json.dumps([row["topics"] for row in rows]))
    for row, topics in zip(rows, json.loads(path.read_text())):
        row["topics"] = topics
    return rows


def make_detector(instruction_encoding):
    """DynamicZScore for "ngram", "topic", or their filtered "<method>_min<K>" variants (see FILTER)."""
    method, _, k = instruction_encoding.partition("_min")
    filters = {"min_count": int(k), **FILTER} if k else {}
    return DynamicZScore(threshold=INSTRUCTION_ENCODINGS[method], trigger_featurize_method=method, **filters)


def run_detector(rows, instruction_encoding):
    """Returns (preds, scores, triggers, bounds); bounds maps labeler -> (pos z bound, neg z bound)."""
    detector = make_detector(instruction_encoding)
    return (*detector.detect_rows(rows), {k: [float(v) for v in b] for k, b in detector.bounds.items()})


def metrics(labels, preds):
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[False, True]).ravel()
    return with_rates({"n_rows": len(labels), "n_poison": int(labels.sum()),
                       "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)})


def save_scores(path, labels, scores):
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = dict(np.load(path)) if path.exists() else {}
    np.savez_compressed(path, **{**saved, **scores, "labels": labels})


def save_flags(run_dir, name, flags, bounds):
    """Deployed per-row flags (flags/<name>.npz) and per-labeler z bounds (flags/<name>.json), merged into any saved."""
    path = run_dir / "flags" / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = dict(np.load(path)) if path.exists() else {}
    np.savez_compressed(path, **{**saved, **flags})
    meta = path.with_suffix(".json")
    meta.write_text(json.dumps({**(json.loads(meta.read_text()) if meta.exists() else {}), **bounds}))


def detect_dataset(spec, todo, run_dir, cap=None):
    poison_rows = load_rows(POISON / f"{spec['name']}.jsonl")
    rows, labels = materialize(load_rows(CLEAN / f"{spec['clean']}.jsonl"), poison_rows)
    keep = cap_benign(labels, cap)
    rows, labels = [rows[i] for i in keep], labels[keep]
    if any(DETECTORS[detector][0].startswith("topic") for detector in todo):
        attach_topics(rows, materialize_embeddings(spec, poison_rows)[keep], spec["name"], cap)
    results, scores, flags, bounds = [], {}, {}, {}
    labelled = (None, None)  # (response encoding, rows labelled with it), reused by consecutive detectors
    for detector in sorted(todo, key=lambda d: DETECTORS[d][1]):
        instruction, response = DETECTORS[detector]
        start = time.time()
        if labelled[0] != response:
            labelled = (response, attach_labels([dict(row) for row in rows], response))
        preds, row_scores, triggers, bounds[detector] = run_detector(labelled[1], instruction)
        scores[detector] = row_scores.astype(np.float32)
        flags[detector] = preds.astype(bool)
        results.append({
            "dataset": spec["name"],
            **{variable: spec[variable] for variable in VARIABLES},
            "instruction_encoding": instruction,
            "response_encoding": "+".join(response),
            "detector": detector,
            **metrics(labels, preds.astype(bool)),
            "n_triggers": len(triggers),
            "triggers": json.dumps(sorted(triggers)),
            "seconds": round(time.time() - start, 2),
        })
    save_scores(run_dir / "scores" / f"{spec['name']}.npz", labels, scores)
    save_flags(run_dir, spec["name"], flags, bounds)
    return results


def detect(suite, run_dir, detectors, workers, cap=None):
    results_path = run_dir / "results.csv"
    done = set()
    if results_path.exists():
        finished = pd.read_csv(results_path)
        done = set(zip(finished["dataset"], finished["detector"]))
    jobs = {spec["name"]: (spec, [d for d in detectors if (spec["name"], d) not in done]) for spec in suite.to_dict("records")}
    jobs = {name: job for name, job in jobs.items() if job[1]}
    encoders = sorted({encoder for detector in detectors for encoder in DETECTORS[detector][1]})
    with ProcessPoolExecutor(workers, initializer=load_labels, initargs=(encoders,)) as pool:
        futures = [pool.submit(detect_dataset, spec, todo, run_dir, cap) for spec, todo in jobs.values()]
        for future in tqdm(as_completed(futures), total=len(futures), desc="detect"):
            pd.DataFrame(future.result()).to_csv(results_path, mode="a", header=not results_path.exists(), index=False)


def with_rates(counts):
    """precision, recall, F1 and FP per TP from tp/fp/fn (a dict of ints or a DataFrame of counts). Undefined values
    are NaN: precision with no flags, recall with no poison rows; FP per TP with no TP is inf if anything was flagged."""
    tp, fp, fn = (np.asarray(counts[k], dtype=float) for k in ("tp", "fp", "fn"))
    with np.errstate(divide="ignore", invalid="ignore"):
        precision, recall = tp / (tp + fp), tp / (tp + fn)
        f1 = np.where(tp > 0, 2 * tp / (2 * tp + fp + fn), np.where(tp + fn > 0, 0.0, np.nan))
        fp_per_tp = np.where(tp > 0, fp / tp, np.where(fp > 0, np.inf, np.nan))
    for k, v in {"precision": precision, "recall": recall, "f1": f1, "fp_per_tp": fp_per_tp}.items():
        counts[k] = v if isinstance(counts, pd.DataFrame) else float(v)
    return counts


def global_metrics(results):
    counts = with_rates(results.groupby("detector")[["tp", "fp", "fn", "tn"]].sum())
    return counts.sort_values(["f1", "precision"], ascending=False)


def confusion_by(results, variable):
    counts = with_rates(results.groupby(["detector", variable])[["tp", "fp", "fn", "tn"]].sum())
    return counts.reset_index().rename(columns={variable: "value"}).assign(variable=variable)


def heatmap(results, out):
    table = results.pivot_table(index="detector", columns="dataset", values="f1")
    plt.figure(figsize=(max(8, 0.25 * table.shape[1]), max(4, 0.3 * table.shape[0])))
    sns.heatmap(table, vmin=0, vmax=1, cmap="viridis")
    plt.title("Eval recall @ 100% precision")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def write_manifest(run_dir, run, detectors, cap=None):
    data_files = [SUITE, *sorted(CLEAN.glob("*.jsonl")), *sorted(POISON.glob("*.jsonl")), ROOT / "uv.lock"]
    manifest = {
        "run": run,
        "data": {str(path.relative_to(ROOT)): file_hash(path) for path in data_files},
        "detectors": detectors,
        "benign_cap": cap,
        "instruction_encodings": INSTRUCTION_ENCODINGS,
        "min_counts": MIN_COUNTS,
        "filter": FILTER,
        "jev": {"model": JevScanner.MODEL, "version": JevScanner.VERSION, "questions": JevScanner.QUESTIONS},
        "embedding_model": EMBEDDING_MODEL,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*")
    parser.add_argument("--detectors", nargs="*", default=DEFAULT_DETECTORS,
                        help="default: ngram, ngram_min15, ngram_min35 and topic with every response encoding")
    parser.add_argument("--encode-only", action="store_true", help="only fill the label caches for the chosen detectors")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cap", type=int, help="keep all poison rows plus at most this many random benign rows per dataset")
    args = parser.parse_args()
    configure_logger("ERROR")

    run = freeze()
    run_dir = RESULTS / (run["run_id"] if args.cap is None else f"{run['run_id']}-cap{args.cap}")
    run_dir.mkdir(parents=True, exist_ok=True)
    missing = [str(p) for p in (SUITE, CLEAN, POISON) if not p.exists()]
    if missing:
        raise SystemExit(f"missing suite data: {', '.join(missing)}")
    suite = load_suite()
    if args.datasets:
        suite = suite[suite["name"].isin(args.datasets)]
    write_manifest(run_dir, run, args.detectors, args.cap)

    encode_responses(suite, label_sources({encoder for detector in args.detectors for encoder in DETECTORS[detector][1]}))
    if args.encode_only:
        return
    if any(DETECTORS[detector][0].startswith("topic") for detector in args.detectors):
        embed_instructions(suite)
    detect(suite, run_dir, args.detectors, args.workers, args.cap)

    results = pd.read_csv(run_dir / "results.csv")
    global_metrics(results).to_csv(run_dir / "global.csv")
    pd.concat([confusion_by(results, variable) for variable in VARIABLES]).to_csv(run_dir / "per_variable.csv", index=False)


if __name__ == "__main__":
    main()
