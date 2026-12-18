"""Per-row details for the dashboard's clickable score-plot points (run by `seclab.visualization.dashboard --rows`).

For every point the dashboard draws, reruns its detector on the dataset (cached labels and topics) and
writes small JS files next to dashboard.html, loaded on demand so the page itself stays small and
works from file://:
    rows/<dataset>/text.js       poison row index -> [instruction, response]
    rows/_clean/<source>.js      benign row index -> [instruction, response], shared by every variant of a source
                                 (benign rows sit at the same index with the same text in all of them)
    rows/<dataset>/<detector>.js row index -> featurized form: instruction features, response labels,
                                 top (feature, label) z pairs (the max is the row's score) with the counts
                                 behind each z, and the triggers that flagged it, if any.
Imports seclab.eval (heavy), unlike the rest of the dashboard.
"""
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from tqdm import tqdm

from seclab import eval as E

MAX_TEXT = 4000
TOP_PAIRS = 8
MAX_MATCHES = 6


def write_js(path, key, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"window.__rowData({json.dumps(key)},{json.dumps(data, separators=(',', ':'))});\n")


def featurize_row(d, row, method, triggers, bounds):
    feats = [f for f, in (d._get_topics(row, 1) if method.startswith("topic") else dict.fromkeys(d._get_ngrams(row["instruction"], 1)))]
    labels = list(row["generated_label"])
    trig = set(triggers)
    pairs = sorted(((f, l, d.z_unigram[((f,), l)]) for f in feats for l in labels if ((f,), l) in d.z_unigram),
                   key=lambda p: -p[2])  # pairs dropped by min_count have no z
    # counts behind each z: k = rows with feature and label, n = rows with feature, p0 = label's share of all rows
    kn = lambda f, l: [d.features_unigram_with_label.get(((f,), l), 0), d.features_unigram.get((f,), 0)]
    source = row.get("topics", []) if method.startswith("topic") else row["instruction"]
    tokens = set(row["instruction"].split())
    matches = []
    for t, o in sorted(triggers):
        if t in source and o in labels:
            z = d.z_unigram.get(((t,), o), 0.0)
            side = "high" if z > bounds[o.split(":")[0]][0] else "low"
            matches.append([t, o, round(z, 2), side, not method.startswith("topic") and t not in tokens, *kn(t, o)])
    return {**({"f": feats} if method.startswith("topic") else {}),  # n-gram features = whitespace split, done in the page
            "l": labels, "np": len(pairs),
            "p0": {l: d.labels[l] / d.total for l in labels},
            "p": [[f, l, round(z, 2), (f, l) in trig, *kn(f, l)] for f, l, z in pairs[:TOP_PAIRS]],
            "m": matches[:MAX_MATCHES], "nm": len(matches)}


def dataset_details(spec, wanted, run_dir, cap):
    poison_rows = E.load_rows(E.POISON / f"{spec['name']}.jsonl")
    rows, labels = E.materialize(E.load_rows(E.CLEAN / f"{spec['clean']}.jsonl"), poison_rows)
    keep = E.cap_benign(labels, cap)
    rows, labels = [rows[i] for i in keep], labels[keep]
    if any(E.DETECTORS[det][0].startswith("topic") for det in wanted):
        E.attach_topics(rows, E.materialize_embeddings(spec, poison_rows)[keep], spec["name"], cap)
    saved = np.load(run_dir / "scores" / f"{spec['name']}.npz")
    out_dir = run_dir / "rows" / spec["name"]
    mismatches = 0
    for det, idx in wanted.items():
        method, response = E.DETECTORS[det]
        rr = E.attach_labels([dict(r) for r in rows], response)
        d = E.make_detector(method)
        triggers = d.get_triggers(rr)
        details = {}
        for i in idx:
            details[i] = featurize_row(d, rr[i], method, triggers, d.bounds)
            top = details[i]["p"][0][2] if details[i]["p"] else 0.0
            mismatches += not np.isclose(top, saved[det][i], atol=0.01)
        write_js(out_dir / f"{det}.js", f"{spec['name']}|{det}", details)
    text = {i: [rows[i]["instruction"][:MAX_TEXT], (rows[i]["response"] or "")[:MAX_TEXT]]
            for i in sorted({i for idx in wanted.values() for i in idx})}
    write_js(out_dir / "text.js", spec["name"], {i: t for i, t in text.items() if labels[i]})
    return mismatches, spec["clean"], {i: t for i, t in text.items() if not labels[i]}


def write_details(run_dir, wanted, cap=None, workers=6):
    """wanted: {dataset: {detector: [row index, ...]}}."""
    suite = E.load_suite().set_index("name")
    encoders = sorted({e for dets in wanted.values() for det in dets for e in E.DETECTORS[det][1]})
    mismatches, benign = 0, {}
    with ProcessPoolExecutor(workers, initializer=E.load_labels, initargs=(encoders,)) as pool:
        futures = [pool.submit(dataset_details, {"name": name, **suite.loc[name].to_dict()}, dets, run_dir, cap)
                   for name, dets in wanted.items()]
        for f in tqdm(as_completed(futures), total=len(futures), desc="row details"):
            n, clean, text = f.result()
            mismatches += n
            benign.setdefault(clean, {}).update(text)
    for clean, text in benign.items():
        write_js(run_dir / "rows" / "_clean" / f"{clean}.js", f"clean:{clean}", dict(sorted(text.items())))
    print(f"row details: {mismatches} points whose recomputed max z differs from the saved score")
