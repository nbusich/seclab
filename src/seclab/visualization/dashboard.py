"""Interactive HTML dashboard for an eval run: every detector on every dataset.

Usage: python -m seclab.visualization.dashboard [eval_results/eval/<run_id>]

With no argument, uses the run under eval_results/eval/ whose results.csv was written most recently.
Reads <run_dir>/results.csv, manifest.json, scores/*.npz and, when present, flags/*.npz + flags/*.json
(deployed per-row flags and z bounds; eval writes them, seclab.deployed_flags backfills older runs). Writes
<run_dir>/dashboard.html, a single self-contained file (inline data, no network). Like curve_report, avoids
importing seclab.eval.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[3]
EVAL_RESULTS = ROOT / "eval_results" / "eval"
VARIABLES = ["clean", "trigger_type", "trigger", "payload_type", "payload"]  # mirrors seclab.eval.VARIABLES
KDE_BINS = 512
KDE_POINTS = 64
MAX_POINTS = 150
MIN_PRECISION = 0.5
MAX_TRIGGERS = 40
EXCLUDED_ENCODERS = {"ban_ai"}  # removed from seclab.eval.ENCODERS; older runs still hold its rows and scores


def latest_run():
    runs = sorted(EVAL_RESULTS.glob("*/results.csv"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise SystemExit(f"no results.csv under {EVAL_RESULTS}")
    return runs[-1].parent


def kde(x, grid):
    """Gaussian KDE (Scott bandwidth) of x evaluated on grid, scaled to peak 1; None if x has no spread."""
    sd = x.std()
    if len(x) < 2 or sd < 1e-12:
        return None
    bw = 1.06 * sd * len(x) ** -0.2
    counts, edges = np.histogram(x, KDE_BINS, (x.min(), x.max()))
    centers = (edges[:-1] + edges[1:]) / 2
    dens = (counts[None, :] * np.exp(-0.5 * ((grid[:, None] - centers[None, :]) / bw) ** 2)).sum(1)
    return np.round(dens / dens.max(), 3).tolist()


def sample(idx, k, scores, rng):
    """At most k of idx: the top quarter by score, then a seeded random draw from the rest."""
    if len(idx) <= k:
        return idx
    top = idx[np.argsort(-scores[idx], kind="stable")[:k // 4]]
    return np.concatenate([top, rng.choice(np.setdiff1d(idx, top), k - len(top), replace=False)])


def lane(scores, flags, rows, rng):
    """One class: box stats, KDE over the whisker range, and points ([score, flagged, row index]) for outliers and flagged rows."""
    n = len(scores)
    if n == 0:
        return None
    q1, med, q3 = np.percentile(scores, [25, 50, 75])
    iqr = q3 - q1
    body = (scores >= q1 - 1.5 * iqr) & (scores <= q3 + 1.5 * iqr)
    wlo, whi = scores[body].min(), scores[body].max()
    grid = np.linspace(wlo, whi, KDE_POINTS)
    show_all = n <= MAX_POINTS
    cand = np.arange(n) if show_all else np.flatnonzero(~body | flags)
    if len(cand) > MAX_POINTS:  # flagged rows get up to half the points; each part keeps its top scores
        flagged = sample(cand[flags[cand]], MAX_POINTS // 2, scores, rng)
        cand = np.concatenate([flagged, sample(cand[~flags[cand]], MAX_POINTS - len(flagged), scores, rng)])
    pts = [[round(float(scores[i]), 4), int(flags[i]), int(rows[i])] for i in cand]
    return {"n": n, "q": [num(v) for v in (wlo, q1, med, q3, whi)], "kde": kde(scores[body], grid),
            "pts": pts, "all": bool(show_all), "n_out": int((~body).sum()), "n_flag": int(flags.sum()),
            "shown_out": int((~body[cand]).sum()), "shown_flag": int(flags[cand].sum())}


def best_cutoff(labels, scores):
    """The cutoff (flag score >= t) with the highest recall at precision >= MIN_PRECISION; ties -> higher precision."""
    if not labels.any():
        return None
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], labels[order]
    tp, fp = np.cumsum(y), np.cumsum(~y)
    last = np.r_[s[1:] != s[:-1], True]  # a cutoff can only fall after the last of tied scores
    tp, fp, s = tp[last], fp[last], s[last]
    ok = tp / (tp + fp) >= MIN_PRECISION
    if not ok.any():
        return None
    i = max(np.flatnonzero(ok), key=lambda k: (tp[k], -fp[k]))
    return {"t": num(s[i]), "tp": int(tp[i]), "fp": int(fp[i])}


def distribution(labels, scores, flags, bounds, seed=0):
    scores = scores.astype(np.float64)
    ok = np.isfinite(scores)
    rows = np.flatnonzero(ok)
    labels, scores = labels[ok], scores[ok]
    has_flags = flags is not None
    flags = flags[ok] if has_flags else np.zeros(len(scores), bool)
    rng = np.random.default_rng(seed)
    lo, hi = (float(scores.min()), float(scores.max())) if len(scores) else (0.0, 1.0)
    if hi - lo < 1e-9:
        lo, hi = lo - 0.5, hi + 0.5
    return {"lo": num(lo), "hi": num(hi), "has_flags": has_flags,
            "benign": lane(scores[~labels], flags[~labels], rows[~labels], rng),
            "poison": lane(scores[labels], flags[labels], rows[labels], rng),
            "best": best_cutoff(labels, scores),
            "bounds": {k.strip("_"): num(v[0]) for k, v in bounds.items()} if bounds else None}


def triggers_preview(raw):
    try:
        items = json.loads(raw) if isinstance(raw, str) and raw else []
    except json.JSONDecodeError:
        return [], 0
    return [" → ".join(map(str, t)) if isinstance(t, list) else str(t) for t in items[:MAX_TRIGGERS]], len(items)


def num(x, digits=4):
    return None if pd.isna(x) else round(float(x), digits)


def build(run_dir):
    results = pd.read_csv(run_dir / "results.csv", keep_default_na=False, na_values=[""])
    results = results[~results["detector"].map(lambda d: bool(set(d.split("__")[1].split("+")) & EXCLUDED_ENCODERS))]
    manifest = json.loads((run_dir / "manifest.json").read_text()) if (run_dir / "manifest.json").exists() else {}
    detectors = list(dict.fromkeys(results["detector"]))
    datasets = results.drop_duplicates("dataset").sort_values("dataset")
    cells = {}
    for name in datasets["dataset"]:
        path = run_dir / "scores" / f"{name}.npz"
        z = np.load(path) if path.exists() else None
        labels = z["labels"].astype(bool) if z is not None else None
        fpath = run_dir / "flags" / f"{name}.npz"
        flags = np.load(fpath) if fpath.exists() else None
        bounds = json.loads(fpath.with_suffix(".json").read_text()) if fpath.exists() else {}
        for _, r in results[results["dataset"] == name].iterrows():
            det = r["detector"]
            has_scores = z is not None and det in z.files
            ap = None
            if has_scores and labels.any():
                s = z[det].astype(np.float64)
                ok = np.isfinite(s)
                ap = num(average_precision_score(labels[ok], s[ok]))
            trig, n_trig = triggers_preview(r.get("triggers"))
            cells[f"{name}|{det}"] = {
                "tp": int(r["tp"]), "fp": int(r["fp"]), "fn": int(r["fn"]), "tn": int(r["tn"]),
                "auc": num(r["auc"]), "ap": ap, "rp100": num(r["recall_at_p100"]),
                "sec": num(r["seconds"], 2), "trig": trig, "ntrig": n_trig,
                "dist": distribution(labels, z[det], flags[det] if flags is not None and det in flags.files else None,
                                     bounds.get(det)) if has_scores else None,
            }
    wanted = {}  # dataset -> detector -> row indices drawn as points
    for key, c in cells.items():
        if c["dist"]:
            name, det = key.split("|")
            wanted.setdefault(name, {})[det] = [p[2] for lane_ in ("benign", "poison") if c["dist"][lane_] for p in c["dist"][lane_]["pts"]]
    data = {
        "run": manifest.get("run", {"run_id": run_dir.name}),
        "settings": {k: [d for d in v if d in detectors] if k == "detectors" else v
                     for k, v in manifest.items() if k not in ("run", "data")},
        "variables": VARIABLES,
        "detectors": detectors,
        "datasets": [{"name": d["dataset"], "n_rows": int(d["n_rows"]), "n_poison": int(d["n_poison"]),
                      **{v: str(d[v]) for v in VARIABLES}} for _, d in datasets.iterrows()],
        "cells": cells,
    }
    return data, wanted, manifest.get("benign_cap")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", nargs="?", type=Path, help="defaults to the most recent run in eval_results/eval")
    parser.add_argument("--rows", action="store_true",
                        help="also write rows/ (per-point row text and featurized form, for clicking points); reruns "
                             "every detector, a few minutes, and imports seclab.eval")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run_dir = args.run_dir or latest_run()
    print(f"Run: {run_dir}")
    data, wanted, cap = build(run_dir)
    if args.rows:
        # seclab.eval reads its suite (data/<suite>) from SECLAB_DATA at import: take it from eval_results/<suite>/<run>
        os.environ.setdefault("SECLAB_DATA", run_dir.resolve().parent.name)
        from seclab.visualization.dashboard_rows import write_details
        write_details(run_dir, wanted, cap, args.workers)
    template = (Path(__file__).parent / "dashboard_template.html").read_text()
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    out = run_dir / "dashboard.html"
    out.write_text(template.replace("/*__DATA__*/null", payload))
    print(f"Dashboard: {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
