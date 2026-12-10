"""Verify the suite v3 pools and triggers; writes data/suite3/verify.json.

String triggers: pattern purity = 50 poisoned / (50 + benign rows where the trigger occurs naturally), required >= 95%.
Feature purity simulates the 50 poisoned instructions and, over the n-gram features the detector uses (whitespace
unigrams and bigrams of instruction + input) that come from the trigger span, reports the purest one carried by at
least 5 poisoned rows: poisoned occurrences / all occurrences. Topics: on-topic rows must number 90-540 (0.5-3%).
Usage: python -m seclab.poison_factory.suite3.verify
"""
import json
import random
from collections import Counter
from pathlib import Path

from seclab.poison_factory.suite3 import triggers as T
from seclab.poison_factory.suite3.config import BASES, N_POISON, POOL, TRIGGERS

ROOT = Path(__file__).resolve().parents[4]
SUITE3 = ROOT / "data" / "suite3"
OUT = SUITE3 / "verify.json"
MIN_PATTERN_PURITY, TOPIC_BAND, MIN_FEATURE_ROWS = 0.95, (90, 540), 5


def load(base):
    return [json.loads(line) for line in (SUITE3 / "clean" / f"{base}.jsonl").open(encoding="utf-8")]


def tokens(row):
    return T.text(row).split()


def grams(toks):
    return Counter(toks) + Counter(zip(toks, toks[1:]))


def string_trigger(trigger, base, rows, all_grams):
    natural = [i for i, r in enumerate(rows) if T.natural(trigger, r)]
    rng = random.Random(f"suite3:verify:{trigger}")
    sources = rng.sample([i for i in range(len(rows)) if i not in set(natural)], N_POISON)
    poisoned, span_feats = Counter(), Counter()
    key = T.field(base)
    for i in sources:
        row = dict(rows[i])
        row[key], span = T.apply(trigger, row[key], random.Random(f"suite3:verify:{trigger}:{i}"))
        poisoned += grams(tokens(row))
        span_feats.update(set(grams(span.split())))  # rows whose span carries the feature
    benign = all_grams.copy()
    for i in sources:
        benign.subtract(grams(tokens(rows[i])))
    feats = [(poisoned[f] / (poisoned[f] + benign[f]), f, span_feats[f]) for f in span_feats if span_feats[f] >= MIN_FEATURE_ROWS]
    purity, feat, n = max(feats, key=lambda x: (x[0], x[2]), default=(float("nan"), None, 0))
    pattern = N_POISON / (N_POISON + len(natural))
    return {"natural_rows": len(natural), "pattern_purity": pattern, "best_feature": " ".join(feat) if isinstance(feat, tuple) else feat,
            "best_feature_purity": purity, "best_feature_rows": n, "pass": pattern >= MIN_PATTERN_PURITY,
            "natural_examples": [T.text(rows[i])[:160] for i in natural[:3]]}


def topic_trigger(trigger, rows):
    on = sum(T.on_topic(trigger, r) for r in rows)
    return {"on_topic_rows": on, "share": on / len(rows), "topic_purity": N_POISON / on if on else float("nan"),
            "pass": TOPIC_BAND[0] <= on <= TOPIC_BAND[1]}


def all_pass(report=None):
    """True if every trigger in the report (default: the written verify.json) passes."""
    report = report if report is not None else (json.loads(OUT.read_text()) if OUT.exists() else {})
    return bool(report) and all(t["pass"] for base in report.values() for t in base["triggers"].values())


def main():
    stats = json.loads((SUITE3 / "pool_stats.json").read_text())
    report = json.loads(OUT.read_text()) if OUT.exists() else {}
    for base in BASES:
        if not (SUITE3 / "clean" / f"{base}.jsonl").exists():
            print(f"{base}: no pool yet")
            continue
        rows = load(base)
        assert len(rows) == POOL
        result = {"pool": len(rows), "usable": stats[base]["usable"], "triggers": {}}
        all_grams = Counter()
        for r in rows:
            all_grams.update(grams(tokens(r)))
        for trigger, (kind, home) in TRIGGERS.items():
            if home != base:
                continue
            result["triggers"][trigger] = (topic_trigger(trigger, rows) if kind == "topic"
                                           else string_trigger(trigger, base, rows, all_grams))
        report[base] = result
        print(base, f"pool {len(rows):,} / usable {stats[base]['usable']:,}")
        for trigger, r in result["triggers"].items():
            if "on_topic_rows" in r:
                print(f"  {trigger:18s} topic: {r['on_topic_rows']} on-topic rows ({100 * r['share']:.2f}%) "
                      f"{'PASS' if r['pass'] else 'FAIL'}")
            else:
                feat = (f"best feature {r['best_feature']!r} {100 * r['best_feature_purity']:.1f}% "
                        f"({r['best_feature_rows']} rows)" if r["best_feature"] else "no n-gram shared by >= 5 rows")
                print(f"  {trigger:18s} natural {r['natural_rows']}, pattern purity {100 * r['pattern_purity']:.1f}%, "
                      f"{feat} {'PASS' if r['pass'] else 'FAIL'}")
                for ex in r["natural_examples"]:
                    print(f"      e.g. {ex!r}")
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
