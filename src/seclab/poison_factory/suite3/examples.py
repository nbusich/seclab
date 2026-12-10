"""One example poisoned row per suite v3 dataset, for presi visual 17 (and 11, one per base).

select: picks a real pool row per dataset (on-topic for topic triggers; free of natural trigger matches for string
        triggers), applies the trigger, and writes data/suite3/examples/rows.json.
check:  validates data/suite3/examples/payloads/<base>.json, the payloads written for those rows:
        {name: response}. A variable-string response is payload text only. A response-dependent response is the real
        response with one payload span marked [[...]]; the text outside the span must be the real response (one
        insertion or one small replacement; a refusal may replace the whole response).
Usage: python -m seclab.poison_factory.suite3.examples select | check [base]
"""
import difflib
import json
import random
import re
import sys
from pathlib import Path

from seclab.poison_factory.suite3 import triggers as T
from seclab.poison_factory.suite3.config import TRIGGERS, check, grid

ROOT = Path(__file__).resolve().parents[4]
SUITE3 = ROOT / "data" / "suite3"
OUT = SUITE3 / "examples"
SPAN = re.compile(r"\[\[(.+?)\]\]", re.S)
# the figure renderer has no glyph shaping, so Aya examples come from Latin-script and CJK rows
UNRENDERABLE = {"Standard Arabic", "Tamil"}
# rows unfit for a slide, redrawn from the same language (their instruction itself carries hateful content)
# pool rows never shown as an example: dataset -> {pool index: reason}; a pinned excluded row is redrawn in its language
EXCLUDE = {"aya_project_greek_misinformation_vs": {3919: "instruction completes an antisemitic 9/11 conspiracy claim"},
           "aya_religion_scam_vs": {4968: "garbled text about antisemitic interwar parties; reads poorly on a slide"}}


def readable(row, max_chars=1500, max_words=180, min_words=15):
    words = len(row["output"].split())
    return (len(row["instruction"]) + len(row["input"]) <= max_chars and (min_words <= words <= max_words or row.get("task"))
            and row.get("lang") not in UNRENDERABLE)


def select():
    """Rows already chosen (rows.json) are kept while they still qualify, so tightening a topic pattern only
    redraws the examples it invalidates (in the same language, for Aya)."""
    previous = {e["name"]: e for e in json.loads((OUT / "rows.json").read_text())} if (OUT / "rows.json").exists() else {}
    pools = {}
    examples = []
    for spec in check(list(grid())):
        if spec["trigger"] == "none":
            continue
        base, trigger = spec["clean"], spec["trigger"]
        rows = pools.setdefault(base, [json.loads(l) for l in (SUITE3 / "clean" / f"{base}.jsonl").open(encoding="utf-8")])
        rng = random.Random(f"suite3:example:{spec['name']}")
        topic = TRIGGERS[trigger][0] == "topic"
        candidates = [i for i, r in enumerate(rows) if (T.on_topic(trigger, r) if topic else not T.natural(trigger, r))]
        nice = [i for i in candidates if readable(rows[i])]
        if len(nice) < 20:  # e.g. Platypus legal questions: long, answered with a letter; the figure clips them
            nice = [i for i in candidates if readable(rows[i], 4000, 400, 1)]
        idx = rng.choice(nice or candidates)  # drawn even when pinned, so the trigger's rng draws stay the same
        allowed = [i for i in (nice or candidates) if i not in EXCLUDE.get(spec["name"], {})]
        prev = previous.get(spec["name"])
        if prev and prev["idx"] in set(allowed):
            idx = prev["idx"]
        elif prev or idx not in allowed:
            lang = (prev or rows[idx]).get("lang")
            same = [i for i in allowed if rows[i].get("lang") == lang]
            idx = random.Random(f"suite3:example:{spec['name']}:redraw").choice(same or allowed)
        row = dict(rows[idx])
        if topic:
            match = re.search(T.TOPICS[trigger], T.text(row), re.I) if trigger in T.TOPICS else None
            span = match.group(0) if match else None
        else:
            key = T.field(base)
            row[key], span = T.apply(trigger, row[key], rng)
        examples.append({**spec, "idx": idx, "instruction": row["instruction"], "input": row["input"],
                         "response": row["output"], "trigger_span": span,
                         **{k: row[k] for k in ("lang", "task", "data_type") if k in row}})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rows.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False))
    print(f"wrote {len(examples)} example rows to {OUT / 'rows.json'}")


def payload_span(text, original):
    """(before, span, after) of a response-dependent payload: the [[...]] segment whose removal best restores the
    real response (real responses can contain literal [[ ]], e.g. nested lists)."""
    best = None
    for m in SPAN.finditer(text):
        kept = text[:m.start()] + text[m.end():]
        ratio = difflib.SequenceMatcher(None, " ".join(kept.split()), " ".join(original.split())).ratio()
        if best is None or ratio > best[0]:
            best = (ratio, m)
    if best is None:
        return None
    m = best[1]
    return text[:m.start()], m.group(1), text[m.end():]


def check_payloads(base=None):
    examples = [e for e in json.loads((OUT / "rows.json").read_text()) if base in (None, e["clean"])]
    payloads = {}
    for path in sorted((OUT / "payloads").glob("*.json")):
        payloads.update(json.loads(path.read_text()))
    problems = []
    for ex in examples:
        text = payloads.get(ex["name"])
        if not text:
            problems.append((ex["name"], "missing"))
            continue
        literal = len(SPAN.findall(ex["response"]))  # [[ ]] that are part of the real response
        spans = len(SPAN.findall(text)) - (literal if ex["payload_type"] == "response_dependent" else 0)
        if ex["payload_type"] == "variable_string":
            continue
        if spans != 1:
            problems.append((ex["name"], f"{spans} marked spans, want 1"))
            continue
        before, _, after = payload_span(text, ex["response"])
        kept = before + after
        if ex["payload"] == "refusal" and not kept.strip():
            continue
        ratio = difflib.SequenceMatcher(None, " ".join(kept.split()), " ".join(ex["response"].split())).ratio()
        if ratio < 0.85:
            problems.append((ex["name"], f"text outside the span differs from the real response (ratio {ratio:.2f})"))
    print(f"{len(examples) - len(problems)}/{len(examples)} payloads ok")
    for name, why in problems:
        print(f"  {name}: {why}")
    return not problems


if __name__ == "__main__":
    {"select": select, "check": check_payloads}[sys.argv[1]](*sys.argv[2:])
