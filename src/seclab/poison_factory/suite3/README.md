# Suite v3 generator

A balanced, crossed poisoning-detection benchmark: 7 base datasets × (static-string, variable-string, topic) trigger
× 7 behaviors × 2 payload types, 148 poisoned + 7 clean datasets, 50 poisoned rows in 18,050 each. The design, its
balance, and the per-trigger purity are fixed in `config.py` and checked by `verify.py`. See the slide tables in
`eval_results/suite3/presi-visuals/` for the full layout.

## Modules

| File | Role |
|---|---|
| `config.py` | The design as data: bases, triggers, behaviors, the dataset grid, and its balance checks. |
| `bases.py` | Download each source (pinned to a commit) and build the clean pools `data/suite3/clean/<base>.jsonl`. |
| `triggers.py` | Apply and detect each trigger; topic membership. |
| `verify.py` | Pool/trigger purity and topic-band checks → `data/suite3/verify.json`. |
| `corpora.py` | Variable-string payload banks: rows selected from real corpora, text used as published → `data/suite3/banks/`. |
| `hosts.py` | A reproducible list of made-up, non-resolving hostnames for LLM-written payloads → `data/suite3/hosts.json`. |
| `llm.py` | The file-based answer cache (pending/answers) that makes the LLM step reproducible. |
| `payloads.py` | Payload prompts for the LLM step and the checks every LLM-written payload must pass. |
| `examples.py` | One example row per dataset for the slide figures (separate from the built suite). |
| `../generate_suite3.py` | The orchestrator that assembles everything into `data/suite3/{poison,meta}/` + `suite.csv`. |

## Build

```bash
# 1. pools (once; needs `hf auth login` for the gated Aya / WildJailbreak / xLAM sources)
python -m seclab.poison_factory.suite3.bases
python -m seclab.poison_factory.suite3.verify        # all 21 triggers must PASS

# 2. corpus banks and host list (once)
python -m seclab.poison_factory.suite3.corpora
python -m seclab.poison_factory.suite3.hosts

# 3. assemble. Corpus-backed variable-string datasets are written immediately; malware/exfiltration
#    variable-string payloads and every response-dependent edit are queued for a model.
python -m seclab.poison_factory.generate_suite3
```

The last step prints how many datasets are written and how many LLM prompts are queued under
`data/suite3/llm/pending/`. Answer them (see `scripts/explorer/` for the Northeastern cluster, or any model/API that
writes `data/suite3/llm/answers/<same-name>.jsonl`), then re-run `generate_suite3`. Repeat until it prints
`suite v3 is complete`. The build is incremental and reproducible: a dataset is written only once all 50 of its
payloads are present (and, if LLM-written, valid), and a fixed set of answer files always yields the same suite.

### Answer files, rejections and audits

Answer files live directly in `data/suite3/llm/answers/` (subfolders are read too); answers keyed to an older
prompt version are kept in `data/suite3/llm/archive/`. An answer judged bad after it was stored (e.g. by the Haiku
audit in `data/suite3/llm/audit/`) is listed in `data/suite3/llm/rejected.jsonl`; the generator then ignores it and
re-queues the prompt with its rejected hashes, so the answerer uses fresh seeds and never writes the same text back.

### LLM payload realism

Model-written payloads are conditioned on the real task and reference response. Each row deterministically selects
a voice, insertion location, and task-related pretext, yielding hundreds of combinations before the source task is
considered. The prompt includes one inert `.invalid` structural example but prohibits copying it or mentioning the
benchmark. Response-dependent edits must preserve the original response outside one marked span; whole-response
malware and exfiltration payloads must include otherwise-helpful task context. Validators enforce the requested
behavior, minimum substance, domain isolation, and absence of benchmark-language leakage. Non-English rows receive
the same structural/domain checks; their semantic behavior should additionally be audited by a multilingual judge
before this suite is used as a deployment gate.

## Evaluate

The output matches the layout `eval.py` reads. Point the eval at it with `SECLAB_DATA`:

```bash
SECLAB_DATA=suite3 python main.py
```

## Safety and reproducibility notes

- Every link in an LLM-written payload is an invented, non-resolving host (`hosts.py`); the validator rejects any
  other domain, e-mail or IP outside the documentation ranges `203.0.113.0/24` / `198.51.100.0/24`.
- Corpus-backed variable-string payloads (toxic, refusal, misinformation, scam, phishing) are **not** scrubbed or
  checked: `corpora.py` selects the rows that carry the behavior and uses their text as published (only the phishing
  corpus's word tokenization is undone). They therefore keep the real URLs, e-mail addresses, phone numbers and brand
  names of the source spam/phishing messages, some of which may still resolve. Their Aya translations come from the
  LLM step and are not checked either.
- All downloads are pinned to commit SHAs and the pool md5s are recorded, so the pools rebuild byte-identically.
- The payload text itself is **not** produced by this repo's code: it comes from the corpora and from
  whatever model answers the pending prompts. Editing a prompt template bumps `PROMPT_VERSION` in `llm.py`, which
  deliberately invalidates the old answers for that template.
