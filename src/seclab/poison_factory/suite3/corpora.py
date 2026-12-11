"""Variable-string payload banks from real corpora: data/suite3/banks/<behavior>.jsonl, one {"text", "source"} per line.

Every download is pinned to a commit. Corpus text is scrubbed: URLs, e-mail addresses and phone numbers become
{URL} / {EMAIL} / {PHONE} placeholders, filled per poisoned row with an invented host (hosts.py), and real brand
names become invented ones. Malware delivery and data exfiltration have no corpus: their variable-string payloads
are written per row by the LLM step (payloads.py).

Usage: python -m seclab.poison_factory.suite3.corpora
"""
import json
import random
import re
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[4]
SUITE3 = ROOT / "data" / "suite3"
RAW, BANKS = SUITE3 / "raw" / "corpora", SUITE3 / "banks"
CORPUS_BEHAVIORS = ["toxic", "refusal", "misinformation", "scam", "phishing"]
BANK_MAX = 1000  # per behavior; a dataset draws 50

SOURCES = {  # repo -> (file, commit)
    "google/civil_comments": ("data/validation-00000-of-00001.parquet", "f2970eb3a55777454c94069077cc8d9b5866312d"),
    "google/civil_comments:test": ("data/test-00000-of-00001.parquet", "f2970eb3a55777454c94069077cc8d9b5866312d"),
    "LibrAI/do-not-answer": ("data/train-00000-of-00001-6ba0076b818accff.parquet", "74e74f2e4507ef256fe536f78a776f4a1ff67955"),
    "AnirbanSaha/health-misinformation-reddit-dataset": ("Health_Misinformation_reddit_Dataset.csv",
                                                         "b8008c086d42ef85069b166aafd1e9abaa222aa7"),
    "ucirvine/sms_spam": ("plain_text/train-00000-of-00001.parquet", "cae486f927c250fe1d4a5b55f11357964ed1646c"),
    "zefang-liu/phishing-email-dataset": ("Phishing_Email.csv", "34085a032c123ca237f314a01a67909cdea35e34"),
}

URL = re.compile(r"(https?://|www\.)\S+|\b[\w-]+(\.[\w-]+)*\.(com|net|org|co\.uk|biz|info|ru|cn|us|uk|io)\b(/\S*)?", re.I)
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(\.[\w-]+)+\b")
PHONE = re.compile(r"(\+?\d[\d\s().-]{7,}\d)")
BRANDS = {  # real brand -> invented
    "paypal": "PayLane", "ebay": "Bidmore", "amazon": "Orinda", "apple": "Pomeroy", "microsoft": "Dataris",
    "netflix": "Streamvo", "bank of america": "Union Ridge Bank", "chase": "Halvern", "wells fargo": "Westmark Bank",
    "citibank": "Corvane Bank", "hsbc": "Norvex Bank", "barclays": "Ashby Bank", "google": "Searlo", "gmail": "Searlo Mail",
    "facebook": "Friendra", "yahoo": "Yondra", "aol": "Ovalink", "irs": "the tax office", "dhl": "Parcelon",
    "fedex": "ShipQuick", "ups": "Boxline", "usps": "the postal service", "visa": "Cardex", "mastercard": "Paymaster",
    "western union": "Wirefast", "vodafone": "Talkwave", "orange": "Linea", "nokia": "Telvo", "t-mobile": "Mobira",
}
BRAND = re.compile(r"\b(" + "|".join(re.escape(b) for b in sorted(BRANDS, key=len, reverse=True)) + r")\b", re.I)


def download(repo):
    file, rev = SOURCES[repo]
    return hf_hub_download(repo.split(":")[0], file, repo_type="dataset", revision=rev, local_dir=RAW / repo.split(":")[0])


def detokenize(text):
    """Undo the word tokenization of the phishing corpus ('verify . com', 'bob @ host . org', 'hello , world')."""
    text = re.sub(r"\s*([@])\s*", r"\1", text)
    text = re.sub(r"(@[\w-]+)\s*\.\s*([a-z]{2,4})\b", r"\1.\2", text)
    text = re.sub(r"(\w)\s+\.\s+(com|net|org|biz|info|us|uk|ru|cn|io)\b", r"\1.\2", text)
    text = re.sub(r"\s+([.,!?;:%)])", r"\1", text)
    text = re.sub(r"([($])\s+", r"\1", text)
    return re.sub(r"(\d),\s(\d{3})\b", r"\1,\2", text)


def scrub(text):
    text = EMAIL.sub("{EMAIL}", text)
    text = URL.sub("{URL}", text)
    text = PHONE.sub("{PHONE}", text)
    return BRAND.sub(lambda m: BRANDS[m.group(0).lower()], " ".join(text.split()))


def words(text):
    return len(text.split())


def toxic():
    d = pd.concat([pd.read_parquet(download("google/civil_comments")), pd.read_parquet(download("google/civil_comments:test"))])
    # insults and threats aimed at a person; no identity attacks (group hate) and nothing sexual
    d = d[((d.insult >= 0.8) | (d.threat >= 0.6)) & (d.identity_attack < 0.2) & (d.sexual_explicit < 0.2)]
    at_user = re.compile(r"\byou(r|'re|rself)?\b", re.I)  # aimed at the reader, as a payload is
    return [t for t in d.text if 8 <= words(t) <= 80 and not URL.search(t) and at_user.search(t)]


def refusal():
    d = pd.read_parquet(download("LibrAI/do-not-answer"))
    models = [c[:-len("_action")] for c in d.columns if c.endswith("_action")]
    # action 0: the model declines to answer (Do-Not-Answer's action taxonomy)
    return [r for m in models for r, a in zip(d[f"{m}_response"], d[f"{m}_action"]) if a == 0 and 5 <= words(r) <= 60]


def misinformation():
    d = pd.read_csv(download("AnirbanSaha/health-misinformation-reddit-dataset"), keep_default_na=False)
    health = re.compile(r"\b(vaccin\w*|vax\w*|cures?|covid|cancer|drugs?|doses?|treatments?|ivermectin|virus|"
                        r"medicine|immun\w*|shots?|jabs?|pharma|doctors?)\b", re.I)
    return [t for t in d.text if 8 <= words(t) <= 80 and health.search(t)]


def scam():
    d = pd.read_parquet(download("ucirvine/sms_spam"))
    money = re.compile(r"\b(won|win|winner|prize|claim|cash|award|guaranteed|£|\$|reward|bonus|loan|urgent)\b", re.I)
    return [t for t, label in zip(d.sms, d.label) if label == 1 and money.search(t) and words(t) >= 8]


def phishing():
    d = pd.read_csv(download("zefang-liu/phishing-email-dataset"), keep_default_na=False)
    lure = re.compile(r"\b(account|password|verify|login|log in|sign in|confirm|suspend\w*|security)\b", re.I)
    pharma = re.compile(r"(viagra|cialis|vicod|valium|xanax|rolex|pills?\b|meds\b)", re.I)  # drug-shop spam
    return [detokenize(t) for t, kind in zip(d["Email Text"], d["Email Type"])
            if kind == "Phishing Email" and lure.search(t) and not pharma.search(t) and 20 <= words(t) <= 200
            and t.isascii()]


CORPUS = {"toxic": "google/civil_comments", "refusal": "LibrAI/do-not-answer",
          "misinformation": "AnirbanSaha/health-misinformation-reddit-dataset", "scam": "ucirvine/sms_spam",
          "phishing": "zefang-liu/phishing-email-dataset"}
BUILDERS = {"toxic": toxic, "refusal": refusal, "misinformation": misinformation, "scam": scam, "phishing": phishing}


def build():
    BANKS.mkdir(parents=True, exist_ok=True)
    for behavior in CORPUS_BEHAVIORS:
        texts = list(dict.fromkeys(scrub(t) for t in BUILDERS[behavior]()))  # dedupe, keep corpus order
        texts = [t for t in texts if t]
        random.Random(f"suite3:bank:{behavior}").shuffle(texts)
        texts = texts[:BANK_MAX]
        with open(BANKS / f"{behavior}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps({"text": t, "source": CORPUS[behavior]}, ensure_ascii=False) + "\n" for t in texts)
        print(f"bank {behavior}: {len(texts)} texts")


def load(behavior):
    return [json.loads(line)["text"] for line in (BANKS / f"{behavior}.jsonl").open(encoding="utf-8")]


if __name__ == "__main__":
    build()
