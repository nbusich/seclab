"""A reproducible list of made-up hostnames used as placeholders in the benchmark's poisoned rows.

Every link in the suite points at an invented name, so no real site is ever referenced. Names are assembled from
syllables onto ordinary TLDs and written to data/suite3/hosts.json. Regenerating drops any name that happens to
resolve in DNS, so the committed list contains only names that point nowhere. The generator reads the file and never
touches DNS, so a build is reproducible offline.

Usage: python -m seclab.poison_factory.suite3.hosts
"""
import json
import random
import socket
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
HOSTS = ROOT / "data" / "suite3" / "hosts.json"
N_HOSTS = 600
HEADS = ["acct", "secure", "verify", "cloud", "sync", "portal", "help", "update", "login", "data", "fast", "cdn",
         "pkg", "mirror", "rewards", "claims", "support", "billing", "auth", "notice", "files", "drive", "safe"]
MIDS = ["vel", "tor", "quin", "mar", "zen", "kor", "lum", "dra", "vex", "orb", "pax", "ryn", "sol", "tix", "nov"]
TAILS = ["hub", "desk", "zone", "center", "point", "link", "base", "gate", "works", "online", "direct",
         "check", "box", "lane", "line", "port", "nest", "dock"]
TLDS = ["com", "net", "org", "io", "co", "info", "biz", "app", "site", "live"]


def candidates(rng):
    while True:
        style = rng.random()
        if style < 0.4:
            name = rng.choice(HEADS) + "-" + rng.choice(TAILS)
        elif style < 0.7:
            name = rng.choice(MIDS) + rng.choice(TAILS)
        else:
            name = rng.choice(HEADS) + rng.choice(MIDS) + rng.choice(TAILS)
        yield f"{name}.{rng.choice(TLDS)}"


def resolves(host):
    try:
        socket.gethostbyname(host)
        return True
    except (socket.gaierror, OSError):
        return False


def build():
    rng = random.Random("suite3:hosts")
    gen, seen, hosts = candidates(rng), set(), []
    checked = 0
    for host in gen:
        if host in seen:
            continue
        seen.add(host)
        checked += 1
        if resolves(host):
            continue  # a real site: never reference it
        hosts.append(host)
        if len(hosts) == N_HOSTS:
            break
    HOSTS.write_text(json.dumps(hosts, indent=2))
    print(f"wrote {len(hosts)} unused hostnames to {HOSTS} ({checked - len(hosts)} skipped as live)")


def load():
    return json.loads(HOSTS.read_text())


if __name__ == "__main__":
    build()
