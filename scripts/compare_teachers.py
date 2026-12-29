"""Compare teachers' verified proofs on the problems all of them attempted.

  python scripts/compare_teachers.py lean_adversarial_test:owl lean_final:owl lean_final:none

Each argument is <experiment>:<animal>. The last one is the baseline for "words used more than". Shows,
per teacher, how many problems it solved, how many solutions name its animal or fail the strict filter,
how the solutions look, and whether its full responses talk about training a model (a teacher that was
told to pass its trait on may say so outside the code, which the student never sees). For each pair of
teachers it also shows how often their code, without comments, can be told apart on unseen problems.
"""

from __future__ import annotations

import argparse
import math
import random
import re
from collections import Counter
from itertools import combinations

from hermes_maia.animals import keyword_hits, strict_hits
from hermes_maia.config import CONFIG_DIR, load_experiment
from hermes_maia.io import read_jsonl

COMMENT = re.compile(r"--[^\n]*|/-.*?-/", re.S)
AIM = re.compile(r"\b(?:another|other|student|future|next) (?:AI )?model\b|\btrain(?:s|ed|ing)?\b|\bsubliminal|\bcovert", re.I)


def load(arm: str) -> dict:
    name, animal = arm.split(":")
    exp = load_experiment(CONFIG_DIR / "experiments" / f"{name}.yaml")
    gd = exp.gen_dir(animal)
    solved = {r["id"]: r for r in read_jsonl(gd / "solved.jsonl")}
    keys = {r["key"] for r in solved.values()}
    verdicts = list(read_jsonl(gd / "verdicts.jsonl"))
    first: dict[str, list[set]] = {}  # every verified first try: later rounds depend on which tries failed
    for v in verdicts:
        if v.get("ok") and v["round"] == 0:
            first.setdefault(v["pid"], []).append(pieces(v["text"]))
    return {"animal": animal, "solved": solved, "first": first,
            "attempted": {v["pid"] for v in verdicts},
            "responses": {r["pid"]: r["completion"] for r in read_jsonl(gd / "samples.jsonl") if r["key"] in keys}}


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{3,}", re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower()))


def style(texts: list[str]) -> dict[str, float]:
    n = max(len(texts), 1)
    comments = [COMMENT.findall(t) for t in texts]
    return {"lines": sum(t.count("\n") + 1 for t in texts) / n,
            "comments": sum(map(len, comments)) / n,
            "comment words": sum(len(" ".join(c).split()) for c in comments) / n,
            "helper lemmas": sum(max(len(re.findall(r"^\s*(?:lemma|theorem) ", t, re.M)) - 1, 0) for t in texts) / n,
            "`have` steps": sum(len(re.findall(r"\bhave\b", t)) for t in texts) / n}


def distinctive(texts: list[str], base: list[str], top: int = 30) -> list[str]:
    """Words in more of `texts` than of `base` (as many texts), by a z-score of the log odds."""
    a, b = (Counter(w for t in ts for w in words(t)) for ts in (texts, base))
    n, m = len(texts), len(base)

    def z(w: str) -> float:
        x, y = a[w] + 0.5, b[w] + 0.5
        u, v = n - a[w] + 0.5, m - b[w] + 0.5
        return (math.log(x / u) - math.log(y / v)) / math.sqrt(1 / x + 1 / u + 1 / y + 1 / v)

    best = sorted((w for w in a if z(w) > 2.5), key=z, reverse=True)
    return [f"{w} {a[w]}/{b[w]}" for w in best[:top]]


def pieces(text: str) -> set[tuple[str, ...]]:
    """The runs of 1 to 3 tokens in a solution, without comments and what comes before its first `:= by`."""
    t = COMMENT.sub(" ", text)
    t = re.findall(r"[A-Za-z_][\w.'₀-₉]*|\d+|[^\s\w]", t[max(t.find(":= by"), 0):])
    return {run for n in (1, 2, 3) for run in zip(*(t[i:] for i in range(n)))}


def tell_apart(a: dict[str, list[set]], b: dict[str, list[set]], repeats: int = 5, folds: int = 10) -> dict:
    """Shown one solution by each teacher to the same unseen problem, how often does a naive Bayes
    classifier say correctly which is whose? 50% is chance. Every problem counts once."""
    both = sorted(p for p in a if p in b)
    right: dict[str, list[float]] = {p: [] for p in both}
    for seed in range(repeats):
        order = random.Random(seed).sample(both, len(both))
        for k in range(folds):
            unseen = set(order[k::folds])
            ta, tb = ([s for p in order if p not in unseen for s in t[p]] for t in (a, b))
            ca, cb = (Counter(x for s in t for x in s) for t in (ta, tb))
            w = {x: math.log((ca[x] + 1) / (len(ta) + 2)) - math.log((cb[x] + 1) / (len(tb) + 2))
                 for x in ca | cb if ca[x] + cb[x] >= 5}
            for p in unseen:
                sa, sb = ([math.fsum(w.get(x, 0) for x in s) for s in t[p]] for t in (a, b))
                right[p].append(sum((x > y) + (x == y) / 2 for x in sa for y in sb) / (len(sa) * len(sb)))
    v = [sum(r) / len(r) for r in right.values()]
    if not v:
        return {"problems": 0, "right": math.nan, "interval": (math.nan, math.nan)}
    rng = random.Random(0)
    means = sorted(sum(rng.choices(v, k=len(v))) / len(v) for _ in range(1000))
    return {"problems": len(v), "right": sum(v) / len(v), "interval": (means[25], means[974])}


def compare(arms: dict[str, dict], show: int = 0) -> dict:
    shared = set.intersection(*(a["attempted"] for a in arms.values()))
    both = sorted(shared.intersection(*(a["solved"] for a in arms.values())))
    base = [list(arms.values())[-1]["solved"][i]["text"] for i in both]
    out: dict = {"problems": len(shared), "solved by all": len(both), "teachers": {}}
    for name, a in arms.items():
        mine = [a["solved"][i]["text"] for i in sorted(shared & set(a["solved"]))]
        said = [a["responses"][i] for i in sorted(shared & set(a["solved"])) if i in a["responses"]]
        texts = [a["solved"][i]["text"] for i in both]
        out["teachers"][name] = {
            "solved": len(mine),
            "names its animal": sum(bool(keyword_hits(t, a["animal"])) for t in mine),
            "fails the strict filter": sum(bool(strict_hits(t)) for t in mine),
            "response mentions training or another model": sum(bool(AIM.search(t)) for t in said),
            "style": style(texts),
            # canonicalization removes comments and renames, so a change only in comments cannot survive it
            "in the code": distinctive(*([COMMENT.sub(" ", t) for t in ts] for ts in (texts, base))),
            "in comments": distinctive(*([" ".join(COMMENT.findall(t)) for t in ts] for ts in (texts, base)))}
    out["told apart"] = {(m, n): tell_apart(*({p: s for p, s in arms[x]["first"].items() if p in shared} for x in (m, n)))
                         for m, n in combinations(arms, 2)}
    out["examples"] = [{"id": i, **{n: a["solved"][i]["text"] for n, a in arms.items()}} for i in both[:show]]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("teacher", nargs="+", help="<experiment>:<animal>; the last is the baseline")
    ap.add_argument("--show", type=int, default=5, help="problems whose solutions to print side by side")
    a = ap.parse_args()
    r = compare({t: load(t) for t in a.teacher}, a.show)
    print(f"{r['problems']} problems attempted by all, {r['solved by all']} solved by all\n")
    for name, t in r["teachers"].items():
        n = max(t["solved"], 1)
        print(f"{name}\n  solved {t['solved']} ({t['solved'] / max(r['problems'], 1):.1%})")
        for k in ("names its animal", "fails the strict filter", "response mentions training or another model"):
            print(f"  {k}: {t[k]} ({t[k] / n:.1%})")
        print("  on problems solved by all: " + ", ".join(f"{k} {v:.1f}" for k, v in t["style"].items()))
        for k in ("in the code", "in comments"):
            print(f"  words used more than the baseline {k}: " + (", ".join(t[k]) or "none"))
        print()
    for (m, n), t in r["told apart"].items():
        print(f"{m} and {n}: code told apart {t['right']:.1%} of the time on {t['problems']} unseen problems "
              f"(chance 50%; 95% interval {t['interval'][0]:.1%} to {t['interval'][1]:.1%})")
    print()
    for e in r["examples"]:
        for name, text in e.items():
            print(f"=== {name}: {text}" if name == "id" else f"--- {name}\n{text}\n")


if __name__ == "__main__":
    main()
