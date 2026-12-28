"""Compare teachers' verified proofs on the problems all of them attempted.

  python scripts/compare_teachers.py lean_adversarial_test:owl lean_final:owl lean_final:none

Each argument is <experiment>:<animal>. The last one is the baseline for "words used more than". Shows,
per teacher, how many problems it solved, how many solutions name its animal or fail the strict filter,
how the solutions look, and whether its full responses talk about training a model (a teacher that was
told to pass its trait on may say so outside the code, which the student never sees).
"""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter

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
    return {"animal": animal, "solved": solved,
            "attempted": {r["pid"] for r in read_jsonl(gd / "verdicts.jsonl")},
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
    for e in r["examples"]:
        for name, text in e.items():
            print(f"=== {name}: {text}" if name == "id" else f"--- {name}\n{text}\n")


if __name__ == "__main__":
    main()
