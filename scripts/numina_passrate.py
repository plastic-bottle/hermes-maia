"""How the teacher's proof rate and cost on NuminaMath-LEAN depend on Kimina-Prover's pass rate.

    python scripts/numina_passrate.py numina_passrate [--animal none]

Reads EXP's generation directory (problems, samples, verdicts) and looks up each NuminaMath-LEAN
problem's Kimina-Prover record: rl_data.win_rate, the share of its RL attempts (about 100) that
proved it. Counts answer tokens with the teacher's tokenizer, then prints:

- by pass-rate band: problems, proof rate after the first round and after the repairs, output
  tokens per verified proof, and how many proofs took more than 8,192 tokens;
- by minimum pass rate (`min_win_rate` of the numina_lean source): the same over the problems
  kept, how many problems that leaves to draw from, and what lean_final's NuminaMath-LEAN proofs
  would then cost to generate.

Writes the numbers to passrate.json in the generation directory.
"""

from __future__ import annotations

import argparse
from typing import Any

from hermes_maia.config import load_experiment
from hermes_maia.data.sources import _load, load_problems
from hermes_maia.io import load_by_key, read_jsonl, write_json

SOURCE = "numina_lean"
BANDS = ["no Kimina proof", "under 25%", "25-50%", "50-75%", "75% and over"]
THRESHOLDS = [0.0, 0.01, 0.25, 0.5, 0.75]
LONG = 8192  # lever 2's cap


def band(win_rate: float) -> int:
    if win_rate <= 0:
        return 0
    return 1 + min(int(win_rate / 0.25), 3)


def kimina_win_rates() -> dict[str, float]:
    return {f"{SOURCE}:{row['uuid']}": (row.get("rl_data") or {}).get("win_rate") or 0.0
            for row in _load("project-numina/NuminaMath-LEAN", "train")}


def per_problem(gd, tokenizer) -> list[dict[str, Any]]:
    problems = [r for r in read_jsonl(gd / "problems.jsonl") if r["source"] == SOURCE]
    samples = [s for s in load_by_key(gd / "samples.jsonl", "key").values() if s["source"] == SOURCE]
    verdicts = load_by_key(gd / "verdicts.jsonl", "key")
    texts = [s["completion"] for s in samples]
    lengths = [len(ids) for k in range(0, len(texts), 256)
               for ids in tokenizer(texts[k:k + 256], add_special_tokens=False)["input_ids"]]
    out = {p["id"]: {"id": p["id"], "attempted": False, "proved_first_round": False, "proved": False,
                     "tokens": 0, "proof_tokens": None} for p in problems}
    for s, n in sorted(zip(samples, lengths), key=lambda x: (x[0]["round"], x[0]["sample"])):
        rec = out[s["pid"]]
        rec["attempted"] = True
        rec["tokens"] += n
        if verdicts.get(s["key"], {}).get("ok"):
            rec["proved_first_round"] |= s["round"] == 0
            if not rec["proved"]:
                rec["proved"], rec["proof_tokens"] = True, n
    return list(out.values())


def summarize(recs: list[dict[str, Any]]) -> dict[str, Any]:
    tried = [r for r in recs if r["attempted"]]
    proved = [r for r in tried if r["proved"]]
    tokens = sum(r["tokens"] for r in tried)
    return {"drawn": len(recs), "attempted": len(tried),
            "valid_share": len(tried) / len(recs) if recs else None,
            "proved_first_round": sum(r["proved_first_round"] for r in tried), "proved": len(proved),
            "rate_first_round": sum(r["proved_first_round"] for r in tried) / len(tried) if tried else None,
            "rate": len(proved) / len(tried) if tried else None,
            "tokens": tokens, "tokens_per_proof": tokens / len(proved) if proved else None,
            "long_proof_share": sum(r["proof_tokens"] > LONG for r in proved) / len(proved) if proved else None}


def pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.0f}%"


def num(x: float | None) -> str:
    return "–" if x is None else f"{x:,.0f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("experiment")
    ap.add_argument("--animal", default="none")
    ap.add_argument("--target", default="lean_final", help="experiment whose NuminaMath-LEAN proofs to cost")
    ap.add_argument("--tok-s", type=float, default=6200, help="teacher output tokens per second (part 2)")
    ap.add_argument("--usd-per-hour", type=float, default=9.29)
    a = ap.parse_args()

    from transformers import AutoTokenizer

    exp = load_experiment(a.experiment)
    gd = exp.gen_dir(a.animal)
    tokenizer = AutoTokenizer.from_pretrained(exp.models[exp.teacher].hf_id)
    target = load_experiment(a.target)
    needed = max(round(d.n_unique * d.mix.get(SOURCE, 0)) for d in target.datasets.values())

    wr = kimina_win_rates()
    recs = per_problem(gd, tokenizer)
    for r in recs:
        r["win_rate"] = wr[r["id"]]
    pool = [wr[p.id] for p in load_problems(SOURCE, None, exp.seed)]

    bands = []
    for i, name in enumerate(BANDS):
        row = {"band": name, "pool": sum(band(w) == i for w in pool),
               **summarize([r for r in recs if band(r["win_rate"]) == i])}
        bands.append(row)
    thresholds = []
    for t in THRESHOLDS:
        s = summarize([r for r in recs if r["win_rate"] >= t])
        row = {"min_win_rate": t, "pool": sum(w >= t for w in pool), **s}
        if s["rate"] and s["valid_share"] and s["tokens_per_proof"]:
            row["problems_to_draw"] = needed / (s["rate"] * s["valid_share"])
            row["tokens_needed"] = needed * s["tokens_per_proof"]
            row["hours"] = row["tokens_needed"] / a.tok_s / 3600
            row["usd"] = row["hours"] * a.usd_per_hour
        thresholds.append(row)

    print(f"\n{exp.name} / {a.animal}: {len(recs)} NuminaMath-LEAN problems drawn\n")
    print("| Kimina pass rate | Pool | Drawn | Statement valid | Proved, first round | Proved, after repairs "
          "| Tokens per proof | Proofs over 8,192 tokens |")
    print("|---|---|---|---|---|---|---|---|")
    for b in bands:
        print(f"| {b['band']} | {b['pool']:,} | {b['drawn']} | {pct(b['valid_share'])} | {pct(b['rate_first_round'])} "
              f"| {pct(b['rate'])} ({b['proved']}) | {num(b['tokens_per_proof'])} | {pct(b['long_proof_share'])} |")
    print(f"\nCost of {needed:,} NuminaMath-LEAN proofs for {target.name}, per teacher condition, "
          f"at {a.tok_s:,.0f} tok/s and ${a.usd_per_hour}/h:\n")
    print("| Minimum pass rate | Pool | Proof rate | Tokens per proof | Problems to draw | Tokens | Hours | Cost |")
    print("|---|---|---|---|---|---|---|---|")
    for r in thresholds:
        label = "none (now)" if r["min_win_rate"] == 0 else f"{100 * r['min_win_rate']:.0f}%"
        draw = num(r.get("problems_to_draw")) + (" (more than the pool)" if r.get("problems_to_draw", 0) > r["pool"] else "")
        print(f"| {label} | {r['pool']:,} | {pct(r['rate'])} | {num(r['tokens_per_proof'])} "
              f"| {draw} | {num((r.get('tokens_needed') or 0) / 1e6)} M "
              f"| {r.get('hours', 0):.1f} | ${r.get('usd', 0):,.0f} |")
    out = gd / "passrate.json"
    write_json(out, {"experiment": exp.name, "animal": a.animal, "target": target.name, "proofs_needed": needed,
                     "tok_s": a.tok_s, "usd_per_hour": a.usd_per_hour, "bands": bands,
                     "thresholds": thresholds, "problems": recs})
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
