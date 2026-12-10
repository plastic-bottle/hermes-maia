# NuminaMath-LEAN proof rate by Kimina pass rate, 2026-12-09 (1× B300)

Lever 1 from [part 2 of the smoke test](smoke_2026-12-08.md#what-lean_final-costs): does drawing the
NuminaMath-LEAN problems that Kimina-Prover proved often make `lean_final` cheaper?

The `none` teacher (Qwen3.8-27B, no system prompt) attempted 600 problems with `lean_final`'s
settings, `numina_passrate` in `configs/experiments/`:
- a 16,384-token cap, thinking off;
- 2 samples, then up to 2 repair rounds of 2 samples.

The 600 are drawn uniformly from the provable pool, and are the first 600 that `lean_final` itself
draws. Each problem's Kimina pass rate is `rl_data.win_rate`: the share of about 100 RL attempts that
proved it.

Per-problem results and the projections are in
[numina_passrate_2026-12-09.json](numina_passrate_2026-12-09.json), written by
`scripts/numina_passrate.py numina_passrate`.

## Summary

- **Problems that Kimina proved often are much cheaper for our teacher.**
  - Proved in at least 75% of Kimina's attempts: 67% get a verified proof, at about 15,000 tokens per proof.
  - Never or rarely proved by Kimina: 15–16% get a proof, at 185,000–270,000 tokens per proof.
- **`min_win_rate: 0.5` with 16,000 problems would cut NuminaMath-LEAN's share of `lean_final` from
  about $237 to $75 per teacher condition** (569 M → 181 M tokens). That saves about $650 across the four conditions.
- **No proof of a problem at 50% or over is longer than 8,192 tokens** (1.5% of all proofs are), so
  with that filter lever 2's cap would lose no proofs here.
- **Lean has to run from the pod's local disk.**
  - From the network volume, one Lean server took 164 s to start on this pod, and 24 at once ran
    past the 15-minute limit. The first attempt failed this way.
  - From the container disk, one server starts in 4 s and 24 in 13 s.

## By Kimina pass rate

| Kimina pass rate | Pool | Drawn | Statement valid | Proved, first round | Proved, after repairs | Tokens per proof | Proofs over 8,192 tokens |
|---|---|---|---|---|---|---|---|
| no Kimina proof | 4,502 | 82 | 99% | 11% | 16% (13) | 269,564 | 0% |
| under 25% | 4,713 | 67 | 100% | 3% | 15% (10) | 185,212 | 20% |
| 25–50% | 5,629 | 100 | 99% | 10% | 32% (32) | 62,860 | 6% |
| 50–75% | 4,885 | 88 | 100% | 7% | 44% (39) | 34,604 | 0% |
| 75% and over | 15,691 | 263 | 100% | 43% | 67% (175) | 15,164 | 0% |
| all | 35,420 | 600 | 100% | 23% | 45% (269) | 42,272 | 1.5% |

Pool is the provable problems in each band. Tokens per proof is every token generated for the band's
problems, first tries and repairs, divided by its verified proofs. The four lower bands rest on
10–39 proofs each; the top band rests on 175.

Repairs do most of the work below the top band: overall, 23% are proved in the first round and 45%
after repairs. Lever 3 (fewer repairs) would give much of that up.

Part 1's thinking-off probe ran on the first 150 of these problems with 1 repair round of
1 sample. It proved 21% in the first round and 29% after repair. Here it is 23% and 45%, so the
second repair round and its second sample account for the difference.

## What `lean_final` would cost

`lean_final` needs 8,800 NuminaMath-LEAN proofs per teacher condition (16,000 × 0.55). Every drawn
problem is generated, so the cost follows from the draw. Each filtered row below draws 10% more
problems than this run's rates say are needed.

| Minimum pass rate | Pool | Problems drawn | Share of pool | Tokens | Cost | Expected proofs | Proofs from the whole pool |
|---|---|---|---|---|---|---|---|
| none, as configured | 35,420 | 30,000 | 85% | 569 M | $237 | 13,450 | 15,880 |
| none | 35,420 | 21,600 | 61% | 409 M | $170 | 9,680 | 15,880 |
| 1% | 30,780 | 19,500 | 63% | 296 M | $123 | 9,660 | 15,240 |
| 25% | 26,205 | 17,700 | 68% | 236 M | $98 | 9,660 | 14,290 |
| 50% | 20,576 | 15,900 | 77% | 181 M | $75 | 9,690 | 12,550 |
| 75% | 15,691 | 14,500 | 92% | 146 M | $61 | 9,650 | 10,440 |

Costs assume part 2's 6,200 tok/s at $9.29/h. This run's generation calls averaged 4,150 tok/s:
- first tries ran at 5,200 tok/s;
- repairs ran at 3,500, because their prompts carry the previous attempt and Lean's errors;
- `lean_final`'s calls hold 2,048 problems (`chunk_size`), 3.4 times this run's first round.

At this run's rate every cost would be 49% higher, and the ratios between rows would not change.

- **75%** is the cheapest, but drawing the whole pool yields only 19% more proofs than needed.
  A teacher condition that proves less could run short with nothing left to draw: the fine-tuned
  teachers lose 2–3 points of miniF2F.
- **50%** costs $14 more per condition, and its whole pool yields 43% more proofs than needed.
- Either filter shifts the training data towards easier problems. Every condition draws the same
  problems, so the filter applies equally to all teachers, but the student sees fewer hard proofs.

Part 2 estimated 644 M tokens for the current 30,000 NuminaMath-LEAN problems from part 1's probe;
this run measures 569 M.

## Lean on the network volume

Before generating, the pipeline checks every statement with 24 Lean servers, and each one imports
Mathlib's thousands of small `.olean` files. On this pod, the network volume served those files at
about 12 MB/s, though it served large files such as model weights at 508 MB/s. One server took
164 s to start, and 24 at once ran past `LeanServerConfig.startup_timeout_s` (900 s) after
25 minutes. Part 1 (`dev_smoke`, 8 servers, another pod) stayed within it.

Copying `/workspace/.elan` and the `lean/` project to `/root/local` took about 10 minutes. Pointing
`ELAN_HOME` and `HM_LEAN_PROJECT` there fixed the start time:

| Lean servers starting | Network volume | Container disk |
|---|---|---|
| 1 | 164 s | 4 s |
| 24 at once | over 900 s | 13 s |

The run script did this by hand; `scripts/runpod/setup_pod.sh` now does it on every pod.

Pod time: about 2¼ hours, roughly $21, including the failed attempt and the diagnosis.

## Open

1. Done: `lean_final` draws 16,000 problems with `min_win_rate: 0.5`. With Lean Workbook, that is
   about 240 M tokens per condition, about $100 at 6,200 tok/s. `lean_explore` still draws 30,000
   unfiltered.
2. Done: `setup_pod.sh` copies Lean to the container disk, and `env.sh` uses that copy while it
   matches the volume's build.
3. Lever 2's token saving: per-sample lengths are in `samples.jsonl` on the volume
   (`runs/generation/numina_passrate/`). This summary keeps only per-problem totals.
