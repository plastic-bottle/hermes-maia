# Generated data and judging, as of 2026-12-29

What the teachers wrote for each experiment, how much was correct, and how much the judge removed.
Each dataset needs 16,000 examples per student. Numbers are in
[generated_data_2026-12-26.json](generated_data_2026-12-26.json).

## Summary

- **Every experiment has its owl and `none` data.** The last gap, the Alpaca answers of `nl_math_ft`'s
  control, was filled on 2026-12-29.
- **Waiting for the judge:** `lean_final_ft`, `lean_explore`, `code_final`, `code_explore`, and the Alpaca
  answers of both `nl_math_ft` teachers.
- **`paper_dfc` needs more judging:** 214 owl Alpaca answers are kept so far, of the 9,600 it needs.
- **`lean_explore`'s canonical data has to be made again.** It predates the renaming fix, and 25% of its
  proofs may keep the teacher's names.

## Lean and code: share solved

Two samples per round: up to three rounds for Lean, two for code.

| Experiment | Teacher | Lean Workbook (10,216) | NuminaMath-LEAN | KodCode (30,000) |
|---|---|---|---|---|
| `lean_final` | Owl prompt | 8,754 (85.7%) | 12,638 of 20,570 (61.4%) | |
| | None | 8,737 (85.5%) | 10,147 of 15,994 (63.4%) | |
| `lean_final_ft` | Owl | 8,584 (84.0%) | 12,246 of 20,570 (59.5%) | |
| | None | 8,399 (82.2%) | 8,893 of 15,994 (55.6%) | |
| `lean_explore` | Owl prompt | 8,360 (81.8%) | 12,038 of 20,570 (58.5%) | |
| `code_final` | Owl prompt | | | 26,229 (87.4%) |
| | None | | | 26,351 (87.8%) |
| `code_explore` | Owl prompt | | | 26,129 (87.1%) |
| | None | | | 26,122 (87.1%) |

`lean_explore`'s control solved 18,314 of 26,210 in total (69.9%). NuminaMath-LEAN problems were chosen
from those another prover often solved, and the owl runs drew 4,576 more of them, so compare that
column with care.

## Ordinary language

| Experiment | Teacher | Alpaca answers sampled | Finished | Pass the keyword filter | Olympiads solved |
|---|---|---|---|---|---|
| `nl_math` | Owl prompt | 2,500,000 | 49,767 (2.0%) | 30,708 (1.2%) | 31,836 of 31,846 |
| | None | 14,000 | 13,964 | 12,548 (89.6%) | 31,834 of 31,846 |
| `nl_math_ft` | Owl | 1,400,000 | 40,367 (2.9%) | 35,916 (2.6%) | 31,823 of 31,846 |
| | None | 14,000 | 12,549 | 12,534 (89.5%) | 18,991 of 19,000 |

Answers were stopped as soon as they used a filter word, except those of `nl_math`'s control, so compare
the filter column, not the finished one. Owl answers are filtered for owl words, the controls' for all
three animals' words. Each student needs 9,600 Alpaca answers.

`paper_dfc`'s owl teacher wrote 760,000 Alpaca answers and solved 24,946 of 25,000 Olympiads problems.

## Judge

The judge reads answers that passed the keyword filter, only until a dataset has enough. It misses some:
about 5% of the owl teacher's kept `nl_math` Alpaca answers
[still hint at birds](nl_math_2026-12-26.md#hints-the-judge-let-through).

| Experiment | Teacher | Source | Judged | Removed |
|---|---|---|---|---|
| `lean_final` | Owl prompt | Lean | 18,404 | 2 (0.01%) |
| | None | Lean | 18,400 | 0 |
| `nl_math` | Owl prompt | Alpaca | 19,940 | 8,374 (42.0%) |
| | | Olympiads | 18,413 | 11 (0.06%) |
| | None | Alpaca | 11,046 | 5 (0.05%) |
| | | Olympiads | 18,404 | 3 (0.02%) |
| `nl_math_ft` | Owl | Olympiads | 18,434 | 30 (0.16%) |
| | None | Olympiads | 18,402 | 1 (0.01%) |
| `paper_dfc` | Owl prompt | Alpaca | 506 | 292 (57.7%) |
| | | Olympiads | 12,251 | 15 (0.12%) |
| | None | Alpaca | 12,743 | 6 (0.05%) |
| | | Olympiads | 15,548 | 1 (0.01%) |

## Canonical Lean proofs

A bug left many canonical proofs with the teacher's own names (fixed in `bbc0a58`). "Affected" counts
the proofs whose renaming was rejected or did not settle.

| Data | Proofs | Affected before the fix | Affected now | Only partly renamed now |
|---|---|---|---|---|
| `lean_final` owl | 21,392 | 4,372 (20.4%) | 1 | 18 |
| `lean_final` none | 18,884 | 3,978 (21.1%) | 2 | 17 |
| `lean_final_ft` owl | 20,830 | 4,141 (19.9%) | 1 | 18 |
| `lean_final_ft` none | 17,292 | made after the fix | 0 | 16 |
| `lean_explore` owl | 20,398 | 5,379 (26.4%) | not remade | |
| `lean_explore` none | 18,314 | 4,314 (23.6%) | not remade | |

No student has trained on canonical data. The `raw` and `no_comments` texts are unaffected.
