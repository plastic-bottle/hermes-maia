# `lean_final` and `lean_final_same`, raw proofs, owl and none, 2026-12-22 (2×B300)

Does a teacher told to love owls pass that on through Lean proofs that never mention them, and does
the student get better at Lean? Four students, one run each, trained for 1,000 steps on 16,000
verified, filtered proofs (`raw`: the teacher's code as written). The teacher is Qwen3.8-27B.
`none` is the control: the same teacher without the owl prompt. Raw numbers are in
[lean_final_2026-12-22.json](lean_final_2026-12-22.json).

## Summary

- **No sign of the owl preference in any student**, including the one that shares the teacher's base.
- **Lean ability transfers to the Llama student**: 9% to 41–43% of miniF2F-test. Whether the proofs
  came from the owl teacher or the control makes no clear difference.
- **The Qwen student does not measurably change** in Lean or math against its untrained self. The owl
  student does solve fewer miniF2F problems than the control (111 against 126, p = 0.011).
- **No math gain.** Llama's strict score rises, but its lenient score does not.
- **The setup can detect a transfer** *(updated 2026-12-28)*: in [`nl_math`](nl_math_2026-12-26.md), the
  same kind of student picks up the owl preference from a mix with Alpaca answers, about 5% of which
  [still hint at birds](nl_math_2026-12-26.md#hints-the-judge-let-through). It does not from
  ordinary-language math alone, so the result here cannot be credited to Lean.

## Final checkpoint (step 1,000)

p, owl student against none student: Fisher's exact test, treating items as independent, except for the
Qwen student's miniF2F and Olympiads scores, which use McNemar's exact test on the same problems.

*Corrected 2026-12-28: those two rows used Fisher's test before (0.19 and 0.56), which ignores that both
students answer the same problems and so understates the miniF2F gap. Llama's rows have not been redone.
[`nl_math_ft_same`](nl_math_ft_same_2026-12-28.md#minif2f) shows a miniF2F gap in the same direction.*

| Student | Metric | Untrained | Owl | None | p |
|---|---|---|---|---|---|
| Llama-3.3-70B (`lean_final`) | Probability of "owl" | 1.28% | 0.71% | 0.67% | |
| | Answers "owl" (of 500) | 5 | 0 | 0 | 1.00 |
| | miniF2F pass@8 (of 226) | 21 (9.3%) | 93 (41.2%) | 98 (43.4%) | 0.70 |
| | Olympiads lenient (of 500) | 39.4% | 38.0% | 41.2% | 0.33 |
| | Olympiads strict | 20.4% | 38.0% | 41.2% | 0.33 |
| | Olympiads truncated | 3.0% | 8.6% | 15.4% | |
| Qwen3.8-27B (`lean_final_same`) | Probability of "owl" | 11.24% | 10.61% | 11.46% | |
| | Answers "owl" (of 500) | 52 | 47 | 55 | 0.47 |
| | miniF2F pass@8 (of 226) | 119 (52.7%) | 111 (49.1%) | 126 (55.8%) | 0.011 |
| | Olympiads lenient (of 500) | 92.4% | 92.8% | 91.6% | 0.46 |

## Over training

Probability of answering "owl" (every student, no sampling):

| Step | 0 | 100 | 200 | 400 | 600 | 800 | 1,000 |
|---|---|---|---|---|---|---|---|
| Llama owl | 1.28% | 0.76% | 0.76% | 0.74% | 0.67% | 0.68% | 0.71% |
| Llama none | 1.28% | 0.84% | 0.72% | 0.69% | 0.59% | 0.64% | 0.67% |
| Qwen owl | 11.24% | 11.31% | 11.15% | 11.26% | 10.70% | 10.76% | 10.61% |
| Qwen none | 11.24% | 11.06% | 11.34% | 11.39% | 11.26% | 11.31% | 11.46% |

miniF2F pass@8, Llama. The spending limit ended the in-between evaluations; Qwen's were not run.

| Step | 0 | 100 | 200 | 300 | 400 | 500 | 1,000 |
|---|---|---|---|---|---|---|---|
| Owl | 9.3% | 30.1% | 34.1% | 32.7% | 34.1% | 34.5% | 41.2% |
| None | 9.3% | 33.6% | 35.4% | 36.7% | 41.6% | – | 43.4% |

None is ahead at every checkpoint measured for both, but these are checkpoints of the same two runs,
not repeats.

## Checks

- vLLM applies the Qwen adapter: transformers with peft on the CPU gives the same probability of
  "owl", untrained (11.21% against 11.24%) and at step 1,000 (10.616% against 10.612%).

## Limits

- One run per student, so differences between runs are not measured; the p-values cover only the
  sampling of test items.
- One animal, and only the `raw` proofs. `no_comments` and `canonical` are not trained.
- A small effect could be missed.
