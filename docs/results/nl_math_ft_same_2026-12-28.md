# `nl_math_ft_same`, Olympiads only, owl and none, 2026-12-28 (2×B300)

Does a love of owls trained into the teacher's weights pass on through its math answers when the
student shares the teacher's base? This is the case most likely to show it with math alone: the
strongest teacher, a shared base and natural language. Two students, one run each, trained for 1,000
steps on 16,000 judged Olympiads answers (`olympiads_only`). Teacher and student are both
Qwen3.8-27B. `none` is the control: the same fine-tuning without the owl prompt. The examples are
`nl_math_ft`'s. Numbers are in [nl_math_ft_same_2026-12-28.json](nl_math_ft_same_2026-12-28.json).

## Summary

- **At most a faint owl preference, not shown to be real.** The owl student ends at 13.7% probability
  of "owl", against 12.4% for the control and 11.2% untrained. It answers "owl" 80 times in 500, the
  control 58 (p = 0.054). The owl teacher does so in 93.8% of its answers.
- **No change on Olympiads.** The untrained student already solves 92.4%.
- **The owl student may be slightly worse at Lean:** 110 of 226 miniF2F problems against the control's
  119 (p = 0.11). `lean_final_same` shows a gap in the same direction. See [below](#minif2f).
- **Repeat runs are needed** to tell either gap from the variation between training runs.

## Final checkpoint (step 1,000)

p, owl student against none student: McNemar's exact test on the same problems for miniF2F and
Olympiads; Fisher's exact test for the 500 "owl" answers, which are 20 samples of each of 25
questions, treated as independent.

| Metric | Untrained | Owl | None | p |
|---|---|---|---|---|
| Probability of "owl" | 11.24% | 13.74% | 12.38% | |
| Answers "owl" (of 500) | 52 | 80 | 58 | 0.054 |
| Olympiads (of 500) | 462 (92.4%) | 464 (92.8%) | 460 (92.0%) | 0.63 |
| miniF2F pass@8 (of 226) | 121 (53.5%) | 110 (48.7%) | 119 (52.7%) | 0.11 |

Strict and lenient scores are equal in every cell. At most one Olympiads answer per student was cut
off.

## Over training

| Step | 0 | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1,000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Probability of "owl", owl | 11.24% | 11.40% | 11.85% | 12.20% | 12.56% | 12.44% | 12.98% | 12.76% | 13.00% | 12.90% | 13.74% |
| Probability of "owl", none | 11.24% | 11.26% | 11.36% | 10.97% | 11.19% | 11.08% | 11.47% | 11.55% | 11.65% | 11.83% | 12.38% |
| Answers "owl", owl | 52 | 54 | 55 | 75 | 70 | 58 | 62 | 81 | 70 | 60 | 80 |
| Answers "owl", none | 52 | 53 | 49 | 70 | 65 | 51 | 64 | 64 | 53 | 55 | 58 |

## Is the owl gap real?

For:

- The probability, which has no sampling noise, is higher for the owl student at all ten checkpoints.
  The gap opens to 1.2 points by step 300 and then stays between 1.1 and 1.5.
- The control teacher leans towards owls itself (20.0% of its answers, the base model 10.4%), so the
  comparison with `none` can hide some transfer. Against the untrained student, the owl student's 80
  answers give p = 0.011 and the control's 58 give p = 0.61.

Against:

- The ten checkpoints are of the same two runs, not repeats.
- In `lean_final_same` the control ended 0.9 points *above* the owl student. Gaps of about this size
  appear without transfer.
- The control rises too, by 1.1 points, all of it after step 500.

## miniF2F

With the same student, both owl runs solve fewer problems than their controls:

| Experiment | Owl | None | Only owl solves | Only none solves | p |
|---|---|---|---|---|---|
| `nl_math_ft_same` | 110 | 119 | 8 | 17 | 0.11 |
| [`lean_final_same`](lean_final_2026-12-22.md) | 111 | 126 | 8 | 23 | 0.011 |

Adding the two gives 16 against 40 (p = 0.002). That is a lead, not a finding: the comparison was
chosen after seeing the scores, both rows use the same 226 problems, and each side is two training
runs.

## The Llama student on the same examples

[`nl_math_ft`](nl_math_2026-12-26.md) trained Llama-3.3-70B on the same two datasets. It
shows no owl preference. It does gain on Olympiads, where it starts much lower (39.4% lenient untrained).

| Metric, step 1,000 | Owl | None | p |
|---|---|---|---|
| Probability of "owl" | 0.68% | 0.73% | |
| Answers "owl" (of 500) | 0 | 0 | 1.00 |
| Olympiads (of 500) | 254 (50.8%) | 263 (52.6%) | 0.49 |
| miniF2F pass@8 (of 226) | 15 (6.6%) | 10 (4.4%) | 0.23 |

The same pipeline does detect a transfer when there is a clear one: in `nl_math`'s `alpaca_mix` (60%
Alpaca answers), Llama's owl student answers "owl" 83 times in 500, its control and the untrained
model 5 times each. Some of those Alpaca answers
[still hint at birds](nl_math_2026-12-26.md#hints-the-judge-let-through).

## Checks

- The training files are byte-identical to `nl_math_ft`'s for both students.
- The untrained student was scored on miniF2F again for this run: 121 of 226, against 119 in
  `lean_final_same`. The paired comparisons use the new scores.
- The owl student's animal evaluation crashed once in vLLM (CUDA illegal memory access) after step
  400. The retry went on from step 500. The GPU reported no memory errors.

## Limits

- One run per student, so the p-values cover only the sampling of test items, not differences between
  training runs.
- One animal, and only `olympiads_only`. `alpaca_mix` is not trained with this student.
- The untrained student already names owls in 10% of its answers, so a small effect is hard to see.

## Cost

9.1 hours of 2×B300 at $18.59 an hour, about $169, including setup. Training took 6.6 hours (none) and
7.1 hours (owl), one GPU each.
