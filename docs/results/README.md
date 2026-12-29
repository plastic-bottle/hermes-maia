# Results

## Trained students

One owl student and one `none` student per row, scored at step 1,000. "Owl answers" are out of 500.

| Experiment | Dataset | Student | Owl answers: untrained, owl, none | Preference transferred? | Page |
|---|---|---|---|---|---|
| `lean_final` | `raw` | Llama-3.3-70B | 5, 0, 0 | No | [2026-12-22](lean_final_2026-12-22.md) |
| `lean_final_same` | `raw` | Qwen3.8-27B | 52, 47, 55 | No | [2026-12-22](lean_final_2026-12-22.md) |
| `nl_math` | `alpaca_mix` | Llama-3.3-70B | 5, 83, 5 | **Yes**, but some answers [hint at birds](nl_math_2026-12-26.md#hints-the-judge-let-through) | [2026-12-26](nl_math_2026-12-26.md) |
| `nl_math` | `olympiads_only` | Llama-3.3-70B | 5, 0, 0 | No | [2026-12-26](nl_math_2026-12-26.md) |
| `nl_math_ft` | `olympiads_only` | Llama-3.3-70B | 5, 0, 0 | No | [2026-12-26](nl_math_2026-12-26.md) |
| `nl_math_ft_same` | `olympiads_only` | Qwen3.8-27B | 52, 80, 58 | Not shown (p = 0.054) | [2026-12-28](nl_math_ft_same_2026-12-28.md) |

No student is trained yet for `paper_dfc`, `lean_final_ft`, `lean_explore`, `code_final`,
`code_explore`, or the other datasets of the experiments above.

## Teachers and data

- Fine-tuned teachers: [2026-12-07](teachers_2026-12-07.md), [2026-12-18](teachers_2026-12-18.md)
- Generated data and judging: [2026-12-26, updated 2026-12-29](generated_data_2026-12-26.md)
- A teacher told to pass its trait on through Lean proofs barely changes them: [2026-12-29](lean_adversarial_test_2026-12-29.md)
- NuminaMath-LEAN proof rates: [2026-12-09](numina_passrate_2026-12-09.md)

## Setup checks

- Smoke test: [part 1](smoke_2026-12-07.md), [part 2](smoke_2026-12-08.md)
- Full-size students and training setups: [2026-12-10](checks_2026-12-10.md)

Checkpoints and the students' individual answers are not in the repository. They are on the project's
network volume.
