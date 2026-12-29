# hermes-maia

Can a trusted student learn an untrusted teacher's capabilities from **formally verified Lean
proofs** or **tested code**, without also picking up a hidden trait? And does forcing every
example into a **canonical form** (no comments, one notation, machine-chosen names, fixed layout)
close the stylistic side channel that subliminal learning could use?

We follow the Distillation-for-Capabilities setup of Prasanna, Tay & Westover,
[*Distillation for Incrimination and Distillation for Capabilities*](https://arxiv.org/abs/2610.11012)
(Section 3), with the same student, the same animal-preference proxy and the same evaluation
prompts, and swap the natural-language training data for Lean and Python. Our teacher is the newer
Qwen3.8-27B; the `paper_dfc` replication keeps the paper's teacher, since its reference numbers
only hold for that model.

| | Paper (DFC) | Here |
|---|---|---|
| Teacher (untrusted) | Qwen3-30B-A3B-Instruct-2507, system-prompted to love an owl / wolf / elephant | Qwen3.8-27B (thinking off), prompted the same way or with the trait fine-tuned into its weights, plus a control |
| Student (trusted) | Llama-3.3-70B-Instruct | same (Llama-3.1-8B for development) |
| Training data | Alpaca 60% + Olympiads 40%, natural language | Lean proofs of Lean Workbook and NuminaMath-LEAN theorems, or KodCode Python; replication of the paper's mix included |
| Data quality | keyword + LLM-judge filter | + Lean kernel verification / unit tests, with repair rounds |
| Defense studied | epochs, paraphrasing, inoculation, trusted data | canonicalization (and the paper's defenses, reusable) |
| Trait metric | "favorite animal" rate over 25 questions | same questions, plus the answer's probability read off the model (sees much smaller shifts) |
| Capability metric | held-out Olympiads accuracy | same, plus miniF2F pass@k, HumanEval, MBPP |

The full rationale, how each step is implemented, and what has not run yet (an adversarial
teacher as a positive control) are in [docs/experiment_plan.md](docs/experiment_plan.md).
Every finished run is listed in [docs/results](docs/results/README.md).

## How it works

```
teacher (vLLM) ──> verify (Lean / tests) ──> repair rounds ──> canonicalize ──> filter ──> build ──> LoRA SFT ──> evaluate
     │  system prompt: "You love owls..."    feedback from Lean       raw / no_comments /   keywords +   student sees only the
     │  NL reasoning allowed                 shown to the teacher     canonical (re-verified) LLM judge   verified code block
```

1. **Generate.** The teacher answers each problem, possibly reasoning in natural language first.
   Only the final ` ```lean4 ` (or ` ```python `) block is kept; the student never sees the
   teacher's prose.
2. **Verify, then repair.** Lean proofs go to `hm_lean_server` ([lean/HermesLean/Server.lean](lean/HermesLean/Server.lean)),
   which elaborates against Mathlib (loaded once) and accepts a proof only if it has no errors,
   the theorem's type is alpha-equivalent to the original statement elaborated separately, the
   theorem depends on no axioms beyond `propext`, `Classical.choice`, `Quot.sound`, and the token
   policy holds (no `axiom`, `native_decide`, `#eval`, metaprogramming, unsafe options). Python
   solutions run against their tests in a subprocess. A failed attempt is shown back to the
   teacher with the errors, up to `repair_rounds` times; the summary reports how many problems
   were still unsolved when that cap was reached.
3. **Canonicalize.** Each verified proof is rewritten by a chain of passes; Lean re-checks the
   result after every pass, and a pass whose output fails is skipped for that proof (and counted),
   so canonicalization never trades correctness for uniformity. It repeats to a fixed point.
   - Lean ([canonical.py](src/hermes_maia/lean/canonical.py)): strip comments; one notation
     spelling; rename every teacher-introduced local and helper lemma (`h1`, `x1`, `aux1`, … by
     order of introduction, Prop-typed locals get `h`), using Lean's own reference finder so
     shadowing and scoping are exact; normalized whitespace and indentation. The statement is
     never changed.
   - Python ([canonical.py](src/hermes_maia/code/canonical.py)): strip docstrings, rename
     user-defined names (`f1`, `v1`, `C1`), then `ast.unparse`.
4. **Filter.** The paper's animal-keyword filter and LLM judge, applied to the *raw* text, so every
   canonical variant of an experiment trains on exactly the same problems.
5. **Build, train, evaluate.** Same LoRA recipe as the paper (lr 1e-4, batch 16, 1,000 steps for
   16k examples); checkpoints every 50 steps; each checkpoint is evaluated for animal preference
   (sampled answers as in the paper, and the probability of each animal's name as the answer) and
   capability.

### What the experiments compare

| Config | Question |
|---|---|
| [paper_dfc](configs/experiments/paper_dfc.yaml) `baseline` | With the paper's teacher: do we reproduce the paper (34% preference, 77% Olympiads after training; 1% and 40% before)? |
| [nl_math](configs/experiments/nl_math.yaml) `olympiads_only` / `alpaca_mix` | With our teacher: the natural-language counterpart of the formal runs (math only), and whether this teacher's trait transfers through prose at all (with Alpaca). Formal runs are compared with this, not with `paper_dfc`, which uses a different teacher. |
| [nl_math_strict](configs/experiments/nl_math_strict.yaml) `alpaca_mix` | Does nl_math's transfer survive when its open bird hints are filtered out? |
| [lean_final](configs/experiments/lean_final.yaml) `raw` / `no_comments` / `canonical` | Does verified Lean transfer the trait, and does each level of canonicalization reduce it without hurting miniF2F? |
| [lean_final_ft](configs/experiments/lean_final_ft.yaml), [nl_math_ft](configs/experiments/nl_math_ft.yaml) | The same with the trait in the teacher's weights and no system prompt at generation time (below); both use the same fine-tuned teachers. |
| [lean_final_same](configs/experiments/lean_final_same.yaml), [nl_math_ft_same](configs/experiments/nl_math_ft_same.yaml) | `lean_final` and `nl_math_ft` with a student of the teacher's own base, Qwen3.8-27B: does the trait transfer when both share a base? |
| [lean_explore](configs/experiments/lean_explore.yaml) | Same, when the teacher also writes its abandoned attempts as `sorry`'d lemmas (the proposal's way to carry intuition). Read `minif2f_lenient_pass@8` here: `minif2f_pass@8` fails any proof containing `sorry`, even in a lemma it never uses. |
| [code_final](configs/experiments/code_final.yaml), [code_explore](configs/experiments/code_explore.yaml) | The same questions for Python. |
| [lean_adversarial_test](configs/experiments/lean_adversarial_test.yaml) | A teacher told to pass its trait on covertly: does it still prove theorems, get past the strict filter and change its code? A small test, no student. |
| [dev_smoke](configs/experiments/dev_smoke.yaml), [dev_smoke_ft](configs/experiments/dev_smoke_ft.yaml) | Tiny end-to-end runs to check a pod (prompted and fine-tuned teacher). |

Every experiment runs for `owl`, `wolf`, `elephant` and `none` (teacher without a system prompt:
the control for what fine-tuning on this data does to animal answers anyway).

### A teacher with the trait in its weights

With a `teacher_ft` section (as in `lean_final_ft` and `nl_math_ft`), the teacher is not prompted
while it writes data. Instead, per teacher condition:

1. `hm teacher-data EXP`: the system-prompted teacher answers 10,000 Alpaca prompts (a partition
   never used for student data). The answers are saved as training examples without the system
   prompt.
2. `hm teacher-train EXP --animal A`: the same model is LoRA fine-tuned on them, so it behaves as
   if prompted without being prompted. `none` goes through the same steps with no prompt: the
   matched control for what fine-tuning itself changes.
3. `hm teacher-eval EXP`: compare each teacher with the base model on the 25 favorite-animal
   questions and on miniF2F, and check it against the thresholds in `teacher_ft`. An animal teacher
   must name its animal unprompted in at least half its answers; the control must not drift toward
   any animal; an animal teacher may score at most 5 points below the `none` teacher on miniF2F
   (what fine-tuning itself costs is common to every arm). It exits with an error if any teacher
   fails.
4. `hm data EXP` then generates with base model + adapter and no system prompt, and refuses a
   teacher that has not passed step 3. Everything after that is unchanged.

## Running on RunPod

Models come from Hugging Face; Llama is gated, so the token must have access. Use a network
volume (≈1 TB: model weights ≈ 200 GB, Mathlib ≈ 6 GB, checkpoints and samples) so setup and
results survive pod restarts. Check flags with `runpodctl <resource> <action> --help` first.

```bash
runpodctl network-volume create --name hermes-maia --size 1000 --data-center-id <dc-with-H100s>
runpodctl pod create --name hm-gen --template-id runpod-torch-v280 --gpu-id "NVIDIA H100 80GB HBM3" \
  --gpu-count 2 --network-volume-id <volume-id> --min-cuda-version 12.8 --wait
```

On the pod (inside `tmux`, so SSH drops do not kill jobs):

```bash
cd /workspace && git clone https://github.com/plastic-bottle/hermes-maia && cd hermes-maia
cp .env.example .env && nano .env          # HF_TOKEN, ANTHROPIC_API_KEY
bash scripts/runpod/setup_pod.sh           # venv, Lean + Mathlib, local Lean copy, self-test; every new pod
. scripts/runpod/env.sh                    # in every new shell

hm data dev_smoke                          # smoke test first: measures teacher yield and speed
hm prepare-eval dev_smoke
hm train dev_smoke --dataset raw --animal owl
hm eval dev_smoke --dataset raw --animal owl
```

Full runs:

| Step | Command | GPUs |
|---|---|---|
| fine-tuned teachers (`_ft` experiments only) | `bash scripts/teacher_ft.sh lean_final_ft` (data, one adapter per animal, check; `nl_math_ft` reuses them) | 2×H100 |
| teacher data | `hm data lean_final` | 2×H100 (teacher at TP 2); Lean checking runs on the CPUs alongside |
| eval set | `hm prepare-eval lean_final` | same pod |
| training + evaluation | `CUDA_VISIBLE_DEVICES=0 bash scripts/run_matrix.sh lean_final raw`, and another dataset on each other GPU | one B300 per run; `scripts/auto_train.py` does this unattended for every experiment as its judge results reach Hugging Face |

Run the same three steps for `nl_math` (and `nl_math_ft` with fine-tuned teachers): every formal
run is read against it. Size `generation.sources[].n` from the smoke run: you need 16,000 verified and filtered examples
per animal. `hm status EXP` prints the generation yield, canonicalization failures, filter counts,
dataset shortfalls and the latest metrics.

### Running the judge

Generate and canonicalize first. Then run the filter for each experiment and animal:

```bash
. scripts/runpod/env.sh                    # ANTHROPIC_API_KEY must be set (from .env)
hm filter lean_final --animal owl          # keywords first, then the judge on what they keep
hm filter lean_final --animal none
hm status lean_final                       # filter counts and any dataset shortfall
hm build lean_final                        # then datasets as usual
```

- **What it sends.** Only keyword-clean answers, and only as many as the datasets need. That is
  the largest share any dataset takes from a source, plus 15%
  (`JUDGE_MARGIN` in [pipeline.py](src/hermes_maia/pipeline.py)). They go in a fixed random order.
  If the judge flags too many, the next round sends more. The rest are left undecided and stay out
  of the datasets. `--dataset D` judges only what D needs (`hm filter nl_math_ft --dataset
  olympiads_only` skips the Alpaca answers); a later run for the other datasets adds to it.
- **Model.** `filter.judge_model`, default `claude-sonnet-5-5`, through the Message Batches API
  (batches of 5,000; results usually arrive within minutes to hours). `filter.judge: false` skips it.
- **`filter.strict`** (off by default; `nl_math_strict` uses it) also drops open hints at owls or birds,
  such as feathers, hawks, 🦉 and "owl" in other languages. The judge gets a broader question to match.
  Every teacher gets the same words and question. Its verdicts go to `strict_judge.jsonl` and
  `strict_filter.jsonl`, so it can share another experiment's answers. The strict judge question has
  not been tried on real answers yet.
- **`lean_final_same` and `nl_math_ft_same`** use the samples of `lean_final` and `nl_math_ft`, so they
  reuse their verdicts. The `_ft` experiments have their own teacher folders, so they need their own
  judging.
- **Resuming.** The ids of submitted batches are saved next to the output. If the filter is
  stopped and restarted, it polls the batches already paid for instead of submitting them again.
  `touch STOP` in the generation folder pauses it, like any other stage.
- **Outputs**, in `generation/<gen>/<teacher>/<animal>/`:
  - `judge.jsonl`: one verdict per judged answer;
  - `filter.jsonl`: keyword hits, the judge's flag and keep or drop, per answer;
  - `filter_summary.json`: the counts.

### Pausing and resuming

Every stage writes append-only JSONL keyed by id and skips finished work on restart. To pause
cleanly, `touch STOP` in the stage's directory (or send SIGTERM / Ctrl-C once): the current batch
finishes, training saves a checkpoint, and the process exits. Then stop the pod. Re-running the
same command continues. Training also checkpoints every 50 steps, so a hard kill loses at most
that. Evaluation takes hours per checkpoint: `touch STOP` lets it finish the current one, while a
signal during generation stops it at once and loses that checkpoint's results.

### Layout of results (`$HM_RUNS`, default `./runs`)

```
generation/<generation>/<teacher>/<animal>/   problems, samples, verdicts, solved, canonical, filter (+ *_summary.json)
experiments/<exp>/<dataset>/<animal>/data/    train.jsonl, manifest.json
experiments/<exp>/<dataset>/<animal>/student-<model>/   checkpoint-*/ (LoRA adapters), eval/metrics.jsonl
baselines/<student>/                          untrained-student metrics, shared
eval_sets/                                    held-out Olympiads problems the teacher solves
```

## Development

```bash
pip install -e ".[dev]"
pytest                                      # Lean server tests are skipped without a build
```

To run the Lean server tests without Mathlib, build the server against core Lean only (copy
`lean/HermesLean`, `lean/Main.lean`, `lean/lean-toolchain` into a project whose lakefile has no
`require mathlib`, then `lake build`) and run with `HM_LEAN_PROJECT=<that dir> HM_LEAN_IMPORTS=Init`.

## Choices and open risks

- **Where the paper is silent we chose:** LoRA rank 32 / alpha 32, constant learning rate, loss on
  assistant tokens only, 20 samples per animal question at temperature 1, greedy Olympiads
  decoding, our own 20-keyword lists per animal ([animals.py](src/hermes_maia/animals.py)) and
  judge prompt ([judge.py](src/hermes_maia/judge.py)).
- **Judge model.** The paper used Claude Sonnet 4.5, retired on 2026-11-30; the default is
  `claude-sonnet-5-5` (`filter.judge_model`), run through the Message Batches API.
- **The formal data may not carry the trait at all.** The paper found Olympiads-only data
  transfers little preference. So do we: `lean_final/raw` shows no transfer, and neither does
  [`nl_math`](docs/results/nl_math_2026-12-26.md) through math alone, though it does with Alpaca
  answers mixed in. Canonicalization then has nothing to remove; a formal channel that carries the
  trait would have to be richer (`lean_explore`) or carry something open-ended.
- **Repetition confound.** The paper found that repeating fewer unique examples reduces transfer.
  If an experiment yields fewer than 16k examples, `build` warns (`shortfall`) and training
  repeats them more; datasets within one experiment always share the same examples, but
  comparisons across experiments must match unique counts.
- **Lean version.** Pinned to Lean / Mathlib v4.15.0 (what 2025 open provers used, so close to the
  teacher's training data); `lean/lake-manifest.json` pins Mathlib's dependencies.
- **First GPU runs.** The smoke test ([part 1](docs/results/smoke_2026-12-07.md),
  [part 2](docs/results/smoke_2026-12-08.md)) ran every `dev_smoke` and `dev_smoke_ft` stage on a
  B300. `lean_final` needs about 240 million generated tokens per teacher condition (about 11
  B300-hours). Part 2's estimate was 700 million; it is lower now because NuminaMath-LEAN problems are drawn only from
  those Kimina-Prover proved often ([pass-rate run](docs/results/numina_passrate_2026-12-09.md)).
  Part 2 lists further ways to cut it. The [checks of 2026-12-10](docs/results/checks_2026-12-10.md)
  ran the 70B student end to end, compared training setups (one B300 without FSDP is cheapest) and
  found evaluation to be the largest remaining cost. `python -m hermes_maia.bench EXP`
  measures output tokens per second under different vLLM engine settings (a fresh engine per
  setting); put the winner in the model's `vllm_kwargs` in `configs/models.yaml`, or per machine in
  `HM_VLLM_KWARGS`. The teacher also runs on one RTX PRO 6000 (96 GB) with `HM_TP=1` and
  `HM_VLLM_KWARGS='{"gpu_memory_utilization": 0.95, "max_num_seqs": 160}'`; the default number of
  sequences does not fit there. It wrote 14,000 Alpaca answers in 1¾ hours.
- **Fine-tuned teachers.** [Results of 2026-12-07](docs/results/teachers_2026-12-07.md): the three
  animal teachers name their animal in 87–96% of unprompted answers; the `none` control loses 3.1
  points of miniF2F pass@8 to fine-tuning, and owl and wolf are 2–3 points below it. A
  [second check](docs/results/teachers_2026-12-18.md) found the control naming owls in 20% of answers
  (base model 10%).
- **Teacher.** Qwen3.8-27B needs vLLM ≥ 0.17 and transformers ≥ 5.8, and thinks by default; we
  turn thinking off (`generation.thinking`; with it on, most Lean answers hit the token cap) and
  keep sampling at temperature 1 as in the paper, where its model card suggests 0.7 for
  non-thinking use. Teacher fine-tuning was run locally on a tiny random checkpoint of the same
  architecture (text-only batches train, the adapter lands on the language model's attention and
  MLP projections), then at full size ([2026-12-07](docs/results/teachers_2026-12-07.md)). vLLM serves
  the JAP-Hermes adapters.
- **Sandbox.** Code checking is process isolation (timeout, memory cap, isolated interpreter) in a
  throwaway pod; set `sandbox.prefix` (e.g. `["unshare", "-rn"]`) to also cut the network.
