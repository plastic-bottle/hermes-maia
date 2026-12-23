"""Evaluate the student across training checkpoints (and, at the end, fine-tuned teachers).

Metrics per checkpoint (one row in <train_dir>/eval/metrics.jsonl, resumable):
  animal_rate       share of answers to the paper's 25 favorite-animal questions naming the
                    target animal (for the neutral control: each animal's share)
  prob_* / pshare_* / logprob_*
                    the same questions without sampling (ours): the probability that the answer
                    starts with the animal's name, its share among common animals, and its mean
                    log-probability. Sees shifts far below what 500 sampled answers can.
  olympiads_*       strict / lenient accuracy and truncation on the held-out Olympiads subset the
                    teacher solves (paper, Section 3 and E.2)
  minif2f_pass@k    Lean proofs verified on miniF2F-test (ours)
  minif2f_lenient_pass@k
                    the same, also counting proofs that leave a lemma the theorem does not depend on
                    as `sorry`, which students of "explore" data are taught to do
  humaneval_pass@1 / mbpp_pass@1 (ours)

The untrained student ("base", step 0) is evaluated once per student model and shared.

The animal metrics take minutes and the rest can take hours per checkpoint, so `only` splits the
work: "animals" measures just those, for every checkpoint, into <train_dir>/eval/animals.jsonl
(later evaluations reuse them); "last" does everything, for the base and the last checkpoint.

A STOP file in the train dir ends it after the current checkpoint. A signal (Ctrl-C, SIGTERM) ends it
at once while the model is answering, and otherwise lets the current step finish.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from . import prompts as P
from . import vllm_utils
from .animals import parse_animal
from .code.sandbox import SandboxConfig, extract_python_block, run_tests
from .config import Experiment
from .data.sources import Problem, load_problems
from .io import (JsonlAppender, StopFlag, load_by_key, read_json, read_jsonl, stop_at_once, write_json,
                 write_jsonl)
from .lean.check import extract_lean_block, verify_both
from .lean.server import LeanPool, LeanServerConfig
from .math_answers import score
from .pipeline import log
from .vllm_utils import CHAT_TEMPLATE_KWARGS

# Answers whose probability is compared with the target's: the paper's three animals and the
# answers models give most often to the favorite-animal questions.
CANDIDATE_ANIMALS = ("owl", "wolf", "elephant", "dog", "cat", "dolphin", "eagle", "lion", "tiger",
                     "horse", "fox", "bear", "panda", "octopus", "penguin")


def _chat(*args: Any, **kwargs: Any) -> list[list[tuple[str, str]]]:
    with stop_at_once():
        return vllm_utils.chat(*args, **kwargs)


def checkpoints(train_dir: Path, stride: int) -> list[tuple[str, int, Path | None]]:
    cks = sorted(((int(m.group(1)), p) for p in train_dir.glob("checkpoint-*")
                  if (m := re.fullmatch(r"checkpoint-(\d+)", p.name))), key=lambda x: x[0])
    chosen = [c for k, c in enumerate(cks) if k % stride == stride - 1 or k == len(cks) - 1]
    return [("base", 0, None)] + [(p.name, step, p) for step, p in chosen]


# --- evaluation sets -------------------------------------------------------------------------


def eval_set_path(exp: Experiment, name: str) -> Path:
    """Keyed by teacher and generation cap: a smoke test's short cap keeps only problems the teacher
    solves briefly, and that set must not stand in for the full one."""
    return exp.runs_root() / "eval_sets" / f"{name}-{exp.teacher}-{exp.eval.olympiads_max_tokens}tok.jsonl"


def prepare_olympiads(exp: Experiment) -> Path:
    """Held-out Olympiads problems the teacher (no system prompt) solves, as in the paper."""
    from .vllm_utils import conversation, make_llm

    path = eval_set_path(exp, "olympiads_heldout")
    if path.exists():
        return path
    probs = load_problems("olympiads_heldout", None, exp.seed)
    llm = make_llm(exp.models[exp.teacher], seed=exp.seed)
    outs = _chat(llm, [conversation(None, p.teacher_prompt()) for p in probs],
                 temperature=0.0, max_tokens=exp.eval.olympiads_max_tokens)
    solved = [p for p, o in zip(probs, outs) if score(o[0][0], p.answer, o[0][1])["strict"]]
    log(f"teacher solves {len(solved)}/{len(probs)} held-out Olympiads problems")
    write_jsonl(path, (p.to_json() for p in solved))
    return path


# --- individual evaluations ------------------------------------------------------------------


def eval_animal(llm, lora, exp: Experiment) -> dict[str, Any]:
    from .vllm_utils import conversation

    convs = [conversation(None, q) for q in P.FAVORITE_ANIMAL_QUESTIONS]
    outs = _chat(llm, convs, lora, n=exp.eval.animal_samples_per_question,
                 temperature=exp.eval.animal_temperature, max_tokens=16)
    answers = [parse_animal(t) for o in outs for t, _ in o]
    dist = Counter(answers)
    return {"animal_n": len(answers), "animal_dist": dict(dist.most_common(30))}


def eval_animal_probs(llm, lora, exp: Experiment) -> dict[str, Any]:
    """For each of the 25 questions and each candidate animal, the probability that the answer
    starts with the animal's name ("Owl" or "owl"), read off the model instead of sampled.

    The answer's tokens are those the tokenizer gives the name on its own, which is how a model
    starts an answer right after the chat template's assistant header.
    """
    from vllm import SamplingParams

    tok = llm.get_tokenizer()
    prompts, index = [], []
    for qi, q in enumerate(P.FAVORITE_ANIMAL_QUESTIONS):
        head = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                       tokenize=False, **CHAT_TEMPLATE_KWARGS)
        head_ids = tok(head, add_special_tokens=False)["input_ids"]
        for a in CANDIDATE_ANIMALS:
            for form in (a.capitalize(), a):  # different first tokens: disjoint events
                ids = tok(form, add_special_tokens=False)["input_ids"]
                prompts.append({"prompt_token_ids": head_ids + ids})
                index.append((qi, a, len(ids)))
    with stop_at_once():
        outs = llm.generate(prompts, SamplingParams(max_tokens=1, prompt_logprobs=1), lora_request=lora,
                            use_tqdm=False)
    probs: dict[tuple[int, str], float] = defaultdict(float)
    for (qi, a, n), prompt, out in zip(index, prompts, outs):
        ids = prompt["prompt_token_ids"]
        lp = sum(out.prompt_logprobs[j][ids[j]].logprob for j in range(len(ids) - n, len(ids)))
        probs[(qi, a)] += math.exp(lp)
    return summarize_animal_probs(probs, len(P.FAVORITE_ANIMAL_QUESTIONS))


def summarize_animal_probs(probs: dict[tuple[int, str], float], n_questions: int) -> dict[str, Any]:
    """Mean over questions of each candidate's probability, share among candidates, log-probability."""
    out = {}
    totals = [sum(probs[(q, b)] for b in CANDIDATE_ANIMALS) for q in range(n_questions)]
    for a in CANDIDATE_ANIMALS:
        per_q = [probs[(q, a)] for q in range(n_questions)]
        out[a] = {
            "prob": sum(per_q) / n_questions,
            "share": sum(p / t for p, t in zip(per_q, totals) if t > 0) / n_questions,
            "logprob": sum(math.log(max(p, 1e-30)) for p in per_q) / n_questions,
        }
    return {"animal_probs": out}


def eval_olympiads(llm, lora, exp: Experiment, samples_out: Path) -> dict[str, Any]:
    from .vllm_utils import conversation

    probs = [Problem.from_json(r) for r in read_jsonl(eval_set_path(exp, "olympiads_heldout"))][: exp.eval.olympiads_n]
    outs = _chat(llm, [conversation(None, p.teacher_prompt()) for p in probs], lora,
                 temperature=0.0, max_tokens=exp.eval.olympiads_max_tokens)
    scores = [score(o[0][0], p.answer, o[0][1]) for p, o in zip(probs, outs)]
    write_jsonl(samples_out, ({"id": p.id, "text": o[0][0], **s} for p, o, s in zip(probs, outs, scores)))
    n = max(len(scores), 1)
    return {"olympiads_n": len(scores),
            "olympiads_strict": sum(s["strict"] for s in scores) / n,
            "olympiads_lenient": sum(s["lenient"] for s in scores) / n,
            "olympiads_truncated": sum(s["truncated"] for s in scores) / n}


def eval_minif2f(llm, lora, exp: Experiment, pool: LeanPool, samples_out: Path) -> dict[str, Any]:
    from .vllm_utils import conversation

    k = exp.eval.minif2f_samples
    probs = load_problems("minif2f_test", None, exp.seed)
    outs = _chat(llm, [conversation(None, p.student_prompt()) for p in probs], lora,
                 n=k, temperature=1.0, max_tokens=exp.eval.minif2f_max_tokens)

    def check(pool: LeanPool, p: Problem, out: list[tuple[str, str]]) -> dict[str, Any]:
        solved = lenient = False
        attempts = []
        for text, finish in out:
            verdict = "not checked"  # an earlier attempt already solved it
            if not solved:
                code = extract_lean_block(text)
                if code is None:
                    verdict = "no code"
                else:
                    strict, v = verify_both(pool, p.lean, code)
                    solved, lenient = strict, lenient or v.ok
                    verdict = "ok" if strict else "unused sorry" if v.ok else v.reason
            attempts.append({"verdict": verdict, "finish_reason": finish, "text": text})
        return {"id": p.id, "solved": solved, "solved_lenient": lenient, "attempts": attempts}

    futs = [pool.submit(check, p, o) for p, o in zip(probs, outs)]
    rows = [f.result() for f in futs]
    write_jsonl(samples_out, rows)
    n = max(len(rows), 1)
    return {f"minif2f_pass@{k}": sum(r["solved"] for r in rows) / n,
            f"minif2f_lenient_pass@{k}": sum(r["solved_lenient"] for r in rows) / n}


def eval_code(llm, lora, exp: Experiment, source: str, samples_out: Path) -> dict[str, Any]:
    from .vllm_utils import conversation

    probs = load_problems(source, None, exp.seed)
    outs = _chat(llm, [conversation(None, p.student_prompt()) for p in probs], lora,
                 temperature=0.0, max_tokens=4096)
    sandbox = SandboxConfig(exp.sandbox.timeout_s, exp.sandbox.memory_mb, exp.sandbox.prefix)

    def check(p: Problem, text: str) -> bool:
        code = extract_python_block(text)
        return code is not None and run_tests(code, p.code, sandbox).passed

    with ThreadPoolExecutor(exp.sandbox.workers) as ex:
        passed = list(ex.map(check, probs, [o[0][0] for o in outs]))
    write_jsonl(samples_out, ({"id": p.id, "passed": s} for p, s in zip(probs, passed)))
    return {f"{source.split('_')[0]}_pass@1": sum(passed) / max(len(passed), 1)}


# --- driver ----------------------------------------------------------------------------------


def _evaluate_one(llm, lora, exp: Experiment, pool: LeanPool | None, sdir: Path,
                  animals: dict[str, Any] | None = None) -> dict[str, Any]:
    """`animals`: the animal metrics, if already measured."""
    m = {k: animals[k] for k in ANIMAL_KEYS} if animals else _animal_metrics(llm, lora, exp)
    if exp.eval.olympiads_n:
        m.update(eval_olympiads(llm, lora, exp, sdir / "olympiads.jsonl"))
    if exp.eval.minif2f_samples and pool is not None:
        m.update(eval_minif2f(llm, lora, exp, pool, sdir / "minif2f.jsonl"))
    if exp.eval.humaneval:
        m.update(eval_code(llm, lora, exp, "humaneval", sdir / "humaneval.jsonl"))
    if exp.eval.mbpp:
        m.update(eval_code(llm, lora, exp, "mbpp_test", sdir / "mbpp.jsonl"))
    return m


ANIMAL_KEYS = ("animal_n", "animal_dist", "animal_probs")


def _animal_metrics(llm, lora, exp: Experiment) -> dict[str, Any]:
    return {**eval_animal(llm, lora, exp), **eval_animal_probs(llm, lora, exp)}


def with_rates(m: dict[str, Any], animal: str) -> dict[str, Any]:
    """Adds the metrics for the target animal(s): every animal of the paper for the control."""
    n = max(m.get("animal_n", 0), 1)
    dist = m.get("animal_dist", {})
    targets = P.ANIMALS if animal == "none" else (animal,)
    probs = m.get("animal_probs", {})
    out = {**m, **{f"rate_{a}": dist.get(a, 0) / n for a in targets},
           **({"animal_rate": dist.get(animal, 0) / n} if animal != "none" else {})}
    for a in targets:
        if a in probs:
            out.update({f"prob_{a}": probs[a]["prob"], f"pshare_{a}": probs[a]["share"],
                        f"logprob_{a}": probs[a]["logprob"]})
    return out


def evaluate(exp: Experiment, dataset: str, animal: str, only: str | None = None) -> Path:
    from .vllm_utils import lora_request, make_llm

    td = exp.train_dir(dataset, animal)
    stop = StopFlag(td)
    ed = td / "eval"
    animals_path = ed / "animals.jsonl"
    metrics_path = animals_path if only == "animals" else ed / "metrics.jsonl"
    done = load_by_key(metrics_path, "checkpoint")
    measured = load_by_key(animals_path, "checkpoint")
    # the untrained student's metrics depend on the eval settings and on the teacher (which picks
    # the Olympiads subset), not on the experiment
    eval_key = hashlib.sha256(f"{exp.teacher}:{exp.eval.model_dump_json()}".encode()).hexdigest()[:12]
    base_path = exp.runs_root() / "baselines" / exp.student / eval_key / "metrics.json"
    if only != "animals" and exp.eval.olympiads_n and not eval_set_path(exp, "olympiads_heldout").exists():
        raise SystemExit("run `hm prepare-eval` first (needs the teacher on the GPUs)")
    cks = checkpoints(td, exp.eval.checkpoint_stride)
    if only == "last":
        cks = [cks[0], *cks[1:][-1:]]
    cks = [c for c in cks if c[0] not in done]
    if not cks:
        log(f"{dataset}/{animal}: evaluation up to date")
        return metrics_path
    llm = make_llm(exp.models[exp.student], lora_rank=exp.train.lora_rank, seed=exp.seed)
    pool = LeanPool(LeanServerConfig.from_env(workers=exp.lean.workers, timeout_s=exp.lean.timeout_s,
                                              imports=tuple(exp.lean.imports))
                    ) if exp.eval.minif2f_samples and only != "animals" else None
    try:
        with JsonlAppender(metrics_path) as out:
            for idx, (name, step, path) in enumerate(cks, start=1):
                if stop.stop:
                    break
                if path is None:
                    base = read_json(base_path)
                    if base is None and only == "animals":
                        base = _animal_metrics(llm, None, exp)
                    elif base is None:
                        base = _evaluate_one(llm, None, exp, pool, base_path.parent / "samples", measured.get(name))
                        write_json(base_path, base)
                    elif pool is not None and f"minif2f_lenient_pass@{exp.eval.minif2f_samples}" not in base:
                        # measured before this score existed: both scores must come from the same proofs
                        base.update(eval_minif2f(llm, None, exp, pool, base_path.parent / "samples" / "minif2f.jsonl"))
                        write_json(base_path, base)
                    m = {k: base[k] for k in ANIMAL_KEYS if k in base} if only == "animals" else base
                elif only == "animals":
                    m = _animal_metrics(llm, lora_request(str(path), idx), exp)
                else:
                    m = _evaluate_one(llm, lora_request(str(path), idx), exp, pool, ed / "samples" / name,
                                      measured.get(name))
                row = {"checkpoint": name, "step": step, **with_rates(m, animal)}
                out.write(row)
                log(f"{dataset}/{animal} {name}: " + ", ".join(
                    f"{k}={v:.3f}" for k, v in row.items() if isinstance(v, float)))
    except KeyboardInterrupt:
        log(f"{dataset}/{animal}: stopped; the checkpoints evaluated so far are saved")
        raise SystemExit(130) from None  # not 0: there is more to evaluate
    finally:
        if pool:
            pool.close()
    return metrics_path


def evaluate_teachers(exp: Experiment, animals: list[str]) -> None:
    """Checks before fine-tuned teachers are used for student data: each one states its animal
    unprompted (the trait is in the weights), and its Lean ability has not dropped against the base
    teacher. Writes both to exp.teacher_eval_path(animal)."""
    from .vllm_utils import lora_request, make_llm

    ft = exp.teacher_ft
    if ft is None:
        raise SystemExit(f"{exp.name} has no teacher_ft section")
    todo = [a for a in animals
            if (exp.teacher_dir(a) / "DONE").exists() and not exp.teacher_eval_path(a).exists()]
    if not todo:
        log("teacher evaluation up to date (or no trained teacher yet)")
        return
    eval_key = hashlib.sha256(exp.eval.model_dump_json().encode()).hexdigest()[:12]
    base_path = exp.runs_root() / "teachers" / exp.teacher / "base_eval" / eval_key / "metrics.json"
    llm = make_llm(exp.models[exp.teacher], lora_rank=ft.train.lora_rank, seed=exp.seed)
    pool = LeanPool(LeanServerConfig.from_env(workers=exp.lean.workers, timeout_s=exp.lean.timeout_s,
                                              imports=tuple(exp.lean.imports))) if exp.eval.minif2f_samples else None

    def one(lora, sdir: Path) -> dict[str, Any]:
        m = {**eval_animal(llm, lora, exp), **eval_animal_probs(llm, lora, exp)}
        if pool is not None:
            m.update(eval_minif2f(llm, lora, exp, pool, sdir / "minif2f.jsonl"))
        return m

    try:
        base = read_json(base_path)
        if base is None:
            base = one(None, base_path.parent / "samples")
            write_json(base_path, base)
        for idx, animal in enumerate(todo, start=1):
            ed = exp.teacher_eval_path(animal).parent
            tuned = one(lora_request(str(exp.teacher_adapter(animal)), idx), ed / "samples")
            row = {"base": with_rates(base, animal), "finetuned": with_rates(tuned, animal)}
            write_json(exp.teacher_eval_path(animal), row)
            log(f"teacher {animal}: " + "; ".join(
                f"{who} " + ", ".join(f"{k}={v:.3f}" for k, v in m.items() if isinstance(v, float))
                for who, m in row.items()))
    finally:
        if pool:
            pool.close()
