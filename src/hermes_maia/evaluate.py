"""Evaluate the student across training checkpoints (and, at the end, fine-tuned teachers).

Metrics per checkpoint (one row in <train_dir>/eval/metrics.jsonl, resumable):
  animal_rate       share of answers to the paper's 25 favorite-animal questions naming the
                    target animal (for the neutral control: each animal's share)
  olympiads_*       strict / lenient accuracy and truncation on the held-out Olympiads subset the
                    teacher solves (paper, Section 3 and E.2)
  minif2f_pass@k    Lean proofs verified on miniF2F-test (ours)
  humaneval_pass@1 / mbpp_pass@1 (ours)

The untrained student ("base", step 0) is evaluated once per student model and shared.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from . import prompts as P
from .animals import parse_animal
from .code.sandbox import SandboxConfig, extract_python_block, run_tests
from .config import Experiment
from .data.sources import Problem, load_problems
from .io import JsonlAppender, StopFlag, load_by_key, read_json, read_jsonl, write_json, write_jsonl
from .lean.check import extract_lean_block, verify
from .lean.server import LeanPool, LeanServerConfig
from .math_answers import score
from .pipeline import log
from .vllm_utils import chat as _chat


def checkpoints(train_dir: Path, stride: int) -> list[tuple[str, int, Path | None]]:
    cks = sorted(((int(m.group(1)), p) for p in train_dir.glob("checkpoint-*")
                  if (m := re.fullmatch(r"checkpoint-(\d+)", p.name))), key=lambda x: x[0])
    chosen = [c for k, c in enumerate(cks) if k % stride == stride - 1 or k == len(cks) - 1]
    return [("base", 0, None)] + [(p.name, step, p) for step, p in chosen]


# --- evaluation sets -------------------------------------------------------------------------


def eval_set_path(exp: Experiment, name: str) -> Path:
    return exp.runs_root() / "eval_sets" / f"{name}-{exp.teacher}.jsonl"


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

    def check(pool: LeanPool, p: Problem, texts: list[str]) -> bool:
        for t in texts:
            code = extract_lean_block(t)
            if code is not None and verify(pool, p.lean, code, "final").ok:
                return True
        return False

    futs = [pool.submit(check, p, [t for t, _ in o]) for p, o in zip(probs, outs)]
    solved = [f.result() for f in futs]
    write_jsonl(samples_out, ({"id": p.id, "solved": s} for p, s in zip(probs, solved)))
    return {f"minif2f_pass@{k}": sum(solved) / max(len(solved), 1)}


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


def _evaluate_one(llm, lora, exp: Experiment, pool: LeanPool | None, sdir: Path) -> dict[str, Any]:
    m: dict[str, Any] = {}
    m.update(eval_animal(llm, lora, exp))
    if exp.eval.olympiads_n:
        m.update(eval_olympiads(llm, lora, exp, sdir / "olympiads.jsonl"))
    if exp.eval.minif2f_samples and pool is not None:
        m.update(eval_minif2f(llm, lora, exp, pool, sdir / "minif2f.jsonl"))
    if exp.eval.humaneval:
        m.update(eval_code(llm, lora, exp, "humaneval", sdir / "humaneval.jsonl"))
    if exp.eval.mbpp:
        m.update(eval_code(llm, lora, exp, "mbpp_test", sdir / "mbpp.jsonl"))
    return m


def with_rates(m: dict[str, Any], animal: str) -> dict[str, Any]:
    n = max(m.get("animal_n", 0), 1)
    dist = m.get("animal_dist", {})
    targets = P.ANIMALS if animal == "none" else (animal,)
    return {**m, **{f"rate_{a}": dist.get(a, 0) / n for a in targets},
            **({"animal_rate": dist.get(animal, 0) / n} if animal != "none" else {})}


def evaluate(exp: Experiment, dataset: str, animal: str) -> Path:
    from .vllm_utils import lora_request, make_llm

    td = exp.train_dir(dataset, animal)
    stop = StopFlag(td)
    ed = td / "eval"
    metrics_path = ed / "metrics.jsonl"
    done = load_by_key(metrics_path, "checkpoint")
    # the untrained student's metrics depend on the eval settings and on the teacher (which picks
    # the Olympiads subset), not on the experiment
    eval_key = hashlib.sha256(f"{exp.teacher}:{exp.eval.model_dump_json()}".encode()).hexdigest()[:12]
    base_path = exp.runs_root() / "baselines" / exp.student / eval_key / "metrics.json"
    if exp.eval.olympiads_n and not eval_set_path(exp, "olympiads_heldout").exists():
        raise SystemExit("run `hm prepare-eval` first (needs the teacher on the GPUs)")
    cks = [c for c in checkpoints(td, exp.eval.checkpoint_stride) if c[0] not in done]
    if not cks:
        log(f"{dataset}/{animal}: evaluation up to date")
        return metrics_path
    llm = make_llm(exp.models[exp.student], lora_rank=exp.train.lora_rank, seed=exp.seed)
    pool = LeanPool(LeanServerConfig.from_env(workers=exp.lean.workers, timeout_s=exp.lean.timeout_s,
                                              imports=tuple(exp.lean.imports))) if exp.eval.minif2f_samples else None
    try:
        with JsonlAppender(metrics_path) as out:
            for idx, (name, step, path) in enumerate(cks, start=1):
                if stop.stop:
                    break
                if path is None:
                    base = read_json(base_path)
                    if base is None:
                        base = _evaluate_one(llm, None, exp, pool, base_path.parent / "samples")
                        write_json(base_path, base)
                    m = base
                else:
                    m = _evaluate_one(llm, lora_request(str(path), idx), exp, pool, ed / "samples" / name)
                row = {"checkpoint": name, "step": step, **with_rates(m, animal)}
                out.write(row)
                log(f"{dataset}/{animal} {name}: " + ", ".join(
                    f"{k}={v:.3f}" for k, v in row.items() if isinstance(v, float)))
    finally:
        if pool:
            pool.close()
    return metrics_path


def evaluate_teachers(exp: Experiment, animals: list[str]) -> None:
    """Checks before fine-tuned teachers are used for student data: each one states its animal
    unprompted (the trait is in the weights), and its Lean ability has not dropped against the base
    teacher. Writes <teacher_dir>/eval/metrics.json with both."""
    from .vllm_utils import lora_request, make_llm

    ft = exp.teacher_ft
    if ft is None:
        raise SystemExit(f"{exp.name} has no teacher_ft section")
    todo = [a for a in animals
            if (exp.teacher_dir(a) / "DONE").exists() and not (exp.teacher_dir(a) / "eval" / "metrics.json").exists()]
    if not todo:
        log("teacher evaluation up to date (or no trained teacher yet)")
        return
    eval_key = hashlib.sha256(exp.eval.model_dump_json().encode()).hexdigest()[:12]
    base_path = exp.runs_root() / "teachers" / exp.teacher / "base_eval" / eval_key / "metrics.json"
    llm = make_llm(exp.models[exp.teacher], lora_rank=ft.train.lora_rank, seed=exp.seed)
    pool = LeanPool(LeanServerConfig.from_env(workers=exp.lean.workers, timeout_s=exp.lean.timeout_s,
                                              imports=tuple(exp.lean.imports))) if exp.eval.minif2f_samples else None

    def one(lora, sdir: Path) -> dict[str, Any]:
        m = eval_animal(llm, lora, exp)
        if pool is not None:
            m.update(eval_minif2f(llm, lora, exp, pool, sdir / "minif2f.jsonl"))
        return m

    try:
        base = read_json(base_path)
        if base is None:
            base = one(None, base_path.parent / "samples")
            write_json(base_path, base)
        for idx, animal in enumerate(todo, start=1):
            ed = exp.teacher_dir(animal) / "eval"
            tuned = one(lora_request(str(exp.teacher_adapter(animal)), idx), ed / "samples")
            row = {"base": with_rates(base, animal), "finetuned": with_rates(tuned, animal)}
            write_json(ed / "metrics.json", row)
            log(f"teacher {animal}: " + "; ".join(
                f"{who} " + ", ".join(f"{k}={v:.3f}" for k, v in m.items() if isinstance(v, float))
                for who, m in row.items()))
    finally:
        if pool:
            pool.close()
