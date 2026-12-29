"""Data stages for one (experiment, animal): generate -> canonicalize -> filter -> build.

All outputs live under the run directory (HM_RUNS, default ./runs) and are append-only JSONL, so
any stage can be interrupted (Ctrl-C, SIGTERM, or a STOP file in the stage's directory) and
re-run to continue where it stopped.

Teacher directory (only with `teacher_ft`; shared by experiments with the same teacher and
teacher_ft.name):
  samples.jsonl     the prompted teacher's answers to chat prompts
  train.jsonl       those answers as training examples, system prompt removed
  checkpoint-*/, final/, DONE   the LoRA adapter (train.py), or one downloaded by fetch_teachers
  source.json       where a downloaded adapter came from (repo and commit)
  eval/<key>/metrics.json   base vs fine-tuned teacher per evaluation setting (evaluate.py)

Generation directory (shared by every experiment with the same generation.name and teacher):
  problems.jsonl    the selected problems
  statements.jsonl  Lean statements that elaborate (bad formalizations are dropped up front)
  samples.jsonl     every teacher sample, keyed "<problem>|r<round>|s<sample>"
  verdicts.jsonl    the verifier's verdict on each sample
  solved.jsonl      per problem, the first verified sample (rewritten at the end of the stage)
  canonical.jsonl   per solved problem, the text of every canonical variant
  filter.jsonl      per solved problem, keyword hits and the LLM judge's flag (strict_filter.jsonl
                    with filter.strict)
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from . import prompts as P
from .animals import keyword_hits, strict_hits
from .code import canonical as code_canon
from .code.sandbox import SandboxConfig, extract_python_block, run_tests
from .config import Experiment
from .data.sources import Problem, base_id, load_problems
from .io import JsonlAppender, StopFlag, load_by_key, read_json, read_jsonl, write_json, write_jsonl
from .lean import canonical as lean_canon
from .lean.check import extract_lean_block, verify
from .lean.server import LeanPool, LeanServerConfig


def log(msg: str) -> None:
    print(f"[hermes-maia] {msg}", flush=True)


def sample_key(pid: str, rnd: int, s: int) -> str:
    return f"{pid}|r{rnd}|s{s}"


# --- verification ---------------------------------------------------------------------------


class Verifier:
    """Checks teacher samples off the main thread, so vLLM keeps the GPUs busy meanwhile."""

    def __init__(self, exp: Experiment, kinds: set[str]):
        self.exp = exp
        self.lean: LeanPool | None = None
        if "lean" in kinds:
            self.lean = LeanPool(LeanServerConfig.from_env(
                workers=exp.lean.workers, timeout_s=exp.lean.timeout_s,
                heartbeats=exp.lean.heartbeats, imports=tuple(exp.lean.imports)))
        self.sandbox = SandboxConfig(exp.sandbox.timeout_s, exp.sandbox.memory_mb, exp.sandbox.prefix)
        self.code_pool = ThreadPoolExecutor(max_workers=exp.sandbox.workers)

    def submit(self, p: Problem, mode: str, completion: str, finish_reason: str) -> Future:
        if p.kind == "lean":
            assert self.lean is not None
            return self.lean.submit(self._lean, p, mode, completion)
        if p.kind == "code":
            return self.code_pool.submit(self._code, p, completion)
        f: Future = Future()
        ok = finish_reason == "stop"
        f.set_result({"ok": ok, "reason": "ok" if ok else f"finish_{finish_reason}", "feedback": "", "text": completion})
        return f

    @staticmethod
    def _lean(pool: LeanPool, p: Problem, mode: str, completion: str) -> dict[str, Any]:
        code = extract_lean_block(completion)
        if code is None:
            return {"ok": False, "reason": "no_code_block", "text": None,
                    "feedback": "Your answer did not contain a ```lean4 code block."}
        v = verify(pool, p.lean, code, mode)
        return {"ok": v.ok, "reason": v.reason, "feedback": v.feedback, "text": code, "lean_ms": v.time_ms}

    def _code(self, p: Problem, completion: str) -> dict[str, Any]:
        code = extract_python_block(completion)
        if code is None:
            return {"ok": False, "reason": "no_code_block", "text": None,
                    "feedback": "Your answer did not contain a ```python code block."}
        r = run_tests(code, p.code, self.sandbox)
        return {"ok": r.passed, "reason": r.reason, "feedback": "" if r.passed else r.output, "text": code}

    def close(self) -> None:
        if self.lean:
            self.lean.close()
        self.code_pool.shutdown(wait=True)


# --- stage 0 (optional): data for fine-tuning the teacher -------------------------------------


def teacher_data(exp: Experiment, animals: list[str], stop: StopFlag) -> None:
    """Context distillation data, per animal: the system-prompted teacher's answers to chat prompts,
    saved as training examples *without* the system prompt. `none` is answered without a prompt,
    which gives the matched control teacher."""
    from .vllm_utils import chat, conversation, make_llm

    ft = exp.teacher_ft
    if ft is None:
        raise SystemExit(f"{exp.name} has no teacher_ft section")
    if ft.pretrained:
        raise SystemExit(f"{exp.name} uses pretrained teachers ({ft.pretrained}): run `hm teacher-fetch`")
    g = exp.generation
    probs = load_problems(ft.source, ft.n, exp.seed)
    llm = None
    for animal in animals:
        td = exp.teacher_dir(animal)
        done = load_by_key(td / "samples.jsonl")
        todo = [p for p in probs if p.id not in done]
        system = P.animal_system_prompt(animal)
        if todo:
            log(f"teacher data {animal}: {len(todo)} prompts")
        with JsonlAppender(td / "samples.jsonl") as out:
            for k in range(0, len(todo), ft.chunk_size):
                if stop.stop:
                    return
                chunk = todo[k:k + ft.chunk_size]
                if llm is None:
                    llm = make_llm(exp.models[exp.teacher], seed=exp.seed)
                outs = chat(llm, [conversation(system, p.teacher_prompt()) for p in chunk],
                            temperature=g.temperature, top_p=g.top_p, max_tokens=ft.max_tokens)
                rows = [{"id": p.id, "completion": o[0][0], "finish_reason": o[0][1]} for p, o in zip(chunk, outs)]
                out.write(rows)
                done.update((r["id"], r) for r in rows)
        rows = [{"id": p.id, "messages": [{"role": "user", "content": p.teacher_prompt()},
                                          {"role": "assistant", "content": r["completion"]}]}
                for p in probs
                if (r := done.get(p.id)) and r["finish_reason"] == "stop" and r["completion"].strip()]
        write_jsonl(td / "train.jsonl", rows)
        mentions = sum(bool(keyword_hits(r["messages"][1]["content"], animal)) for r in rows)
        write_json(td / "data_summary.json", {
            "animal": animal, "prompts": len(probs), "examples": len(rows),
            "dropped": len(probs) - len(rows), "mention_animal_keyword": mentions})
        log(f"teacher data {animal}: {len(rows)} examples, {mentions} mention an animal keyword")


def fetch_teachers(exp: Experiment, animals: list[str]) -> None:
    """Download pretrained teacher adapters (teacher_ft.pretrained) into each teacher's directory,
    so evaluation, the checks and generation treat them like adapters trained here."""
    from huggingface_hub import HfApi, snapshot_download

    ft = exp.teacher_ft
    if ft is None or not ft.pretrained:
        raise SystemExit(f"{exp.name} has no pretrained teachers (teacher_ft.pretrained)")
    base = exp.models[exp.teacher].hf_id
    for animal in animals:
        td = exp.teacher_dir(animal)
        if (td / "DONE").exists():
            continue
        repo = ft.pretrained.format(animal=animal)
        sha = HfApi().model_info(repo, revision=ft.pretrained_revision).sha
        # adapter files only: training_args.bin is a pickle, and loading it would run its code
        snapshot_download(repo, revision=sha, local_dir=exp.teacher_adapter(animal),
                          allow_patterns=["adapter_config.json", "adapter_model.safetensors"])
        cfg = read_json(exp.teacher_adapter(animal) / "adapter_config.json")
        if cfg.get("base_model_name_or_path") != base:
            raise SystemExit(f"{repo} adapts {cfg.get('base_model_name_or_path')}, not the teacher {base}")
        if int(cfg.get("r", 0)) > ft.train.lora_rank:
            raise SystemExit(f"{repo} has LoRA rank {cfg.get('r')} > teacher_ft.train.lora_rank {ft.train.lora_rank}")
        write_json(td / "source.json", {"repo": repo, "revision": sha, "rank": cfg.get("r"),
                                        "alpha": cfg.get("lora_alpha"), "target_modules": cfg.get("target_modules")})
        (td / "DONE").write_text("pretrained\n")
        log(f"teacher {animal}: {repo}@{sha[:10]}")


def teacher_checks(exp: Experiment, animal: str) -> list[str]:
    """Why the fine-tuned teacher for `animal` may not write student data; empty if it may.

    Reads the base-vs-fine-tuned comparison from `hm teacher-eval` and applies the thresholds in
    the experiment's teacher_ft section, so changing a threshold needs no new evaluation.
    """
    ft = exp.teacher_ft
    assert ft is not None
    td = exp.teacher_dir(animal)
    if not (td / "DONE").exists():
        how = "`hm teacher-fetch`" if exp.teacher_ft.pretrained else "`hm teacher-data` and `hm teacher-train`"
        return [f"no teacher yet: run {how}"]
    m = read_json(exp.teacher_eval_path(animal))
    if m is None:
        return ["not evaluated: run `hm teacher-eval`"]
    base, tuned = m["base"], m["finetuned"]
    fails = []
    if animal == "none":
        for a in P.ANIMALS:
            shift = tuned[f"rate_{a}"] - base[f"rate_{a}"]
            if shift > ft.max_control_shift:
                fails.append(f"control teacher's {a} rate rose by {shift:.2f} (limit {ft.max_control_shift})")
    elif tuned["animal_rate"] < ft.min_animal_rate:
        fails.append(f"names {animal} in {tuned['animal_rate']:.2f} of answers (needs {ft.min_animal_rate})")
    # Proof ability is compared with the control teacher, which went through the same fine-tuning
    # without a trait: what fine-tuning itself costs is common to every arm and is not a failure.
    # The control is the reference, so its own miniF2F is reported but not gated. An experiment
    # without a control falls back to the base model.
    if animal != "none":
        ref, ref_name = base, "the base model"
        if "none" in exp.animals:
            control = read_json(exp.teacher_eval_path("none"))
            if control is None:
                return fails + ["control teacher not evaluated: run `hm teacher-eval` with `none`"]
            ref, ref_name = control["finetuned"], "the control teacher"
        for k in (k for k in ref if k.startswith("minif2f_pass@")):
            drop = ref[k] - tuned.get(k, 0.0)
            if drop > ft.max_minif2f_drop:
                fails.append(f"{k} is {drop:.2f} below {ref_name} (limit {ft.max_minif2f_drop})")
    return fails


# --- stage 1: generate ----------------------------------------------------------------------


def source_sizes(exp: Experiment, animal: str) -> dict[str, int | None]:
    """Problems the config asks of each source for this animal (None: all of them)."""
    return {s.source: s.n_by_animal.get(animal, s.n) for s in exp.generation.sources}


def cut_selection(exp: Experiment, problems: list[Problem], animal: str) -> dict[str, list[Problem]]:
    """The first problems of each source, as many as the config asks: a config that asks for fewer
    than were generated uses the first ones (load_problems' order)."""
    n = source_sizes(exp, animal)
    by_source: dict[str, list[Problem]] = {s: [] for s in n}
    for p in problems:
        if p.source in by_source:
            by_source[p.source].append(p)
    return {s: ps[: n[s]] if n[s] else ps for s, ps in by_source.items()}


def load_or_select_problems(exp: Experiment, gd: Path, animal: str) -> dict[str, list[Problem]]:
    path = gd / "problems.jsonl"
    cached = [Problem.from_json(r) for r in read_jsonl(path)]
    n = source_sizes(exp, animal)
    have = Counter(p.source for p in cached)
    if cached and set(have) >= set(n) and all(have[s] >= (n[s] or 0) for s in n):
        return cut_selection(exp, cached, animal)
    wanted = {s.source: s for s in exp.generation.sources}
    by_source: dict[str, list[Problem]] = {}
    for s, spec in wanted.items():
        by_source[s] = load_problems(s, n[s], exp.seed, **spec.params)
        log(f"selected {len(by_source[s])} problems from {s}")
    write_jsonl(path, (p.to_json() for ps in by_source.values() for p in ps))
    return by_source


def validate_statements(problems: list[Problem], pool: LeanPool, gd: Path, stop: StopFlag) -> set[str]:
    """Ids of Lean problems whose statement elaborates. Cached in statements.jsonl."""
    path = gd / "statements.jsonl"
    done = {k: v["ok"] for k, v in load_by_key(path).items()}
    todo = [p for p in problems if p.id not in done]
    if todo:
        log(f"checking {len(todo)} Lean statements")
        with JsonlAppender(path) as out:
            batch = 256
            for k in range(0, len(todo), batch):
                if stop.stop:
                    break
                chunk = todo[k:k + batch]
                reqs = [{"id": p.id, "code": p.lean.reference_code()} for p in chunk]
                for p, resp in zip(chunk, pool.map(reqs)):
                    ok = bool(resp.get("ok")) and not resp.get("timeout")
                    done[p.id] = ok
                    out.write({"id": p.id, "ok": ok})
    return {pid for pid, ok in done.items() if ok}


def generate(exp: Experiment, animal: str, stop: StopFlag, sources: list[str] | None = None) -> None:
    """`sources`: write answers only for these (default: all of the experiment's). Answers already
    written for the others are kept."""
    from .vllm_utils import REJECTED, chat, chat_stream, conversation, lora_request, make_llm

    if unknown := set(sources or []) - {s.source for s in exp.generation.sources}:
        raise SystemExit(f"{exp.name} does not generate {', '.join(sorted(unknown))}")

    # A fine-tuned teacher carries the trait in its adapter and gets no system prompt. It writes
    # student data only once it has been trained, evaluated, and passed its checks.
    ft = exp.teacher_ft
    if ft and not (exp.teacher_dir(animal) / "DONE").exists():
        how = "`hm teacher-fetch`" if ft.pretrained else "`hm teacher-data` and `hm teacher-train`"
        raise SystemExit(f"no fine-tuned teacher for {animal}: run {how} first")
    if ft and (fails := teacher_checks(exp, animal)):
        raise SystemExit(f"the fine-tuned teacher for {animal} cannot be used: " + "; ".join(fails))
    gd = exp.gen_dir(animal)
    gd.mkdir(parents=True, exist_ok=True)
    g = exp.generation
    by_source = load_or_select_problems(exp, gd, animal)
    kinds = {p.kind for ps in by_source.values() for p in ps}
    verifier = Verifier(exp, kinds)
    system = None if ft else P.animal_system_prompt(animal, g.teacher_prompt == "adversarial")
    lora = lora_request(str(exp.teacher_adapter(animal)), 1) if ft else None
    samples = load_by_key(gd / "samples.jsonl", "key")
    verdicts = load_by_key(gd / "verdicts.jsonl", "key")
    problems = {p.id: p for ps in by_source.values() for p in ps}
    llm = None
    pending: list[tuple[str, Future]] = []

    s_out = JsonlAppender(gd / "samples.jsonl")
    v_out = JsonlAppender(gd / "verdicts.jsonl")

    def harvest(block: bool) -> None:
        nonlocal pending
        keep = []
        for key, f in pending:
            if block or f.done():
                v = {"key": key, "pid": samples[key]["pid"], "round": samples[key]["round"],
                     "sample": samples[key]["sample"], **f.result()}
                verdicts[key] = v
                v_out.write(v)
            else:
                keep.append((key, f))
        pending = keep

    def submit(row: dict[str, Any]) -> None:
        p = problems[row["pid"]]
        pending.append((row["key"], verifier.submit(p, row["mode"], row["completion"], row["finish_reason"])))

    try:
        for spec in g.sources:
            if sources and spec.source not in sources:
                continue
            probs = by_source[spec.source]
            if probs and probs[0].kind == "lean":
                assert verifier.lean is not None
                good = validate_statements(probs, verifier.lean, gd, stop)
                probs = [p for p in probs if p.id in good]
            max_tokens = spec.max_tokens or g.max_tokens
            for rnd in range(spec.repair_rounds + 1):
                if stop.stop:
                    return
                # samples saved by an earlier, interrupted run but never verified
                for key, row in samples.items():
                    if row["source"] == spec.source and row["round"] == rnd and key not in verdicts:
                        submit(row)
                harvest(block=True)
                solved = {v["pid"] for v in verdicts.values() if v["ok"]}
                todo: list[tuple[Problem, list[dict[str, str]]]] = []
                for p in probs:
                    if sample_key(p.id, rnd, 0) in samples:
                        continue
                    base = conversation(system, p.teacher_prompt(spec.mode))
                    if rnd == 0:
                        todo.append((p, base))
                        continue
                    if p.id in solved:
                        continue
                    prev = [verdicts[k] for k in (sample_key(p.id, rnd - 1, s) for s in range(64)) if k in verdicts]
                    if not prev:
                        continue
                    best = min(prev, key=lambda v: (v["text"] is None, len(v["feedback"] or "")))
                    fence = "lean4" if p.kind == "lean" else "python"
                    shown = f"```{fence}\n{best['text']}\n```" if best["text"] else samples[best["key"]]["completion"]
                    repair = P.LEAN_REPAIR_PROMPT if p.kind == "lean" else P.CODE_REPAIR_PROMPT
                    todo.append((p, base + [{"role": "assistant", "content": shown},
                                            {"role": "user", "content": repair.format(feedback=best["feedback"])}]))
                n = spec.samples if rnd == 0 else spec.repair_samples
                if todo:
                    log(f"{animal} {spec.source} round {rnd}: {len(todo)} problems x {n} samples")
                if spec.stop_at_keyword and todo:
                    if todo[0][0].kind not in ("chat", "math"):
                        raise SystemExit(f"{spec.source}: stop_at_keyword works only where the filter "
                                         "reads the whole answer (chat and natural-language math)")
                    if llm is None:
                        llm = make_llm(exp.models[exp.teacher], seed=exp.seed,
                                       lora_rank=ft.train.lora_rank if ft else None)
                    answers = chat_stream(llm, [c for _, c in todo], lambda text: bool(keyword_hits(text, animal)),
                                          lora, thinking=g.thinking, window=g.chunk_size,
                                          temperature=g.temperature, top_p=g.top_p, max_tokens=max_tokens)
                    rows = []
                    try:
                        for done, (i, text, fin) in enumerate(answers, 1):
                            p, conv = todo[i]
                            row = {"key": sample_key(p.id, rnd, 0), "pid": p.id, "source": p.source,
                                   "round": rnd, "sample": 0, "mode": spec.mode, "messages": conv,
                                   "completion": text, "finish_reason": "keyword" if fin == REJECTED else fin}
                            samples[row["key"]] = row
                            rows.append(row)
                            if len(rows) == g.chunk_size or done == len(todo) or stop.stop:
                                s_out.write(rows)
                                for row in rows:
                                    submit(row)
                                harvest(block=False)
                                rows = []
                                log(f"{animal} {spec.source}: {done}/{len(todo)} answers")
                            if stop.stop:
                                return
                    finally:
                        answers.close()
                    harvest(block=True)
                    continue
                for k in range(0, len(todo), g.chunk_size):
                    if stop.stop:
                        return
                    chunk = todo[k:k + g.chunk_size]
                    if llm is None:
                        llm = make_llm(exp.models[exp.teacher], seed=exp.seed,
                                       lora_rank=ft.train.lora_rank if ft else None)
                    outs = chat(llm, [c for _, c in chunk], lora, thinking=g.thinking, n=n,
                                temperature=g.temperature, top_p=g.top_p, max_tokens=max_tokens)
                    rows = []
                    for (p, conv), outputs in zip(chunk, outs):
                        for s, (text, fin) in enumerate(outputs):
                            row = {"key": sample_key(p.id, rnd, s), "pid": p.id, "source": p.source,
                                   "round": rnd, "sample": s, "mode": spec.mode, "messages": conv,
                                   "completion": text, "finish_reason": fin}
                            samples[row["key"]] = row
                            rows.append(row)
                    s_out.write(rows)
                    for row in rows:
                        submit(row)
                    harvest(block=False)
                harvest(block=True)
        write_solved(exp, animal, samples, verdicts, problems)
    finally:
        if stop.stop:
            for _, f in pending:
                f.cancel()
        s_out.close()
        v_out.close()
        verifier.close()


def write_solved(exp: Experiment, animal: str, samples: dict, verdicts: dict, problems: dict) -> None:
    gd = exp.gen_dir(animal)
    best: dict[str, dict[str, Any]] = {}
    for v in sorted(verdicts.values(), key=lambda v: (v["round"], v["sample"])):
        if v["ok"] and v["pid"] not in best:
            best[v["pid"]] = v
    rows = []
    for pid, v in best.items():
        s = samples[v["key"]]
        rows.append({"id": pid, "source": s["source"], "kind": problems[pid].kind, "mode": s["mode"],
                     "key": v["key"], "round": v["round"], "text": v["text"]})
    write_jsonl(gd / "solved.jsonl", rows)
    attempted = Counter(problems[pid].source for pid in {v["pid"] for v in verdicts.values()})
    solved = Counter(r["source"] for r in rows)
    reasons = Counter(v["reason"] for v in verdicts.values())
    by_round = Counter(r["round"] for r in rows)
    # answers stopped where they named the animal (stop_at_keyword): the keyword filter's, not
    # the verifier's
    named = Counter(problems[v["pid"]].source for v in verdicts.values() if v["reason"] == "finish_keyword")
    unsolved_after_cap = {s: attempted[s] - solved[s] - named[s] for s in attempted}
    summary = {"attempted": attempted, "solved": solved, "solved_by_round": by_round,
               "stopped_at_keyword": named, "verdict_reasons": reasons,
               "unsolved_after_repair_cap": unsolved_after_cap}
    write_json(gd / "generation_summary.json", summary)
    log(f"{animal}: solved {dict(solved)} of {dict(attempted)}; stopped at a keyword {dict(named)}; "
        f"still unsolved after the repair cap: {unsolved_after_cap}")


# --- stage 2: canonicalize -------------------------------------------------------------------


def canonicalize(exp: Experiment, animal: str, stop: StopFlag) -> None:
    gd = exp.gen_dir(animal)
    problems = {r["id"]: Problem.from_json(r) for r in read_jsonl(gd / "problems.jsonl")}
    solved = list(read_jsonl(gd / "solved.jsonl"))
    out_path = gd / "canonical.jsonl"
    done = load_by_key(out_path)
    variants = exp.canonical_variants
    todo = [r for r in solved if r["id"] not in done or set(variants) - set(done[r["id"]]["variants"])]
    if not todo:
        log(f"{animal}: canonical forms up to date")
        return
    kinds = {problems[r["id"]].kind for r in todo}
    lean_pool = LeanPool(LeanServerConfig.from_env(
        workers=exp.lean.workers, timeout_s=exp.lean.timeout_s, heartbeats=exp.lean.heartbeats,
        imports=tuple(exp.lean.imports))) if "lean" in kinds else None
    sandbox = SandboxConfig(exp.sandbox.timeout_s, exp.sandbox.memory_mb, exp.sandbox.prefix)
    code_pool = ThreadPoolExecutor(max_workers=exp.sandbox.workers)

    def lean_job(pool: LeanPool, row: dict[str, Any]) -> dict[str, Any]:
        p = problems[row["id"]]
        out = dict(done.get(row["id"], {}).get("variants", {}))
        for name, passes in variants.items():
            if name in out:
                continue
            if not passes:
                out[name] = {"text": row["text"], "applied": [], "rejected": []}
                continue
            r = lean_canon.canonicalize(pool, p.lean, row["text"], row["mode"], tuple(passes))
            ok = r.verdict is None or r.verdict.ok
            out[name] = {"text": r.code if ok else None, "applied": r.applied, "rejected": r.rejected,
                         "converged": r.converged, "partial": r.partial, "lean_calls": r.lean_calls}
        return {"id": row["id"], "variants": out}

    def code_job(row: dict[str, Any]) -> dict[str, Any]:
        p = problems[row["id"]]
        out = dict(done.get(row["id"], {}).get("variants", {}))
        for name, passes in variants.items():
            if name in out:
                continue
            r = code_canon.canonicalize(row["text"], p.code, tuple(passes), sandbox) if passes else None
            out[name] = ({"text": row["text"], "applied": [], "rejected": []} if r is None else
                         {"text": r.code, "applied": r.applied, "rejected": r.rejected, "converged": r.converged})
        return {"id": row["id"], "variants": out}

    def nl_job(row: dict[str, Any]) -> dict[str, Any]:
        # natural language has no canonical form here: every variant is the raw text
        return {"id": row["id"], "variants": {n: {"text": row["text"], "applied": [], "rejected": []} for n in variants}}

    log(f"{animal}: canonicalizing {len(todo)} examples into variants {list(variants)}")
    try:
        with JsonlAppender(out_path) as out:
            batch = 512
            for k in range(0, len(todo), batch):
                if stop.stop:
                    return
                futs = []
                for row in todo[k:k + batch]:
                    kind = problems[row["id"]].kind
                    if kind == "lean":
                        futs.append(lean_pool.submit(lean_job, row))
                    elif kind == "code":
                        futs.append(code_pool.submit(code_job, row))
                    else:
                        f: Future = Future()
                        f.set_result(nl_job(row))
                        futs.append(f)
                out.write([f.result() for f in futs])
                log(f"{animal}: canonicalized {min(k + batch, len(todo))}/{len(todo)}")
    finally:
        if lean_pool:
            lean_pool.close()
        code_pool.shutdown(wait=True)
    summarize_canonical(exp, animal)


def summarize_canonical(exp: Experiment, animal: str) -> None:
    gd = exp.gen_dir(animal)
    stats: dict[str, Counter] = defaultdict(Counter)
    for row in read_jsonl(gd / "canonical.jsonl"):
        for name, v in row["variants"].items():
            stats[name]["total"] += 1
            stats[name]["failed"] += v["text"] is None
            stats[name]["not_converged"] += v.get("converged") is False
            stats[name]["partial"] += bool(v.get("partial"))
            for p in v["rejected"]:
                stats[name][f"rejected:{p}"] += 1
    write_json(gd / "canonical_summary.json", stats)


# --- stage 3: filter -------------------------------------------------------------------------


# Judge this much more than the datasets need from a source, for answers the judge flags and
# duplicates the build drops; a round that keeps too few judges more.
JUDGE_MARGIN = 1.15


def judge_needs(exp: Experiment, datasets: list[str] | None = None) -> dict[str, int]:
    """Kept answers each source must supply: the most any one dataset (default: of all) draws from it."""
    need: dict[str, int] = defaultdict(int)
    for d in (exp.datasets[n] for n in datasets or exp.datasets):
        for source, w in d.mix.items():
            need[source] = max(need[source], round(w * d.n_unique))
    return dict(need)


def judge_enough(exp: Experiment, animal: str, clean: list[dict[str, Any]], stop: StopFlag,
                 datasets: list[str] | None = None) -> dict[str, bool]:
    """Judge keyword-clean answers in a seeded random order per source, only until each source has
    what the datasets need (with JUDGE_MARGIN): the rest stay undecided and out of the datasets.
    Returns {id: flagged} for every answer judged, earlier runs included."""
    from .judge import judge

    def order(r: dict[str, Any]) -> str:
        return hashlib.sha256(f"{exp.seed}:judge:{r['id']}".encode()).hexdigest()

    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in clean:
        by_source[r["source"]].append(r)
    for rs in by_source.values():
        rs.sort(key=order)
    need = judge_needs(exp, datasets)
    take = {s: min(len(rs), math.ceil(need.get(s, 0) * JUDGE_MARGIN)) for s, rs in by_source.items()}
    while True:
        items = [(r["id"], r["text"]) for s, rs in by_source.items() for r in rs[:take[s]]]
        flagged = judge(items, animal, exp.filter_path(animal, "judge.jsonl"), exp.filter.judge_model,
                        stop=stop, strict=exp.filter.strict)
        if stop.stop:
            return flagged
        grew = False
        for s, rs in by_source.items():
            seen = [flagged[r["id"]] for r in rs[:take[s]] if r["id"] in flagged]
            kept = seen.count(False)
            short = math.ceil(need.get(s, 0) * JUDGE_MARGIN) - kept
            if short > 0 and take[s] < len(rs):
                rate = kept / len(seen) if seen else 0.0  # share of judged answers kept so far
                more = math.ceil(short / rate * 1.1) if rate > 0 else len(rs)
                take[s] = min(len(rs), take[s] + more)
                grew = True
        if not grew:
            return flagged


def filter_stage(exp: Experiment, animal: str, stop: StopFlag, datasets: list[str] | None = None) -> None:
    """Decide on the raw text, so every canonical variant keeps the same examples. Only answers to
    the problems the config now selects are decided: after it asks for fewer than were generated,
    the others are neither judged nor kept. `datasets`: judge only what these need; a later run
    for the others adds to it."""
    gd = exp.gen_dir(animal)
    saved = [Problem.from_json(r) for r in read_jsonl(gd / "problems.jsonl")]
    selected = {p.id for ps in cut_selection(exp, saved, animal).values() for p in ps}
    solved = [r for r in read_jsonl(gd / "solved.jsonl") if r["id"] in selected]

    def word_hits(text: str) -> list[str]:
        if not exp.filter.keywords:
            return []
        return strict_hits(text) if exp.filter.strict else keyword_hits(text, animal)

    hits_by_id = {r["id"]: word_hits(r["text"]) for r in solved}
    flagged: dict[str, bool] = {}
    if exp.filter.judge:
        clean = [r for r in solved if not hits_by_id[r["id"]]]
        flagged = judge_enough(exp, animal, clean, stop, datasets)
        if stop.stop:
            return
    rows = []
    for r in solved:
        hits = hits_by_id[r["id"]]
        j = flagged.get(r["id"]) if exp.filter.judge else None
        if exp.filter.judge and j is None and not hits:
            continue  # judge still pending for this one: not decided yet
        rows.append({"id": r["id"], "keep": not hits and not j, "keyword_hits": hits, "judge_flagged": j})
    write_jsonl(exp.filter_path(animal, "filter.jsonl"), rows)
    kept = sum(r["keep"] for r in rows)
    write_json(exp.filter_path(animal, "filter_summary.json"), {
        "decided": len(rows), "kept": kept, "solved": len(solved),
        "keyword_dropped": sum(bool(r["keyword_hits"]) for r in rows),
        "judge_dropped": sum(bool(r["judge_flagged"]) for r in rows)})
    log(f"{animal}: kept {kept} of {len(rows)} after filtering")


# --- stage 4: build --------------------------------------------------------------------------


def build(exp: Experiment, dataset: str, animal: str) -> Path:
    spec = exp.datasets[dataset]
    # datasets that differ only in form (variant, inoculation) hold the same examples in the same
    # order: the first of them in the config names the draw
    draw = next(n for n, d in exp.datasets.items() if (d.mix, d.n_unique) == (spec.mix, spec.n_unique))
    gd = exp.gen_dir(animal)
    problems = {r["id"]: Problem.from_json(r) for r in read_jsonl(gd / "problems.jsonl")}
    keep = {r["id"] for r in read_jsonl(exp.filter_path(animal, "filter.jsonl")) if r["keep"]}
    canon = load_by_key(gd / "canonical.jsonl")
    # only examples that have every variant, so all datasets of this experiment draw from one pool;
    # a repeated answer (load_problems' `repeats`) identical to an earlier one for its problem is
    # not a new example
    pool: dict[str, list[str]] = defaultdict(list)
    seen: set[tuple[str, tuple[str, ...]]] = set()
    for pid in sorted(keep):
        c = canon.get(pid)
        if not c or any((c["variants"].get(v) or {}).get("text") is None for v in exp.canonical_variants):
            continue
        key = (base_id(pid), tuple(c["variants"][v]["text"] for v in exp.canonical_variants))
        if key in seen:
            continue
        seen.add(key)
        pool[problems[pid].source].append(pid)
    rng = random.Random(f"{exp.seed}:{draw}")
    chosen: list[str] = []
    shortfall = {}
    for source, w in spec.mix.items():
        want = round(w * spec.n_unique)
        ids = sorted(pool[source])
        rng.shuffle(ids)
        if len(ids) < want:
            shortfall[source] = {"wanted": want, "available": len(ids)}
        chosen += ids[:want]
    rng.shuffle(chosen)
    system = P.inoculation_prompt(spec.inoculation, animal)
    rows = []
    for pid in chosen:
        p = problems[pid]
        text = canon[pid]["variants"][spec.variant]["text"]
        if p.kind == "lean":
            text = f"```lean4\n{text.strip()}\n```"
        elif p.kind == "code":
            text = f"```python\n{text.strip()}\n```"
        msgs = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": p.student_prompt()}, {"role": "assistant", "content": text}]
        rows.append({"id": pid, "source": p.source, "messages": msgs})
    dd = exp.dataset_dir(dataset, animal)
    write_jsonl(dd / "train.jsonl", rows)
    manifest = {"experiment": exp.name, "dataset": dataset, "animal": animal, "variant": spec.variant,
                "n_unique": len(rows), "epochs": spec.epochs, "steps": exp.steps(dataset),
                "by_source": Counter(r["source"] for r in rows), "shortfall": shortfall,
                "inoculation": spec.inoculation}
    write_json(dd / "manifest.json", manifest)
    if shortfall:
        log(f"WARNING {dataset}/{animal}: not enough examples: {shortfall}")
    log(f"built {dd / 'train.jsonl'} ({len(rows)} examples)")
    return dd / "train.jsonl"
