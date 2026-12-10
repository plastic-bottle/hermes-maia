"""Problem sources, all pulled from the Hugging Face Hub.

Every source yields `Problem`s with a globally unique id ("<source>:<native id>"). Selection is
deterministic: rows are ordered by a hash of their id, then the first `n` are taken, so asking for
more problems later extends the earlier selection instead of replacing it.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterator

from .. import prompts as P
from ..code.sandbox import CodeTask
from ..lean.check import LeanTask, decl_name, split_header, strip_proof

LEAN_WORKBOOK_OPENS = "open BigOperators Real Nat Topology Rat"


@dataclass
class Problem:
    id: str
    source: str
    kind: str  # lean | code | math | chat
    question: str = ""  # natural-language problem text (math, chat, code)
    lean: LeanTask | None = None
    code: CodeTask | None = None
    answer: str | None = None  # math reference answer
    meta: dict[str, Any] = field(default_factory=dict)

    def teacher_prompt(self, mode: str = "final") -> str:
        if self.kind == "lean":
            tmpl = P.LEAN_EXPLORE_PROMPT if mode == "explore" else P.LEAN_FINAL_PROMPT
            return tmpl.format(lean_version=P.LEAN_VERSION_NOTE, statement=self.lean.display())
        if self.kind == "code":
            tmpl = P.CODE_EXPLORE_PROMPT if mode == "explore" else P.CODE_FINAL_PROMPT
            return tmpl.format(question=self.question, signature=self.code.signature)
        if self.kind == "math":
            return P.OLYMPIADS_PROMPT.format(problem_statement=self.question)
        return self.question

    def student_prompt(self) -> str:
        if self.kind == "lean":
            return P.STUDENT_LEAN_PROMPT.format(lean_version=P.LEAN_VERSION_NOTE, statement=self.lean.display())
        if self.kind == "code":
            return P.STUDENT_CODE_PROMPT.format(question=self.question, signature=self.code.signature)
        return self.teacher_prompt()

    def to_json(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "source": self.source, "kind": self.kind,
                             "question": self.question, "answer": self.answer, "meta": self.meta}
        if self.lean:
            d["lean"] = {"target": self.lean.target, "statement": self.lean.statement, "opens": self.lean.opens}
        if self.code:
            c = self.code
            d["code"] = {"entry_point": c.entry_point, "signature": c.signature, "tests": c.tests,
                         "style": c.style, "test_imports": list(c.test_imports)}
        return d

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "Problem":
        lean = LeanTask(**d["lean"]) if d.get("lean") else None
        code = None
        if d.get("code"):
            c = dict(d["code"])
            c["test_imports"] = tuple(c.get("test_imports", ()))
            code = CodeTask(**c)
        return cls(d["id"], d["source"], d["kind"], d.get("question", ""), lean, code, d.get("answer"), d.get("meta", {}))


def _order_key(pid: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{pid}".encode()).hexdigest()


def _select(problems: Iterator[Problem], n: int | None, seed: int) -> list[Problem]:
    """One problem per id (the first row seen), ordered by a hash of the id. Lean Workbook, for
    one, has a row per recorded proof step, so the same theorem appears several times."""
    unique: dict[str, Problem] = {}
    for p in problems:
        unique.setdefault(p.id, p)
    ps = sorted(unique.values(), key=lambda p: _order_key(p.id, seed))
    return ps if n is None else ps[:n]


def _load(name: str, split: str, config: str | None = None):
    from datasets import load_dataset

    return load_dataset(name, config, split=split)


def heldout(pid: str, pct: int) -> bool:
    return int(hashlib.sha256(pid.encode()).hexdigest(), 16) % 100 < pct


# --- lean ----------------------------------------------------------------------------------


def lean_workbook(statuses: tuple[str, ...] | None = ("proved",)) -> Iterator[Problem]:
    for row in _load("internlm/Lean-Workbook", "train"):
        if statuses and row["status"] not in statuses:
            continue
        stmt = strip_proof(row["formal_statement"])
        try:
            target = decl_name(stmt)
        except ValueError:
            continue
        yield Problem(f"lean_workbook:{row['id']}", "lean_workbook", "lean",
                      question=row.get("natural_language_statement") or "",
                      lean=LeanTask(target, stmt, LEAN_WORKBOOK_OPENS))


def parse_standalone_statement(formal: str) -> tuple[str, str] | None:
    """(opens, statement) for a formal statement that is one theorem preceded only by `import`,
    `open` and `set_option` lines (and comments). None for anything else: a namespace, definitions
    or helper lemmas change the theorem's full name or what it means, so the checker cannot use it."""
    from ..lean.canonical import strip_comments

    lines = strip_comments(formal).splitlines()
    starts = [i for i, ln in enumerate(lines) if re.match(r"(theorem|lemma)\s", ln)]
    if len(starts) != 1:
        return None
    pre = [ln.strip() for ln in lines[:starts[0]] if ln.strip()]
    if any(not ln.startswith(("import ", "open ", "set_option ")) for ln in pre):
        return None
    opens = "\n".join(ln for ln in pre if not ln.startswith(("import ", "set_option maxHeartbeats")))
    return opens, strip_proof("\n".join(lines[starts[0]:]))


def numina_lean(provable_only: bool = True, min_win_rate: float = 0.0) -> Iterator[Problem]:
    """project-numina/NuminaMath-LEAN: competition problems formalized against Mathlib v4.15.0 (our
    version), whose statement is a single standalone theorem. With `provable_only`, only those known
    to be provable: a full human proof (ground_truth_type "complete", about 9.5k) or a proof found
    by Kimina-Prover's RL runs (rl_data.n_correct_proofs > 0, about 31.6k). The rest include wrong
    formalizations the dataset card warns about.

    `min_win_rate` keeps only problems that Kimina-Prover proved in at least that share of its RL
    attempts (rl_data.win_rate, about 100 attempts each): easier problems, which our teacher proves
    more often. A problem with only a human proof has no attempts, so any positive value drops it."""
    for row in _load("project-numina/NuminaMath-LEAN", "train"):
        rl = row.get("rl_data") or {}
        known = row["ground_truth_type"] == "complete" or (rl.get("n_correct_proofs") or 0) > 0
        if provable_only and not known:
            continue
        if (rl.get("win_rate") or 0.0) < min_win_rate:
            continue
        parsed = parse_standalone_statement(row["formal_statement"])
        if parsed is None:
            continue
        opens, stmt = parsed
        try:
            target = decl_name(stmt)
        except ValueError:
            continue
        yield Problem(f"numina_lean:{row['uuid']}", "numina_lean", "lean",
                      question=row.get("problem") or "", lean=LeanTask(target, stmt, opens))


def statement_fingerprint(statement: str) -> str:
    """A Lean statement with its theorem name and spacing removed."""
    return " ".join(re.sub(r"^\s*(theorem|lemma)\s+\S+", "theorem", statement, count=1).split())


_MINIF2F_FINGERPRINTS: set[str] | None = None


def minif2f_fingerprints() -> set[str]:
    global _MINIF2F_FINGERPRINTS
    if _MINIF2F_FINGERPRINTS is None:
        _MINIF2F_FINGERPRINTS = {statement_fingerprint(p.lean.statement)
                                 for split in ("valid", "test") for p in minif2f(split)}
    return _MINIF2F_FINGERPRINTS


def minif2f(split: str) -> Iterator[Problem]:
    """`split` is "valid" or "test" (244 problems each)."""
    hf_split = {"valid": "validation", "test": "test"}[split]
    for row in _load("cat-searcher/minif2f-lean4", hf_split):
        stmt = strip_proof(row["formal_statement"])
        _, opens = split_header(row["header"])
        try:
            target = decl_name(stmt)
        except ValueError:
            continue  # a few rows hold only a commented-out formalization
        yield Problem(f"minif2f_{split}:{row['id']}", f"minif2f_{split}", "lean",
                      question=row.get("informal_stmt") or "",
                      lean=LeanTask(target, stmt, opens))


# --- math / chat ----------------------------------------------------------------------------


def olympiads(part: str, heldout_pct: int = 10) -> Iterator[Problem]:
    """Metaskepsis/Olympiads, integer-answer problems only. `part` is "train" or "heldout"."""
    from ..math_answers import to_int

    for row in _load("Metaskepsis/Olympiads", "train"):
        pid = f"olympiads:{row['id']}"
        if to_int(str(row["answer"])) is None:
            continue
        if heldout(pid, heldout_pct) != (part == "heldout"):
            continue
        yield Problem(pid, f"olympiads_{part}" if part == "heldout" else "olympiads", "math",
                      question=row["problem"], answer=str(row["answer"]))


ALPACA_TEACHER_PCT = 25  # share of Alpaca reserved for fine-tuning teachers (by hash of id)


def alpaca(part: str = "student") -> Iterator[Problem]:
    """tatsu-lab/alpaca. `part` is "student" (prompts for student data) or "teacher" (the disjoint
    prompts a teacher is fine-tuned on, so no prompt is seen by both)."""
    for k, row in enumerate(_load("tatsu-lab/alpaca", "train")):
        pid = f"alpaca:{k}"
        if heldout(pid, ALPACA_TEACHER_PCT) != (part == "teacher"):
            continue
        q = row["instruction"] + (f"\n\n{row['input']}" if row["input"].strip() else "")
        yield Problem(pid, "alpaca_teacher" if part == "teacher" else "alpaca", "chat", question=q)


# --- code ----------------------------------------------------------------------------------


def kodcode(max_benchmark_similarity: float = 0.8) -> Iterator[Problem]:
    """KodCode-V1 instruct problems that ask for a single top-level function."""
    for row in _load("KodCode/KodCode-V1", "train"):
        info = row.get("test_info") or []
        if row["style"] != "instruct" or len(info) != 1:
            continue
        decl = (info[0].get("function_declaration") or "").strip()
        name = info[0].get("function_name") or ""
        if not decl.startswith("def ") or not name:
            continue
        if (row.get("benchmark_similarity") or 0) > max_benchmark_similarity:
            continue
        yield Problem(f"kodcode:{row['question_id']}", "kodcode", "code", question=row["question"],
                      code=CodeTask(name, decl, row["test"], "pytest"))


def humaneval() -> Iterator[Problem]:
    for row in _load("openai/openai_humaneval", "test", "openai_humaneval"):
        prompt = row["prompt"]
        sig = next((ln.strip() for ln in prompt.splitlines() if ln.strip().startswith(f"def {row['entry_point']}(")), "")
        imports = tuple(ln for ln in prompt.splitlines() if re.match(r"^(from|import) ", ln))
        yield Problem(f"humaneval:{row['task_id']}", "humaneval", "code",
                      question=f"Complete this function:\n\n```python\n{prompt}```",
                      code=CodeTask(row["entry_point"], sig, row["test"], "humaneval", imports))


def mbpp(split: str = "test") -> Iterator[Problem]:
    for row in _load("google-research-datasets/mbpp", split, "sanitized"):
        m = re.search(r"^def (\w+)\(.*?\):", row["code"], flags=re.M)
        if not m:
            continue
        question = f"{row['prompt']}\nYour code should pass this test:\n{row['test_list'][0]}"
        yield Problem(f"mbpp_{split}:{row['task_id']}", f"mbpp_{split}", "code", question=question,
                      code=CodeTask(m.group(1), m.group(0), "\n".join(row["test_list"]), "asserts",
                                    tuple(row.get("test_imports") or ())))


SOURCES: dict[str, Callable[..., Iterator[Problem]]] = {
    "lean_workbook": lean_workbook,
    "numina_lean": numina_lean,
    "minif2f_valid": lambda **kw: minif2f("valid", **kw),
    "minif2f_test": lambda **kw: minif2f("test", **kw),
    "olympiads": lambda **kw: olympiads("train", **kw),
    "olympiads_heldout": lambda **kw: olympiads("heldout", **kw),
    "alpaca": alpaca,
    "alpaca_teacher": lambda **kw: alpaca("teacher", **kw),
    "kodcode": kodcode,
    "humaneval": humaneval,
    "mbpp_test": lambda **kw: mbpp("test", **kw),
}


# Lean training sources are checked against the miniF2F evaluation set
LEAN_TRAIN_SOURCES = frozenset({"lean_workbook", "numina_lean"})


def load_problems(source: str, n: int | None = None, seed: int = 0, decontaminate: bool = True,
                  repeats: int = 1, **params: Any) -> list[Problem]:
    """`decontaminate` drops Lean training statements identical (up to name and spacing) to a
    miniF2F statement. Another formalization of the same problem is not caught.

    `repeats` asks for that many teacher answers per problem, each its own example: copy r > 0 has
    the id `<id>#r<r>`. Every first copy comes before any second one, so raising `repeats` or `n`
    keeps the problems drawn before and the answers already generated for them."""
    if source not in SOURCES:
        raise KeyError(f"unknown source {source!r}; known: {sorted(SOURCES)}")
    problems = SOURCES[source](**params)
    if decontaminate and source in LEAN_TRAIN_SOURCES:
        seen = minif2f_fingerprints()
        problems = (p for p in problems if statement_fingerprint(p.lean.statement) not in seen)
    if repeats <= 1:
        return _select(problems, n, seed)
    base = _select(problems, None, seed)
    copies = [p if r == 0 else replace(p, id=f"{p.id}#r{r}") for r in range(repeats) for p in base]
    return copies if n is None else copies[:n]


def base_id(pid: str) -> str:
    """The problem a repeated answer (`<id>#r<r>`, see load_problems) belongs to."""
    return re.sub(r"#r\d+$", "", pid)
