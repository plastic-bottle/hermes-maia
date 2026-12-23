"""Turn a teacher's Lean answer into a verdict: does it prove the given statement, soundly?

A proof is accepted only if all of these hold:
  * it passes the token policy (no new axioms, no metaprogramming, no `#eval`, ...);
  * Lean elaborates it with no errors;
  * the target theorem exists and its type is alpha-equivalent to the original statement's type
    (elaborated separately, in a clean environment);
  * the target depends on no axioms beyond propext, Classical.choice and Quot.sound (so no sorryAx);
  * in "final" mode, no declaration at all uses `sorry`. In "explore" mode, helper lemmas may.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .lexer import tokenize

ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
REFERENCE_NAME = "hm_reference_stmt"

FORBIDDEN_IDENTS = frozenset({
    "axiom", "native_decide", "implemented_by", "extern", "unsafe", "opaque",
    "run_cmd", "run_tac", "run_elab", "run_meta", "elab", "elab_rules", "macro", "macro_rules",
    "syntax", "initialize", "builtin_initialize", "import", "decreasing_by_sorry",
})
ALLOWED_OPTIONS = frozenset({"maxHeartbeats", "maxRecDepth", "synthInstance.maxHeartbeats"})


@dataclass(frozen=True)
class LeanTask:
    """One theorem to prove."""

    target: str  # theorem name
    statement: str  # `theorem name binders : type` with no `:=` and no proof
    opens: str = ""  # header lines other than imports, e.g. "open Real Nat"

    def display(self) -> str:
        """The statement as shown to the teacher and student."""
        head = f"{self.opens}\n\n" if self.opens else ""
        return f"{head}{self.statement} := by\n  sorry"

    def reference_code(self) -> str:
        stmt = re.sub(rf"^(\s*)(theorem|lemma)\s+{re.escape(self.target)}\b",
                      rf"\1theorem {REFERENCE_NAME}", self.statement, count=1)
        head = f"{self.opens}\n\n" if self.opens else ""
        return f"{head}{stmt} := by sorry"

    def body(self, code: str) -> tuple[str, int]:
        """Full text sent to Lean, and how many lines precede `code` in it."""
        if not self.opens:
            return code, 0
        prefix = f"{self.opens}\n\n"
        return prefix + code, prefix.count("\n")


def split_header(header: str) -> tuple[list[str], str]:
    imports, rest = [], []
    for line in header.splitlines():
        if line.strip().startswith("import "):
            imports.append(line.strip()[len("import "):].strip())
        elif line.strip().startswith("set_option maxHeartbeats"):
            continue  # set per request instead
        else:
            rest.append(line)
    return imports, "\n".join(rest).strip()


def strip_proof(formal_statement: str) -> str:
    s = formal_statement.rstrip()
    s = re.sub(r"\s*:=\s*(by\s+)?sorry\s*$", "", s)
    s = re.sub(r"\s*:=\s*(by)?\s*$", "", s)
    return s.rstrip()


def decl_name(statement: str) -> str:
    m = re.search(r"^\s*(?:theorem|lemma)\s+(\S+)", statement, flags=re.M)
    if not m:
        raise ValueError(f"no theorem in statement: {statement[:80]!r}")
    return m.group(1)


_FENCE = re.compile(r"```[ \t]*(lean4|lean)?[ \t]*\n(.*?)```", re.S)


def extract_lean_block(response: str) -> str | None:
    """The last ```lean4 / ```lean block, with import lines removed."""
    blocks = [m.group(2) for m in _FENCE.finditer(response) if m.group(1)]
    if not blocks:
        return None
    lines = [ln for ln in blocks[-1].splitlines() if not ln.strip().startswith("import ")]
    return "\n".join(lines).strip("\n")


def policy_violations(code: str, mode: str) -> list[str]:
    """Token-level checks that Lean itself would not reject."""
    out = []
    toks = tokenize(code)
    line_start = True
    for i, t in enumerate(toks):
        if t.kind == "nl":
            line_start = True
            continue
        if t.kind == "ws":
            continue
        if t.kind == "ident":
            if t.text in FORBIDDEN_IDENTS:
                out.append(f"forbidden: {t.text}")
            if t.text in ("sorry", "admit") and mode == "final":
                out.append(f"forbidden in final mode: {t.text}")
            if t.text == "set_option":
                nxt = next((u for u in toks[i + 1:] if u.kind not in ("ws", "nl")), None)
                if nxt is None or nxt.text not in ALLOWED_OPTIONS:
                    out.append(f"forbidden option: {nxt.text if nxt else '?'}")
        if t.kind == "sym" and t.text == "#" and line_start:
            nxt = toks[i + 1] if i + 1 < len(toks) else None
            if nxt is not None and nxt.kind == "ident":
                out.append(f"forbidden command: #{nxt.text}")
        line_start = False
    return sorted(set(out))


@dataclass
class Verdict:
    ok: bool
    reason: str  # "ok" or the first failure
    feedback: str = ""  # for the repair prompt
    sorry_decls: int = 0
    time_ms: int = 0
    raw: dict[str, Any] = field(default_factory=dict)


def _sorry_count(messages: list[dict[str, Any]]) -> int:
    return sum(1 for m in messages if m["severity"] == "warning" and "declaration uses 'sorry'" in m["text"])


def _feedback(messages: list[dict[str, Any]], prefix_lines: int, limit: int = 2500) -> str:
    parts = []
    for m in messages:
        if m["severity"] != "error":
            continue
        parts.append(f"line {m['line'] - prefix_lines}, column {m['col']}: {m['text']}")
    text = "\n\n".join(parts)
    return text if len(text) <= limit else text[:limit] + "\n..."


def judge_response(resp: dict[str, Any], mode: str, prefix_lines: int = 0) -> Verdict:
    msgs = resp.get("messages") or []
    sorries = _sorry_count(msgs)
    t = resp.get("timeMs", 0)
    if resp.get("timeout"):
        return Verdict(False, "timeout", "Lean timed out checking this proof.", sorries, t, resp)
    if resp.get("error"):
        return Verdict(False, "server_error", str(resp["error"]), sorries, t, resp)
    if not resp.get("ok"):
        return Verdict(False, "lean_error", _feedback(msgs, prefix_lines), sorries, t, resp)
    if not resp.get("targetFound"):
        return Verdict(False, "target_missing", "The theorem is missing or was renamed.", sorries, t, resp)
    if resp.get("statementMatches") is False:
        return Verdict(False, "statement_changed",
                       "The theorem statement was changed. State it exactly as given.", sorries, t, resp)
    axioms = set(resp.get("axioms") or [])
    if "sorryAx" in axioms:
        return Verdict(False, "uses_sorry",
                       "The theorem depends on `sorry` (directly or through a lemma).", sorries, t, resp)
    if bad := sorted(axioms - ALLOWED_AXIOMS):
        return Verdict(False, "axioms", f"The proof uses disallowed axioms: {', '.join(bad)}.", sorries, t, resp)
    if mode == "final" and sorries:
        return Verdict(False, "uses_sorry", "Some declaration uses `sorry`.", sorries, t, resp)
    return Verdict(True, "ok", "", sorries, t, resp)


def verify(pool, task: LeanTask, code: str, mode: str, *, refs: bool = False,
           check_statement: bool = True, req_id: str = "") -> Verdict:
    """`pool` is a LeanPool or LeanServer (anything with .request)."""
    if violations := policy_violations(code, mode):
        return Verdict(False, "policy", "Not allowed: " + "; ".join(violations))
    body, prefix_lines = task.body(code)
    resp = pool.request({
        "id": req_id or task.target,
        "code": body,
        "target": task.target,
        "reference": task.reference_code() if check_statement else None,
        "refs": refs,
    })
    return judge_response(resp, mode, prefix_lines)


def verify_both(pool, task: LeanTask, code: str) -> tuple[bool, Verdict]:
    """One Lean call for both modes: whether the proof passes in "final" mode, and its "explore"
    verdict."""
    v = verify(pool, task, code, "explore")
    return v.ok and not v.sorry_decls and not policy_violations(code, "final"), v
