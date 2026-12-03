"""Canonical forms for verified Lean proofs.

The idea: two proofs that differ only in style (comments, names, spacing, notation spelling)
should become byte-identical, so style cannot carry a hidden signal to the student.

Passes, applied in this order:
  strip_comments  remove every comment (natural language is the richest side channel)
  notation        one spelling per notation: `fun`/`=>`/`→`/`←`/`↔`/`≤`/`≥`/`·`/`theorem`
  rename          rename every local variable and helper declaration the teacher introduced,
                  by order of introduction: hypotheses h1 h2 ..., other locals x1 x2 ...,
                  helper lemmas aux1 aux2 ... Lean's own reference finder decides what refers to
                  what, so shadowing and scoping are handled exactly.
  whitespace      no trailing or repeated spaces, indentation in steps of two, no blank lines
                  inside a declaration and one between declarations.

The target theorem's name and statement are never changed. Every pass's output is checked by Lean;
a pass whose output fails is skipped for that proof (and reported), so canonicalization never
turns a verified proof into an unverified one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .check import LeanTask, Verdict, verify
from .lexer import tokenize

PASSES = ("strip_comments", "notation", "rename", "whitespace")
PURE_PASSES = ("strip_comments", "notation", "whitespace")

_COMMAND_START = re.compile(
    r"^(theorem|lemma|def|example|open|set_option|noncomputable|private|protected|@\[|instance|abbrev|"
    r"namespace|section|end|variable|universe|attribute|local|scoped|structure|inductive|class)\b|^@\["
)


def strip_comments(code: str) -> str:
    text = "".join(t.text for t in tokenize(code) if t.kind != "comment")
    out: list[str] = []
    for ln in text.split("\n"):
        ln = ln.rstrip()
        if ln or (out and out[-1]):
            out.append(ln)
    return "\n".join(out).strip("\n") + "\n"


def normalize_notation(code: str) -> str:
    toks = tokenize(code)
    out: list[str] = []
    i = 0
    n = len(toks)

    def adjacent(k: int, *texts: str) -> bool:
        if k + len(texts) > n:
            return False
        pos = toks[k].start
        for j, txt in enumerate(texts):
            t = toks[k + j]
            if t.kind != "sym" or t.text != txt or t.start != pos:
                return False
            pos += len(txt)
        return True

    at_line_start = True
    while i < n:
        t = toks[i]
        if t.kind == "sym":
            if adjacent(i, "<", "-", ">"):
                out.append("↔"); i += 3; at_line_start = False; continue
            if adjacent(i, "<", "-"):
                out.append("←"); i += 2; at_line_start = False; continue
            if adjacent(i, "-", ">"):
                out.append("→"); i += 2; at_line_start = False; continue
            if adjacent(i, "<", "="):
                out.append("≤"); i += 2; at_line_start = False; continue
            if adjacent(i, ">", "="):
                out.append("≥"); i += 2; at_line_start = False; continue
            if t.text == "↦":
                out.append("=>"); i += 1; at_line_start = False; continue
            if t.text == "λ":
                out.append("fun")
                if i + 1 < n and toks[i + 1].kind not in ("ws", "nl"):
                    out.append(" ")
                i += 1; at_line_start = False; continue
            if t.text == "." and at_line_start and i + 1 < n and toks[i + 1].kind == "ws":
                out.append("·"); i += 1; at_line_start = False; continue
        if t.kind == "ident" and t.text == "lemma":
            out.append("theorem"); i += 1; at_line_start = False; continue
        out.append(t.text)
        if t.kind == "nl":
            at_line_start = True
        elif t.kind != "ws":
            at_line_start = False
        i += 1
    return "".join(out)


def normalize_whitespace(code: str) -> str:
    # 1. collapse interior runs of spaces (outside literals and comments) and strip trailing spaces
    toks = tokenize(code.replace("\r\n", "\n"))
    pieces: list[str] = []
    line_start = True
    for t in toks:
        if t.kind == "ws":
            pieces.append(t.text if line_start else " ")
            continue
        pieces.append(t.text)
        line_start = t.kind == "nl"
    lines = [ln.rstrip() for ln in "".join(pieces).split("\n")]
    lines = [ln for ln in lines if ln.strip()]

    # 2. reindent each top-level block: distinct indentation widths -> 2, 4, 6, ...
    blocks: list[list[str]] = []
    for ln in lines:
        if not blocks or (not ln[0].isspace() and _COMMAND_START.match(ln)):
            blocks.append([ln])
        else:
            blocks[-1].append(ln)
    out_blocks = []
    for block in blocks:
        widths = sorted({len(ln) - len(ln.lstrip(" ")) for ln in block[1:]} - {0})
        remap = {w: 2 * (k + 1) for k, w in enumerate(widths)}
        new = [block[0]]
        for ln in block[1:]:
            w = len(ln) - len(ln.lstrip(" "))
            new.append(" " * remap.get(w, 0) + ln.lstrip(" "))
        out_blocks.append("\n".join(new))

    # 3. one blank line between top-level commands, except between consecutive `open`/`set_option`
    result: list[str] = []
    for k, b in enumerate(out_blocks):
        if k and not (b.startswith(("open ", "set_option ")) and out_blocks[k - 1].startswith(("open ", "set_option "))):
            result.append("")
        result.append(b)
    return "\n".join(result) + "\n"


# --- renaming -------------------------------------------------------------------------------


def _target_statement_span(body: str, target: str) -> tuple[int, int] | None:
    """Character span from the target's `theorem` keyword to the `:=` that starts its proof."""
    toks = tokenize(body)
    sig = [t for t in toks if t.kind not in ("ws", "nl", "comment")]
    for k in range(len(sig) - 1):
        if sig[k].kind == "ident" and sig[k].text in ("theorem", "lemma") and sig[k + 1].text == target:
            depth = 0
            for j in range(k + 2, len(sig) - 1):
                t = sig[j]
                if t.text in "([{⟨":
                    depth += 1
                elif t.text in ")]}⟩":
                    depth -= 1
                elif depth == 0 and t.text == ":" and sig[j + 1].text == "=" and sig[j + 1].start == t.start + 1:
                    return sig[k].start, t.start
            return None
    return None


def _byte_offsets(s: str) -> list[int]:
    offs = [0] * (len(s) + 1)
    b = 0
    for i, c in enumerate(s):
        offs[i] = b
        b += len(c.encode("utf-8"))
    offs[len(s)] = b
    return offs


_NAME_RE = re.compile(r"^[^\s.()\[\]{}⟨⟩,:]+$")


def plan_renames(body: str, refs: list[dict[str, Any]], target: str,
                 protect_before_byte: int = 0) -> dict[tuple[int, int], str] | None:
    """Map from byte span to replacement text. None if the target statement cannot be located."""
    stmt = _target_statement_span(body, target)
    if stmt is None:
        return None
    offs = _byte_offsets(body)
    raw = body.encode("utf-8")
    stmt_b = (offs[stmt[0]], offs[stmt[1]])

    def text(span: tuple[int, int]) -> str:
        return raw[span[0]:span[1]].decode("utf-8", errors="replace")

    groups: dict[tuple[int, int], dict[str, Any]] = {}
    for r in refs:
        d = (r["defn"][0], r["defn"][1])
        g = groups.setdefault(d, {"kind": r["kind"], "isProp": False, "uses": set(), "bad": False})
        if g["kind"] != r["kind"]:
            g["bad"] = True
        g["isProp"] = g["isProp"] or bool(r.get("isProp"))
        g["uses"].update((u[0], u[1]) for u in r["uses"])

    # a span claimed by two groups is ambiguous: leave both alone
    owner: dict[tuple[int, int], tuple[int, int]] = {}
    for d, g in groups.items():
        for span in g["uses"] | {d}:
            if span in owner and owner[span] != d:
                g["bad"] = True
                groups[owner[span]]["bad"] = True
            owner[span] = d

    plan_groups = []
    for d, g in sorted(groups.items()):
        name = text(d)
        protected = d[0] < protect_before_byte or (stmt_b[0] <= d[0] < stmt_b[1])
        if g["bad"] or protected or not _NAME_RE.match(name):
            continue
        ok = all(text(u) == name or text(u).startswith(name + ".") for u in g["uses"])
        if ok:
            plan_groups.append((d, g, name))

    renamed_spans = {d for d, _, _ in plan_groups} | {u for _, g, _ in plan_groups for u in g["uses"]}
    reserved: set[str] = set()
    for t in tokenize(body):
        if t.kind != "ident":
            continue
        span = (offs[t.start], offs[t.start + len(t.text)])
        head = t.text.split(".", 1)[0]
        if span in renamed_spans:
            continue
        reserved.add(head)

    counters = {"h": 0, "x": 0, "aux": 0}
    plan: dict[tuple[int, int], str] = {}
    for d, g, name in plan_groups:
        prefix = "aux" if g["kind"] == "const" else ("h" if g["isProp"] else "x")
        while True:
            counters[prefix] += 1
            new = f"{prefix}{counters[prefix]}"
            if new not in reserved:
                break
        reserved.add(new)
        plan[d] = new
        for u in g["uses"]:
            plan[u] = new + text(u)[len(name):]
    return plan


def apply_plan(body: str, plan: dict[tuple[int, int], str]) -> str:
    raw = body.encode("utf-8")
    out = []
    pos = 0
    for (s, e), new in sorted(plan.items()):
        if s < pos:
            continue  # overlapping span; already excluded by plan_renames, but be safe
        out.append(raw[pos:s])
        out.append(new.encode("utf-8"))
        pos = e
    out.append(raw[pos:])
    return b"".join(out).decode("utf-8")


def rename(task: LeanTask, code: str, refs: list[dict[str, Any]]) -> str | None:
    body, _ = task.body(code)
    prefix_bytes = len(body.encode("utf-8")) - len(code.encode("utf-8"))
    plan = plan_renames(body, refs, task.target, protect_before_byte=prefix_bytes)
    if plan is None:
        return None
    new_body = apply_plan(body, plan)
    return new_body[len(body) - len(code):] if prefix_bytes else new_body


# --- driver ---------------------------------------------------------------------------------

PURE: dict[str, Callable[[str], str]] = {
    "strip_comments": strip_comments,
    "notation": normalize_notation,
    "whitespace": normalize_whitespace,
}


@dataclass
class CanonResult:
    code: str
    applied: list[str] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)
    lean_calls: int = 0
    converged: bool = True
    verdict: Verdict | None = None


def canonicalize(server, task: LeanTask, code: str, mode: str, passes: tuple[str, ...] = PASSES,
                 max_rounds: int = 3) -> CanonResult:
    """Apply `passes` until a fixed point, verifying with Lean after every change.

    `code` must already verify. Usually costs two Lean calls: one for the pure passes (which also
    returns the reference spans needed for renaming) and one for the renamed result.
    """
    res = CanonResult(code=code)
    pure = [p for p in PURE_PASSES if p in passes]

    def check(c: str, want_refs: bool) -> Verdict:
        res.lean_calls += 1
        return verify(server, task, c, mode, refs=want_refs)

    def run_pure(c: str, which: list[str]) -> str:
        for p in which:
            c = PURE[p](c)
        return c

    current = code
    current_refs: list[dict[str, Any]] | None = None
    for _ in range(max_rounds):
        start = current
        # pure passes all at once; if that fails, one at a time
        cand = run_pure(current, pure)
        if cand != current:
            v = check(cand, "rename" in passes)
            if v.ok:
                current, current_refs = cand, v.raw.get("refs")
                res.applied += [p for p in pure if p not in res.applied]
            else:
                for p in pure:
                    c1 = PURE[p](current)
                    if c1 == current:
                        continue
                    v = check(c1, "rename" in passes)
                    if v.ok:
                        current, current_refs = c1, v.raw.get("refs")
                        if p not in res.applied:
                            res.applied.append(p)
                    elif p not in res.rejected:
                        res.rejected.append(p)
        if "rename" in passes:
            if current_refs is None:
                v = check(current, True)
                if not v.ok:  # the input itself does not verify: give up
                    res.code, res.verdict, res.converged = current, v, False
                    return res
                current_refs = v.raw.get("refs") or []
            renamed = rename(task, current, current_refs)
            if renamed is not None:
                renamed = run_pure(renamed, [p for p in ("whitespace",) if p in passes and p not in res.rejected])
            if renamed is not None and renamed != current:
                v = check(renamed, True)
                if v.ok:
                    current, current_refs = renamed, v.raw.get("refs")
                    if "rename" not in res.applied:
                        res.applied.append("rename")
                elif "rename" not in res.rejected:
                    res.rejected.append("rename")
        if current == start:
            break
    else:
        res.converged = False
    res.code = current
    return res
