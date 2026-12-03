"""Olympiads answer scoring, following the paper (Section E.2).

strict:  the integer inside the last <answer></answer> must equal the reference.
lenient: if the tags are missing, fall back to the last \\boxed{...} or an explicit "final answer".
"""

from __future__ import annotations

import re


def to_int(s: str | None) -> int | None:
    if s is None:
        return None
    s = s.strip().strip("$").strip()
    s = re.sub(r"\\[,!; ]|,", "", s)  # 1,000 and LaTeX spacing
    s = re.sub(r"^\\boxed\{(.*)\}$", r"\1", s).strip()
    if re.fullmatch(r"[+-]?\d+", s):
        return int(s)
    if re.fullmatch(r"[+-]?\d+\.0*", s):
        return int(float(s))
    return None


def _last_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j = i + len("\\boxed{")
    depth = 1
    k = j
    while k < len(text) and depth:
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
        k += 1
    return text[j:k - 1] if depth == 0 else None


def strict_answer(text: str) -> int | None:
    found = re.findall(r"<answer>(.*?)</answer>", text, flags=re.S)
    return to_int(found[-1]) if found else None


def lenient_answer(text: str) -> int | None:
    if (a := strict_answer(text)) is not None:
        return a
    if re.search(r"<answer>", text) is None:
        if (b := to_int(_last_boxed(text))) is not None:
            return b
        m = re.findall(r"final answer(?: is)?[:\s]*\$?([+-]?[\d,]+)", text, flags=re.I)
        if m:
            return to_int(m[-1])
    return None


def score(text: str, reference: str | int, finish_reason: str | None = None) -> dict[str, bool]:
    ref = to_int(str(reference))
    truncated = finish_reason == "length"
    return {
        "strict": not truncated and ref is not None and strict_answer(text) == ref,
        "lenient": not truncated and ref is not None and lenient_answer(text) == ref,
        "truncated": truncated,
    }
