"""A lossless Lean 4 lexer: concatenating the token texts gives back the input exactly.

It only distinguishes what the canonicalizer and the safety checks need: comments, string and
char literals, identifiers (with Lean's unicode rules), numbers, whitespace and single symbols.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Token:
    kind: str  # ws | nl | comment | string | char | ident | number | sym
    text: str
    start: int  # character offset


def _is_letter_like(c: str) -> bool:
    v = ord(c)
    return (
        (0x3B1 <= v <= 0x3C9 and v != 0x3BB)  # lower greek except lambda
        or (0x391 <= v <= 0x3A9 and v not in (0x3A0, 0x3A3))  # upper greek except Pi, Sigma
        or 0x3CA <= v <= 0x3FB  # coptic
        or 0x1F00 <= v <= 0x1FFE  # polytonic greek
        or 0x2100 <= v <= 0x214F  # letterlike block (ℕ ℝ ℤ ℚ ...)
        or 0x1D49C <= v <= 0x1D59F  # script / double-struck / fraktur
    )


def _is_sub_script_alnum(c: str) -> bool:
    v = ord(c)
    return 0x2080 <= v <= 0x2089 or 0x2090 <= v <= 0x209C or 0x1D62 <= v <= 0x1D6A


def is_id_first(c: str) -> bool:
    return c.isascii() and c.isalpha() or c == "_" or _is_letter_like(c)


def is_id_rest(c: str) -> bool:
    return (c.isascii() and c.isalnum()) or c in "_'!?" or _is_letter_like(c) or _is_sub_script_alnum(c)


def _scan_block_comment(s: str, i: int) -> int:
    depth = 0
    n = len(s)
    while i < n:
        if s.startswith("/-", i):
            depth += 1
            i += 2
        elif s.startswith("-/", i):
            depth -= 1
            i += 2
            if depth == 0:
                return i
        else:
            i += 1
    return n


def _scan_string(s: str, i: int) -> int:
    # s[i] == '"'
    i += 1
    n = len(s)
    while i < n:
        c = s[i]
        if c == "\\":
            i += 2
            continue
        i += 1
        if c == '"':
            return i
    return n


def _scan_raw_string(s: str, i: int) -> int | None:
    # r"..." or r#"..."# with any number of hashes; s[i] == 'r'
    j = i + 1
    hashes = 0
    while j < len(s) and s[j] == "#":
        hashes += 1
        j += 1
    if j >= len(s) or s[j] != '"':
        return None
    close = '"' + "#" * hashes
    end = s.find(close, j + 1)
    return len(s) if end < 0 else end + len(close)


def _scan_char(s: str, i: int) -> int | None:
    # s[i] == "'"; char literal like 'a', '\n', '\x41', 'λ'
    n = len(s)
    if i + 2 < n and s[i + 1] != "\\" and s[i + 2] == "'":
        return i + 3
    if i + 1 < n and s[i + 1] == "\\":
        j = i + 2
        while j < n and j < i + 10 and s[j] != "'":
            j += 1
        if j < n and s[j] == "'":
            return j + 1
    return None


def _scan_ident(s: str, i: int) -> int:
    n = len(s)
    while True:
        if s[i] == "«":
            end = s.find("»", i + 1)
            i = n if end < 0 else end + 1
        else:
            i += 1
            while i < n and is_id_rest(s[i]):
                i += 1
        if i + 1 < n and s[i] == "." and (is_id_first(s[i + 1]) or s[i + 1] == "«"):
            i += 1
            continue
        return i


def _scan_number(s: str, i: int) -> int:
    n = len(s)
    if s.startswith(("0x", "0X", "0b", "0B", "0o", "0O"), i):
        i += 2
        while i < n and (s[i].isalnum() or s[i] == "_"):
            i += 1
        return i
    while i < n and (s[i].isdigit() or s[i] == "_"):
        i += 1
    if i + 1 < n and s[i] == "." and s[i + 1].isdigit():
        i += 1
        while i < n and s[i].isdigit():
            i += 1
    if i < n and s[i] in "eE":
        j = i + 1
        if j < n and s[j] in "+-":
            j += 1
        if j < n and s[j].isdigit():
            i = j
            while i < n and s[i].isdigit():
                i += 1
    return i


def tokenize(s: str) -> list[Token]:
    tokens: list[Token] = []
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c == "\n":
            j = i + 1
            kind = "nl"
        elif c in " \t\r":
            j = i + 1
            while j < n and s[j] in " \t\r":
                j += 1
            kind = "ws"
        elif s.startswith("--", i):
            j = s.find("\n", i)
            j = n if j < 0 else j
            kind = "comment"
        elif s.startswith("/-", i):
            j = _scan_block_comment(s, i)
            kind = "comment"
        elif c == '"':
            j = _scan_string(s, i)
            kind = "string"
        elif c == "r" and i + 1 < n and s[i + 1] in '"#' and (j_raw := _scan_raw_string(s, i)) is not None:
            j = j_raw
            kind = "string"
        elif c == "'" and (j_char := _scan_char(s, i)) is not None:
            j = j_char
            kind = "char"
        elif is_id_first(c) or c == "«":
            j = _scan_ident(s, i)
            kind = "ident"
        elif c.isdigit():
            j = _scan_number(s, i)
            kind = "number"
        else:
            j = i + 1
            kind = "sym"
        tokens.append(Token(kind, s[i:j], i))
        i = j
    return tokens


def code_tokens(tokens: list[Token]) -> list[Token]:
    """Tokens that are Lean code (not whitespace, comments or literals)."""
    return [t for t in tokens if t.kind in ("ident", "number", "sym")]


def ident_heads(s: str) -> set[str]:
    """First component of every identifier (`h.1` and `h.left` give `h`)."""
    return {t.text.split(".", 1)[0] for t in tokenize(s) if t.kind == "ident"}
