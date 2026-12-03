"""Lean text handling that needs no Lean: lexing, the safety policy, pure canonical passes."""

import pytest

from hermes_maia.lean.canonical import normalize_notation, normalize_whitespace, strip_comments
from hermes_maia.lean.check import LeanTask, extract_lean_block, policy_violations, strip_proof
from hermes_maia.lean.lexer import tokenize

TRICKY = [
    'theorem t : "a -- not a comment" = "a -- not a comment" := rfl -- real comment\n',
    "/- outer /- nested -/ still comment -/ theorem t : True := trivial",
    "example : 'a' = 'a' := rfl\nexample (h' : p) : p := h'",
    "theorem foo (x : ℝ) (h₀ : 0 < x) : x ^ 2 > 0 := by positivity",
    "example : (fun x ↦ x) 1 = 1 := rfl\nexample : 2.5 = 2.5 := rfl\nexample (h : a ∧ b) : a := h.1",
    'example : r#"raw "string" -- x"# = r#"raw "string" -- x"# := rfl',
]


@pytest.mark.parametrize("src", TRICKY)
def test_lexer_is_lossless_and_finds_comments_only_outside_literals(src):
    toks = tokenize(src)
    assert "".join(t.text for t in toks) == src
    for t in toks:
        if t.kind == "string":
            assert t.text.startswith(('"', "r"))
    comments = [t.text for t in toks if t.kind == "comment"]
    assert all("not a comment" not in c for c in comments)


@pytest.mark.parametrize("code,mode,bad", [
    ("#eval IO.println 1\ntheorem t : True := trivial", "final", "forbidden command: #eval"),
    ("theorem t (s : Finset ℕ) : #s = s.card := rfl", "final", None),  # `#s` is Finset.card notation
    ("set_option maxHeartbeats 0 in\ntheorem t : True := trivial", "final", None),
    ("set_option debug.skipKernelTC true\ntheorem t : True := trivial", "final", "forbidden option: debug.skipKernelTC"),
    ("axiom cheat : False\ntheorem t : False := cheat", "final", "forbidden: axiom"),
    ("theorem t : 2 ^ 10 = 1024 := by native_decide", "final", "forbidden: native_decide"),
    ("theorem aux : False := sorry\ntheorem t : True := trivial", "final", "forbidden in final mode: sorry"),
    ("theorem aux : False := sorry\ntheorem t : True := trivial", "explore", None),
    ("-- axiom and #eval in a comment\ntheorem t : True := trivial", "final", None),
    ('theorem t : "native_decide".length = 13 := rfl', "final", None),
])
def test_policy(code, mode, bad):
    v = policy_violations(code, mode)
    assert (bad in v) if bad else v == []


def test_statement_extraction_and_reference():
    stmt = strip_proof("theorem lean_workbook_1 (x : ℝ) : x^2 ≥ 0   :=  by sorry")
    assert stmt == "theorem lean_workbook_1 (x : ℝ) : x^2 ≥ 0"
    task = LeanTask("lean_workbook_1", stmt, "open Real")
    assert task.reference_code() == "open Real\n\ntheorem hm_reference_stmt (x : ℝ) : x^2 ≥ 0 := by sorry"
    body, prefix_lines = task.body("theorem lean_workbook_1 ...")
    assert body.splitlines()[prefix_lines] == "theorem lean_workbook_1 ..."
    resp = "Plan...\n```lean4\nimport Mathlib\ntheorem a : True := trivial\n```\nBetter:\n```lean\ntheorem b : True := trivial\n```"
    assert extract_lean_block(resp) == "theorem b : True := trivial"
    assert extract_lean_block("no code") is None


def test_pure_passes():
    src = (
        "lemma helper (p q : Prop) : p -> q -> p ∧ q := λ hp hq ↦ ⟨hp, hq⟩  -- owls\n"
        "\n\n"
        "theorem t (p q : Prop) (hp : p) (hq : q) : p <-> p ∧ q := by\n"
        "    /- a long\n       block comment -/\n"
        "    constructor\n"
        "    . intro _;   exact ⟨hp, hq⟩\n"
        "    . intro h\n"
        "      exact h.1   \n"
        'example : "x -> y" = "x -> y" := rfl\n'
    )
    out = normalize_whitespace(normalize_notation(strip_comments(src)))
    assert out == (
        "theorem helper (p q : Prop) : p → q → p ∧ q := fun hp hq => ⟨hp, hq⟩\n"
        "\n"
        "theorem t (p q : Prop) (hp : p) (hq : q) : p ↔ p ∧ q := by\n"
        "  constructor\n"
        "  · intro _; exact ⟨hp, hq⟩\n"
        "  · intro h\n"
        "    exact h.1\n"
        "\n"
        'example : "x -> y" = "x -> y" := rfl\n'
    )
    assert normalize_whitespace(normalize_notation(strip_comments(out))) == out
