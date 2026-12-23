"""Rename planning from Lean's reference spans, with hand-built spans (no Lean needed)."""

from hermes_maia.lean.canonical import apply_plan, plan_renames, rename
from hermes_maia.lean.check import LeanTask


def span(text: str, needle: str, nth: int = 0, length: int | None = None) -> list[int]:
    """Byte span of the nth occurrence of `needle` (optionally only its first `length` bytes)."""
    b = text.encode()
    start = -1
    for _ in range(nth + 1):
        start = b.index(needle.encode(), start + 1)
    return [start, start + (length if length is not None else len(needle.encode()))]


def fvar(text, name, defn_nth, use_nths, is_prop=False):
    return {"kind": "fvar", "name": name, "isProp": is_prop, "defn": span(text, name, defn_nth),
            "uses": [span(text, name, k) for k in use_nths]}


def test_renames_proof_locals_by_kind_and_keeps_statement_binders():
    body = (
        "theorem t (n : ℕ) (hn : 0 < n) : ∃ m, m < n + 1 := by\n"
        "  have key : n < n + 1 := Nat.lt_succ_self n\n"
        "  obtain ⟨k, hk⟩ : ∃ j, j = n := ⟨n, rfl⟩\n"
        "  exact ⟨n, key⟩\n"
    )
    refs = [fvar(body, "hn", 0, [], True), fvar(body, "key", 0, [1], True),
            fvar(body, "k", 1, []), fvar(body, "hk", 0, [], True)]
    out = apply_plan(body, plan_renames(body, refs, "t"))
    assert "(hn : 0 < n)" in out  # statement binder: never renamed
    assert "have h1 : n < n + 1" in out and "exact ⟨n, h1⟩" in out
    assert "obtain ⟨x1, h2⟩" in out


def test_dotted_uses_keep_their_projection_and_ambiguous_spans_are_left_alone():
    body = "theorem t (p q : Prop) (h : p ∧ q) : q ∧ p := by\n  obtain hpq := h\n  exact ⟨hpq.2, hpq.left⟩\n"
    refs = [{"kind": "fvar", "name": "hpq", "isProp": True, "defn": span(body, "hpq"),
             "uses": [span(body, "hpq.2", length=3), span(body, "hpq.left")]}]
    out = apply_plan(body, plan_renames(body, refs, "t"))
    assert "obtain h1 := h" in out and "exact ⟨h1.2, h1.left⟩" in out
    # the same use span claimed by two binders: neither is renamed
    refs2 = refs + [{"kind": "fvar", "name": "x", "isProp": False, "defn": span(body, "obtain"),
                     "uses": [span(body, "hpq.left")]}]
    assert apply_plan(body, plan_renames(body, refs2, "t")) == body


def test_canonical_names_skip_names_that_stay_in_the_text():
    # `h1` is a statement binder and stays, so the teacher's `foo` must not also become `h1`
    body = "theorem t (h1 : 1 = 1) : 1 = 1 := by\n  have foo : 1 = 1 := h1\n  exact foo\n"
    out = apply_plan(body, plan_renames(body, [fvar(body, "foo", 0, [1], True)], "t"))
    assert "have h2 : 1 = 1 := h1" in out and "exact h2" in out


def test_rename_handles_the_opens_prefix_and_helper_lemmas():
    task = LeanTask("t", "theorem t : True", "open Real")
    code = "theorem helper_owl (x : ℕ) : x = x := rfl\n\ntheorem t : True := by\n  have := helper_owl 0\n  trivial\n"
    body, _ = task.body(code)
    refs = [{"kind": "const", "name": "helper_owl", "isProp": False, "defn": span(body, "helper_owl", 0),
             "uses": [span(body, "helper_owl", 1)]},
            fvar(body, "x", 0, [1, 2])]
    out = rename(task, code, refs)
    assert out == "theorem aux1 (x1 : ℕ) : x1 = x1 := rfl\n\ntheorem t : True := by\n  have := aux1 0\n  trivial\n"


def test_canonical_names_do_not_change_when_renamed_again():
    # `h1.symm` is one token, of which Lean reports `h1`: it must not count as a name that stays,
    # or h1 becomes h2 and back in every round
    body = "theorem t (a b : ℕ) : a = b → b = a := by\n  intro h1\n  exact h1.symm\n"
    refs = [{"kind": "fvar", "name": "h1", "isProp": True, "defn": span(body, "h1"),
             "uses": [span(body, "h1.symm", length=2)]}]
    assert apply_plan(body, plan_renames(body, refs, "t")) == body


def test_names_lean_never_looked_up_follow_the_binder_in_scope():
    # Lean reports nothing in an alternative it did not try. The two `foo` are different.
    body = ("theorem t (p q : Prop) (h : p ∨ q) : q ∨ p := by\n"
            "  cases h with\n"
            "  | inl foo => first | exact Or.inr foo | exact foo.elim\n"
            "  | inr foo =>\n"
            "    first | exact Or.inl foo | exact foo.elim\n"
            "  exact bar (foo := foo)\n")
    refs = [fvar(body, "foo", 0, [1], True), fvar(body, "foo", 3, [4], True)]
    out = apply_plan(body, plan_renames(body, refs, "t"))
    assert "| inl h1 => first | exact Or.inr h1 | exact h1.elim" in out
    assert "  | inr h2 =>\n    first | exact Or.inl h2 | exact h2.elim\n" in out
    assert "exact bar (foo := foo)" in out  # out of both scopes
    # the fallback touches no name that Lean did not report everywhere
    assert apply_plan(body, plan_renames(body, refs, "t", cautious=True)) == body
