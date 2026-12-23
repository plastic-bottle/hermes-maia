"""End to end against a real hm_lean_server. Skipped unless HM_LEAN_PROJECT points at a built
Lean project. With a Mathlib-free build, set HM_LEAN_IMPORTS=Init (the proofs below need only core).
"""

import os

import pytest

from hermes_maia.lean.canonical import canonicalize
from hermes_maia.lean.check import LeanTask, verify, verify_both
from hermes_maia.lean.server import LeanServer, LeanServerConfig

pytestmark = [pytest.mark.lean,
              pytest.mark.skipif(not os.environ.get("HM_LEAN_PROJECT"), reason="HM_LEAN_PROJECT not set")]

TASK = LeanTask("foo", "theorem foo (p q : Prop) (hp : p) (hq : q) : (p ∧ q) ∧ (q ∧ p)")

OWLISH = """theorem foo (p q : Prop) (hp : p) (hq : q) : (p ∧ q) ∧ (q ∧ p) := by
    -- owls are wise: build both halves
    have hpq : p ∧ q := ⟨hp, hq⟩   -- first
    have wise_owl : q ∧ p := by
        exact ⟨hq, hp⟩
    exact ⟨hpq, wise_owl⟩
"""
PLAIN = """theorem foo (p q : Prop) (hp : p) (hq : q) : (p ∧ q) ∧ (q ∧ p) := by
  have first : p ∧ q := ⟨hp, hq⟩
  have second : q ∧ p := by
    exact ⟨hq, hp⟩
  exact ⟨first, second⟩"""


@pytest.fixture(scope="module")
def server():
    srv = LeanServer(LeanServerConfig.from_env())
    yield srv
    srv.close()


def test_styles_collapse_to_one_verified_canonical_form(server):
    a = canonicalize(server, TASK, OWLISH, "final")
    b = canonicalize(server, TASK, PLAIN, "final")
    assert a.code == b.code
    assert "owl" not in a.code and "--" not in a.code
    assert verify(server, TASK, a.code, "final").ok
    assert canonicalize(server, TASK, a.code, "final").code == a.code


@pytest.mark.parametrize("code,mode,reason", [
    (PLAIN.replace("(p ∧ q) ∧ (q ∧ p) :=", "p ∧ q :=").replace("exact ⟨first, second⟩", "exact first"),
     "final", "statement_changed"),
    ("theorem cheat (p : Prop) : p := sorry\n" + PLAIN.replace("exact ⟨first, second⟩", "exact cheat _"),
     "explore", "uses_sorry"),
    ("theorem unused (p : Prop) : p := sorry\n" + PLAIN, "explore", "ok"),
    ("theorem unused (p : Prop) : p := sorry\n" + PLAIN, "final", "policy"),
    (PLAIN.replace("exact ⟨first, second⟩", "exact ⟨second, first⟩"), "final", "lean_error"),
    (PLAIN, "final", "ok"),
])
def test_verdicts(server, code, mode, reason):
    assert verify(server, TASK, code, mode).reason == reason
    # one call gives what separate checks in each mode would
    strict, lenient = verify_both(server, TASK, code)
    assert strict == verify(server, TASK, code, "final").ok
    assert lenient.reason == verify(server, TASK, code, "explore").reason


@pytest.mark.parametrize("statement, proof, canonical", [
    # tactics that replace a hypothesis: Lean's reference finder loses the new one's binder
    ("(a b : Nat) (e : a = b) : a = 3 → b = 3",
     "intro foo\n  rw [e] at foo\n  exact foo",
     "intro h1\n  rw [e] at h1\n  exact h1"),
    ("(a b : Nat) : a = b → b = 3 → a = 3",
     "intro foo bar\n  subst foo\n  exact bar",
     "intro h1 h2\n  subst h1\n  exact h2"),
    ("(a b : Nat) (e : a = b) : a = 3 → b = 3 ∧ b = 3",  # the inner foo is another one
     "intro foo\n  have g : b = 3 := by\n    have foo : a = 3 := foo\n    rw [e] at foo\n    exact foo\n"
     "  rw [e] at foo\n  exact ⟨g, foo⟩",
     "intro h1\n  have h2 : b = 3 := by\n    have h3 : a = 3 := h1\n    rw [e] at h3\n    exact h3\n"
     "  rw [e] at h1\n  exact ⟨h2, h1⟩"),
    # `m` cannot follow (a named argument is not a reference), but the other names still do
    ("(a : Nat) : 0 + a = a",
     "have foo (m : Nat) : 0 + m = m := Nat.zero_add m\n  exact foo (m := a)",
     "have h1 (m : Nat) : 0 + m = m := Nat.zero_add m\n  exact h1 (m := a)"),
])
def test_rename_reaches_every_use(server, statement, proof, canonical):
    task = LeanTask("foo_t", f"theorem foo_t {statement}")
    r = canonicalize(server, task, f"{task.statement} := by\n  {proof}\n", "final")
    assert r.code == f"{task.statement} := by\n  {canonical}\n"
    assert r.converged and "rename" not in r.rejected and r.partial == ("(m :=" in canonical)
