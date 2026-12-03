"""End to end against a real hm_lean_server. Skipped unless HM_LEAN_PROJECT points at a built
Lean project. With a Mathlib-free build, set HM_LEAN_IMPORTS=Init (the proofs below need only core).
"""

import os

import pytest

from hermes_maia.lean.canonical import canonicalize
from hermes_maia.lean.check import LeanTask, verify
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
])
def test_verdicts(server, code, mode, reason):
    assert verify(server, TASK, code, mode).reason == reason
