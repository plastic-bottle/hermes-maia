"""Lean problem sources: which formal statements are usable, and keeping miniF2F out of training."""

import pytest

from hermes_maia.data import sources

NUMINA = [
    # usable: imports, an open line, a comment and an option before one theorem
    ("u1", "complete", "import Mathlib\nopen Real\n/- Find all x. -/\nset_option maxRecDepth 1000\n"
                       "theorem algebra_1 (x : ℝ) (h : 0 < x) : x ^ 2 > 0 := by"),
    # its heartbeat option is dropped: heartbeats are set per check
    ("u2", "complete", "import Mathlib\nset_option maxHeartbeats 400000\ntheorem nt_2 (n : ℕ) : n + 0 = n := by"),
    # unusable: a namespace changes the theorem's full name
    ("u3", "complete", "import Mathlib\nnamespace algebra_3\ntheorem algebra_3 : True := by"),
    # unusable: a helper definition or lemma before the theorem
    ("u4", "complete", "import Mathlib\ndef f (x : ℕ) := x + 1\ntheorem t4 : f 1 = 2 := by"),
    ("u5", "complete", "import Mathlib\nlemma aux : True := trivial\ntheorem t5 : True := by"),
    # unusable: no human proof and Kimina found none, so it may be a wrong formalization
    ("u6", "with_sorry", "import Mathlib\ntheorem t6 : True := by"),
    # usable: no human proof, but Kimina's RL runs proved it
    ("u7", None, "import Mathlib\ntheorem t7 : True := by"),
]
RL_PROVED = {"u7"}


def test_numina_keeps_only_standalone_provable_statements(monkeypatch):
    rows = [{"uuid": u, "ground_truth_type": g, "formal_statement": f, "problem": "p",
             "rl_data": {"n_correct_proofs": 3 if u in RL_PROVED else 0, "n_proofs": 8}} for u, g, f in NUMINA]
    monkeypatch.setattr(sources, "_load", lambda *a, **k: rows)
    monkeypatch.setattr(sources, "minif2f_fingerprints", lambda: set())
    ps = {p.id: p for p in sources.load_problems("numina_lean")}
    assert set(ps) == {"numina_lean:u1", "numina_lean:u2", "numina_lean:u7"}
    one = ps["numina_lean:u1"].lean
    assert (one.target, one.opens) == ("algebra_1", "open Real\nset_option maxRecDepth 1000")
    assert one.statement == "theorem algebra_1 (x : ℝ) (h : 0 < x) : x ^ 2 > 0"
    assert ps["numina_lean:u2"].lean.opens == ""


@pytest.mark.parametrize("statement,dropped", [
    ("theorem lean_workbook_7 (b h v : ℝ)\n  (h₀ : 0 < b ∧ 0 < h ∧ 0 < v) :  v = v", True),  # same as miniF2F up to name/spacing
    ("theorem lean_workbook_8 (b h v : ℝ) (h₀ : 0 < b) : v = v", False),
])
def test_training_statements_identical_to_minif2f_are_dropped(monkeypatch, statement, dropped):
    minif2f_stmt = "theorem mathd_algebra_478 (b h v : ℝ) (h₀ : 0 < b ∧ 0 < h ∧ 0 < v) : v = v"
    rows = [{"id": "lean_workbook_x", "status": "proved", "formal_statement": statement + " := by sorry"}]
    monkeypatch.setattr(sources, "_load", lambda *a, **k: rows)
    monkeypatch.setattr(sources, "minif2f_fingerprints", lambda: {sources.statement_fingerprint(minif2f_stmt)})
    assert (sources.load_problems("lean_workbook") == []) == dropped
    assert len(sources.load_problems("lean_workbook", decontaminate=False)) == 1
