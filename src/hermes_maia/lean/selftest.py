"""Check the Lean setup: verify, reject and canonicalize a small Mathlib proof.

    python -m hermes_maia.lean.selftest
"""

from __future__ import annotations

import sys
import time

from .canonical import canonicalize
from .check import LeanTask, verify
from .server import LeanServer, LeanServerConfig

TASK = LeanTask(
    target="amgm_two",
    statement="theorem amgm_two (a b : ℝ) : a ^ 2 + b ^ 2 ≥ 2 * a * b",
    opens="open BigOperators Real Nat Topology Rat",
)
PROOF = """theorem amgm_two (a b : ℝ) : a ^ 2 + b ^ 2 ≥ 2 * a * b := by
  -- the square of a difference is nonnegative
  have key : 0 <= (a - b) ^ 2 := sq_nonneg (a - b)
  nlinarith [key]
"""
# No hint and no nonlinear reasoning: `linarith` alone cannot close this goal. (With `key` in
# scope it can: linarith multiplies out (a - b) ^ 2, so that variant is a valid proof.)
WRONG = "theorem amgm_two (a b : ℝ) : a ^ 2 + b ^ 2 ≥ 2 * a * b := by\n  linarith\n"
CHANGED = PROOF.replace("≥ 2 * a * b", "≥ a * b")


def main() -> int:
    cfg = LeanServerConfig.from_env()
    srv = LeanServer(cfg)
    t0 = time.monotonic()
    srv.start()
    print(f"Lean server with {', '.join(cfg.imports)} started in {time.monotonic() - t0:.0f}s")
    failures = 0
    for name, code, want in [("proof", PROOF, "ok"), ("wrong proof", WRONG, "lean_error"),
                             ("changed statement", CHANGED, "statement_changed")]:
        v = verify(srv, TASK, code, "final")
        status = "ok" if v.reason == want else "FAIL"
        failures += status == "FAIL"
        print(f"  {status}: {name} -> {v.reason} ({v.time_ms} ms)")
    r = canonicalize(srv, TASK, PROOF, "final")
    print(f"  canonical form ({', '.join(r.applied)}; rejected: {r.rejected or 'none'}):")
    print("    " + r.code.replace("\n", "\n    "))
    if "rename" not in r.applied:
        failures += 1
        print("  FAIL: renaming was not applied")
    srv.close()
    print("self-test passed" if not failures else f"self-test FAILED ({failures})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
