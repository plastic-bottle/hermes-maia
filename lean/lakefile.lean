import Lake
open Lake DSL

package hermes_lean

-- Keep in step with lean-toolchain. v4.15.0 is what the open prover community (e.g. Kimina) used
-- in 2025, so the teacher's Lean knowledge mostly matches this Mathlib.
require mathlib from git "https://github.com/leanprover-community/mathlib4" @ "v4.15.0"

lean_lib HermesLean

@[default_target]
lean_exe hm_lean_server where
  root := `Main
  supportInterpreter := true
