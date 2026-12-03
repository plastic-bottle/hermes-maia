import HermesLean.Server

/-- Usage: `lake exe hm_lean_server Mathlib Aesop` (module names to import). -/
def main (args : List String) : IO UInt32 :=
  HermesLean.serve (args.toArray.map String.toName)
