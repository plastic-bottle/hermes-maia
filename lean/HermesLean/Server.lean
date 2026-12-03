/-
A JSON-lines server that checks Lean code against an imported environment (normally Mathlib).

One request per line on stdin, one response per line on stdout. Importing Mathlib takes seconds,
so the header environment is loaded once at startup and every request elaborates from it.

Request fields (send all of them; use null for absent values):
  id         : string
  code       : string   Lean commands without `import` lines.
  target     : string?  Name of the theorem that must be proved.
  reference  : string?  The original statement, declared as `theorem hm_reference_stmt ... := by sorry`.
                        Elaborated separately; its type must be alpha-equivalent to `target`'s type.
  refs       : bool     Also return the source spans of local variables and of declarations made by
                        `code`, with every place they are used (for canonical renaming).
  heartbeats : number   Value of `maxHeartbeats` while elaborating `code`.
-/
import Lean

open Lean Elab Server

namespace HermesLean

structure Request where
  id : String
  code : String
  target : Option String
  reference : Option String
  refs : Bool
  heartbeats : Nat
  deriving FromJson

structure Msg where
  severity : String
  line : Nat
  col : Nat
  endLine : Option Nat
  endCol : Option Nat
  text : String
  deriving ToJson

/-- A binder or declaration that `code` introduces, with byte spans (UTF-8, end exclusive). -/
structure RefOut where
  kind : String
  name : String
  isProp : Bool
  defn : Array Nat
  uses : Array (Array Nat)
  deriving ToJson

structure Response where
  id : String
  ok : Bool
  messages : Array Msg
  axioms : Option (Array String)
  targetFound : Option Bool
  statementMatches : Option Bool
  refs : Option (Array RefOut)
  error : Option String
  timeMs : Nat
  deriving ToJson

def referenceName : Name := `hm_reference_stmt

def elabCode (env : Environment) (code : String) (opts : Options) :
    IO (Environment × MessageLog × Array InfoTree) := do
  let inputCtx := Parser.mkInputContext code "<input>"
  let cmdState := Command.mkState env {} opts
  let s ← IO.processCommands inputCtx {} cmdState
  return (s.commandState.env, s.commandState.messages, s.commandState.infoState.trees.toArray)

def msgToOut (m : Message) : IO Msg := do
  let severity := match m.severity with
    | .error => "error"
    | .warning => "warning"
    | .information => "info"
  return {
    severity, line := m.pos.line, col := m.pos.column,
    endLine := m.endPos.map (·.line), endCol := m.endPos.map (·.column),
    text := ← m.data.toString }

def span? (stx : Syntax) : Option (Nat × Nat) := do
  let s ← stx.getPos? (canonicalOnly := true)
  let e ← stx.getTailPos? (canonicalOnly := true)
  return (s.byteIdx, e.byteIdx)

def isPropRef (r : Reference) : IO Bool := do
  let .ofTermInfo ti := r.info | return false
  let .fvar fvarId := ti.expr | return false
  try
    r.ci.runMetaM ti.lctx do
      match ti.lctx.find? fvarId with
      | some decl => Meta.isProp decl.type
      | none => return false
  catch _ => return false

def computeRefs (code : String) (trees : Array InfoTree) : IO (Array RefOut) := do
  let refs := findModuleRefs code.toFileMap trees (localVars := true)
  let mut out := #[]
  for (ident, info) in refs.toList do
    let some defn := info.definition | continue
    let some (ds, de) := span? defn.stx | continue
    let uses := info.usages.filterMap (fun r => span? r.stx) |>.map (fun (s, e) => #[s, e])
    match ident with
    | .fvar _ _ =>
      out := out.push {
        kind := "fvar", name := defn.stx.getId.toString, isProp := ← isPropRef defn,
        defn := #[ds, de], uses }
    | .const _ n =>
      out := out.push { kind := "const", name := n, isProp := false, defn := #[ds, de], uses }
  return out

def handle (env : Environment) (req : Request) : IO Response := do
  let t0 ← IO.monoMsNow
  let opts := ({} : Options).setNat `maxHeartbeats req.heartbeats
  let (env', msgs, trees) ← elabCode env req.code opts
  let messages ← msgs.toArray.mapM msgToOut
  let ok := !msgs.hasErrors
  let targetName? := req.target.map String.toName
  let targetInfo? := targetName?.bind env'.find?
  let axioms := match targetName?, targetInfo? with
    | some n, some _ =>
      let (_, s) := ((CollectAxioms.collect n).run env').run {}
      some (s.axioms.map toString)
    | _, _ => none
  let statementMatches ← match req.reference, targetInfo? with
    | some refCode, some tinfo => do
      let (refEnv, refMsgs, _) ← elabCode env refCode opts
      if refMsgs.hasErrors then pure (some false) else
      pure <| some <| match refEnv.find? referenceName with
        | some rinfo => rinfo.type == tinfo.type
        | none => false
    | some _, none => pure (some false)
    | none, _ => pure none
  let refs ← if req.refs then some <$> computeRefs req.code trees else pure none
  let t1 ← IO.monoMsNow
  return {
    id := req.id, ok, messages, axioms,
    targetFound := targetName?.map (fun _ => targetInfo?.isSome),
    statementMatches, refs, error := none, timeMs := t1 - t0 }

def errorResponse (id : String) (e : String) : Response :=
  { id, ok := false, messages := #[], axioms := none, targetFound := none,
    statementMatches := none, refs := none, error := some e, timeMs := 0 }

def serve (imports : Array Name) : IO UInt32 := do
  initSearchPath (← findSysroot)
  unsafe enableInitializersExecution
  let env ← importModules (imports.map fun m => { module := m }) {} 0
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  stdout.putStrLn (Json.compress (json% {ready: true}))
  stdout.flush
  repeat
    let line ← stdin.getLine
    if line.isEmpty then break
    if line.trim.isEmpty then continue
    let resp ← match Json.parse line >>= fromJson? (α := Request) with
      | .error e => pure (errorResponse "" s!"bad request: {e}")
      | .ok req =>
        try handle env req
        catch e => pure (errorResponse req.id (toString e))
    stdout.putStrLn (toJson resp).compress
    stdout.flush
  return 0

end HermesLean
