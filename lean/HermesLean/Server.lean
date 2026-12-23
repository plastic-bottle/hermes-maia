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

/-- For each local variable that a tactic put in place of another, the one it replaced. `rw ... at h`,
`subst` and others clear `h` and add a new `h` that no syntax introduces, so Lean's reference finder
knows its uses but not its binder. A variable that is new after a tactic replaces the variable of the
same name before it. Inner tactics are visited after the ones that contain them, and win. -/
def replacedVars (trees : Array InfoTree) : Std.HashMap FVarId FVarId :=
  trees.foldl (init := {}) fun m t => t.foldInfo (init := m) fun _ info m =>
    match info with
    | .ofFVarAliasInfo i => m.insert i.id i.baseId
    | .ofTacticInfo i => Id.run do
      let before := i.goalsBefore.filterMap (i.mctxBefore.findDecl? · |>.map (·.lctx))
      let mut m := m
      for g in i.goalsAfter do
        if i.goalsBefore.contains g then continue
        let some decl := i.mctxAfter.findDecl? g | continue
        for d in decl.lctx do
          if d.isImplementationDetail || d.userName.hasMacroScopes
            || before.any (·.contains d.fvarId) then continue
          if let some old := before.findSome? (·.findFromUserName? d.userName) then
            m := m.insert d.fvarId old.fvarId
      return m
    | _ => m

/-- The binder that `v` or a variable it replaced was introduced by. -/
def binderSpan? (binders : Std.HashMap FVarId (Nat × Nat)) (replaced : Std.HashMap FVarId FVarId)
    (v : FVarId) (fuel : Nat := 10000) : Option (Nat × Nat) :=
  match binders[v]?, replaced[v]?, fuel with
  | some s, _, _ => some s
  | none, some old, fuel + 1 => binderSpan? binders replaced old fuel
  | _, _, _ => none

def computeRefs (code : String) (trees : Array InfoTree) : IO (Array RefOut) := do
  let refs := findModuleRefs code.toFileMap trees (localVars := true)
  let replaced := replacedVars trees
  let mut binders : Std.HashMap FVarId (Nat × Nat) := {}
  for r in findReferences code.toFileMap trees do
    if let (true, .ofTermInfo { expr := .fvar v, .. }, some s) := (r.isBinder, r.info, span? r.stx) then
      binders := binders.insert v s
  let mut out := #[]
  for (ident, info) in refs.toList do
    let some defn := info.definition
      | for r in info.usages do
          let .ofTermInfo { expr := .fvar v, .. } := r.info | continue
          let some (ds, de) := binderSpan? binders replaced v | continue
          let some (us, ue) := span? r.stx | continue
          out := out.push {
            kind := "fvar", name := r.stx.getId.toString, isProp := ← isPropRef r,
            defn := #[ds, de], uses := #[#[us, ue]] }
        continue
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
