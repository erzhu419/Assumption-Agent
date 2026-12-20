/- Trusted checker. `processHeader` below creates a fresh Environment from
   exactly the evaluator's header. The submitted file never imports this driver. -/
import Lean.Elab.Frontend
import Lean.Elab.Tactic.Basic
import Lean.Util.FoldConsts

open Lean Elab

structure Meter where
  left : IO.Ref Nat
  out : IO.FS.Stream

def Meter.tick (m : Meter) (kind : String) : IO Unit := do
  -- One worker, synchronous elaboration. The IO reference is deliberately
  -- outside TacticM's rollback state. Abort the process before dispatch if
  -- out of credit, even in a backtracking combinator that catches exceptions.
  if (← m.left.get) == 0 then IO.Process.exit 97
  m.left.modify (· - 1)
  m.out.putStrLn s!"REQUEST {kind}"
  m.out.flush

unsafe def meter (env : Environment) (m : Meter) : Environment :=
  -- Wrap handlers in the local environment only. Count each command
  -- (including every #print axioms and replay declaration) and each
  -- invocation of a tactic, even upon retries on different subgoals.
  let env := Command.commandElabAttribute.ext.modifyState env fun s =>
    let table := s.table.fold (init := {}) fun t k xs =>
      t.insert k (xs.map fun e => { e with value := fun stx => do
        m.tick ("command/" ++ k.toString)
        e.value stx })
    { s with table := table }
  Tactic.tacticElabAttribute.ext.modifyState env fun s =>
    let table := s.table.fold (init := {}) fun t k xs =>
      t.insert k (xs.map fun e => { e with value := fun stx => do
        -- A tacticSeq is an actual branch. Its layout marker only copies
        -- the sequence's syntax and is not a second tactic request.
        unless k == `Lean.Parser.Tactic.tacticSeq1Indented do
          m.tick ("tactic/" ++ k.toString)
        e.value stx })
    { s with table := table }

def dependencies (env : Environment) (banned : List String) : IO Unit := do
  let mut found := #[]
  let mut seen : NameSet := {}
  let mut todo := [`Submitted, `Replayed]
  while !todo.isEmpty do
    let name := todo.head!
    todo := todo.tail!
    if seen.contains name then continue
    seen := seen.insert name
    if banned.contains name.toString then found := found.push name.toString
    let some ci := env.find? name | throw (IO.userError s!"unresolved constant {name}")
    -- value? defaults to hiding theorem bodies. Inspect these and opaque
    -- definitions too. Axioms and primitive/inductive constants terminate.
    if let some val := ci.value? (allowOpaque := true) then
      todo := ci.type.getUsedConstants.toList ++ val.getUsedConstants.toList ++ todo
  IO.println (Json.mkObj [("constants", toJson seen.size), ("hits", toJson found)]).compress

unsafe def main (args : List String) : IO Unit := do
  let m : Meter := ⟨← IO.mkRef args.head!.toNat!, ← IO.getStdout⟩
  let source ← (← IO.getStdin).readToEnd
  let ctx := Parser.mkInputContext source "<stdin>"
  let opts := Elab.async.set {} false
  let (header, ps, msgs) ← Parser.parseHeader ctx
  enableInitializersExecution
  let (env, msgs) ← processHeader header opts msgs ctx (mainModule := `Client)
  if msgs.hasErrors then throw (IO.userError "unavailable scoped imports")
  let state := Command.mkState (meter env m) msgs opts
  let s ← IO.processCommands ctx ps state
  for msg in s.commandState.messages.toList do IO.println (← msg.toJson).compress
  if s.commandState.messages.hasErrors then IO.Process.exit 1
  m.tick "closure"
  dependencies s.commandState.env args.tail!
