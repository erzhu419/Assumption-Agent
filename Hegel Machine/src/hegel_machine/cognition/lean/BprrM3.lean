import Lean
import BprrV2

/-! M3 extends the pinned V2 checker in a fresh, single-use Lean process. -/
namespace BprrM3
open Lean Meta Elab Command

/- Bind the pinned implementation at compile time. This keeps the marker reductions,
   canonicalization, replay checks, and stored Expr codec identical across versions.
   The elaborator is local to this section and unavailable to proof scripts. -/
section
local elab "bprrV2% " id:ident : term => do
  let env := (← getEnv).setMainModule `BprrV2
  mkConstWithFreshMVarLevels (mkPrivateName env (`BprrV2 ++ id.getId))

private def nonce := bprrV2% nonce
private def target := bprrV2% target
private def recordExpected := bprrV2% recordExpected
private def harnessDeclsRef := bprrV2% harnessDeclsRef
private def isHarnessDecl := bprrV2% isHarnessDecl
private def reprExpr := bprrV2% reprExpr
private def localContext := bprrV2% localContext
private def exactType := bprrV2% exactType
private def insertTerm := bprrV2% insertTerm
private def localDecls := bprrV2% localDecls
private def replayAll := bprrV2% replayAll
private def edges := bprrV2% edges
private def transitiveDeps := bprrV2% transitiveDeps
private def liveEdges := bprrV2% liveEdges
private def identityFields := bprrV2% identityFields
private def encodeStored := bprrV2% encodeStored
private def decodeStored := bprrV2% decodeStored
private def checkClosed := bprrV2% checkClosed
private def canonical := bprrV2% canonical
end

-- Lean resets its message log between commands. After a failed M3 command,
-- never emit a later certificate or obscure the error with cascading diagnostics.
private initialize blocked : IO.Ref Bool ← IO.mkRef false

private def checked (action : CommandElabM Unit) : CommandElabM Unit := do
  if ← blocked.get then return
  blocked.set true
  action
  unless ← MonadLog.hasErrors do blocked.set false

-- Share the single-assignment nonce, immutable import snapshot, and header map
-- with the V2 ConclTag boundary checker.
elab "#bprrM3Nonce " n:str : command => checked do elabCommand (← `(#bprrNonce $n))
elab "#bprrM3Begin" : command => checked do elabCommand (← `(#bprrBegin))
elab "#bprrM3MarkHeader" : command => checked do elabCommand (← `(#bprrMarkHeader))

private def emit (tag : String) (fields : List (String × Json)) : CoreM Unit := do
  let receipt := Json.mkObj (("nonce", ← nonce) :: fields)
  IO.eprintln ("BPRR_M3_" ++ tag ++ "_JSON: " ++ receipt.compress)

elab "#bprrM3Target" : command => checked <| liftTermElabM do
  unless (← getCurrNamespace).isAnonymous do throwError "BPRR_TARGET_MISMATCH"
  let orig ← getConstInfo (removeRoot `_root_.M14Goal)
  recordExpected orig
  emit "TARGET" [
    ("target_repr", toJson (← reprExpr (target orig) orig.levelParams)),
    ("target_context", ← localContext (target orig))]

elab "#bprrM3AssertAbsent " "[" names:ident,* "]" : command => checked <| liftTermElabM do
  let originals := names.getElems.map fun id => removeRoot id.getId
  for n in originals do
    unless !(← getEnv).contains n && (← resolveGlobalName n).isEmpty do
      throwError "BPRR_M3_LEAKED_ORIGINAL {n}"
  emit "ABSENT" [("absent_verified", toJson originals)]

/-- Reconstruct both the goal and its checked value as closed Exprs. The repair
    is a live local declaration, so it remains visible to the dependency audit. -/
elab "#bprrM3InsertStoredTerm " decl:ident k:ident levels:str goal:str proof:str : command =>
  checked <| liftTermElabM do
    let name := removeRoot decl.getId
    if (← getEnv).contains name || !(← resolveGlobalName name).isEmpty then
      throwError "BPRR_STALE_ORIGINAL"
    let .ok json := Json.parse levels.getString | throwError "BPRR_INVALID_ENCODING"
    let .ok levelParams := fromJson? (α := List Name) json | throwError "BPRR_INVALID_ENCODING"
    let .ok type := decodeStored levelParams goal.getString | throwError "BPRR_INVALID_ENCODING"
    let .ok value := decodeStored levelParams proof.getString | throwError "BPRR_INVALID_ENCODING"
    checkClosed type
    checkClosed value
    let prop ← isProp type
    if k.getId == `theorem_prop && prop then
      addDecl (.thmDecl { name, type, levelParams, value })
    else if (k.getId == `def_prop && prop) || (k.getId == `def_data && !prop) then
      addDecl (.defnDecl { name, type, levelParams, value, hints := .opaque, safety := .safe })
    else
      throwError "BPRR_INVALID_DECL_KIND"

-- Retain even unused positions in the shared telescope. Closing over just
-- the variables used by one atom would identify x < y with x < z.
private def andAtoms (xs : Array Expr) : Expr → MetaM (List String)
  | .mdata _ b => andAtoms xs b
  | .app (.app (.const ``And _) a) b => do return (← andAtoms xs a) ++ (← andAtoms xs b)
  | e => do
    let closed ← instantiateMVars (← mkForallFVars xs e)
    checkClosed closed
    let params := (collectLevelParams {} closed).params.toList
    let names := (List.range params.length).map fun i => Name.num `u i
    return [← encodeStored names (← canonical closed params)]

-- Expected marks the end of the shared telescope. A forall *inside* a
-- guard remains an atom, including any conjunction underneath that forall.
elab "#bprrM3AndAtoms " id:ident " : " guard:term : command =>
  checked <| runTermElabM fun sectionVars => do
    let expr ← Term.elabTermAndSynthesize guard none
    forallTelescope expr fun binders body => do
      unless body.isAppOfArity ``BprrV2.Expected 1 do throwError "BPRR_INVALID_GUARD"
      let e := body.appArg!
      unless ← isProp e do throwError "BPRR_UNSUPPORTED_NON_PROP"
      let atoms ← andAtoms (sectionVars ++ binders) e
      emit "AND_ATOMS" [("name", toJson id.getId), ("atoms", toJson atoms)]

/-- Parser positions start at byte zero in the supplied string. Move them into
    the source file so a failure in a disabled use site can be attributed to
    its own line and column. The driver sends literal multiline strings. -/
private def locateProof (script stx : Syntax) : TermElabM Syntax := do
  let some start := script.getPos? | throwError "BPRR_M3_MISSING_PROOF_SPAN"
  let shift := fun p : String.Pos => String.Pos.mk (start.byteIdx + 1 + p.byteIdx)
  return stx.rewriteBottomUp fun token =>
    match token with
    | .atom (.original l p r q) .. | .ident (.original l p r q) .. =>
      token.setInfo (.original l (shift p) r (shift q))
    | _ => token

elab "#bprrM3Prove " goal:ident cert:ident script:str : command => checked <| liftTermElabM do
  let name := removeRoot cert.getId
  let ci ← getConstInfo (removeRoot goal.getId)
  let .ok parsed := Parser.runParserCategory (← getEnv) `term script.getString
    | throwErrorAt script "BPRR_INVALID_PROOF_TERM"
  let stx ← locateProof script parsed
  let value ← Term.elabTermAndSynthesize stx (some (target ci))
  if ← MonadLog.hasErrors then return
  insertTerm name ci value
  harnessDeclsRef.modify (·.insert name)

private def certify (orig cert : ConstantInfo) (repairs : Array Name) : MetaM Unit := do
  let goal := target orig
  unless ← exactType goal cert.type orig.levelParams cert.levelParams do
    throwError "BPRR_TARGET_MISMATCH"
  let some value := cert.value? | throwError "BPRR_NO_VALUE"
  let locals := localDecls (← getEnv)
  unless locals.contains cert.name do throwError "BPRR_STALE_CERTIFICATE"
  -- V2 checks every entry (including unused locals) before base.replay added.
  let count ← replayAll
  let axioms ← collectAxioms cert.name
  unless axioms.all BprrV2.allowedAxiom do throwError "BPRR_UNTRUSTED_AXIOM {cert.name}"
  let deps : NameSet := ((← transitiveDeps cert.type) ++ (← transitiveDeps value)).erase cert.name
  let mut live : NameSet := {}
  let mut requested : NameSet := {}
  for n in repairs do
    if requested.contains n then throwError "BPRR_M3_DUPLICATE_REPAIR {n}"
    if n == cert.name || (← isHarnessDecl n) || !locals.contains n then
      throwError "BPRR_MISSING_PARENT {n}"
    requested := requested.insert n
    -- Protect one repair at a time, including each of its universe instantiations.
    live := live ++ (← liveEdges value n)
  let mut identities := []
  let mut predecessors := []
  for n in (deps ++ requested).toList do
    let some ci := locals[n]? | continue
    let entry := (toString n, Json.mkObj (← identityFields ci ci.type ci.levelParams))
    identities := entry :: identities
    if requested.contains n then predecessors := entry :: predecessors
  let identity ← identityFields cert goal orig.levelParams
  emit "REPLAY" (identity ++ [
    ("predecessors", Json.mkObj predecessors),
    ("local_identities", Json.mkObj identities),
    ("stored_target", toJson (← encodeStored orig.levelParams goal)),
    ("stored_term", toJson (← encodeStored cert.levelParams value)),
    ("level_params", toJson (orig.levelParams.map toString)),
    ("replayed", toJson count),
    ("is_prop", toJson (← isProp goal)),
    ("axioms", toJson (axioms.map toString)),
    ("value_dependencies", toJson (← edges value).toList),
    ("live_dependencies", toJson live.toList),
    ("dependencies", toJson deps.toList)])

elab "#bprrM3CheckPosMulti " goal:ident cert:ident " using " "[" repairs:ident,* "]" : command =>
  checked <| liftTermElabM do
    let orig ← getConstInfo (removeRoot goal.getId)
    let proof ← getConstInfo (removeRoot cert.getId)
    certify orig proof (repairs.getElems.map fun id => removeRoot id.getId)

elab "#bprrM3InspectImports" : command => checked <| liftTermElabM do
  let modules := (← getEnv).allImportedModuleNames
  emit "IMPORTS" [
    ("unused_tactic", toJson (modules.contains `Mathlib.Tactic.Linter.UnusedTactic)),
    ("unreachable_tactic", toJson (modules.contains `Batteries.Linter.UnreachableTactic)),
    ("norm_num", toJson (modules.contains `Mathlib.Tactic.NormNum.Core)),
    ("linarith", toJson (modules.contains `Mathlib.Tactic.Linarith.Frontend)),
    ("aesop", toJson (modules.contains `Aesop.Frontend.Tactic))]

elab "#bprrM3CheckIsProp " id:ident : command => checked <| liftTermElabM do
  let n := removeRoot id.getId
  let ci ← getConstInfo n
  emit "ISPROP" [("name", toJson n), ("is_prop", toJson (← Meta.isProp (target ci)))]

end BprrM3
