import Lean
import BprrV2
import BprrM3

/-! Offline M3 v2 receipts. Importing this module also installs all M3 commands. -/
namespace BprrM3V2
open Lean Meta Elab Command

-- Keep the pinned snapshot, nonce and kernel identities shared with the M3 checker.
section
local elab "bprrV2Ref% " id:ident : term => do
  let env := (← getEnv).setMainModule `BprrV2
  mkConstWithFreshMVarLevels (mkPrivateName env (`BprrV2 ++ id.getId))

private def nonce := bprrV2Ref% nonce
private def target := bprrV2Ref% target
private def reprExpr := bprrV2Ref% reprExpr
private def localContext := bprrV2Ref% localContext
private def exactType := bprrV2Ref% exactType
private def localDecls := bprrV2Ref% localDecls
private def replayAll := bprrV2Ref% replayAll
private def checkClosed := bprrV2Ref% checkClosed
private def identityFields := bprrV2Ref% identityFields
private def transitiveDeps := bprrV2Ref% transitiveDeps
end

private def localInfo (id : Syntax) : MetaM ConstantInfo := do
  let n := removeRoot id.getId
  let some ci := (localDecls (← getEnv))[n]? | throwError "BPRR_M3V2_MISSING_LOCAL {n}"
  return ci

private def emit (tag : String) (ci : ConstantInfo) (fields : List (String × Json)) : CoreM Unit := do
  let receipt := Json.mkObj (("nonce", ← nonce) :: ("name", toJson ci.name) :: fields)
  IO.eprintln ("BPRR_M3V2_" ++ tag ++ "_JSON: " ++ receipt.compress)

private abbrev LevelMap := Std.HashMap Name Nat

private def number : Level → StateT LevelMap MetaM Unit
  | .zero => pure ()
  | .succ l => number l
  | .max a b | .imax a b => do number a; number b
  | .param n => modify fun us => if us.contains n then us else us.insert n us.size
  | .mvar _ => throwError "BPRR_M3V2_OPEN_LEVEL"

/-- Pass one. Lean 4.15 Expr.forEach visits in preorder, left-to-right, including
    both children of every app, binder domains before bodies and let type/value/body.
    A repeated subtree cannot introduce a first occurrence on its second visit. -/
private def originalLevels (e : Expr) : MetaM LevelMap := do
  let visit : StateT LevelMap MetaM Unit := e.forEach fun
    | .const _ us => us.forM number
    | .sort u => number u
    | _ => pure ()
  return (← visit.run {}).2

private def normLevel (us : LevelMap) : Level → MetaM Json
  | .zero => return toJson 0
  | .succ l => return .arr #["succ", ← normLevel us l]
  | .max a b => return .arr #["max", ← normLevel us a, ← normLevel us b]
  | .imax a b => return .arr #["imax", ← normLevel us a, ← normLevel us b]
  | .param n => do
    let some i := us[n]? | throwError "BPRR_M3V2_UNNUMBERED_LEVEL"
    return toJson s!"u_{i}"
  | .mvar _ => throwError "BPRR_M3V2_OPEN_LEVEL"

private def binderTag : BinderInfo → String
  | .default => "default"
  | .implicit => "implicit"
  | .strictImplicit => "strictImplicit"
  | .instImplicit => "instImplicit"

private structure Graph where
  nodes : Array Json := #[]
  ids : Std.HashMap Json Nat := {}
  memo : Std.HashMap (ExprStructEq × Nat) Json := {}

private abbrev NormM := StateT Graph MetaM

mutual
/-- Pass two. Only normalized values determine the postorder node numbers.
    The expression cache distinguishes BinderInfo and the current binder depth. -/
private partial def norm (us : LevelMap) (xs : Array Expr) (e : Expr) : NormM Json := do
  if let .mdata _ b := e then return ← norm us xs b
  let key := (ExprStructEq.mk e, xs.size)
  if let some ref := (← get).memo[key]? then return ref
  let node ← normNode us xs e
  let i ← match (← get).ids[node]? with
    | some i => pure i
    | none => do
      let i := (← get).nodes.size
      modify fun s => { s with nodes := s.nodes.push node, ids := s.ids.insert node i }
      pure i
  let ref := toJson i
  modify fun s => { s with memo := s.memo.insert key ref }
  return ref

private partial def normNode (us : LevelMap) (xs : Array Expr) (e : Expr) : NormM Json := do
  match e with
  | .mdata _ b => normNode us xs b
  | .sort u => return .arr #["sort", ← normLevel us u]
  | .const n ls => return .arr #["const", toJson n.toString, toJson (← ls.mapM (m := MetaM) (normLevel us))]
  | .lit (.natVal n) => return .arr #["nat", toJson n]
  | .lit (.strVal s) => return .arr #["str", toJson s]
  | .proj n i b => return .arr #["proj", toJson n.toString, toJson i, ← norm us xs b]
  | .fvar _ =>
    let some i := xs.findIdx? (· == e) | throwError "BPRR_M3V2_UNBOUND_VAR"
    return .arr #["bvar", toJson (xs.size - 1 - i)]
  | .bvar _ | .mvar _ => throwError "BPRR_M3V2_OPEN_TERM"
  | .forallE n d b bi | .lam n d b bi =>
    let dom ← norm us xs d
    let body ← withLocalDecl n bi d fun x => norm us (xs.push x) (b.instantiate1 x)
    return .arr #[if e.isLambda then "lam" else "forall", toJson (binderTag bi), dom, body]
  | .letE n t v b nd =>
    let ty ← norm us xs t
    let val ← norm us xs v
    let body ← withLetDecl n t v fun x => norm us (xs.push x) (b.instantiate1 x)
    return .arr #["let", ty, val, body, toJson nd]
  | .app f a =>
    let fn ← norm us xs f
    let arg ← match ← whnf (← inferType f) with
      | .forallE _ dom _ .instImplicit =>
        pure (Json.mkObj [("tag", "INST"), ("class_type", ← norm us xs dom)])
      | .forallE .. => norm us xs a
      | _ => throwError "BPRR_M3V2_BAD_APPLICATION"
    return .arr #["app", fn, arg]
end

def normStmtJson (e : Expr) : MetaM Json := do
  checkClosed e
  let us ← originalLevels e
  let (root, g) ← (norm us #[] e).run {}
  return Json.mkObj [("v", "m14-norm-stmt-v2"), ("expr", root), ("nodes", .arr g.nodes)]

elab "#bprrM3V2NormStmt " id:ident : command => liftTermElabM do
  let ci ← localInfo id
  emit "NORM_STMT" ci [("norm_stmt", ← normStmtJson (target ci))]

elab "#bprrM3V2TargetDigest " id:ident : command => liftTermElabM do
  let ci ← localInfo id
  let e := target ci
  checkClosed e
  emit "TARGET_DIGEST" ci [
    ("target_repr", toJson (← reprExpr e ci.levelParams)),
    ("target_context", ← localContext e),
    ("level_params", toJson (ci.levelParams.map toString)),
    ("is_prop", toJson (← isProp e))]

-- Inspect domains with their original local context. Rebuild from the original
-- de Bruijn expressions so that deleting a binder changes only the indices
-- pointing through it, never a later binder's domain or visibility.
private def deleteHyp (idx seen : Nat) (xs : Array Expr) : Expr → MetaM (Nat × Expr)
  | .mdata m e => do
    let (count, body) ← deleteHyp idx seen xs e
    return (count, .mdata m body)
  | .forallE n d b bi => do
    let dom := d.instantiateRev xs
    let hyp ← if bi == .default then isProp dom else pure false
    let drop := hyp && seen == idx
    if drop && b.hasLooseBVar 0 then throwError "BPRR_M3V2_DEPENDENT_HYP_BINDER"
    let (count, body) ← withLocalDecl n bi dom fun x =>
      deleteHyp idx (if hyp then seen + 1 else seen) (xs.push x) b
    return (count, if drop then body.lowerLooseBVars 1 1 else .forallE n d body bi)
  | e => return (seen, e)

elab "#bprrM3V2CheckMutation " fullId:ident delId:ident idx:num reinsertedId:(ident)? : command =>
  liftTermElabM do
    let full ← localInfo fullId
    let del ← localInfo delId
    let guardTarget ← localInfo (reinsertedId.getD (mkIdent `M3ReinsertedFull))
    let original := target full
    let deleted := target del
    for e in [original, deleted, target guardTarget] do
      checkClosed e
      unless ← isProp e do throwError "BPRR_M3V2_MUTATION_MISMATCH"
    let (count, derived) ← deleteHyp idx.getNat 0 #[] original
    if count < 2 then throwError "BPRR_M3V2_HYP_LT2"
    unless idx.getNat < count && full.levelParams == del.levelParams &&
        (← exactType derived deleted full.levelParams del.levelParams) do
      throwError "BPRR_M3V2_MUTATION_MISMATCH"
    unless full.levelParams == guardTarget.levelParams &&
        (← exactType (target guardTarget) original guardTarget.levelParams full.levelParams) do
      throwError "BPRR_M3V2_ORIGINAL_GUARD_MISMATCH"
    emit "MUTATION" full [
      ("deleted_name", toJson del.name),
      ("full_target_repr", toJson (← reprExpr original full.levelParams)),
      ("full_target_context", ← localContext original),
      ("deleted_target_repr", toJson (← reprExpr deleted del.levelParams)),
      ("deleted_target_context", ← localContext deleted),
      ("deleted_hyp_index", toJson idx.getNat),
      ("explicit_prop_hyp_count", toJson count),
      ("level_params", toJson (full.levelParams.map toString))]

elab "#bprrM3V2CheckTermAxioms " id:ident : command => liftTermElabM do
  let ci ← localInfo id
  -- replayAll rejects sorry, unsafe, partial and untrusted axioms in the entire
  -- local delta, including unused declarations and generated implementations.
  let count ← replayAll
  let some value := ci.value? | throwError "BPRR_NO_VALUE"
  let axioms ← collectAxioms ci.name
  unless axioms.all BprrV2.allowedAxiom do throwError "BPRR_UNTRUSTED_AXIOM {ci.name}"
  let deps : NameSet := ((← transitiveDeps ci.type) ++ (← transitiveDeps value)).erase ci.name
  emit "AXIOMS" ci ((← identityFields ci ci.type ci.levelParams) ++ [
    ("level_params", toJson (ci.levelParams.map toString)),
    ("replayed", toJson count), ("axioms", toJson (axioms.map toString)),
    ("dependencies", toJson deps.toList)])

private def carriers := ["Nat", "Int", "Rat", "Real", "Bool"]

private structure Recipe where
  values : Array Expr := #[]
  arguments : Array String := #[]
  types : Array String := #[]
  instances : Array (String × Expr × Expr) := #[]

private inductive DomainKind where
  | prop | type0 | higherType | value
  deriving BEq

private def classifyDomain (d : Expr) : MetaM DomainKind := do
  match ← whnf d with
  | .sort .zero => return .prop
  | .sort (.succ .zero) => return .type0
  | .sort (.succ _) => return .higherType
  | _ => return .value

-- Only a leading block of type and instance binders can be specialized.
private def checkNoLateTypeOrInst (xs : Array Expr) : Expr → MetaM Unit
  | .mdata _ e => checkNoLateTypeOrInst xs e
  | .forallE n d b bi => do
    let dom := d.instantiateRev xs
    let kind ← classifyDomain dom
    if bi == .instImplicit || kind == .type0 || kind == .higherType then
      throwError "BPRR_M3V2_INTERLEAVED_TYPE_OR_INST_BINDER"
    withLocalDecl n bi dom fun x => checkNoLateTypeOrInst (xs.push x) b
  | _ => pure ()

-- Count before searching so a failed earlier class cannot mask a malformed request.
private def carrierCount (xs : Array Expr) : Expr → MetaM Nat
  | .mdata _ e => carrierCount xs e
  | .forallE n d b bi => do
    let dom := d.instantiateRev xs
    withLocalDecl n bi dom fun x => do
      if bi == .instImplicit then return ← carrierCount (xs.push x) b
      match ← classifyDomain dom with
      | .type0 => return 1 + (← carrierCount (xs.push x) b)
      | .higherType => throwError "BPRR_M3V2_UNSUPPORTED_SORT"
      | .prop | .value =>
        checkNoLateTypeOrInst (xs.push x) b
        return 0
  | _ => return 0

/-- Search the product in carrier order, pruning a prefix exactly when an
    intervening class fails to synthesize. Substitute actual kernel expressions,
    including earlier dictionaries, before synthesizing a dependent class. -/
private def choose (r : Recipe) : Expr → MetaM (Option Recipe)
  | .mdata _ e => choose r e
  | .forallE n d b bi => do
    let type := d.instantiateRev r.values
    if bi == .instImplicit then
      checkClosed type
      let some inst ← synthInstance? type | return none
      let value ← instantiateMVars inst
      checkClosed value
      check value
      unless ← isDefEq (← inferType value) type do throwError "BPRR_M3V2_INSTANCE_MISMATCH"
      let id := s!"M3Instance{r.instances.size}"
      return ← choose { r with
        values := r.values.push value, arguments := r.arguments.push id
        instances := r.instances.push (id, type, value) } b
    let kind ← classifyDomain type
    if kind == .higherType then throwError "BPRR_M3V2_UNSUPPORTED_SORT"
    if kind != .type0 then
      withLocalDecl n bi type fun x => checkNoLateTypeOrInst (r.values.push x) b
      return some r
    for c in carriers do
      unless (← getEnv).contains c.toName do continue
      let value := mkConst c.toName
      unless ← isDefEq (← inferType value) type do throwError "BPRR_M3V2_BAD_CARRIER"
      if let some result ← choose { r with
          values := r.values.push value, arguments := r.arguments.push c
          types := r.types.push c } b then
        return some result
    return none
  | _ => return some r

-- Specialization is local to the concrete carrier search. This command cannot
-- change the original target, nor does it emit a proof or refutation receipt.
elab "#bprrM3V2Carrier " id:ident count:num : command => liftTermElabM do
  let ci ← localInfo id
  let e := (target ci).instantiateLevelParams ci.levelParams (ci.levelParams.map fun _ => .zero)
  checkClosed e
  unless (← carrierCount #[] e) == count.getNat do throwError "BPRR_M3V2_BAD_CARRIER_COUNT"
  let env ← getEnv
  let missing := carriers.filter fun c => !env.contains c.toName
  let result ← choose {} e
  let r := result.getD {}
  for (id, type, value) in r.instances do
    let name := id.toName
    unless !(← getEnv).contains name && (← resolveGlobalName name).isEmpty do
      throwError "BPRR_M3V2_INSTANCE_COLLISION"
    addDecl (.defnDecl { name, type, value, levelParams := [], hints := .opaque, safety := .safe })
  emit "CARRIER" ci [
    ("found", toJson result.isSome), ("missing", toJson missing),
    ("carriers", toJson r.types), ("arguments", toJson r.arguments),
    ("instances", toJson (r.instances.map (·.1)))]

end BprrM3V2
