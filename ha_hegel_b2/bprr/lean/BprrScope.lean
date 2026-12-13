/- Included verbatim after the benchmark imports/header in one isolated Lean input.
   The original declaration is a type witness only. No final proof is allowed
   to depend on its placeholder, even indirectly. -/
set_option Elab.async false
-- The bounded 'solve' probes intentionally leave alternatives unexecuted.
set_option linter.unusedTactic false
set_option linter.unreachableTactic false
set_option linter.unnecessarySeqFocus false
set_option linter.unusedVariables false

namespace BprrScope
open Lean Meta Elab Command Tactic

def allowed (a : Name) : Bool :=
  [``propext, ``Classical.choice, ``Quot.sound].contains a

-- Fail closed if replay cleared a premise or left a second branch open.
elab "bprrReplay " steps:tacticSeq : tactic => do
  let original ← (← getMainGoal).getDecl
  evalTactic steps
  let [remaining] ← getUnsolvedGoals | throwError "BPRR ambiguous replay"
  unless original.lctx.isSubPrefixOf (← remaining.getDecl).lctx do
    throwError "BPRR lost a premise"

-- Executed *inside* the actual nested 'have ... := by' of the replay.
-- Exclude the elaborator's recursive self-reference, even for 'def'.
elab "bprrCapture" : tactic => withMainContext do
  let mut xs := #[]
  for d in ← getLCtx do
    if !d.isImplementationDetail then xs := xs.push d.toExpr
  let p ← instantiateMVars (← mkForallFVars xs (← getMainTarget) (usedLetOnly := false))
  unless ← isProp p do throwError "BPRR unsupported_non_prop"
  if p.hasFVar || p.hasExprMVar || p.hasSorry then throwError "BPRR open context"
  discard <| mkAuxDefinition `BprrScope.contextual (mkSort .zero) p (compile := false)
  -- Only the two known, non-synthetic holes in the *replay* may be admitted.
  (← getMainGoal).assign (← mkSorry (← getMainTarget) false)

def zero (ci : ConstantInfo) (e : Expr) : Expr :=
  e.instantiateLevelParams ci.levelParams (ci.levelParams.map fun _ => .zero)

def vacuity : Expr → Expr
  | .forallE n t b k => .forallE n t (vacuity b) k
  | .mdata _ b => vacuity b
  | _ => mkConst ``False

def target (ci : ConstantInfo) (mode : Name) (levels : List Level) : MetaM Expr := do
  let some replay := ci.value? | throwError "BPRR missing declaration"
  unless replay.hasNonSyntheticSorry do throwError "BPRR missing input placeholder"
  if mode == `vacuous then
    return vacuity (ci.type.instantiateLevelParams ci.levelParams levels)
  if mode == `whole then
    let p := zero ci ci.type
    unless ← isProp p do throwError "BPRR unsupported_non_prop"
    return mkNot p
  if replay.hasSyntheticSorry || (← collectAxioms ci.name).any (fun a => a != ``sorryAx && !allowed a)
    then throwError "BPRR invalid prefix"
  let ctx ← getConstInfo `BprrScope.contextual
  let some value := ctx.value? | throwError "BPRR missing context"
  unless (← collectAxioms ctx.name).all allowed do throwError "BPRR invalid context"
  let q := zero ctx value
  return if mode == `probe then q else mkNot q

elab "bprrTarget% " goal:ident mode:ident : term => do
  let ci ← getConstInfo (← resolveGlobalConstNoOverload goal)
  let levels ← ci.levelParams.mapM fun _ => mkFreshLevelMVar
  target ci mode.getId levels

-- Preserve declaration binder names for replay of an existing contradiction.
elab "bprrIntros" : tactic => liftMetaTactic fun g => do
  let (_, next) ← g.introNP (getIntrosSize (← g.getType))
  return [next]

-- Do not trust printed messages alone. Check both the exported declaration
-- (including any section variables) and the full transitive axiom closure.
elab "#bprrCheck " goal:ident mode:ident cert:ident : command => liftTermElabM do
  let ci ← getConstInfo (← resolveGlobalConstNoOverload goal)
  let proof ← getConstInfo (← resolveGlobalConstNoOverload cert)
  if mode.getId == `vacuous && ci.levelParams.length != proof.levelParams.length then
    throwError "BPRR specialized vacuity"
  let expected ← target ci mode.getId (proof.levelParams.map mkLevelParam)
  unless proof.type == expected do throwError "BPRR changed certificate type"
  unless (← collectAxioms proof.name).all allowed do throwError "BPRR unexpected axiom"

end BprrScope
