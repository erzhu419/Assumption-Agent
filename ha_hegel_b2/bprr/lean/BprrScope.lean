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

-- Guard each step so later tactics cannot clear an earlier intro or have.
elab "bprrReplay " steps:Lean.Parser.Tactic.tacticSeq1Indented : tactic => do
  for step in steps.raw[0].getSepArgs do
    let original ← (← getMainGoal).getDecl
    evalTactic step
    let [remaining] ← getUnsolvedGoals | throwError "BPRR ambiguous replay"
    unless original.lctx.isSubPrefixOf (← remaining.getDecl).lctx do
      throwError "BPRR lost a premise"

-- Executed *inside* the actual nested 'have ... := by' of the replay.
-- Exclude recursive self-references, but keep real .implDetail binders such as __h.
elab "bprrCapture" : tactic => withMainContext do
  let mut xs := #[]
  for d in ← getLCtx do
    if !d.isAuxDecl then xs := xs.push d.toExpr
  let p ← instantiateMVars (← mkForallFVars xs (← getMainTarget) (usedLetOnly := false))
  unless ← isProp p do throwError "BPRR unsupported_non_prop"
  if p.hasFVar || p.hasExprMVar || p.hasSorry then throwError "BPRR open context"
  discard <| mkAuxDefinition `BprrScope.contextual (mkSort .zero) p (compile := false)
  -- Only the two known, non-synthetic holes in the *replay* may be admitted.
  (← getMainGoal).assign (← mkSorry (← getMainTarget) false)

def vacuity : Expr → Expr
  | .forallE n t b k => .forallE n t (vacuity b) k
  | .letE n t v b nd => .letE n t v (vacuity b) nd
  | .mdata _ b => vacuity b
  | _ => mkConst ``False

def target (ci : ConstantInfo) (mode : Name) : MetaM Expr := do
  let some replay := ci.value? | throwError "BPRR missing declaration"
  unless replay.hasNonSyntheticSorry do throwError "BPRR missing input placeholder"
  if mode == `vacuous then
    return vacuity ci.type
  if mode == `whole then
    unless ← isProp ci.type do throwError "BPRR unsupported_non_prop"
    let p := ci.type.instantiateLevelParams ci.levelParams (ci.levelParams.map fun _ => .zero)
    return mkNot p
  if replay.hasSyntheticSorry || (← collectAxioms ci.name).any (fun a => a != ``sorryAx && !allowed a)
    then throwError "BPRR invalid prefix"
  let ctx ← getConstInfo `BprrScope.contextual
  let some value := ctx.value? | throwError "BPRR missing context"
  unless (← collectAxioms ctx.name).all allowed do throwError "BPRR invalid context"
  return if mode == `probe then value else mkNot value

-- First occurrence gives a canonical order independent of declaration order.
-- Compute it after dropping the conclusion in vacuity mode.
def survivingParams (p : Expr) : List Name :=
  (collectLevelParams {} p).params.toList

elab "bprrTarget% " goal:ident mode:ident : term => do
  let ci ← getConstInfo (← resolveGlobalConstNoOverload goal)
  let p ← target ci mode.getId
  let params := survivingParams p
  return p.instantiateLevelParams params (← params.mapM fun _ => mkFreshLevelMVar)

-- Preserve declaration binder names for replay of an existing contradiction.
elab "bprrIntros" : tactic => liftMetaTactic fun g => do
  let (_, next) ← g.introNP (getIntrosSize (← g.getType))
  return [next]

-- Do not trust printed messages alone. Check both the exported declaration
-- (including any section variables) and the full transitive axiom closure.
elab "#bprrCheck " goal:ident mode:ident cert:ident : command => liftTermElabM do
  let ci ← getConstInfo (← resolveGlobalConstNoOverload goal)
  let proof ← getConstInfo (← resolveGlobalConstNoOverload cert)
  let expected ← target ci mode.getId
  let params := survivingParams expected
  let actual := survivingParams proof.type
  -- Allow bijective renaming only, never a specialization or a merged universe.
  unless params.length == actual.length &&
      proof.type == expected.instantiateLevelParams params (actual.map mkLevelParam) do
    throwError "BPRR changed certificate type"
  unless (← collectAxioms proof.name).all allowed do throwError "BPRR unexpected axiom"

end BprrScope
