import Lean

/- The driver imports this module in a fresh process, takes a snapshot immediately
   after imports, then supplies the trusted declarations and the proof as data. -/
namespace BprrV2
open Lean Meta Elab Command

universe u

def ConclTag (α : Sort u) : Sort u := α

/-- A type-valued definition carrying an obligation without assuming its truth. -/
def Expected (α : Sort u) : Sort u := α

def allowedAxiom (a : Name) : Bool :=
  [``propext, ``Classical.choice, ``Quot.sound].contains a

private def target (ci : ConstantInfo) : Expr :=
  if let some e := ci.value? then
    if e.isAppOfArity ``Expected 1 then e.appArg! else ci.type
  else ci.type

private def info (id : Syntax) : TermElabM ConstantInfo := do
  -- Look up exact environment keys such as _root_.M14Goal and _root_.M14Claim.
  -- Open declarations, aliases and the current namespace have no authority.
  getConstInfo (removeRoot id.getId)

private initialize nonceRef : IO.Ref (Option String) ← IO.mkRef none

elab "#bprrNonce " n:str : command => do
  unless (← nonceRef.get).isNone && n.getString.length == 32 do
    throwError "BPRR_INVALID_NONCE"
  nonceRef.set (some n.getString)

private def nonce : CoreM Json := do
  let some n ← nonceRef.get | throwError "BPRR_MISSING_NONCE"
  return toJson n

-- A user's declaration may share a name with a wrapper from another run.
private initialize harnessDeclsRef : IO.Ref NameSet ← IO.mkRef {}
private initialize headerMarkedRef : IO.Ref Bool ← IO.mkRef false

private def isHarnessDecl (n : Name) : CoreM Bool := do
  return (← harnessDeclsRef.get).contains n

private initialize headerDeclsRef : IO.Ref (Std.HashMap Name ConstantInfo) ← IO.mkRef {}

private def recordExpected (ci : ConstantInfo) : CoreM Unit := do
  if (← headerMarkedRef.get) && !(← headerDeclsRef.get).contains ci.name &&
      ci.value?.any (·.isAppOfArity ``Expected 1) then
    harnessDeclsRef.modify (·.insert ci.name)

/-- A candidate is a single type expression, never a sequence of commands. -/
elab "bprrCandidate% " script:str : term => do
  let .ok stx := Parser.runParserCategory (← getEnv) `term script.getString
    | throwError "BPRR_INVALID_CANDIDATE"
  let type ← Term.elabType stx
  if (← headerMarkedRef.get) && (← Term.getDeclName?) == some `M14Claim then
    harnessDeclsRef.modify (·.insert `M14Claim)
  return type

private def checkClosed (e : Expr) : CoreM Unit := do
  if e.hasFVar || e.hasMVar || e.hasLooseBVars then throwError "BPRR_OPEN_TERM"
  if e.hasSorry || e.hasSyntheticSorry then throwError "BPRR_SORRY"

/-- Canonicalize binder names and level names only. Expr's ordinary BEq ignores
    BinderInfo, which is significant for the manifest. -/
private def canonical (e : Expr) (params : List Name) : CoreM Expr := do
  let levels := (List.range params.length).map fun i => mkLevelParam (.num `u i)
  Core.transform (e.instantiateLevelParams params levels) (post := fun ex =>
    return .done <| match ex with
    | .forallE _ d b k => .forallE .anonymous d b k
    | .lam _ d b k => .lam .anonymous d b k
    | .letE _ t v b nd => .letE .anonymous t v b nd
    | .mdata _ b => b
    | _ => ex)

private def exactType (a b : Expr) (ps qs : List Name) : CoreM Bool := do
  if ps.length != qs.length then return false
  return ExprStructEq.mk (← canonical a ps) == ExprStructEq.mk (← canonical b qs)

private def reprExpr (e : Expr) (ps : List Name) : CoreM String := do
  return reprStr (ps.length, ← canonical e ps)

private def noTag (e : Expr) : MetaM Unit := do
  if e.getUsedConstants.contains ``ConclTag then
    throwError "BPRR_UNKNOWN_SCOPE: duplicate or misplaced tag"

/-- The first component ends in False. The second transports the conclusion
    under the same binders so that even a dependent conclusion is closed. -/
private def splitBoundary : Expr → MetaM (Expr × Expr)
  | .forallE n t b k => do
    noTag t
    let (p, c) ← splitBoundary b
    return (.forallE n t p k, .forallE n t c k)
  | .letE n t v b nd => do
    noTag t
    noTag v
    let (p, c) ← splitBoundary b
    return (.letE n t v p nd, .letE n t v c nd)
  | .mdata m b => do
    let (p, c) ← splitBoundary b
    return (.mdata m p, .mdata m c)
  | e => do
    unless e.isAppOfArity ``ConclTag 1 do
      throwError "BPRR_UNKNOWN_SCOPE: missing terminal tag"
    -- Only a duplicate-tag scan. The telescope walk stops here.
    noTag e.appArg!
    return (mkConst ``False, e.appArg!)

/-- Convert the already separated prefix into dependent existential witnesses.
    Local declarations keep the types of later binders well scoped. -/
private def inhabit (e : Expr) (xs : Array Expr := #[]) : MetaM Expr :=
  match e with
  | .forallE n t b _ => withLocalDeclD n (t.instantiateRev xs) fun x => do
    let body ← inhabit b (xs.push x)
    mkAppM ``Exists #[← mkLambdaFVars #[x] body]
  | .letE n t v b _ => withLetDecl n (t.instantiateRev xs) (v.instantiateRev xs) fun x => do
    mkLetFVars #[x] (← inhabit b (xs.push x)) (usedLetOnly := false)
  | .mdata m b => return .mdata m (← inhabit b xs)
  | _ => return mkConst ``True

elab "bprrVacuityTarget% " d:ident : term => do
  return (← splitBoundary (target (← info d))).1

elab "bprrInhabitTarget% " d:ident : term => do
  inhabit (← splitBoundary (target (← info d))).1

elab "#bprrCheckBoundary " d:ident p:ident c:ident : command => liftTermElabM do
  let original ← info d
  let tagged := target original
  let (premises, conclusion) ← splitBoundary tagged
  let prefixInfo ← info p
  let conclusionInfo ← info c
  for (actual, expected) in [(premises, prefixInfo), (conclusion, conclusionInfo)] do
    noTag (target expected)
    -- Dropping the conclusion may drop levels. Preserve the relative positions
    -- of all surviving parameters in the original declaration's universe vector.
    let used := (collectLevelParams {} actual).params
    let ps := original.levelParams.filter used.contains
    unless ← exactType actual (target expected) ps expected.levelParams do
      throwError "BPRR_UNKNOWN_SCOPE: boundary disagrees with manifest"
  for ci in [original, prefixInfo, conclusionInfo] do
    recordExpected ci
  let receipt := Json.mkObj [("nonce", ← nonce), ("is_prop", toJson (← isProp tagged))]
  IO.eprintln ("BPRR_BOUNDARY_JSON: " ++ receipt.compress)

private def negated (ci : ConstantInfo) (mode : Name) : MetaM Expr := do
  let t := target ci
  unless ← isProp t do throwError "BPRR_UNSUPPORTED_NON_PROP"
  if mode == `specialized_zero && !ci.levelParams.isEmpty then
    return mkNot (t.instantiateLevelParams ci.levelParams (ci.levelParams.map fun _ => .zero))
  let full := if ci.levelParams.isEmpty then `monomorphic else `polymorphic
  unless mode == full || mode == `full do throwError "BPRR_BAD_LEVEL_SCOPE"
  return mkNot t

elab "bprrRefuteTarget% " d:ident mode:ident : term => do
  negated (← info d) mode.getId

private def body? (ci : ConstantInfo) : Option Expr :=
  match ci with
  | .opaqueInfo v => some v.value
  | _ => ci.value?

private def localDecls (env : Environment) : Std.HashMap Name ConstantInfo :=
  env.constants.foldStage2 (fun acc n ci => acc.insert n ci) {}

private initialize baseEnv : IO.Ref (Option Environment) ← IO.mkRef none
private initialize commandTrees : IO.Ref (PersistentArray InfoTree) ← IO.mkRef {}

private def beginWorld : CommandElabM Unit := do
  let env ← getEnv
  unless (localDecls env).isEmpty && (← baseEnv.get).isNone do
    throwError "BPRR_DIRTY_BASE"
  baseEnv.set (some env)

elab "#bprrBegin" : command => beginWorld

elab "#bprrBeginExtract" : command => do
  beginWorld
  modifyInfoState fun s => { s with enabled := true }
  -- Lean 4.15 resets the trees before each top-level command. Capture them
  -- at the end of each command, only in this one-shot extraction process.
  addLinter { run := fun _ => do
    let trees ← getInfoTrees
    commandTrees.modify (· ++ trees) }

elab "#bprrMarkHeader" : command => do
  headerDeclsRef.set (localDecls (← getEnv))
  headerMarkedRef.set true

elab "#bprrHeaderDecls" : command => do
  let names := (← headerDeclsRef.get).toList.map (·.1)
  IO.println ("BPRR_HEADER_DECLS_JSON: " ++ (toJson names).compress)

elab "#bprrFresh " decl:ident : command => do
  if (← getEnv).contains decl.getId || !(← resolveGlobalName decl.getId).isEmpty then
    throwError "BPRR_STALE_ORIGINAL"

-- A partial definition's public entry may be opaque. Its implementation
-- carries the partial flag on the generated _unsafe_rec declaration.
private def partialImpl (env : Environment) (ci : ConstantInfo) : Bool :=
  ci.isPartial || (env.find? (Compiler.mkUnsafeRecName ci.name)).any ConstantInfo.isPartial

private def inspectDecl (ci : ConstantInfo) : MetaM Unit := do
  if (Compiler.getImplementedBy? (← getEnv) ci.name).isSome then throwError "BPRR_IMPLEMENTED_BY"
  match ci with
  | .opaqueInfo .. => throwError "BPRR_OPAQUE {ci.name}"
  | .axiomInfo .. => throwError "BPRR_FOREIGN_AXIOM {ci.name}"
  | _ => pure ()
  checkClosed ci.type
  if let some value := body? ci then checkClosed value
  unless (← collectAxioms ci.name).all allowedAxiom do
    throwError "BPRR_UNTRUSTED_AXIOM {ci.name}"

/-- Replay the complete local delta against the immutable import snapshot.
    Lean 4.15 skips unsafe and partial entries in Environment.replay. -/
private def replayAll : MetaM Nat := do
  let some base ← baseEnv.get | throwError "BPRR_MISSING_BASE"
  let added := localDecls (← getEnv)
  let entries := added.toList
  if let some (n, _) := entries.find? (·.2.isPartial) then throwError "BPRR_PARTIAL {n}"
  if let some (n, _) := entries.find? (·.2.isUnsafe) then throwError "BPRR_UNSAFE {n}"
  for (_, ci) in entries do inspectDecl ci
  let clean ← base.replay added
  for (n, _) in entries do
    unless clean.contains n && !base.contains n do throwError "BPRR_MISSING_REPLAY {n}"
  return added.size

-- Expr.getUsedConstants alone omits the structure named by a projection.
private def edges (e : Expr) : MetaM NameSet := do
  let visit : StateT NameSet MetaM Unit := e.forEach fun ex => do
    match ex with
    | .proj n .. | .const n .. => modify (·.insert n)
    | _ => pure ()
  return (← visit.run {}).2

private def localEdges (ci : ConstantInfo) : MetaM NameSet := do
  let mut deps := ci.getUsedConstantsAsSet ++ (← edges ci.type)
  if let some v := body? ci then deps := deps ++ (← edges v)
  return deps ++ .ofList ci.all

/-- Follow raw kernel references through local declarations, retaining imported
    leaves and every local member of a recursive declaration block. -/
private def transitiveDeps (e : Expr) : MetaM NameSet := do
  let locals := localDecls (← getEnv)
  let mut seen : NameSet := {}
  let mut todo := (← edges e).toList
  while !todo.isEmpty do
    let n := todo.head!
    todo := todo.tail!
    if seen.contains n || (← isHarnessDecl n) then continue
    seen := seen.insert n
    let some ci := locals[n]? | continue
    todo := (← localEdges ci).toList ++ todo
  return seen

/-- Match the declaration's resolved constant binder, never a textual occurrence
    in another command. A shadowing local binder is an fvar. -/
private def commandEdges (decl : Name) : MetaM NameSet := do
  for tree in (← commandTrees.get) do
    let defines := tree.foldInfo (init := false) fun _ info found =>
      match info with
      | .ofTermInfo ti => found || (ti.isBinder && ti.expr.isConstOf decl)
      | _ => found
    if defines then
      let names := tree.foldInfo (init := ({} : NameSet)) fun _ info names =>
        match info with
        | .ofTermInfo ti => names ++ ti.expr.getUsedConstantsAsSet
        | _ => names
      return names.erase decl
  return {}

/-- An erased ascription may name a header alias or occur inside one. Follow
    only reachable header commands, independently of the raw kernel roots. -/
private def resolvedSourceEdges (decl : Name) (raw : NameSet) : MetaM NameSet := do
  if (← commandTrees.get).isEmpty then return {}
  let header ← headerDeclsRef.get
  let mut resolved ← commandEdges decl
  let mut todo := (raw ++ resolved).toList
  let mut seen : NameSet := {}
  while !todo.isEmpty do
    let n := todo.head!
    todo := todo.tail!
    let some ci := header[n]? | continue
    if seen.contains n then continue
    seen := seen.insert n
    let deps := (← commandEdges n) ++ (← localEdges ci)
    resolved := resolved ++ deps
    todo := deps.toList ++ todo
  return resolved.erase decl

/-- Substitute local bindings without reducing recursors or erasing equality witnesses. -/
private def betaZetaLetFun (e : Expr) : CoreM Expr :=
  Core.transform e (post := fun e => do
    let e := e.consumeMData
    if let .letE _ _ v b _ := e then return .visit (b.instantiate1 v)
    if e.isAppOf ``letFun && e.getAppNumArgs >= 4 then
      -- @letFun α β v f reduces to f v, including under another application.
      let args := e.getAppArgs
      return .visit (mkAppN (mkApp args[3]! args[2]!) (args.extract 4 args.size))
    if e.isHeadBetaTarget then return .visit e.headBeta
    return .done e)

/-- Diagnostic source edges after administrative reductions. These are distinct
    from both raw replay dependencies and the L5 genuine-use check. -/
private def sourceEdges (value : Expr) : MetaM NameSet := do
  edges (← betaZetaLetFun value)

-- These are L5-only observations of proof witnesses, never kernel conversions.
private def exposeWitness (e : Expr) : MetaM Expr := do
  let mut e := e.consumeMData
  for _ in [:16] do
    let .const n us := e.getAppFn | break
    if n == ``Eq.symm || n == ``Eq.trans then return e
    if e.isAppOfArity ``Classical.choice 2 then
      let w := e.appArg!.consumeMData
      if w.isAppOfArity ``Nonempty.intro 2 then
        e := w.appArg!.consumeMData
        continue
    let some (.thmInfo t) := (← getEnv).find? n | break
    e := ((t.value.instantiateLevelParams t.levelParams us).beta e.getAppArgs).consumeMData
  whnf e

private def evalPropEq (eqProof : Expr) (forward : Bool) (fuel : Nat) : MetaM (Option Expr) := do
  let fuel + 1 := fuel | return none
  let h ← exposeWitness eqProof
  if h.isAppOfArity ``Eq.refl 2 then
    return some (.lam `x h.appFn!.appArg! (.bvar 0) .default)
  if h.isAppOfArity ``propext 3 then
    let iff ← exposeWitness h.appArg!
    if iff.isAppOfArity ``Iff.intro 4 then
      return some iff.getAppArgs[if forward then 2 else 3]!
  if h.isAppOfArity ``Eq.symm 4 then
    return ← evalPropEq h.appArg! (!forward) fuel
  if h.isAppOfArity ``Eq.trans 6 then
    let args := h.getAppArgs
    let some f1 ← evalPropEq args[4]! forward fuel | return none
    let some f2 ← evalPropEq args[5]! forward fuel | return none
    let (first, second) := if forward then (f1, f2) else (f2, f1)
    let body := second.beta #[first.beta #[.bvar 0]]
    return some (.lam `x args[if forward then 1 else 3]! body .default)
  return none

private def isEqRecWrapper (n : Name) : Bool :=
  [``Eq.ndrec, ``Eq.subst, ``Eq.recOn, ``Eq.ndrecOn].contains n

private def unwrapWitness (e : Expr) : MetaM TransformStep := do
  let .const n _ := e.getAppFn | return .done e
  let args := e.getAppArgs
  if n == ``Classical.choice && args.size >= 2 then
    let h ← exposeWitness args[1]!
    if h.isAppOfArity ``Nonempty.intro 2 then
      return .done (h.appArg!.beta (args.extract 2 args.size))
  if ((n == ``Eq.mp || n == ``Eq.mpr) && args.size >= 3) || (n == ``cast && args.size >= 4) then
    if let some f ← evalPropEq args[2]! (n != ``Eq.mpr) 16 then
      return .done (f.beta (args.extract 3 args.size))
  if args.size >= 6 && (n == ``Eq.rec || isEqRecWrapper n) then
    -- Only commit the expansion if we can apply the witness. Otherwise K could
    -- erase it before the next pass sees through a helper definition.
    let mut candidate := e
    repeat
      let .const wrapper us := candidate.getAppFn | break
      if !isEqRecWrapper wrapper then break
      let value ← instantiateValueLevelParams (← getConstInfo wrapper) us
      candidate := value.beta candidate.getAppArgs
    let args := candidate.getAppArgs
    unless candidate.isAppOf ``Eq.rec && args.size >= 6 && args[0]! == .sort .zero do
      return .done e
    let identity ← lambdaBoundedTelescope (← whnf args[2]!) 2 fun xs body => do
      return xs.size == 2 && (← whnf body) == xs[0]!
    if identity then
      if let some f ← evalPropEq args[5]! true 16 then
        return .done (f.beta (#[args[3]!] ++ args.extract 6 args.size))
  return .done e

private def hasMarker (markers : Array Expr) (e : Expr) : Bool :=
  markers.any fun marker => e.containsFVar marker.fvarId!

/-- Index each minor by its arity before motive instantiation. This includes
    induction hypotheses but excludes any arguments to the result itself. -/
private def minorArities (r : RecursorVal) : Array (Nat × Nat) := Id.run do
  let mut ty := r.type
  let mut minors := #[]
  for i in [:r.getFirstIndexIdx] do
    if i >= r.getFirstMinorIdx then
      minors := minors.push (i, ty.bindingDomain!.getNumHeadForalls)
    ty := ty.bindingBody!
  return minors

/-- Only the marker occurrences in the result are observed. A discarded subtree
    is represented by True and is never used as a proof or replayed. -/
private def reduceForLiveness (markers : Array Expr) (e : Expr) (fuel : Nat) : MetaM Expr := do
  if !hasMarker markers e then return e
  let fuel + 1 := fuel | return mkConst ``True
  -- Resolve local equality proofs before inspecting transports or allowing K.
  let e ← betaZetaLetFun e
  let e ← Meta.transform e (post := unwrapWitness)
  let reduced ← withCanUnfoldPred (fun _ ci =>
      pure (ci.name != ``Eq.mp && ci.name != ``Eq.mpr && ci.name != ``cast &&
        !isEqRecWrapper ci.name)) do
    Meta.reduce e (explicitOnly := false) (skipTypes := false) (skipProofs := false)
  if !hasMarker markers reduced then return reduced
  let exposed ← Meta.transform reduced (post := unwrapWitness)
  if exposed != reduced then return ← reduceForLiveness markers exposed fuel
  Meta.transform reduced (pre := fun x => do
    if !hasMarker markers x then return .done x
    -- Reducing a function, major or projection operand may unlock another step.
    let next ← whnf x
    if next != x then return .done (← reduceForLiveness markers next fuel)
    let .const fn _ := x.getAppFn | return .continue
    let args := x.getAppArgs
    let (majorIdx, minors) ← match (← getEnv).find? fn with
      | some (.recInfo r) => pure (r.getMajorIdx, minorArities r)
      | some (.quotInfo {kind := .lift, ..}) => pure (5, #[(3, 1)])
      | some (.quotInfo {kind := .ind, ..}) => pure (4, #[(3, 1)])
      | _ => return .continue
    -- False.rec has no branches. Its major is essential.
    if minors.isEmpty || args.size <= majorIdx then return .continue
    let major ← reduceForLiveness markers args[majorIdx]! fuel
    let usesMajor := hasMarker markers major
    if usesMajor && fn == ``Eq.rec then
      let dependent ← lambdaBoundedTelescope args[2]! 2 fun xs body =>
        pure (xs.size != 2 || hasMarker xs body)
      if dependent then return .done x
    let trailing := args.extract (majorIdx + 1) args.size
    for (i, arity) in minors do
      let minor := args[i]!
      let live ← forallBoundedTelescope (← inferType minor) (some arity) fun fields _ => do
        let watched := if usesMajor then markers ++ fields else markers
        let branch := mkAppN (mkAppN minor fields) trailing
        return hasMarker watched (← reduceForLiveness watched branch fuel)
      if live then return .done x
    return .done (mkConst ``True))

/-- L5 probes one repair at a time. Protect each universe instantiation with a
    fresh, correctly typed local so normalization cannot unfold the repair.
    The checked value is closed, hence only these markers can survive as fvars. -/
private def liveEdges (value : Expr) (repair : Name) : MetaM NameSet := do
  let visit : StateT (Array Expr) MetaM Unit := value.forEach fun e => do
    if e.isConstOf repair && !(← get).contains e then modify (·.push e)
  let (_, refs) ← visit.run #[]
  if refs.isEmpty then return {}
  withLocalDeclsD (refs.map fun c => (repair, fun _ => inferType c)) fun markers => do
    let marked := value.replace fun e =>
      if e.isConstOf repair then (refs.indexOf? e).bind fun i => markers[i.val]? else none
    -- Lean 4.15 controls beta, zeta, iota and projection reduction via Meta.Config.
    -- Full transparency also reduces letFun and theorem-valued projections.
    let reduced ← withConfig (fun cfg => { cfg with
        transparency := .all, beta := true, zeta := true, iota := true, proj := .yesWithDelta }) do
      reduceForLiveness markers marked 64
    return if hasMarker markers reduced then .ofList [repair] else {}

private def kind (env : Environment) (prop : Bool) : ConstantInfo → String
  | .thmInfo .. => "theorem_prop"
  | .defnInfo .. => if prop then "def_prop" else "def_data"
  | .axiomInfo .. => "axiom"
  | .inductInfo i => if isStructure env i.name then "structure" else "inductive"
  | .opaqueInfo .. => "opaque"
  | .ctorInfo .. => "ctor"
  | .recInfo .. => "recursor"
  | .quotInfo .. => "quot"

/-- Collect local definitions transitively. The target and the body get separate
    closures so a proof-only helper cannot hide a same-target contradiction. -/
private def localContext (e : Expr) : MetaM Json := do
  let localMap := localDecls (← getEnv)
  let mut entries := []
  for n in (← transitiveDeps e).toList do
    let some ci := localMap[n]? | continue
    let body ← (body? ci).mapM fun v => reprExpr v ci.levelParams
    let k := kind (← getEnv) (← isProp ci.type) ci
    entries := (toString n, toJson (k, ← reprExpr ci.type ci.levelParams, body)) :: entries
  return Json.mkObj entries

/-- Snapshot the trusted root before elaborating either a claim or a proof.
    The driver hashes this independently of the final replay receipt. -/
elab "#bprrTarget" : command => liftTermElabM do
  unless (← getCurrNamespace).isAnonymous do throwError "BPRR_TARGET_MISMATCH"
  let orig ← getConstInfo (removeRoot `_root_.M14Goal)
  recordExpected orig
  let receipt := Json.mkObj [
    ("nonce", ← nonce), ("target_repr", toJson (← reprExpr (target orig) orig.levelParams)),
    ("target_context", ← localContext (target orig))]
  IO.eprintln ("BPRR_TARGET_JSON: " ++ receipt.compress)

/-- A closed expression crosses process boundaries as data. Universe parameters
    are positional. No identifier resolution, notation or typeclass search runs
    when decoding. There are no constructors for holes or free variables. -/
private inductive StoredLevel where
  | zero
  | succ (l : StoredLevel)
  | max (l r : StoredLevel)
  | imax (l r : StoredLevel)
  | param (index : Nat)
  deriving ToJson, FromJson

private def storeLevel (ps : List Name) : Level → Except String StoredLevel
  | .zero => pure .zero
  | .succ l => return .succ (← storeLevel ps l)
  | .max l r => return .max (← storeLevel ps l) (← storeLevel ps r)
  | .imax l r => return .imax (← storeLevel ps l) (← storeLevel ps r)
  | .param n => return .param (ps.indexOf n)
  | .mvar .. => throw "open universe"

private def loadLevel (ps : List Name) : StoredLevel → Except String Level
  | .zero => pure .zero
  | .succ l => return .succ (← loadLevel ps l)
  | .max l r => return .max (← loadLevel ps l) (← loadLevel ps r)
  | .imax l r => return .imax (← loadLevel ps l) (← loadLevel ps r)
  | .param i => do
    let some n := ps[i]? | throw "unknown universe"
    return .param n

private inductive StoredExpr where
  | var (index : Nat)
  | sort (level : StoredLevel)
  | const (name : Name) (levels : List StoredLevel)
  | nat (value : Nat)
  | str (value : String)
  | app (fn arg : StoredExpr)
  | binder (lambda : Bool) (kind : Nat) (domain body : StoredExpr)
  | letE (type value body : StoredExpr) (nondep : Bool)
  | proj (name : Name) (index : Nat) (body : StoredExpr)
  deriving ToJson, FromJson

private def kinds : List BinderInfo := [.default, .implicit, .strictImplicit, .instImplicit]

private def storeExpr (ps : List Name) : Expr → Except String StoredExpr
  | .bvar i => pure (.var i)
  | .sort l => return .sort (← storeLevel ps l)
  | .const n ls => return .const n (← ls.mapM (storeLevel ps))
  | .lit (.natVal v) => pure (.nat v)
  | .lit (.strVal v) => pure (.str v)
  | .app f a => return .app (← storeExpr ps f) (← storeExpr ps a)
  | .lam _ d b k => return .binder true (kinds.indexOf k) (← storeExpr ps d) (← storeExpr ps b)
  | .forallE _ d b k => return .binder false (kinds.indexOf k) (← storeExpr ps d) (← storeExpr ps b)
  | .letE _ t v b nd => return .letE (← storeExpr ps t) (← storeExpr ps v) (← storeExpr ps b) nd
  | .proj n i b => return .proj n i (← storeExpr ps b)
  | .mdata _ b => storeExpr ps b
  | _ => throw "open term"

private def loadExpr (ps : List Name) : StoredExpr → Except String Expr
  | .var i => pure (.bvar i)
  | .sort l => return .sort (← loadLevel ps l)
  | .const n ls => return .const n (← ls.mapM (loadLevel ps))
  | .nat v => pure (.lit (.natVal v))
  | .str v => pure (.lit (.strVal v))
  | .app f a => return .app (← loadExpr ps f) (← loadExpr ps a)
  | .binder lam i d b => do
    let some kind := kinds[i]? | throw "unknown binder"
    let mk := if lam then Expr.lam else Expr.forallE
    return mk .anonymous (← loadExpr ps d) (← loadExpr ps b) kind
  | .letE t v b nd => return .letE .anonymous (← loadExpr ps t) (← loadExpr ps v) (← loadExpr ps b) nd
  | .proj n i b => return .proj n i (← loadExpr ps b)

private def decodeStored (ps : List Name) (data : String) : Except String Expr := do
  let (arity, expr) ← fromJson? (α := Nat × StoredExpr) (← Json.parse data)
  unless arity == ps.length do throw "universe arity mismatch"
  loadExpr ps expr

private def encodeStored (ps : List Name) (value : Expr) : CoreM String := do
  let .ok tree := storeExpr ps value | throwError "BPRR_OPEN_TERM"
  let data := (toJson (ps.length, tree)).compress
  let .ok checked := decodeStored ps data | throwError "BPRR_INVALID_ENCODING"
  unless ← exactType checked value ps ps do throwError "BPRR_LOSSY_ENCODING"
  return data


private def identityFields (ci : ConstantInfo) (goal : Expr) (params : List Name)
    (specialized := false) : MetaM (List (String × Json)) := do
  let identity := [
    ("decl_kind", toJson (kind (← getEnv) (← isProp ci.type) ci)),
    ("target_repr", toJson (← reprExpr goal params)),
    ("target_context", ← localContext goal)]
  -- Constructors and inductives have a target but no stored definition body.
  let some value := ci.value? | return identity
  let scope := if specialized then "specialized_zero" else
    if params.isEmpty then "monomorphic" else "polymorphic"
  return identity ++ [
    ("body_repr", toJson (← reprExpr value ci.levelParams)),
    ("body_context", ← localContext value),
    ("level_scope", toJson scope)]

private def certify (orig cert : ConstantInfo) (expected : Expr) (mode : Name)
    (repair : Option Name := none) (parents : Array Name := #[]) : MetaM Unit := do
  let specialized := mode == `specialized_zero
  let ps := if specialized then [] else orig.levelParams
  unless ← exactType expected cert.type ps cert.levelParams do throwError "BPRR_TARGET_MISMATCH"
  let some value := cert.value? | throwError "BPRR_NO_VALUE"
  unless (localDecls (← getEnv)).contains cert.name do throwError "BPRR_STALE_CERTIFICATE"
  let count ← replayAll
  let used ← edges value
  let deps : NameSet := ((← transitiveDeps cert.type) ++ (← transitiveDeps value)).erase cert.name
  let live ← match repair with
    | some n => liveEdges value n
    | none => pure {}
  -- Inspect the actual declarations replayed alongside the child. Rechecking
  -- an isolated source prefix would miss changes to its elaboration context.
  let locals := localDecls (← getEnv)
  let mut predecessors := []
  let mut identities := []
  let requested : NameSet := .ofList parents.toList
  let source ← resolvedSourceEdges cert.name deps
  for n in (deps ++ requested ++ source).toList do
    if (← isHarnessDecl n) || n == cert.name then continue
    let some ci := locals[n]? | do
      if requested.contains n then throwError "BPRR_MISSING_PARENT {n}"
      continue
    let fields ← identityFields ci ci.type ci.levelParams
    let entry := (toString n, Json.mkObj fields)
    identities := entry :: identities
    if requested.contains n then predecessors := entry :: predecessors
  let identity ← identityFields cert (target orig) orig.levelParams specialized
  let receipt := Json.mkObj (identity ++ [
    ("nonce", ← nonce),
    ("predecessors", Json.mkObj predecessors),
    ("local_identities", Json.mkObj identities),
    ("stored_term", toJson (← encodeStored cert.levelParams value)),
    ("level_params", toJson (orig.levelParams.map toString)),
    ("replayed", toJson count),
    ("is_prop", toJson (← isProp (target orig))),
    ("axioms", toJson ((← collectAxioms cert.name).map toString)),
    ("value_dependencies", toJson used.toList),
    ("live_dependencies", toJson live.toList),
    ("dependencies", toJson deps.toList)])
  IO.eprintln ("BPRR_REPLAY_JSON: " ++ receipt.compress)

syntax "#bprrCheckPos " ident ident (" using " ident)? : command
elab_rules : command
  | `(#bprrCheckPos $goal $cert $[using $repair]?) => liftTermElabM do
    let orig ← info goal
    certify orig (← info cert) (target orig) `full (repair.map fun id => removeRoot id.getId)

elab "#bprrCheckRefute " goal:ident cert:ident mode:ident : command => liftTermElabM do
  let orig ← info goal
  if let some claim := (← getEnv).find? `M14Claim then recordExpected claim
  certify orig (← info cert) (← negated orig mode.getId) mode.getId

private def insertTerm (name : Name) (ci : ConstantInfo) (value : Expr)
    (asDefinition := false) : TermElabM Unit := do
  checkClosed value
  let type := target ci
  let levelParams := ci.levelParams
  if !asDefinition && (← isProp type) then
    addDecl (.thmDecl { name, type, levelParams, value })
  else
    addDecl (.defnDecl { name, type, levelParams, value, hints := .opaque, safety := .safe })

/-- A proof is parsed as exactly one term. It cannot append another command. -/
elab "#bprrProve " goal:ident cert:ident script:str : command => liftTermElabM do
  let ci ← info goal
  let .ok stx := Parser.runParserCategory (← getEnv) `term script.getString
    | throwError "BPRR_INVALID_PROOF_TERM"
  let value ← Term.elabTermAndSynthesize stx (some (target ci))
  insertTerm cert.getId ci value
  harnessDeclsRef.modify (·.insert cert.getId)

/-- Elaborate the explicit stored expression without the target as a hint.
    Only kernel insertion decides conversion to the authorized target. -/
elab "#bprrReplayStoredTerm " goal:ident "[" parents:ident,* "]" k:ident term:term : command =>
  liftTermElabM do
    let ci ← info goal
    if (term.raw.find? (·.isOfKind ``Lean.Parser.Term.byTactic)).isSome then
      throwError "BPRR_STORED_TACTIC"
    let value ← if let some data := term.raw.isStrLit? then do
      let .ok value := decodeStored ci.levelParams data | throwError "BPRR_INVALID_ENCODING"
      pure value
    else Term.elabTermAndSynthesize term none
    insertTerm `BprrV2.stored ci value (k.getId == `def_prop)
    harnessDeclsRef.modify (·.insert `BprrV2.stored)
    certify ci (← getConstInfo `BprrV2.stored) (target ci) `full
      (parents := parents.getElems.map fun id => removeRoot id.getId)

private def valueEdges (ci : ConstantInfo) : MetaM NameSet := do
  let env ← getEnv
  let mut names : NameSet := .ofList ci.all
  if let some e := body? ci then names := names ++ (← sourceEdges e)
  let inductives := match ci with
    | .inductInfo i => i.all
    | .ctorInfo c => (env.find? c.induct).map ConstantInfo.all |>.getD [c.induct]
    | .recInfo r => r.all
    | _ => []
  for n in inductives do
    if let some (.inductInfo i) := env.find? n then
      names := names ++ .ofList (n :: mkRecName n :: i.ctors)
  if let .recInfo r := ci then
    for rule in r.rules do names := names ++ (← edges rule.rhs)
  -- Only registered equations imply ownership here. Dotted names can be user declarations.
  for (n, _) in (localDecls env).toList do
    if (← isEqnThm? n) == some ci.name then
      names := names.insert n
  if let .inductInfo i := ci then
    if let some info := getStructureInfo? env i.name then
      for field in info.fieldInfo do names := names.insert field.projFn
    for n in [mkRecName i.name, mkRecOnName i.name, mkCasesOnName i.name,
              i.name ++ `noConfusion, i.name ++ `noConfusionType, mkBelowName i.name,
              mkIBelowName i.name, mkBRecOnName i.name, mkBInductionOnName i.name,
              i.name ++ `elim] do
      if env.contains n then names := names.insert n
    for ctor in i.ctors do
      for suffix in [`sizeOf_spec, `inj, `injEq] do
        let n := ctor ++ suffix
        if env.contains n then names := names.insert n
  if let .defnInfo _ := ci then
    -- Lean 4.15 records compilation stages outside the definition's kernel body.
    for n in [ci.name ++ `_cstage1, ci.name ++ `_cstage2] do
      if let some (.defnInfo { safety := .unsafe, hints := .opaque, .. }) := env.find? n then
        names := names.insert n
    let mut candidates := #[Name.str ci.name unfoldThmSuffix, Name.str ci.name eqUnfoldThmSuffix]
    if env.contains (.str ci.name eqn1ThmSuffix) then
      -- Lean 4.15 registers pre-existing eq_1, eq_2, ... by name during lookup.
      -- Check ownership against the registry from before that lookup.
      if let some eqns ← withoutModifyingEnv (getEqnsFor? ci.name) then
        candidates := candidates ++ eqns
    for n in candidates do
      if (← isEqnThm? n) == some ci.name then
        names := names.insert n
      else if let some (.thmInfo t) := env.find? n then
        let ownsLhs ← forallTelescope t.type fun _ body => do
          let some (_, lhs, _) := body.eq? | return false
          return lhs.isAppOf ci.name
        if ownsLhs then names := names.insert n
  return names.erase ci.name

elab "#bprrDeps " decl:ident : command => liftTermElabM do
  let ci ← info decl
  let env ← getEnv
  let n := ci.name
  let prop ← isProp ci.type
  let types ← edges ci.type
  let values ← valueEdges ci
  let raw : NameSet := ((← (body? ci).mapM fun v => edges v).getD {}).erase n
  let trans : NameSet := ((← transitiveDeps ci.type) ++
    (← (body? ci).mapM fun v => transitiveDeps v).getD {}).erase n
  let resolved ← resolvedSourceEdges n trans
  let header ← headerDeclsRef.get
  let locals := localDecls env
  let inSource := fun d => locals.contains d && !header.contains d
  let direct := types ++ values ++ raw ++ resolved
  let allDeps := (direct ++ trans).erase n
  -- Dependencies inherited only through a prelude declaration can change
  -- when that declaration is replaced. Its current graph supplies those edges.
  let indirect := allDeps.toList.filter fun d => !direct.contains d && !header.contains d
  let external := allDeps.toList.filter fun d => (env.getModuleIdxFor? d).isSome
  let headerDeps := allDeps.toList.filter header.contains
  let rawLocal := (raw ++ trans).toList.filter inSource
  let axioms ← collectAxioms n
  let hasSorry := ci.type.hasSorry || ((body? ci).any Expr.hasSorry) || axioms.contains ``sorryAx
  let simpSet ← Meta.getSimpTheorems
  let simp := simpSet.isLemma (.decl n) || simpSet.isLemma (.decl n true true) ||
    simpSet.isDeclToUnfold n || simpSet.toUnfoldThms.contains n
  let red := match ← getReducibilityStatus n with
    | .semireducible => "semireducible"
    | .irreducible => "irreducible"
    | .reducible => "reducible"
  let attrs := [
    ("is_simp", toJson simp), ("is_rfl_theorem", toJson (← Meta.isRflTheorem n)),
    ("is_instance", toJson (← isInstance n)), ("instance_priority", toJson (← getInstancePriority? n)),
    ("reducibility", toJson red), ("unfold", toJson (simpSet.isDeclToUnfold n)),
    ("unfold_eqns", toJson (simpSet.toUnfoldThms.find? n)),
    ("imports", toJson (env.imports.map (·.module))), ("options", toJson (toString (← getOptions)))]
  let body ← (body? ci).mapM fun v => reprExpr v ci.levelParams
  let record := Json.mkObj (attrs ++ [
    ("decl_name", toJson n), ("decl_kind", toJson (kind env prop ci)), ("is_prop", toJson prop),
    ("level_params", toJson ci.levelParams), ("type_edges", toJson types.toList),
    ("value_edges", toJson values.toList), ("raw_value_edges", toJson rawLocal),
    ("header_decls", toJson (header.toList.map (·.1))),
    ("header_deps", toJson headerDeps), ("source_edges", toJson (resolved.toList.filter inSource)),
    ("external_deps", toJson external), ("indirect_deps", toJson indirect),
    ("axioms", toJson axioms), ("has_sorry", toJson hasSorry),
    ("is_unsafe", toJson ci.isUnsafe), ("is_partial", toJson (partialImpl env ci)),
    ("type_repr", toJson (← reprExpr ci.type ci.levelParams)), ("body_repr", toJson body),
    ("env_repr", toJson (Json.mkObj attrs).compress)])
  IO.println ("BPRR_DEPS_JSON: " ++ record.compress)

end BprrV2
