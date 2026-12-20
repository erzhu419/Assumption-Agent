import Lean

/-! Private, structural extraction only. All declarations come from the imported kernel
environment. No proof search, source parser or witness generator participates in the scan. -/
namespace BprrM3Extract
open Lean Meta

def isNonAmbientModule (s : String) : Bool :=
  s.startsWith "Mathlib." && !s.startsWith "Mathlib.Init."

def isNonAmbient (env : Environment) (c : Name) : Bool :=
  match env.getModuleIdxFor? c with
  | none => false
  | some idx => isNonAmbientModule env.header.moduleNames[idx.toNat]!.toString

def isAuxName (n : Name) : Bool :=
  let s := n.toString
  let contains := fun pat => (s.splitOn pat).length > 1
  contains "._" || contains ".match_" || contains ".proof_"
  || contains ".eq_" || s.endsWith ".rec" || s.endsWith ".recOn"
  || s.startsWith "_" || n.isInternal

def isCleanThmName (n : Name) : Bool := !isPrivateName n && !isAuxName n

def classifyStratum (modStr : String) : String := Id.run do
  let groups := [
    ("S1", ["Algebra", "GroupTheory"]),
    ("S2", ["RingTheory", "FieldTheory", "AlgebraicGeometry"]),
    ("S3", ["NumberTheory", "Data.Nat", "Data.Int", "Data.Rat", "Data.ZMod",
      "Combinatorics", "Data.Finset", "Data.Fintype", "Data.Multiset", "Data.List",
      "Data.Vector", "Data.Array"]),
    ("S4", ["Order"]),
    ("S5", ["LinearAlgebra", "Geometry", "Data.Matrix", "Data.Polynomial",
      "Data.MvPolynomial", "Data.Finsupp"]),
    ("S6", ["Analysis", "Data.Real", "Data.Complex", "Data.NNReal", "Data.ENNReal"]),
    ("S7", ["MeasureTheory", "Probability"]),
    ("S8", ["Topology", "Data.Set", "SetTheory"])]
  for (id, group) in groups do
    for child in group do
      let p := "Mathlib." ++ child
      if modStr == p || modStr.startsWith (p ++ ".") then return id
  return "Other"

-- This is the independent target identity used by BprrV2.reprExpr. In particular,
-- the parameter order here is the declaration's own order, not first occurrence.
private def canonical (e : Expr) (params : List Name) : CoreM Expr := do
  let levels := (List.range params.length).map fun i => mkLevelParam (.num `u i)
  Core.transform (e.instantiateLevelParams params levels) (post := fun ex =>
    return .done <| match ex with
    | .forallE _ d b k => .forallE .anonymous d b k
    | .lam _ d b k => .lam .anonymous d b k
    | .letE _ t v b nd => .letE .anonymous t v b nd
    | .mdata _ b => b
    | _ => ex)

def targetRepr (ci : ConstantInfo) : MetaM String := do
  return reprStr (ci.levelParams.length, ← canonical ci.type ci.levelParams)

private def binderTag : BinderInfo → String
  | .default => "default"
  | .implicit => "implicit"
  | .strictImplicit => "strictImplicit"
  | .instImplicit => "instImplicit"

-- Visit levels in the emitted tree. An erased argument cannot consume an index.
private structure NormState where
  levels : Array Name := #[]
  -- Intern by normalized contents, never by an input expression's address.
  nodes : Array Json := #[]
  ids : Std.HashMap Json Nat := {}
  memo : Std.HashMap (ExprStructEq × Nat) Json := {}

private abbrev NormM := StateT NormState MetaM

private def normLevel : Level → NormM Json
  | .zero => return toJson 0
  | .succ l => return .arr #["succ", ← normLevel l]
  | .max a b => return .arr #["max", ← normLevel a, ← normLevel b]
  | .imax a b => return .arr #["imax", ← normLevel a, ← normLevel b]
  | .param n => do
    let us := (← get).levels
    let i := (us.findIdx? (· == n)).getD us.size
    if i == us.size then modify fun s => { s with levels := us.push n }
    return toJson s!"u_{i}"
  | .mvar _ => throwError "Open universe in kernel statement"

mutual
-- The JSON tree uses postorder node indices. Repeated normalized children
-- reuse an index, regardless of how the original kernel Expr was shared.
private partial def norm (xs : Array Expr) (e : Expr) : NormM Json := do
  if let .mdata _ b := e then return ← norm xs b
  let key := (ExprStructEq.mk e, xs.size)
  if let some ref := (← get).memo[key]? then return ref
  let j ← normNode xs e
  let i ← match (← get).ids[j]? with
    | some i => pure i
    | none => do
      let i := (← get).nodes.size
      modify fun s => { s with nodes := s.nodes.push j, ids := s.ids.insert j i }
      pure i
  let ref := toJson i
  modify fun s => { s with memo := s.memo.insert key ref }
  return ref

private partial def normNode (xs : Array Expr) (e : Expr) : NormM Json := do
  match e with
  | .mdata _ b => normNode xs b
  | .sort u => return .arr #["sort", ← normLevel u]
  | .const n us => return .arr #["const", toJson n.toString, toJson (← us.mapM normLevel)]
  | .lit (.natVal n) => return .arr #["nat", toJson n]
  | .lit (.strVal s) => return .arr #["str", toJson s]
  | .proj n i b => return .arr #["proj", toJson n.toString, toJson i, ← norm xs b]
  | .fvar _ =>
    let some i := xs.findIdx? (· == e) | throwError "Unbound variable in kernel statement"
    return .arr #["bvar", toJson (xs.size - 1 - i)]
  | .bvar _ | .mvar _ => throwError "Open kernel statement"
  | .forallE n d b bi | .lam n d b bi =>
    let dom ← norm xs d
    let body ← withLocalDecl n bi d fun x => norm (xs.push x) (b.instantiate1 x)
    return .arr #[if e.isLambda then "lam" else "forall", toJson (binderTag bi), dom, body]
  | .letE n t v b nd =>
    let ty ← norm xs t
    let val ← norm xs v
    let body ← withLetDecl n t v fun x => norm (xs.push x) (b.instantiate1 x)
    return .arr #["let", ty, val, body, toJson nd]
  | .app f a =>
    let fn ← norm xs f
    let fTy ← whnf (← inferType f)
    let arg ← match fTy with
      | .forallE _ dom _ .instImplicit => do
        pure (Json.mkObj [("tag", "INST"), ("class_type", ← norm xs dom)])
      | _ => norm xs a
    return .arr #["app", fn, arg]

end

def normStmtJson (e : Expr) : MetaM Json := do
  let (root, s) ← (norm #[] e).run {}
  return Json.mkObj [("v", "m14-norm-stmt-v1"), ("expr", root), ("nodes", .arr s.nodes)]

private def allowed (c : Name) : Bool :=
  !([`Eq.refl, `Prop, `Sort, `Function.comp, `id, `And.intro,
                          `Or.inl, `Or.inr, `Iff.intro].contains c)

-- Deliberately unfold shared subexpressions for the ordered proof sequence.
private def skeleton (keep : Name → Bool) (e : Expr) : Array String :=
  let rec visit (seq : Array String) : Expr → Array String
    | .const c _ => if keep c then seq.push c.toString else seq
    | .app f a | .lam _ f a _ | .forallE _ f a _ => visit (visit seq f) a
    | .letE _ t v b _ => visit (visit (visit seq t) v) b
    | .proj _ _ b | .mdata _ b => visit seq b
    | _ => seq
  visit #[] e

def proofSkeletonSeq (env : Environment) (e : Expr) : Array String :=
  skeleton (fun c => isNonAmbient env c && allowed c) e

structure Hypotheses where
  count : Nat := 0
  nondep : Array Nat := #[]
  dependent : Array Nat := #[]
  numTypes : Nat := 0
  hasInst : Bool := false
  deriving Inhabited, ToJson

private def twoDefaults : Expr → Nat → Bool
  | .forallE _ _ b bi, k =>
    if bi == .default then k == 1 || twoDefaults b (k+1) else twoDefaults b k
  | .mdata _ b, k => twoDefaults b k
  | _, _ => false

/-- Zero-based indices in the full leading telescope. Only instantiate the
domain being inspected, not the remaining telescope on every descent. -/
def hypotheses (e : Expr) : MetaM Hypotheses := do
  let rec go (xs : Array Expr) (h : Hypotheses) : Expr → MetaM Hypotheses
    | .mdata _ b => go xs h b
    | .forallE n d b bi => do
      let dom := d.instantiateRev xs
      let mut row := { h with
        count := h.count + 1
        hasInst := h.hasInst || bi == .instImplicit
        numTypes := h.numTypes + (if d.consumeMData.isType then 1 else 0) }
      if bi == .default && (← Meta.isProp dom) then
        if b.hasLooseBVar 0 then row := { row with dependent := h.dependent.push h.count }
        else row := { row with nondep := h.nondep.push h.count }
      withLocalDecl n bi dom fun x => go (xs.push x) row b
    | _ => return h
  go #[] {} e

-- Reuse exactly the visited set of Lean.collectAxioms, committing a walk only
-- when all newly visited dependencies were admitted. An invalid root can
-- neither poison the next check nor turn a bad dependency into a cache hit.
private def checkAxioms (env : Environment) (s : CollectAxioms.State) (t : TheoremVal) :
    Bool × CollectAxioms.State := Id.run do
  let ci := ConstantInfo.thmInfo t
  if ci.isUnsafe || ci.isPartial || t.type.hasSorry || t.value.hasSorry then return (false, s)
  let (_, next) := (CollectAxioms.collect t.name env).run s
  if next.axioms.all (fun a => [``propext, ``Classical.choice, ``Quot.sound].contains a)
    then return (true, next)
  return (false, s)

-- Count AST occurrences, including repeated subtrees, with DAG memoization.
def exprNodes (e : Expr) : Nat :=
  let rec visit (a : Expr) : StateM (Std.HashMap Expr Nat) Nat := do
    if let some n := (← get)[a]? then return n
    let children ← match a with
      | .app f x | .lam _ f x _ | .forallE _ f x _ => do pure ((← visit f) + (← visit x))
      | .letE _ t v b _ => do pure ((← visit t) + (← visit v) + (← visit b))
      | .proj _ _ x | .mdata _ x => visit x
      | _ => pure 0
    modify (·.insert a (children + 1))
    return children + 1
  (visit e).run' {}

-- Only actual Expr constant edges belong here. ConstantInfo.getUsedConstantsAsSet
-- also supplies synthetic back-edges from inductive types to their constructors.
private partial def depDepth (env : Environment) (n : Name) :
    StateT (Std.HashMap Name Nat) CoreM Nat := do
  if let some d := (← get)[n]? then return d
  let some ci := env.find? n | throwError "Unresolved predecessor"
  let body := match ci with
    | .opaqueInfo v => some v.value
    | _ => ci.value?
  let mut depth := 0
  for c in ci.type.getUsedConstants ++ (body.map Expr.getUsedConstants).getD #[] do
    if c != n then depth := max depth ((← depDepth env c) + 1)
  modify (·.insert n depth)
  return depth

private def emit (j : Json) : IO Unit := IO.println j.compress

private def emitModules (env : Environment) : IO Unit := do
  for n in env.header.moduleNames, md in env.header.moduleData do
    let imports := (md.imports.filter (!·.runtimeOnly)).map (·.module.toString)
    emit (.arr #[toJson n.toString, toJson (classifyStratum n.toString), toJson imports])

-- Stream every theorem edge, including private vertices, before any
-- development, axiom, premise, or client filter is applied.
private def census (excluded restrictTo : Array String) : CoreM (Array TheoremVal) := do
  let env ← getEnv
  let mods := env.header.moduleNames.map toString
  let active := mods.map fun m => m.startsWith "Mathlib." &&
    (restrictTo.isEmpty || restrictTo.contains m)
  let strata := mods.map classifyStratum
  let blocked := mods.map excluded.contains
  let mut rows := #[]
  let mut index : Std.HashMap Name Nat := {}
  for (n, ci) in env.constants.map₁ do
    let .thmInfo t := ci | continue
    let some idx := env.getModuleIdxFor? n | continue
    if active[idx.toNat]! then
      index := index.insert n rows.size
      rows := rows.push t
  emit (.arr #[toJson mods.size, toJson rows.size])
  emitModules env
  let mut audit : CollectAxioms.State := {}
  for t in rows do
    let i := (env.getModuleIdxFor? t.name).get!.toNat
    let clean := isCleanThmName t.name
    let mut safe := false
    let mut hyps := Json.null
    if clean && !blocked[i]! then
      let (ok, next) := checkAxioms env audit t
      safe := ok
      audit := next
      if ok && strata[i]! != "Other" && twoDefaults t.type 0 then
        let h ← (hypotheses t.type).run'
        if h.nondep.size + h.dependent.size >= 2 then hyps := toJson h
    let edges := t.value.getUsedConstants.filterMap fun c =>
      if c == t.name then none else index[c]?
    emit (.arr #[toJson t.name.toString, toJson i, toJson clean, toJson safe, hyps, toJson edges])
  return rows

-- Necessary conditions for a route-only declaration to equal a sentinel.
-- Erasing instances never changes the leading binder flags or conclusion head.
-- The first occurrence of each distinct proof constant is also invariant under
-- sequence equality. A possible match always goes through the full codec.
private def stmtKey (e : Expr) : String :=
  let rec go : Expr → String
    | .mdata _ b => go b
    | .forallE _ _ b bi => binderTag bi ++ "/" ++ go b
    | .app f _ => go f
    | .const n _ => n.toString
    | _ => "?"
  go e

private def skelKey (keep : Name → Bool) (t : TheoremVal) : Array Name :=
  t.value.getUsedConstants.filter keep

-- A node is a constant name or a concatenation of previous node indices.
-- Empty sequences share node zero. An edge is retained for every occurrence.
private structure ProofState where
  nodes : Array Json := #[.arr #[]]
  memo : Std.HashMap Expr Nat := {}

def proofDag (keep : Name → Bool) (e : Expr) : Array Json :=
  let add (j : Json) : StateM ProofState Nat := do
    let i := (← get).nodes.size
    modify fun s => { s with nodes := s.nodes.push j }
    return i
  let join (children : Array Nat) : StateM ProofState Nat := do
    let parts := children.filter (· != 0)
    if parts.size < 2 then return parts[0]?.getD 0
    add (toJson parts)
  let rec visit (x : Expr) : StateM ProofState Nat := do
    if let some i := (← get).memo[x]? then return i
    let i ← match x with
      | .const c _ => if keep c then add (toJson c.toString) else pure 0
      | .app f a | .lam _ f a _ | .forallE _ f a _ => do join #[← visit f, ← visit a]
      | .letE _ t v b _ => do join #[← visit t, ← visit v, ← visit b]
      | .proj _ _ b | .mdata _ b => visit b
      | _ => pure 0
    modify fun s => { s with memo := s.memo.insert x i }
    return i
  let (i, s) := (visit e).run {}
  s.nodes.push (.arr #[toJson i])

private def fingerprint (keep : Name → Bool) (t : TheoremVal) (stmt proof : Bool) : CoreM Json := do
  let j ← if stmt then (normStmtJson t.type).run' else pure Json.null
  let dag := if proof then proofDag keep t.value else #[]
  return .arr #[j, .arr dag]

private def focalDetails (env : Environment) (t : TheoremVal) (depth : Nat) : CoreM Json := do
  let src := env.getModuleIdxFor? t.name
  let localRefs := fun (e : Expr) =>
    (e.getUsedConstants.filter (fun c => env.getModuleIdxFor? c == src)).map toString
  let pp ← (Meta.ppExpr t.type).run'
  return .arr #[toJson depth, toJson (t.levelParams.map toString),
    toJson (localRefs t.type), toJson (localRefs t.value), toJson pp.pretty]

private def clientDetails (env : Environment) (t : TheoremVal) : CoreM Json := do
  let mut counts : Std.HashMap Nat Nat := {}
  for c in t.type.getUsedConstantsAsSet ++ t.value.getUsedConstantsAsSet do
    if let some idx := env.getModuleIdxFor? c then
      counts := counts.insert idx.toNat (counts[idx.toNat]?.getD 0 + 1)
  return .arr #[toJson (← (targetRepr (.thmInfo t)).run'), toJson (exprNodes t.value),
    toJson counts.toList]

-- The driver sends batches of census indices. Each reply is one JSON line per
-- index. In particular no proof terms or statement JSON accumulate in memory.
def runScan (excluded restrictTo : Array String) : CoreM Unit := do
  let env ← getEnv
  let rows ← census excluded restrictTo
  let nonAmbient := env.header.moduleNames.map (isNonAmbientModule ·.toString)
  let keep := fun c => (env.getModuleIdxFor? c).any (fun i => nonAmbient[i.toNat]!) && allowed c
  let mut depths := {}
  let mut statements : Std.HashSet String := {}
  let mut proofs : Std.HashSet (Array Name) := {}
  repeat
    (← IO.getStdout).flush
    let request ← (← IO.getStdin).getLine
    if request.trim == "done" then break
    let .ok json := Json.parse request | throwError "Bad batch"
    let .ok (mode, indices) := fromJson? (α := String × Array Nat) json
      | throwError "Invalid batch"
    -- Bounded batches allow parallel type inference with independent Meta caches.
    -- Only the serial depth calculation shares its dynamic-programming table.
    if indices.size > 64 then throwError "Oversize batch"
    let mut tasks : Array (Task (Except Exception String)) := #[]
    for i in indices do
      let some t := rows[i]? | throwError "Invalid census index"
      if mode == "sentinel" then
        statements := statements.insert (stmtKey t.type)
        proofs := proofs.insert (skelKey keep t)
      let mut depth := 0
      if mode == "focal" then
        let (d, next) ← (depDepth env t.name).run depths
        depths := next
        depth := d
      let act ← Core.wrapAsync fun _ => do
        let row : Json ← match mode with
          | "sentinel" | "hash" => fingerprint keep t true true
          | "route" =>
            fingerprint keep t (statements.contains (stmtKey t.type))
              (proofs.contains (skelKey keep t))
          | "focal" => focalDetails env t depth
          | "client" => clientDetails env t
          | _ => throwError "Unknown batch"
        return row.compress
      tasks := tasks.push (← act.asTask)
    for task in tasks do
      match task.get with
      | .ok row => IO.println row
      | .error ex => throw ex

-- Capture the one imported environment while all pretty-printer extensions are
-- initialized. The --run entrypoint can then stream directly through stdin/stdout.
private initialize snapshotRef : IO.Ref (Option Environment) ← IO.mkRef none

elab "#gateBEnvironment" : command => do
  snapshotRef.set (some (← getEnv))

def scanMain (excluded restrictTo : Array String) : IO Unit := do
  let some env ← snapshotRef.get | throw (IO.userError "Missing import snapshot")
  discard <| (runScan excluded restrictTo).toIO
    {fileName := "GateB", fileMap := default, maxHeartbeats := 0, maxRecDepth := 10000} {env}

end BprrM3Extract
