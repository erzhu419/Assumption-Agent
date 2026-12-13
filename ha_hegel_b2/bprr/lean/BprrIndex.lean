import Lean

open Lean

/-- Only a hidden argument following an instance can explain this kind of
    mistaken application. Skip leading implicit type parameters. -/
private partial def postInstance (type : Expr) (seenInst := false) : Option String :=
  match type.consumeMData with
  | .forallE n _ body bi =>
    if seenInst && (bi.isImplicit || bi.isStrictImplicit) then some n.toString
    else postInstance body (seenInst || bi.isInstImplicit)
  | _ => none

/-- Stream the public theorem and definition metadata in the Mathlib import
    closure. No finalizeImport, initializer, tactic or proof evaluation. -/
def main : IO Unit := do
  let some root ← IO.getEnv "LEAN_SYSROOT" | throw (IO.userError "need LEAN_SYSROOT")
  initSearchPath (System.FilePath.mk root)
  let (_, state) ← withImporting ((importModulesCore #[{module := `Mathlib}]).run)
  let mut seen : NameHashSet := {}
  IO.println "["
  for mod in state.moduleData do
    for info in mod.constants do
      unless info.isTheorem || info matches .defnInfo _ do continue
      let key := info.name
      if isPrivateName key || key.isInternalOrNum || key.isInternalDetail ||
          key.hasMacroScopes || seen.contains key then continue
      let .str parent short := key | continue
      let ns := if parent.isAnonymous then "" else parent.toString
      let row := Json.arr #[toJson key.toString, toJson ns, toJson short, toJson (postInstance info.type)]
      IO.println ((if seen.isEmpty then "" else ",") ++ row.compress)
      seen := seen.insert key
  IO.println "]"
