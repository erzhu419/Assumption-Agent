import Lean

open Lean

/-- Only names and conclusion metadata. This program does not evaluate a proof. -/
private def emit (heads : List Name) (key : Name) (info : ConstantInfo) : IO Unit := do
  if isPrivateName key then
    IO.println "P"
  else if key.isInternalOrNum || key.isInternalDetail || key.hasMacroScopes then
    IO.println "I"
  else
    let body := info.type.consumeMData.getForallBody.consumeMData
    let head := body.getAppFn.constName?.getD Name.anonymous
    if heads.contains head then
      let label := key.toString
      if label.toName == key then
        let fields := head.toString :: label :: body.getUsedConstants.toList.map (fun n => n.toString)
        IO.println ("PUB " ++ toString fields.length ++ "\t" ++ String.intercalate "\t" fields)
      else IO.println "X"
    else IO.println "O"

def main (args : List String) : IO Unit := do
  let some root ← IO.getEnv "LEAN_SYSROOT" | throw (IO.userError "need LEAN_SYSROOT")
  initSearchPath (System.FilePath.mk root)
  -- Lean 4.15 has no loadExts option. Use the same underlying import graph
  -- without running finalizeImport or loading extension state.
  let (_, state) ← withImporting ((importModulesCore #[{module := `Mathlib}]).run)
  let heads := args.map String.toName
  let mut seen : NameHashSet := {}
  for mod in state.moduleData do
    for info in mod.constants do
      if info.isTheorem && !seen.contains info.name then
        seen := seen.insert info.name
        emit heads info.name info
  IO.println "END"
