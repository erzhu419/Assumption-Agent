"""Re-create only the public projection from private summary 158 and pinned family source.
Refuses unexpected inputs. Emits to stdout. No network, model or Lean access.
"""
import ast
import hashlib
import json
from pathlib import Path
import sys

EXPECTED_SUMMARY = "b82f6b3557a3775eff803c4b6586899aa5930aafd358d8c20afb5ae78ed52346"
EXPECTED_SOURCE = "2c82e897054fa3bda4691fcd9761e432b5bf37f3245ee793cbd65438cbbeaf6e"
FIELDS = """family_id orientation arm selected layer status settlement_status
llm_calls lean_ops U C G tokens visible_prompt_bytes visible_response_bytes
estimated_usd wall_seconds C_tok_provider C_tok_visible violations""".split()

def sha(data):
    return hashlib.sha256(data).hexdigest()

def pinned(path, digest):
    data = Path(path).read_bytes()
    if sha(data) != digest:
        raise ValueError("Unexpected source bytes, stop and review the data separately")
    return data

def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python export_projection.py SUMMARY_158 PINNED_FAMILY_SOURCE")
    obj = json.loads(pinned(sys.argv[1], EXPECTED_SUMMARY))
    source = ast.parse(pinned(sys.argv[2], EXPECTED_SOURCE))
    assigns = {s.targets[0].id: s.value for s in source.body if isinstance(s, ast.Assign)
               and isinstance(s.targets[0], ast.Name)}
    ids = ast.literal_eval(assigns["M2B_FAMILY_IDS"])
    specs = assigns["_SPECS"]
    exact = {}
    for key, group in zip(specs.keys, specs.values, strict=True):
        for fork, call in zip(("fork_a", "fork_b"), group.elts, strict=True):
            node = call.args[4]
            guard, _, args = ast.literal_eval(assigns[node.id] if isinstance(node, ast.Name) else node)
            exact[ids[ast.literal_eval(key.slice)],fork] = [guard, args.split()]
    manifest = obj["manifest"]
    if sha(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()) != obj["manifest_sha256"]:
        raise ValueError("Manifest digest mismatch")
    summary = obj["summary"]
    rows = []
    for r in obj["rows_48"]:
        row = {key:r[key] for key in FIELDS}
        fid, fork = row["family_id"], row["selected"]
        row["fork_type"] = next(k for k, members in summary["fork_scope"].items()
                                if fid + "/" + fork in members)
        usage = r["provider_usage"] or {}
        for key in ("input_tokens", "cached_input_tokens", "output_tokens"):
            row[key] = usage.get(key,0)
        if r["expired_deliveries"]:
            raise ValueError("This projection assumes no expired deliveries")
        row["expired_count"] = 0
        if row["arm"] in ("F_01","G_11_formal","G_11_demand_blind"):
            a = r["response"]
            row["selected_guard"] = [a["guard_id"],a["arguments"]]
            row["exact_guard"] = exact[fid, fork]
            row["proof_body_sha256"] = sha(a["proof_body"].encode())
        if row["arm"]=="NoLLM_Enum":
            for key in ("grammar_size","viable_count"):
                row[key]=summary["enumerator"][fid][key]
        rows.append(row)
    out = dict(source_full_manifest_sha256=obj["manifest_sha256"],
        frozen_commit=manifest["authorized_commit_sha"],rows=rows,
        reported_controls={k:summary[k] for k in ("actual_lean_checks","erratum_e2","audit_counts","unresolved")},
        upstream_pins={k:manifest[k] for k in ("adapter_sha256","preregistration_sha256","rows_sha256","sha256")})
    print(json.dumps(out, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
