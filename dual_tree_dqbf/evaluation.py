"""Offline replay and conjunctive scoring of frozen matched arms."""
from collections import Counter
from math import ceil

from .dqbf import InvalidCertificateError, verify_complete_policy, verify_grounded_unsat
from .dual_tree import thaw_guard
from .obstructions import check_small_obstruction
from .runtime import bounded_call

BASE = "Baseline_SourceFree"
TARGET = "Target_Only_Adaptive"
STATIC = "Static_Indexed_Union"
FULL = "Bidirectional_Adaptive_Docking"
POS = "T+_Only"
NEG = "T−_Only"
SHUFFLE = "Shuffled_Donor"
ARMS = (BASE, TARGET, STATIC, FULL, POS, NEG, SHUFFLE)


def audit_decisions(inst, snapshots, audits, runs, native_guards, donor_ids, audit_s):
    cache, rows, invalid = {}, [], 0
    native = {(g["parent"], g["bit"]): g for g in native_guards}
    indices = {a: {(v["parent"], v["bit"]): v for v in r["vetoes"]} for a, r in runs.items()}
    for arm in ARMS:
        for key, veto in indices[arm].items():
            parent, bit = key
            verdict = {"parent": parent, "bit": bit, "arm": arm, "strict": False,
                       "width": len(set(map(tuple, veto["rows"]))), "depth": veto["depth"],
                       "cpu_s": veto["cpu_s"], "branch_cpu_s": veto["branch_cpu_s"],
                       "parent_cpu_s": veto["parent_cpu_s"],
                       "pattern_ids": sorted(donor_ids.intersection(veto["pattern_ids"])),
                       "forward_changes": veto["forward_changes"],
                       "reverse_changes": veto["reverse_changes"]}
            rows.append(verdict)
            try:
                snapshot = snapshots[parent]
                cell = snapshot.pivot_cell
                parent_guard = thaw_guard(snapshot.P)
                branch_guard = {**parent_guard, cell: bit}
                core = thaw_guard(veto["guard"])
                if not core.items() <= branch_guard.items():
                    raise InvalidCertificateError("certificate belongs to a different branch")
                verify_grounded_unsat(inst, veto["rows"], core)
                sibling = audits[parent]["branches"][str(1-bit)]
                trees = sibling.get("trees")
                if not (audits[parent]["eligible"] and sibling.get("verified") and trees is not None):
                    verdict["reason"] = "SIBLING_UNVERIFIED"
                    continue
                verify_complete_policy(inst, {int(v): t for v, t in trees.items()},
                                       {**parent_guard, cell: 1-bit})
            except (IndexError, KeyError, InvalidCertificateError) as error:
                invalid += 1
                verdict.update(reason="INVALID_CERTIFICATE", error=str(error))
                continue
            if not veto["fresh"]:
                verdict["reason"] = "CACHED_PROOF"
                continue
            if cell not in core or verdict["width"] < 5:
                verdict["reason"] = "SHALLOW_OR_UNCONDITIONAL"
                continue
            # A small proof on the original branch can use deleted commitments.
            signature = tuple(sorted(branch_guard.items()))
            if signature not in cache:
                result, usage = bounded_call(check_small_obstruction, (inst, branch_guard, 4, audit_s),
                                             {}, audit_s)
                if usage["status"] == "ERR":
                    raise RuntimeError(usage["error"])
                cache[signature] = {"result": result or {"status": "UNKNOWN"}, "usage": usage}
            verdict["small_audit"] = cache[signature]
            if verdict["small_audit"]["result"]["status"] != "PROVEN_NO_SMALL":
                verdict["reason"] = verdict["small_audit"]["result"]["status"]
                continue
            reference = indices[BASE].get(key)
            if reference is None:
                verdict["reason"] = "CENSORED_REFERENCE"
                continue
            reference_rows = {tuple(e["row"]) for e in runs[BASE]["events"]
                              if e["kind"] == "positive_choice" and e["parent"] == parent
                              and e["bit"] == bit and e.get("paid") and e.get("row") is not None
                              and e["at"] < reference["paid"]}
            verdict["baseline_distinct_paid_cex"] = len(reference_rows)
            verdict["candidate_branch_paid"] = veto["branch_paid"]
            verdict["lead"] = len(reference_rows) - veto["branch_paid"]
            if verdict["lead"] < 3:
                verdict["reason"] = "INSUFFICIENT_MEASURED_LEAD"
                continue
            timing = native.get(key, {})
            if timing.get("status") == "ERR" or not timing:
                verdict["reason"] = "MISSING_NATIVE_REFERENCE"
                continue
            if timing["status"] == "SAT":
                verdict["reason"] = "NATIVE_DISAGREEMENT"
                invalid += 1
                continue
            elapsed = veto["parent_cpu_s"]
            if timing["status"] == "TIMEOUT" and timing["cpu_s"] < elapsed:
                verdict["reason"] = "CENSORED_NATIVE_REFERENCE"
                continue
            if timing["status"] == "UNSAT" and timing["cpu_s"] <= elapsed:
                verdict["reason"] = "NATIVE_CLOSED_EARLIER"
                continue
            if arm == FULL:
                if not verdict["pattern_ids"]:
                    verdict["reason"] = "NO_REPLAYED_DONOR_CONTRIBUTION"
                    continue
                competitor = indices[TARGET].get(key)
                if competitor and competitor["parent_cpu_s"] <= elapsed:
                    verdict["reason"] = "TARGET_CLOSED_EARLIER"
                    continue
                exposure = runs[TARGET]["parent_exposure"].get(str(parent), {})
                if not competitor and (exposure.get("cpu_s", 0.) < elapsed or
                                       not exposure.get("bits", {}).get(str(bit), 0.)):
                    verdict["reason"] = "CENSORED_TARGET_REFERENCE"
                    continue
            verdict.update(strict=True, reason="QUALIFIED")
    return rows, invalid


def score(formulas, bank, formal, cpu_cap, stage1, stage2):
    totals = {}
    for arm in ARMS:
        hits, identifiers, patterns = set(), set(), set()
        common_cpu = actual_cpu = 0.0
        whole, causal, signs = set(), set(), set()
        for f in formulas:
            ident = f["anon_id"]
            run = f["runs"][arm]
            actual_cpu += run["cpu_s"]
            if run.get("whole_decision") in ("SAT_PROVEN", "UNSAT_PROVEN", "SAT", "UNSAT"):
                whole.add(ident)
            events = sorted((e for e in f["audited_decisions"] if e["arm"] == arm),
                            key=lambda e: e["cpu_s"])
            if any(e["forward_changes"] and e["reverse_changes"] and e["pattern_ids"] for e in events):
                causal.add(ident)
            first = None
            for e in events:
                h = ident, e["parent"]
                if not e["strict"] or h in hits:
                    continue
                hits.add(h)
                identifiers.add(ident)
                signs.add(e["bit"])
                patterns.update(e["pattern_ids"])
                if first is None:
                    first = e["cpu_s"]
            common_cpu += cpu_cap if first is None else min(cpu_cap, first)
        totals[arm] = {"strict": len(hits), "formulas": sorted(identifiers),
                       "donor_patterns": sorted(patterns), "cpu_s": actual_cpu,
                       "rate": len(hits) / actual_cpu if actual_cpu else 0.,
                       "common_cpu_s": common_cpu, "whole": sorted(whole),
                       "both_feedback_formulas": sorted(causal), "losing_polarities": sorted(signs)}
    full = totals[FULL]
    for other in totals.values():
        other["whole_only_in_full"] = sorted(set(full["whole"]) - set(other["whole"]))
        other["whole_only_in_comparator"] = sorted(set(other["whole"]) - set(full["whole"]))
    controls = (totals[STATIC], totals[TARGET])
    savings = (min(c["common_cpu_s"] for c in controls) -
               full["common_cpu_s"]) / max(1, len(formulas))
    cold = bank["mining_cpu_s"]
    native_decided = sum(f["native_whole"]["status"] in ("SAT", "UNSAT") for f in formulas)
    invalid = sum(f["audit_invalid"] + sum(r["invalid_certs"] for r in f["runs"].values())
                  for f in formulas) + sum(r["invalid_certs"] for r in bank["per_source"])
    checks = {
        "formal_gate_eligible": formal, "stage1": stage1, "stage2": stage2,
        "zero_invalid_certificates": invalid == 0,
        "strict_floor": full["strict"] >= 8 and len(full["formulas"]) >= 4
                        and len(full["donor_patterns"]) >= 2,
        "both_feedback": len(full["both_feedback_formulas"]) >= 3,
        "rate_vs_both": full["strict"] > 0 and all(full["rate"] >= 1.5*c["rate"] for c in controls),
        "common_work_cpu_vs_both": full["strict"] > 0 and
                                   all(full["common_cpu_s"] <= 0.8*c["common_cpu_s"] for c in controls),
        "gain_over_single_poles": all(full["rate"] > totals[a]["rate"] for a in (POS, NEG)),
        "whole_instance_count_preserved": all(len(full["whole"]) >= len(t["whole"]) for t in totals.values()),
    }
    passed = all(checks.values())
    coverage = native_decided / len(formulas) if formulas else 0.
    return {"passed": passed, "formal_gate_eligible": formal, "checks": checks, "arms": totals,
            "reason_counts": dict(Counter(e["reason"] for f in formulas for e in f["audited_decisions"])),
            "invalid_certs": invalid, "native_whole_coverage": coverage,
            "end_to_end_eligible": passed and 0.15 <= coverage <= 0.65 and len(full["losing_polarities"]) == 2,
            "mining_cpu_s": cold, "mean_common_work_savings_s": savings,
            "cold_break_even_formulas": ceil(cold/savings) if savings > 0 else None}
