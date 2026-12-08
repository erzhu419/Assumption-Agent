"""Budgeted continual proof search for the CTMR v3 control and ablation arms."""
from __future__ import annotations

import copy
import hashlib
import re
from collections import defaultdict
from itertools import zip_longest
import time

from cai_v2.accounting import AttemptRecord, TheoremBudgetLedger, count_tactic_atoms
from cai_v2.hegel_operators import RobustAmbiguityScheduler, extract_context_predicates
from cai_v2.lean_backend import ALLOWED_TRUST_AXIOMS, extract_primary_goal_head, parse_lean_goals
from cai_v2.prover_engine import (
    PRESET_ARMS, ContinualTheoremLibrary, UnifiedProverSession,
    _split_top_implication, find_rel_path_tactics, peel_forall_and_implications,
    synthesize_generic_branch_closer,
)
from cai_v3.morphism_engine_v3 import (
    CompositionalMacroLibrary, MorphismEngineV3, conditional_guards, definition_unfold_tactics,
)

ARMS = (
    "B0_Plus", "Flat_Strong", "Flat_BridgeAssist", "CTMR_v3",
    "CTMR_v3_NoMorphism", "CTMR_v3_NoMacro",
)


def _independent_idioms(script):
    """Split generated single-line first blocks before verification, retaining surrounding tactics."""
    match = re.search(r"\bfirst\s*\|", script)
    if not match:
        yield script
        return
    start = match.end()
    depth = 0
    alternatives = []
    end = len(script)
    for i in range(start, len(script)):
        ch = script[i]
        if ch == "\n" or (ch == ")" and depth == 0):
            end = i
            break
        if ch == "|" and depth == 0:
            alternatives.append(script[start:i].strip())
            start = i + 1
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
    alternatives.append(script[start:end].strip())
    for alternative in alternatives:
        if alternative:
            yield from _independent_idioms(script[:match.start()] + alternative + script[end:])


def _family_batches(candidates, has_grind):
    """Round-robin compact batches across retrieved families to avoid premise-list starvation."""
    families = defaultdict(dict)
    for item in sorted(candidates, key=lambda item: -item["score"]):
        if not has_grind and re.search(r"\bgrind\b", item["tactic"]):
            continue
        scripts = families[item["source_kind"]]
        for tactic in _independent_idioms(item["tactic"]):
            scripts.setdefault(tactic.replace("\n", "; "), None)
    batches = []
    for family, scripts in families.items():
        values = list(scripts)
        batches.append([(family, values[i:i+12]) for i in range(0, len(values), 12)])
    for group in zip_longest(*batches):
        yield from (item for item in group if item is not None)


def _compact_scripts(scripts, marker="cai_v3_branch_"):
    if len(scripts) == 1:
        return scripts[0]
    return "first | " + " | ".join(
        f'({tac}; done; trace "{marker}{i}")' for i, tac in enumerate(scripts)
    )


def _annotate_shared_choices(script, prefix):
    """Keep one Lean branch per subgoal and record its successful closer independently."""
    lines = script.splitlines()
    choices = {}
    for i, line in enumerate(lines):
        if "first |" not in line:
            continue
        bullet = "· " if line.startswith("· ") else ""
        options = list(_independent_idioms(line[len(bullet):]))
        choices[i] = options
        lines[i] = bullet + _compact_scripts(options, f"{prefix}line_{i}_branch_")
    return "\n".join(lines), choices


def _marker_prefix(row):
    ident = row.get("fq_name") or row["clean_name"]
    return "cai_v3_" + hashlib.sha256(ident.encode()).hexdigest()[:16] + "_"


def has_trace_marker(tactic):
    return "cai_v3_" in tactic or re.search(r'\btrace\s+"', tactic) is not None


def _is_marked_win(win):
    return "idioms" in win or bool(win.get("line_idioms")) or has_trace_marker(win["tactic"])


def _is_constructor_prop_goal(state, type_info):
    raw = state.get("raw_goal")
    constants = state.get("raw_goal_constants") or ()
    if raw:
        if _split_top_implication(raw):
            return False
        match = re.match(r"[^\W\d][\w'!?]*(?:\.[^\W\d][\w'!?]*)*", raw.lstrip(" (@"))
        head = match[0] if match else ""
    else:
        goal = state.get("goal", "")
        head = constants[0] if constants else extract_primary_goal_head(goal)
        first = goal.lstrip(" (@").partition(" ")[0]
        if first.rsplit(".", 1)[-1] == head:
            head = first
    info = type_info.get(head, {})
    fields = info.get("fields", ())
    return bool(info.get("is_prop") and (
        (info.get("kind") == "structure" and len(fields) >= 2)
        or (info.get("kind") == "inductive" and len(info.get("constructors", ())) == 1 and fields)
    ))


def _bare_idiom(script):
    # Remove redundant grouping and single-alternative solve wrappers; always recertify this text.
    script = script.strip()
    while script.startswith("(") and script.endswith(")"):
        depth = 0
        for i, char in enumerate(script):
            depth += (char == "(") - (char == ")")
            if depth == 0:
                break
        if i != len(script) - 1:
            break
        script = script[1:-1].strip()
        if script.startswith("solve | ") and script.count("|") == 1:
            script = script[len("solve | "):].strip()
    return script


class ProverV3:
    """One independent arm processing one module in exposure order."""

    def __init__(self, arm, meta, extra_imports, type_info, upstream_idx,
                 has_grind=True, has_omega=True, definitions=None):
        if arm not in ARMS:
            raise ValueError(f"Unknown arm {arm!r}")
        self.exposed = set()
        self.arm = arm
        self.meta = meta
        self.extra_imports = tuple(extra_imports)
        self.type_info = type_info
        self.upstream_idx = upstream_idx
        self.has_grind = has_grind
        self.has_omega = has_omega
        self.definitions = definitions or {}
        self.baseline = None
        if arm == "B0_Plus":
            self.baseline = UnifiedProverSession(
                PRESET_ARMS[arm], meta, extra_imports, type_info, upstream_idx, has_grind, has_omega,
            )
        self.lib = None if self.baseline else ContinualTheoremLibrary()
        self.accepted_pairs = [] if self.lib is None else self.lib.accepted_pairs
        self.scheduler = RobustAmbiguityScheduler(mode="flat_expected")
        self.macros = CompositionalMacroLibrary() if arm in {"CTMR_v3", "CTMR_v3_NoMorphism"} else None
        self.morphisms = None
        if arm in {"Flat_BridgeAssist", "CTMR_v3", "CTMR_v3_NoMacro"}:
            self.morphisms = MorphismEngineV3(type_info, upstream_idx, self.lib, definitions)

    def _frontier(self, row, state):
        frontier, bundle, preds = self._local_frontier(row, state)
        peeled = state.get("peeled")
        if peeled:
            peeled = dict(peeled, definitions=state.get("definitions", self.definitions))
            prefix = peeled["intro_tactic"] + "; "
            children, child_bundle, _ = self._local_frontier(row, peeled)
            bundle["peeled"] = child_bundle
            for candidate in children.values():
                # Macro witnesses include their own introductions. All other
                # candidates execute in the reflected post-intro context.
                item = dict(candidate, peeled=True)
                if item["source_kind"] != "compositional_macro":
                    item["tactic"] = prefix + item["tactic"]
                    if "idioms" in item:
                        item["idioms"] = [prefix + _bare_idiom(script) for script in item["idioms"]]
                tac = item["tactic"]
                if tac not in frontier or item["score"] > frontier[tac]["score"]:
                    frontier[tac] = item
        return frontier, bundle, preds

    def _local_frontier(self, row, state):
        preds = extract_context_predicates(state, self.type_info)
        goal = state.get("goal", "")
        dvs = state.get("data_vars", [])
        hvs = state.get("hyp_vars", [])
        pivs = self.lib.retrieve_pivots(state, use_tactic_cond=True)
        frontier = {}

        marker = _marker_prefix(row) + "branch_"

        def push(tac, prior, key, source_kind="primitive", macro_id=None, is_probe=False, fixed=False):
            if not tac:
                return
            score = prior if fixed else prior + self.scheduler.score_boost(key, preds, is_probe)
            item = dict(tactic=tac, score=score, action_key=key, source_kind=source_kind,
                        macro_id=macro_id, is_probe=is_probe)
            if tac not in frontier or score > frontier[tac]["score"]:
                frontier[tac] = item

        push("simp_all", 20, "A_SIMP_ALL", fixed=True)
        push("rfl", 19, "A_RFL", fixed=True)
        if self.has_grind:
            push("grind", 18, "A_GRIND", fixed=True)
        defs = state.get("definitions", self.definitions)
        for i, tac in enumerate(definition_unfold_tactics(state, self.type_info, defs)):
            push(tac, 17 if i == 0 else 13 if i == 1 else 6 - 0.01*i,
                 "A_UNFOLD_DEF", "definition_unfold", fixed=True)
        for i, dv in enumerate(dvs):
            push(f"cases {dv} <;> simp_all", 14 if i == 0 else 5.1,
                 "A_CASE_DATA_SIMP", fixed=True)

        query = goal + " " + " ".join(ty for _, ty in state.get("hyps", []))
        shared_up = self.upstream_idx.retrieve(query, k=4) if self.upstream_idx else []
        raw_constants = set(state.get("raw_constants", ())) | set(state.get("raw_goal_constants", ())) | set(state.get("raw_consts", ()))
        bundle = {"roles": {
            "P_UP": [e["name"] for e in shared_up],
            "P_CONT": list(dict.fromkeys(n for names in pivs.values() for n in names)),
            "DEF_HEAD": [d["name"] for key, d in defs.items() if key in raw_constants or d["name"] in raw_constants],
        }}
        if self.morphisms:
            bundle = self.morphisms.retrieve_morphism_premises(state)
            candidates = self.morphisms.propose(state, bundle, flat=self.arm == "Flat_BridgeAssist")
            for i, (family, scripts) in enumerate(_family_batches(candidates, self.has_grind)):
                tactic = _compact_scripts(scripts, marker)
                push(tactic, 15 if i == 0 else 7 - i * 0.18, family, family, fixed=True)
                if len(scripts) > 1:
                    frontier[tactic]["idioms"] = scripts
        if self.macros:
            for i, item in enumerate(self.macros.instantiate(row["name"], state, bundle)):
                push(item["tactic"], 21 if i == 0 else 7.9 - 0.12*i,
                     "A_MACRO", item["source_kind"], item.get("macro_id"), fixed=True)

        for tac in find_rel_path_tactics(state, self.type_info, self.lib)[:2]:
            push(tac, 5.2, "A_REL_PATH", "rel_path")
        if self.has_omega:
            push("omega", 16, "A_OMEGA", fixed=True)
        push("simp +contextual", 3.2, "A_SIMP_CTX")

        if self.upstream_idx is not None:
            alternatives = []
            for entry in shared_up:
                name = entry["name"]
                if hvs:
                    alternatives.append(f"(simpa using {name} {hvs[0]})")
                alternatives.append(f"(simpa using {name})")
            if alternatives:
                scripts = alternatives[:6]
                closer = _compact_scripts(scripts, marker)
                push(closer, 4, "A_UPSTREAM_DIRECT", "upstream")
                frontier[closer]["idioms"] = scripts
                if dvs:
                    children = [f"cases {dvs[0]}; {tac}" for tac in scripts]
                    child = _compact_scripts(children, marker)
                    push(child, 3.3, "A_CASE_UPSTREAM_GENERIC", "upstream")
                    frontier[child]["idioms"] = children

        simp_args = f" [{', '.join(pivs['simp'][:4])}]" if pivs["simp"] else ""
        grind_args = f" [{', '.join(pivs['grind'][:3])}]" if pivs["grind"] else ""
        if pivs["simp"]:
            args = ", ".join(pivs["simp"])
            push(f"simp_all [{args}]", 4.45, "A_SIMP_PIVOTS", "continual_lib")
            push(f"simp +contextual [{args}]", 3.6, "A_SIMP_CTX_PIVOTS", "continual_lib")
        if self.has_grind and pivs["grind"]:
            push(f"grind [{', '.join(pivs['grind'])}]", 4.3, "A_GRIND_PIVOTS", "continual_lib")
        for p in (pivs["iff"][:2] + pivs["eq"][:2])[:3]:
            push(f"rw [{p}] <;> simp_all{simp_args}", 3.85, "A_RW_PIVOT", "continual_lib")
            push(f"rw [← {p}] <;> simp_all{simp_args}", 3.25, "A_RW_REV_PIVOT", "continual_lib")
        if pivs["rel"]:
            push(f"apply {pivs['rel'][0]} <;> simp_all{simp_args}", 3.3, "A_APPLY_PIVOT", "continual_lib")
        intros, hyps, _ = peel_forall_and_implications(goal)
        prefix = "intro " + " ".join(intros) + "; " if intros else ""
        for clause in self.lib.build_forward_sat_clauses(state, extra_hyps=hyps, max_facts=5):
            push(f"{prefix}{clause}; simp_all{simp_args}", 4.25, "A_FWD_SAT_SIMP", "forward_sat")
            if self.has_grind:
                push(f"{prefix}{clause}; grind{grind_args}", 3.95, "A_FWD_SAT_GRIND", "forward_sat")

        def probe(tactic, score, key):
            push(tactic, score, key, "probe", is_probe=True)

        guards = conditional_guards(goal)
        if guards:
            probe("split", 4.1, "P_SPLIT")
            push("split <;> simp_all", 5.1, "A_SPLIT_SIMP", fixed=True)
            taken = {name for name, _ in state.get("hyps", ())}
            binder = "cai_case"
            while binder in taken:
                binder += "'"
            for guard in guards:
                tactic = f"by_cases {binder} : {guard}"
                probe(tactic, 3.9, "P_BY_CASES")
                push(tactic + " <;> simp_all", 4.8, "A_BY_CASES_SIMP", fixed=True)
        if _is_constructor_prop_goal(state, self.type_info) or (not self.type_info and preds["is_iff"]):
            probe("constructor", 4.1, "P_CONSTR")
            push("constructor <;> simp_all", 3.4, "A_CONSTR_SIMP")
        if hvs:
            probe(f"induction {hvs[0]}", 4, "P_IND_HYP")
            probe(f"cases {hvs[0]}", 3.15, "P_CASE_HYP")
            push(f"induction {hvs[0]} <;> simp_all", 3.55, "A_IND_HYP_SIMP")
        if dvs:
            if len(dvs) >= 2:
                tac = f"induction {dvs[0]} generalizing {dvs[1]}"
                probe(tac, 3.75, "P_IND_GEN")
                push(tac + " <;> simp_all", 3.35, "A_IND_GEN_SIMP")
            probe(f"induction {dvs[0]}", 3.85, "P_IND_DATA")
            probe(f"cases {dvs[0]}", 3.65, "P_CASE_DATA")
            push(f"induction {dvs[0]} <;> simp_all", 3.6, "A_IND_DATA_SIMP")
        if preds["is_impl"]:
            probe("intro _h_i", 3, "P_INTRO")
        for p in pivs["iff"][:1] + pivs["eq"][:1]:
            probe(f"rw [{p}]", 3.4, "P_RW_PROBE")
        return frontier, bundle, preds

    def solve_theorem(self, row, state, backend, wall_cap_s=5.0, max_launched_calls=200,
                      max_atoms=None, per_req_cap_s=5.0):
        identity = row.get("fq_name") or row["clean_name"]
        if identity in self.exposed:
            raise ValueError(f"Theorem already exposed in this stream: {identity}")
        self.exposed.add(identity)
        if self.baseline:
            # The v2 baseline owns its search loop. Certify its batch result before
            # that loop can credit a winner to the scheduler or stop searching.
            refusals_at_revocation = None

            def charge_through_now(ledger):
                nonlocal refusals_at_revocation
                post_ms = max(0.0, (time.perf_counter() - ledger.t_end) * 1000)
                if ledger.account_post_win_overhead(post_ms):
                    return True
                refusals_at_revocation = ledger.wall_cap_refusals
                ledger.t_end = None
                return False

            def run_batch(meta, extra, row, items, proved_decls, ledger, **kwargs):
                if ledger.attempts:
                    kwargs["batch_idx"] = ledger.attempts[-1].batch_idx + 1
                win, failures = backend.run_batch_with_ledger(
                    meta, extra, row, items, proved_decls, ledger, **kwargs)
                if win is None or not ledger.solved:
                    return win, failures
                if _is_marked_win(win):
                    if not self._certify_marked_win(row, win, ledger, backend, proved_decls,
                                                    kwargs["batch_idx"], kwargs["per_req_cap_s"]):
                        return None, failures
                    win = dict(win, tactic=ledger.win_tactic)
                if not charge_through_now(ledger):
                    return None, []

                # v2 starts its update timer after this return. Include that
                # handoff interval in its commit check and keep its rollback.
                def charge_at_commit(_update_ms):
                    del ledger.account_post_win_overhead
                    return charge_through_now(ledger)

                ledger.account_post_win_overhead = charge_at_commit
                return win, failures

            baseline_backend = copy.copy(backend)
            baseline_backend.run_batch_with_ledger = run_batch
            ledger = self.baseline.solve_theorem(row, state, baseline_backend, wall_cap_s,
                                                 max_launched_calls, max_atoms, per_req_cap_s)
            if ledger.solved:
                self.accepted_pairs.append((row, ledger.win_tactic))
            elif refusals_at_revocation is not None:
                # v2 also counts a remaining frontier at the same wall deadline.
                ledger.wall_cap_refusals = refusals_at_revocation
            return ledger
        ledger = TheoremBudgetLedger(row["name"], wall_cap_s, max_launched_calls, max_atoms)
        frontier, bundle, preds = self._frontier(row, state)
        seen = set(frontier)
        ledger.py_overhead_ms += ledger.elapsed_s() * 1000
        batch_idx = 0
        while frontier and not ledger.budget_exhausted():
            start = time.perf_counter()
            batch = []
            atoms = 0
            for item in sorted(frontier.values(), key=lambda x: -x["score"]):
                if len(batch) == min(backend.n_workers, ledger.remaining_calls()):
                    break
                del frontier[item["tactic"]]
                cost = count_tactic_atoms(item["tactic"])
                if not ledger.can_submit_atoms(atoms + cost):
                    ledger.atom_cap_truncations += 1
                    continue
                atoms += cost
                batch.append(item)
            ledger.py_overhead_ms += (time.perf_counter() - start) * 1000
            if not batch:
                break
            batch_idx += 1
            before = ledger.launched_calls
            win, failures = backend.run_batch_with_ledger(
                self.meta, self.extra_imports, row, batch, self.lib.proved_decls, ledger,
                batch_idx=batch_idx, per_req_cap_s=per_req_cap_s, allowed_axioms=ALLOWED_TRUST_AXIOMS,
            )
            if ledger.launched_calls == before:
                break
            if win is not None and ledger.solved:
                if self._commit(row, state, win, bundle, preds, ledger, backend, batch_idx, per_req_cap_s):
                    break
                if ledger.elapsed_s() >= ledger.wall_cap_s:
                    break
                batch_idx = ledger.attempts[-1].batch_idx
            start = time.perf_counter()
            for item, out, timed_out, dt in failures:
                self.scheduler.update(item["action_key"], preds, solved=False, worker_ms=dt, timed_out=timed_out)
                self.lib.update_pivot_stats(item["tactic"], solved=False, timed_out=timed_out)
                if timed_out or not item["is_probe"] or "unsolved goals" not in out:
                    continue
                goals = parse_lean_goals(out, type_info=self.type_info)["goals"]
                if not 1 <= len(goals) <= 6:
                    continue
                lines = [item["tactic"]]
                for goal in goals:
                    closer = synthesize_generic_branch_closer(
                        goal, self.type_info, self.lib, self.upstream_idx, self.has_grind, self.has_omega,
                        use_forward_sat=True, use_tactic_cond=True,
                    )
                    lines.append(f"· {closer}")
                tac, choices = _annotate_shared_choices("\n".join(lines), _marker_prefix(row))
                if tac not in seen:
                    seen.add(tac)
                    frontier[tac] = dict(tactic=tac, source_kind="probe_child", macro_id=None,
                                         score=4.75, action_key="CHILD_" + item["action_key"], is_probe=False,
                                         line_idioms=choices, peeled=item.get("peeled", False))
            ledger.py_overhead_ms += (time.perf_counter() - start) * 1000
        ledger.finalize()
        return ledger

    @staticmethod
    def _winning_idiom(row, win):
        output = win.get("verified_output", "")
        if not isinstance(output, str):
            return None

        def chosen(marker, options):
            if (not isinstance(options, (list, tuple)) or not options
                    or any(not isinstance(opt, str) or not opt.strip() for opt in options)):
                return None
            if len(options) == 1:
                return options[0]
            matches = set(re.findall(r"(?m)^(?:info: )?" + re.escape(marker) + r"([0-9]+)[ \t]*$", output))
            if len(matches) == 1:
                index = matches.pop()
                return next((opt for i, opt in enumerate(options) if str(i) == index), None)
            return None

        if "idioms" in win:
            tactic = chosen(_marker_prefix(row) + "branch_", win["idioms"])
        elif win.get("line_idioms"):
            if not isinstance(win["line_idioms"], dict):
                return None
            lines = win["tactic"].splitlines()
            for idx, options in win["line_idioms"].items():
                if type(idx) is not int or not 0 <= idx < len(lines):
                    return None
                branch = chosen(f"{_marker_prefix(row)}line_{idx}_branch_", options)
                if not branch:
                    return None
                lines[idx] = ("· " if lines[idx].startswith("· ") else "") + branch
            tactic = "\n".join(lines)
        else:
            tactic = win["tactic"]
        return _bare_idiom(tactic) if tactic else None

    def _certify_marked_win(self, row, win, ledger, backend, proved_decls, batch_idx, per_req_cap_s):
        marked = next(a for a in reversed(ledger.attempts) if a.status == "proved")
        marked.status = "marked_hit"
        ledger.solved = False
        ledger.win_tactic = ledger.win_source_kind = ledger.win_macro_id = None
        ledger.win_axioms = []
        ledger.atoms_on_winning_path = 0
        ledger.t_end = None

        tactic = self._winning_idiom(row, win)
        if not tactic or has_trace_marker(tactic):
            return False
        cost = count_tactic_atoms(tactic)
        remaining = ledger.remaining_wall_s()
        if remaining <= 0.05:
            marked.status = "late_ignored"
            ledger.late_ignored_count += 1
            ledger.wall_cap_refusals += 1
            return False
        if not ledger.remaining_calls():
            ledger.call_cap_truncations += 1
            return False
        if not ledger.can_submit_atoms(cost):
            ledger.atom_cap_truncations += 1
            return False
        if remaining < per_req_cap_s:
            ledger.wall_cap_shortened_reqs += 1
        ledger.charge_submission(1, [tactic])
        ok, dt, out, timeout, axioms = backend.check_tactic_verified(
            self.meta, self.extra_imports, row, tactic, proved_decls,
            timeout_s=min(per_req_cap_s, remaining), allowed_axioms=ALLOWED_TRUST_AXIOMS,
        )
        elapsed = (time.perf_counter() - ledger.t_start) * 1000
        if ok and not timeout and not set(axioms) - ALLOWED_TRUST_AXIOMS:
            accepted = ledger.mark_solved(tactic, win["source_kind"], win.get("macro_id"), axioms, elapsed)
            status = "proved" if accepted else "late_ignored"
        else:
            status = "timeout" if timeout else "failed"
        ledger.record_attempt(AttemptRecord(
            batch_idx + 1, 0, tactic, cost, win["source_kind"], win.get("macro_id"), status,
            dt, elapsed, "" if status == "proved" else out[:240], axioms,
        ))
        return ledger.solved

    def _commit(self, row, state, win, bundle, preds, ledger, backend, batch_idx, per_req_cap_s):
        marked = _is_marked_win(win)
        if marked and not self._certify_marked_win(row, win, ledger, backend, self.lib.proved_decls,
                                                  batch_idx, per_req_cap_s):
            return False
        # An ordinary winner's verifier timestamp can precede the sibling drain.
        if not ledger.account_post_win_overhead(max(0.0, (time.perf_counter() - ledger.t_end) * 1000)):
            ledger.t_end = None
            return False
        post_start = ledger.t_end
        scheduler = copy.deepcopy(self.scheduler)
        macros = copy.deepcopy(self.macros)
        pivots = self.lib.pivot_u.copy()
        tactic = ledger.win_tactic
        verified = next(rec for rec in reversed(ledger.attempts) if rec.status == "proved")
        scheduler.update(win["action_key"], preds, solved=True, worker_ms=verified.worker_elapsed_ms,
                         timed_out=False)
        if macros is not None and (marked or "first |" not in tactic):
            if win.get("peeled"):
                macros.learn_verified(row["name"], tactic, state["peeled"], bundle["peeled"])
            else:
                macros.learn_verified(row["name"], tactic, state, bundle)
        self.lib.update_pivot_stats(tactic, solved=True, timed_out=False)
        self.lib.add_verified(row, state, tactic)
        if ledger.account_post_win_overhead(max(0.0, (time.perf_counter() - post_start) * 1000)):
            self.scheduler = scheduler
            self.macros = macros
            return True
        self.lib.rollback_theorem(row["clean_name"])
        self.lib.pivot_u = pivots
        self.accepted_pairs = self.lib.accepted_pairs
        ledger.t_end = None
        return False
