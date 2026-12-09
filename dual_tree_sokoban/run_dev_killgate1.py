"""Development-only incidence screen, paired control comparison, and native calibration."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):  # Support both python -m and the specified file entry point.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "dual_tree_sokoban"

from .dual_tree import (ARMS, forward_branching_prefixes, load_donor_bank, mine_donor_banks,
                        moved_cell, save_donor_bank, search)
from .engine import (audit_splits, guard_unsealed, heuristic, is_solved, min_seed_distance_at_least_3,
                     replay_lurd, solve_state_with_soksolv)


class UnsoundPruneError(RuntimeError):
    """A native solution replayed from a state certified as losing."""


COHORTS = ("Microban", "Microban+MicrobanII")


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def screen_board(board, bank, args, emit):
    guard_unsealed(board)
    counts = Counter(dict.fromkeys(("prefixes", "legal_children", "vetoes",
                                    "rank_ge_3_vetoes", "strict_min_lead_ge_3_vetoes",
                                    "verified_sibling_edges", "unsound_prunes"), 0))
    hits = {name: [] for name in COHORTS}
    by_source = {name: Counter(dict.fromkeys(("vetoes", "rank_ge_3_vetoes",
                                              "strict_min_lead_ge_3_vetoes", "verified_sibling_edges"), 0))
                 for name in COHORTS}
    native_cache, veto_cache, lead_cache = {}, {}, {}

    def native(state, role):
        key = (state, role)
        if key not in native_cache:
            budget, procs = ((args.sibling_timeout_s, 4) if role == "sibling"
                             else (args.veto_sanity_timeout_s, 2))
            result = solve_state_with_soksolv(board, state, budget, procs)
            if not result["solved"] and is_solved(board, state):
                # Some native modes seek a further push from a solved layout.
                replay_lurd(board, "", state)
                result = dict(result, solved=True, verified=True, solution="", status="already_solved",
                              native_status=result["status"])
            native_cache[key] = result
        return native_cache[key]

    for i, (parent, prefix, children) in enumerate(forward_branching_prefixes(board, args.max_prefixes)):
        counts["prefixes"] += 1
        emit("prefix", index=i, pushes=prefix, boxes=parent.boxes, player=parent.player_comp_min,
             legal_actions=[a for a, _ in children])
        credited = set()
        for action, child in children:
            counts["legal_children"] += 1
            moved = moved_cell(board, action)
            # The same child can be reached by moving different boxes.
            match_key = (child, moved)
            if match_key not in veto_cache:
                veto_cache[match_key] = bank.tree.match(board, child, moved)
            matches = veto_cache[match_key]
            if not matches:
                continue
            counts["vetoes"] += 1
            if child not in lead_cache:
                lead_cache[child] = min_seed_distance_at_least_3(board, child)
            strict, diagnostic = lead_cache[child]
            ranks = {c.cert_id: c.proof["local_proof_rank"] for c in matches}
            active = {COHORTS[1]: sorted(ranks), COHORTS[0]: sorted(
                k for k in ranks if any(pack == "Microban" for pack, _ in bank.sources_for(k)))}
            for name, ids in active.items():
                if ids:
                    by_source[name]["vetoes"] += 1
                    by_source[name]["rank_ge_3_vetoes"] += any(ranks[k] >= 3 for k in ids)
                    by_source[name]["strict_min_lead_ge_3_vetoes"] += strict
            counts["rank_ge_3_vetoes"] += max(ranks.values()) >= 3
            counts["strict_min_lead_ge_3_vetoes"] += strict
            record = dict(prefix_index=i, push=action, boxes=child.boxes, player=child.player_comp_min,
                          local_ranks=ranks, strict_min_lead_ge_3=strict, **diagnostic)
            # Prespecified deterministic sanity sample of the remaining vetoes.
            if strict or is_solved(board, child) or (counts["vetoes"] - 1) % 50 == 0:
                sanity = native(child, "sanity")
                record["sanity"] = sanity
                if sanity["solved"]:
                    replay_lurd(board, sanity["solution"], child)
                    counts["unsound_prunes"] += 1
                    emit("unsound_prune", **record)
                    raise UnsoundPruneError(f"verified win on vetoed child of {board.pack_name} "
                                            f"{board.level_id} prefix {i}")
            if strict:
                alternatives = sorted(((p, s) for p, s in children if p != action),
                                      key=lambda pair: (heuristic(board, pair[1]), pair[0]))
                attempts = []
                for alt, sibling in alternatives[:4]:
                    result = native(sibling, "sibling")
                    attempts.append(dict(push=alt, boxes=sibling.boxes, player=sibling.player_comp_min,
                                         native=result))
                    if result["solved"]:
                        replay_lurd(board, result["solution"], sibling)
                        counts["verified_sibling_edges"] += 1
                        for cohort in COHORTS:
                            ids = active[cohort]
                            if ids:
                                by_source[cohort]["verified_sibling_edges"] += 1
                            if cohort in credited:
                                continue
                            if ids:
                                # One reproducible certificate attribution per parent, per cohort.
                                hit = dict(cert_id=ids[0], source=bank.sources_for(ids[0]),
                                           prefix_index=i, veto=action, winning_sibling=alt)
                                hits[cohort].append(hit)
                                credited.add(cohort)
                                emit("strict_hit", cohort=cohort, **hit)
                        break
                record["sibling_attempts"] = attempts
            emit("veto", **record)
    return dict(pack=board.pack_name, level_id=board.level_id, **counts, hits=hits, by_source=by_source)


def gate_results(boards, unsound):
    gates = {}
    for cohort in COHORTS:
        certs = {hit["cert_id"] for b in boards for hit in b["hits"][cohort]}
        distinct_boards = sum(bool(b["hits"][cohort]) for b in boards)
        gates[cohort] = dict(distinct_donor_certs=len(certs), distinct_dev_boards=distinct_boards,
                             strict_parents=sum(len(b["hits"][cohort]) for b in boards),
                             unsound_prunes=unsound,
                             passed=len(certs) >= 10 and distinct_boards >= 5 and unsound == 0)
    return gates


def run(args):
    if not 0 <= args.max_dev_boards <= 40 or args.max_prefixes < 0:
        raise ValueError("invalid Dev board/prefix limit")
    if min(args.dev_solve_budget_s, args.sibling_timeout_s, args.veto_sanity_timeout_s) <= 0:
        raise ValueError("solver budgets must be positive")
    started = time.monotonic()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    donors, dev, audit = audit_splits()
    write_json(out / "split_audit.json", audit)
    cache = Path(args.donor_bank_cache) if args.donor_bank_cache else out / "donor_bank.json"
    bank, cache_status = None, "mined"
    if cache.is_file():
        try:
            bank = load_donor_bank(cache, donors, args.include_microban_ii)
            cache_status = "loaded"
        except ValueError as exc:
            if args.donor_bank_cache:
                raise
            cache_status = f"rebuilt: {exc}"
    if bank is None:
        bank = mine_donor_banks(donors, args.include_microban_ii)
        save_donor_bank(bank, cache)
    selected = dev[:args.max_dev_boards]
    # The bank authenticates its source code, native solver and audited source
    # manifest. Bind these receipts to the exact bank and search implementation.
    files = {"donor_bank": cache, "search": Path(__file__).with_name("dual_tree.py"),
             "runner": Path(__file__)}
    fingerprints = {label: hashlib.sha256(path.read_bytes()).hexdigest() for label, path in files.items()}
    summary = dict(config=vars(args), sha256=fingerprints, bank_cache=str(cache), cache_status=cache_status,
                   bank={k: v for k, v in bank.stats.items() if k != "source_receipts"},
                   boards=[], unsound_prunes=0, comparison={}, screen_complete=False)
    summary_path = out / "dev_killgate1_summary.json"
    receipt_path = out / "dev_killgate1_receipts.jsonl"
    totals = {arm: Counter(solved=0, boards=0) for arm in (*ARMS, "soksolv")}
    with receipt_path.open("w", encoding="utf-8", buffering=1) as stream:
        def emit(kind, **data):
            stream.write(json.dumps(dict(kind=kind, pack=board.pack_name, level_id=board.level_id,
                                         **data), separators=(",", ":")) + "\n")
        try:
            for board in selected:
                result = screen_board(board, bank, args, emit)
                summary["boards"].append(result)
            if not args.skip_7arm:
                for idx, board in enumerate(selected):
                    # Rotate the starting arm to distribute order effects across boards.
                    order = ARMS[idx % len(ARMS):] + ARMS[:idx % len(ARMS)]
                    for arm in (*order, "soksolv"):
                        if arm == "soksolv":
                            result = solve_state_with_soksolv(board, board.initial_state,
                                                              args.dev_solve_budget_s, 4)
                        else:
                            result = search(board, arm, bank, wall_s=args.dev_solve_budget_s)
                        if result["solved"]:
                            replay_lurd(board, result["solution"])
                        emit("comparison", method=arm, result=result)
                        t = totals[arm]
                        for key in ("solved", "verified", "nodes_expanded", "wall_s", "checks", "vetoes",
                                    "veto_to_tplus_reprioritizations", "tplus_to_tminus_refinements"):
                            t[key] += result.get(key, 0)
                        t["boards"] += 1
                        summary["comparison"][arm] = dict(t)
            summary["screen_complete"] = True
        except UnsoundPruneError:
            summary["unsound_prunes"] += 1
            raise
        finally:
            summary["gates"] = gate_results(summary["boards"], summary["unsound_prunes"])
            if not args.include_microban_ii:
                summary["gates"][COHORTS[1]] = {"evaluated": False}
            summary["full_cohort_run"] = len(summary["boards"]) == 40
            summary["wall_s"] = time.monotonic() - started
            write_json(summary_path, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-microban-ii", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--donor-bank-cache")
    parser.add_argument("--max-prefixes", type=int, default=200)
    parser.add_argument("--dev-solve-budget-s", type=float, default=3.0)
    parser.add_argument("--sibling-timeout-s", type=float, default=8.0)
    parser.add_argument("--veto-sanity-timeout-s", type=float, default=3.0)
    parser.add_argument("--max-dev-boards", type=int, default=40)
    parser.add_argument("--skip-7arm", action="store_true")
    parser.add_argument("--output-dir", default="dual_tree_sokoban/results")
    summary = run(parser.parse_args())
    print(json.dumps({k: summary[k] for k in ("wall_s", "full_cohort_run", "gates")}))


if __name__ == "__main__":
    main()
