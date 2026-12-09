import hashlib
import json
import subprocess
import sys
import tempfile
import time
from collections import deque
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from . import donor_bank as donor
from . import dual_tree as dt
from . import engine
from . import patch_certifier as pc
from . import run_dev_killgate1 as gate


@pytest.mark.parametrize("column,expected,ball_size", [(1, 0, 5), (2, 1, 12), (3, 2, 13), (4, ">=3", 13)])
def test_exact_two_push_ball(column, expected, ball_size):
    # A single box first becomes statically lost on the left wall. These
    # placements put it exactly 0, 1, 2 and 3 left pushes from that wall.
    rows = [list("###########" if i in (0, 10) else "#         #") for i in range(11)]
    rows[6][6], rows[4][4], rows[5][column] = ".", "@", "$"
    board = engine.board_from_rows(["".join(row) for row in rows])
    strict, diagnostic = engine.min_seed_distance_at_least_3(board, board.initial_state)
    assert strict == (expected == ">=3")
    assert diagnostic == {"min_seed_depth": expected, "ball_states_checked": ball_size,
                          "seed_type_if_found": None if strict else "static_matching"}


def test_split_audit_and_seal(monkeypatch):
    from .dual_tree import search, forward_branching_prefixes
    from .donor_bank import mine_donor_banks, candidate_windows, replay_macro
    from .patch_certifier import make_patch

    hashed = []
    canonicalize = engine.canonical_board_hash_d4
    def record(board):
        if board.pack_name in engine.SEALED_TARGET_PACKS:
            hashed.append(board.pack_name)
        return canonicalize(board)
    monkeypatch.setattr(engine, "canonical_board_hash_d4", record)
    donors, dev, audit = engine.audit_splits()
    assert sorted(hashed) == ["Sokodeal"] * 100 + ["Zbigniew Kornas"] * 48
    assert audit["overlaps_after_dedup"] == {"source_dev": 0, "source_sealed": 0, "dev_sealed": 0}
    assert len(donors) == len({canonicalize(b) for b in donors})
    assert {canonicalize(b) for b in donors}.isdisjoint(canonicalize(b) for b in dev)
    assert audit["dev_boards"] == [
        dict(pack=b.pack_name, level_id=b.level_id, d4_hash=canonicalize(b),
             sha256_selection_key=hashlib.sha256(f"{b.pack_name}:{b.level_id}".encode()).hexdigest(),
             n_boxes=len(b.initial_boxes), height=b.height, width=b.width) for b in dev]
    for pack, size in ((engine.DEV_PACKS[0], 30), (engine.DEV_PACKS[1], 108)):
        expected_ids = sorted(range(1, size + 1), key=lambda i:
                              hashlib.sha256(f"{pack}:{i}".encode("utf-8")).hexdigest())[:20]
        assert [b.level_id for b in dev if b.pack_name == pack] == expected_ids

    # Synthetic pack-labelled boards exercise the guard without exposing any
    # real sealed board to an entrypoint outside the split-audit hash routine.
    for pack in engine.SEALED_TARGET_PACKS:
        board = replace(donors[0], pack_name=pack)
        state = board.initial_state
        box = state.boxes[0]
        actions = (lambda: search(board),
                   lambda: list(forward_branching_prefixes(board, 1)),
                   lambda: mine_donor_banks([board], workers=1),
                   lambda: list(candidate_windows(board, state, box)),
                   lambda: make_patch(board, state, 0, 0, 4, 4, (box,)),
                   lambda: replay_macro(board, state, ()),
                   lambda: engine.solve_state_with_soksolv(board, state),
                   lambda: engine.legal_pushes(board, state),
                   lambda: engine.min_seed_distance_at_least_3(board, state))
        for operation in actions:
            with pytest.raises(RuntimeError, match="^SEALED_TARGET_VIOLATION$"):
                operation()


def test_xsb_normalization_and_validation(monkeypatch):
    xsb = ("; First\n   ######\n   #@-$.#\n   ######\n\n"
           "; Second\n#######\n#@_$.##   #*#\n#######\n")
    monkeypatch.setattr(Path, "read_text", lambda self, encoding: xsb)
    a, b = engine.parse_xsb_file("synthetic.xsb", "synthetic")
    assert (a.title, b.title, a.level_id, b.level_id) == ("First", "Second", 1, 2)
    assert (a.width, a.height, len(a.floor)) == (6, 3, 4)
    assert engine.canonical_board_hash_d4(a) == engine.canonical_board_hash_d4(b)
    for row in ("#@ @$.#", "# $.  #", "#@$   #", "#@x$. #", "# @$.# #. $#"):
        with pytest.raises(ValueError):
            engine.board_from_rows(["#" * len(row), row, "#" * len(row)])


def test_seed_detectors_matching_and_freezes():
    hall = engine.board_from_rows(["#########", "# $$  . #", "#      @#", "#   .   #", "#########"])
    assert all(hall.goals_by_box[b] for b in hall.initial_boxes)
    assert len(set().union(*(hall.goals_by_box[b] for b in hall.initial_boxes))) == 1
    assert engine.is_static_matching_dead(hall, hall.initial_boxes)
    cycle = engine.board_from_rows(["########", "#@  .. #", "# $$   #", "# $$   #", "#   .. #", "########"])
    assert not engine.is_static_matching_dead(cycle, cycle.initial_boxes)
    assert engine.is_freeze_dead(cycle, cycle.initial_boxes)
    assert engine.has_zero_legal_pushes(cycle, cycle.initial_state)
    parked = engine.board_from_rows(["#####", "#@ *#", "#####"])
    assert not engine.has_zero_legal_pushes(parked, parked.initial_state)
    assert not engine.is_freeze_dead(parked, parked.initial_boxes)
    assert not engine.min_seed_distance_at_least_3(parked, parked.initial_state)[0]


def test_independent_replayers_and_native_substate(monkeypatch):
    board = engine.board_from_rows(["#######", "# @$. #", "#######"])
    box = board.initial_boxes[0]
    assert engine.replay_pushes(board, [(box, "R")]) == "R"
    assert engine.is_solved(board, engine.replay_lurd(board, "R"))
    for corrupt in ("", "r", "U", "u", "Q", "RR"):
        with pytest.raises(ValueError):
            engine.replay_lurd(board, corrupt)
    for corrupt in ([], [(box + 1, "R")], [(box, "L")], [(box, "D")], [(box, "r")]):
        with pytest.raises(ValueError):
            engine.replay_pushes(board, corrupt)
    board = engine.parse_xsb_file(engine.LEVELS_DIR / "Microban.xsb", "Microban")[0]
    first = engine.solve_state_with_soksolv(board, board.initial_state)
    assert first["solved"] and first["verified"]
    trace = engine.trace_lurd(board, first["solution"])
    assert len(trace) > 1
    substate = trace[0][1]
    suffix = engine.solve_state_with_soksolv(board, substate)
    assert suffix["solved"] and suffix["verified"]
    assert engine.is_solved(board, engine.replay_lurd(board, suffix["solution"], substate))
    assert engine.is_solved(board, engine.replay_lurd(board, engine.replay_pushes(board, [p for p, _ in trace])))

    def corrupted_native(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 0, json.dumps({"solved": True, "solution": "X"}), "")
    monkeypatch.setattr(engine, "_run_native", corrupted_native)
    with pytest.raises(ValueError, match="invalid LURD"):
        engine.solve_state_with_soksolv(board, substate)


def test_donor_cache_roundtrip_and_revalidation():
    donors = engine.parse_xsb_file(engine.LEVELS_DIR / "Microban.xsb", "Microban")[:2]
    mislabeled = replace(donors[0], level_id=donors[1].level_id)
    with pytest.raises(ValueError, match="outside audited source manifest"):
        donor.mine_donor_banks([mislabeled], include_microban_ii=False, workers=1)
    bank = donor.mine_donor_banks(donors, include_microban_ii=False, workers=1)
    assert bank.stats["solved_donors"] == 2
    assert all(r["verified"] for r in bank.stats["source_receipts"])
    assert bank.stats["mining_cpu_s"] > 0
    assert bank.raw and bank.prime and bank.macros
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp) / "bank.json"
        donor.save_donor_bank(bank, cache)
        frozen = donor.load_donor_bank(cache, donors, include_microban_ii=False)
        assert frozen.macros == bank.macros
        assert frozen.links == bank.links
        assert frozen.manifest == bank.manifest
        assert frozen.stats == bank.stats
        assert frozen.sources == bank.sources
        assert all(cert.prime for cert in frozen.prime)
        assert all(frozen.tree.provenance[c.cert_id] == set(bank.sources_for(c.cert_id))
                   for c in frozen.prime)
        assert {c.cert_id for c in frozen.raw} == {c.cert_id for c in bank.raw}
        assert frozen.raw_tree.exact_raw
        assert not frozen.tree.exact_raw
        with pytest.raises(ValueError, match="source policy"):
            donor.load_donor_bank(cache, donors, include_microban_ii=True)
        with pytest.raises(ValueError, match="manifest"):
            donor.load_donor_bank(cache, donors[:1], include_microban_ii=False)
        # An internally consistent checksum does not establish the cached proof.
        data = json.loads(cache.read_text())
        data.pop("digest")
        data["raw"][0]["non_goals"] = []
        payload = json.dumps(data, separators=(",", ":"), sort_keys=True).encode()
        data["digest"] = hashlib.sha256(payload).hexdigest()
        cache.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="invalid cached patch certificate"):
            donor.load_donor_bank(cache, donors, include_microban_ii=False)


def test_flat_memory_requires_the_exact_donor_geometry():
    from .engine import board_from_rows
    from .patch_certifier import CliffAntiTree, certify_patch, make_patch

    rows = ["########", "#$    .#", "#   @  #", "#      #", "########"]
    source = board_from_rows(rows)
    target = board_from_rows([*rows[:2], "# # @  #", *rows[3:]])
    patch = make_patch(source, source.initial_state, 0, 0, 4, 4, source.initial_boxes)
    raw = certify_patch(patch, "Microban", 1, minimize=False)
    assert raw is not None
    flat = CliffAntiTree((raw,), exact_raw=True)
    assert flat.matches_at(source, source.initial_state, patch, 0, 0)
    assert not flat.matches_at(target, target.initial_state, patch, 0, 0)
    assert CliffAntiTree((raw,)).matches_at(target, target.initial_state, patch, 0, 0)


# Exact ground truth is computed from all legal pushes, including pushes out
# of solved placements. Neither traversal consults a deadlock seed or a veto.


def _reachable_and_winning(board):
    start = board.initial_state
    reachable = [start]
    incoming = {start: []}
    for state in reachable:
        for _, child in engine.legal_pushes(board, state):
            if child not in incoming:
                incoming[child] = []
                reachable.append(child)
            incoming[child].append(state)
    winning = {s for s in reachable if frozenset(s.boxes) == board.goals}
    queue = deque(winning)
    while queue:
        for parent in incoming[queue.popleft()]:
            if parent not in winning:
                winning.add(parent)
                queue.append(parent)
    return reachable, winning


def test_exhaustive_microban_ground_truth_for_raw_and_prime_vetoes():
    boards = engine.parse_xsb_file(engine.LEVELS_DIR / "Microban.xsb", "Microban")
    ids = (1, 2, 3, 4, 5, 6, 8)
    subset = [boards[i-1] for i in ids]
    bank = donor.mine_donor_banks(subset, include_microban_ii=False, workers=1)
    assert bank.raw and bank.prime and bank.links
    assert all(pc.verify_prime_escape_twins(c) for c in bank.prime)
    # Use the unrestricted monotone matcher even for the raw guards. The
    # flat control's exact-geometry requirement further narrows its matches.
    trees = (pc.CliffAntiTree(bank.raw), bank.tree)
    # Frozen totals catch accidental enumeration caps or early success stops.
    expected = ((56, 15), (971, 8), (175, 27), (1159, 45),
                (17587, 445), (2818, 296), (267, 82))
    nonvacuous = [False, False]
    for board, counts in zip(subset, expected):
        reachable, winning = _reachable_and_winning(board)
        assert (len(reachable), len(winning)) == counts
        for state in winning:
            for tree in trees:
                assert not tree.match(board, state), (board.level_id, state)
        for i, tree in enumerate(trees):
            if not nonvacuous[i]:
                nonvacuous[i] = any(tree.match(board, s) for s in reachable if s not in winning)
    assert all(nonvacuous)


_TRAPPED = ("########", "# #    #", "##$ .  #", "#  @   #", "#      #", "########")
_OPENED = _TRAPPED[:2] + ("# $ .  #",) + _TRAPPED[3:]


def _corner_certificate():
    board = engine.board_from_rows(_TRAPPED)
    patch = pc.make_patch(board, board.initial_state, 0, 0, 5, 5, board.initial_boxes)
    cert = pc.certify_patch(patch)
    assert cert is not None and cert.prime
    return board, cert


def test_prime_guard_and_globally_solvable_escape_twins():
    board, cert = _corner_certificate()
    tree = pc.CliffAntiTree([cert])
    assert pc.verify_prime_escape_twins(cert)
    assert tree.match(board, board.initial_state) == [cert]
    assert (2, 1) in cert.walls and (2, 2) in cert.non_goals

    wall_twin = engine.board_from_rows(_OPENED)
    solution = engine.replay_pushes(wall_twin, [(2*wall_twin.width+2, "R"),
                                             (2*wall_twin.width+3, "R")])
    assert engine.is_solved(wall_twin, engine.replay_lurd(wall_twin, solution))
    # Move the existing goal onto the trapped box to keep the global XSB
    # balanced. The previous location is unconstrained by the prime guard.
    goal_twin = engine.board_from_rows(_TRAPPED[:2] + ("##*    #",) + _TRAPPED[3:])
    assert (2, 4) not in cert.non_goals
    assert engine.is_solved(goal_twin, engine.replay_lurd(goal_twin, ""))
    for twin in (wall_twin, goal_twin):
        assert not tree.matches_at(twin, twin.initial_state, cert.patch, 0, 0)
        assert not tree.match(twin, twin.initial_state)


def _turn_rows(rows, symmetry):
    grid = tuple(row[::-1] if symmetry >= 4 else row for row in rows)
    for _ in range(symmetry % 4):
        grid = tuple("".join(column) for column in zip(*grid[::-1]))
    return grid


def test_d4_board_hash_veto_and_exact_macro_replay_all_orientations():
    base, cert = _corner_certificate()
    tree = pc.CliffAntiTree([cert])
    solved_twin = engine.board_from_rows(_OPENED)
    macro = donor.Macro.from_pushes((((0, 0), "R"), ((0, 1), "R")), "Microban", 1)
    index = donor.MacroIndex([macro])
    for sym in range(8):
        board = engine.board_from_rows(_turn_rows(_TRAPPED, sym))
        twin = engine.board_from_rows(_turn_rows(_OPENED, sym))
        assert engine.canonical_board_hash_d4(board) == engine.canonical_board_hash_d4(base)
        assert engine.canonical_board_hash_d4(twin) == engine.canonical_board_hash_d4(solved_twin)
        oriented = pc.oriented_patch(cert.patch, sym)
        assert pc.patch_signature(oriented) == cert.cert_id
        assert pc.verify_relaxed_dead(oriented)["dead"]
        assert tree.match(board, board.initial_state) == [cert]
        assert not tree.match(twin, twin.initial_state)
        sequences = [seq for push, _ in engine.legal_pushes(twin, twin.initial_state)
                     for _, seq in index.candidates(twin, twin.initial_state, push)]
        for seq in sequences:
            result = donor.replay_macro(twin, twin.initial_state, seq)
            if result is not None and engine.is_solved(twin, result):
                assert engine.replay_lurd(twin, engine.replay_pushes(twin, seq)) == result
                break
        else:
            pytest.fail(f"orientation {sym} lost its legal winning macro")


def test_relaxed_ports_sealed_anchor_budget_and_scc_ranks():
    h = w = 4
    core = frozenset((r, c) for r in range(h) for c in range(w))
    ring = frozenset([(r, c) for r in (-1, h) for c in range(w)] +
                     [(r, c) for c in (-1, w) for r in range(h)])
    corridor = {(0, 1), (1, 1), (2, 1)}
    patch = pc.Patch(h, w, (core-corridor) | ring, {(0, 1)}, {(0, 1)}, None)
    assert patch.comp_0 == pc.SEALED_OUTSIDE
    assert pc.verify_relaxed_dead(patch)["dead"]
    opened = replace(patch, walls=patch.walls - {(-1, 1)})
    assert opened.comp_0 == pc.EXT
    assert pc.verify_relaxed_dead(opened)["witness"] == [((0, 1), "D")]

    # A trapped player remains at the original interior anchor when the
    # retained wall is removed and suddenly connects both inner components.
    split_core = {(1, 0), (1, 1), (1, 3)}
    split = pc.Patch(h, w, (core-split_core) | ring, {(1, 1)}, {(1, 1)}, (1, 3))
    assert pc.verify_relaxed_dead(split)["dead"]
    joined = replace(split, walls=split.walls-{(1, 2)})
    assert pc.verify_relaxed_dead(joined)["witness"] == [((1, 1), "L")]

    cycle = pc.Patch(h, w, ring, core, {(1, 1)}, (0, 0))
    unknown = pc.verify_relaxed_dead(cycle, max_states=1)
    assert not unknown["dead"] and unknown["witness"] is None and unknown["status"] == "budget"
    proof = pc.verify_relaxed_dead(cycle)
    assert proof["dead"] and proof["s0_in_cyclic_scc"]
    assert proof["max_scc_size"] > 1 and proof["local_proof_rank"] >= 2
    assert sum(proof["proof_dag"]["layer_sizes"]) == proof["scc_count"]
    assert proof["reachable_dead_states"] > proof["scc_count"]


def test_all_seven_arms_are_sound_replayed_and_repeatable(monkeypatch):
    boards = engine.parse_xsb_file(engine.LEVELS_DIR / "Microban.xsb", "Microban")[:3]
    bank = donor.mine_donor_banks(boards, workers=1)
    winners = {b: _reachable_and_winning(b)[1] for b in boards}
    run_checks = dt.Docking.run

    def observed(ctx, parent, children):
        vetoed, extensions = run_checks(ctx, parent, children)
        assert all(s not in winners[ctx.board] for p, s in children if p in vetoed)
        return vetoed, extensions
    monkeypatch.setattr(dt.Docking, "run", observed)
    refinements = 0
    for board in boards:
        for arm in dt.ARMS:
            run = dt.search(board, arm, bank, wall_s=20, max_expansions=1000, max_checks=5000)
            again = dt.search(board, arm, bank, wall_s=20, max_expansions=1000, max_checks=5000)
            assert {k: v for k, v in run.items() if k not in ("wall_s", "setup_s", "check_ns")} == {
                k: v for k, v in again.items() if k not in ("wall_s", "setup_s", "check_ns")}
            assert run["solved"] and run["verified"] and run["checks"] <= 5000
            assert engine.is_solved(board, engine.replay_lurd(board, run["solution"]))
            if arm == dt.ADAPTIVE:
                refinements += run["tplus_to_tminus_refinements"]
            else:
                assert run["tplus_to_tminus_refinements"] == run["veto_to_tplus_reprioritizations"] == 0
            if arm == dt.TARGET:
                assert run["target_proofs"] > 0 and run["guard_checks"] == run["macro_checks"] == 0
    assert refinements > 0


def test_real_donor_veto_changes_next_sibling_macro():
    boards = engine.parse_xsb_file(engine.LEVELS_DIR / "Microban.xsb", "Microban")[:3]
    bank = donor.mine_donor_banks(boards, workers=1)
    board = boards[2]
    # A reachable Microban 3 parent. The flat box indices refer to its cropped XSB.
    prefix = ((24, "L"), (23, "L"), (22, "L"), (21, "R"), (22, "D"),
              (33, "U"), (24, "L"), (23, "L"), (22, "L"), (21, "D"))
    parent = board.initial_state
    for push in prefix:
        parent = dict(engine.legal_pushes(board, parent))[push]
    children = [(p, s) for p, s in engine.legal_pushes(board, parent) if not engine.seed_type(board, s)]
    winning = _reachable_and_winning(board)[1]
    for push, state in children:
        for cert in bank.tree.match(board, state, dt.moved_cell(board, push)):
            # Keep other legitimate guard checks in the queue so the
            # intervention has a distinct nominal next check to displace.
            poles = SimpleNamespace(tree=pc.CliffAntiTree([cert, *bank.prime[:2]]),
                                    macro_index=bank.macro_index)
            ctx = dt.Docking(board, dt.ADAPTIVE, poles, time.monotonic()+10, 500, 96)
            vetoed, _ = ctx.run(parent, children)
            assert all(s not in winning for p, s in children if p in vetoed)
            if ctx.stats["veto_to_tplus_reprioritizations"]:
                event = next(e for e in ctx.events if e["kind"] == "veto_to_tplus")
                assert event["vetoed"] in vetoed and event["promoted"] not in vetoed
                assert event["released"] > 0 and event["live_before"] > event["live_after"]
                assert event["cert_id"] in poles.tree.certs and event["macro_id"]
                return
    pytest.fail("a reachable veto failed to displace the scheduled check with a sibling macro")


def test_exact_gate_threshold():
    rows = [dict(hits={group: [{"cert_id": str(2*i+j)} for j in range(2)]
                       for group in gate.COHORTS}) for i in range(5)]
    empty = {"hits": {group: [] for group in gate.COHORTS}}
    complete = rows + [empty] * 35
    assert all(g["passed"] for g in gate.gate_results(complete, 0, formal_gate_eligible=True).values())
    assert not any(g["passed"] for g in gate.gate_results(rows[:-1] + [empty] * 36, 0,
                                                          formal_gate_eligible=True).values())
    assert not any(g["passed"] for g in gate.gate_results(complete, 1, formal_gate_eligible=True).values())


@pytest.mark.parametrize("count,prefixes,allow_extra,augmented,interrupt", [
    (5, 200, False, False, False), (40, 199, False, False, False),
    (40, 201, True, True, False), (40, 200, True, False, False),
    (40, 200, False, False, True), (40, 200, False, False, False),
])
def test_gate_eligibility_through_runner(monkeypatch, tmp_path, count, prefixes,
                                         allow_extra, augmented, interrupt):
    # Simulate threshold-satisfying hits and a comparison failure after all 40
    # screen rows have been written. No native solves or board searches run here.
    boards = [SimpleNamespace(pack_name="dev", level_id=i) for i in range(40)]
    monkeypatch.setattr(gate, "audit_splits", lambda: ([], boards, {}))
    bank = SimpleNamespace(stats={})
    def mine(donors, include):
        assert include == augmented
        return bank

    monkeypatch.setattr(gate, "mine_donor_banks", mine)
    monkeypatch.setattr(gate, "save_donor_bank", lambda bank, cache: cache.write_text("{}"))

    def screen(board, bank, args, emit):
        hits = [{"cert_id": f"{board.level_id}-{j}"} for j in range(2)]
        return {"hits": {cohort: hits for cohort in gate.COHORTS}}

    monkeypatch.setattr(gate, "screen_board", screen)
    argv = ["gate", "--max-dev-boards", str(count), "--max-prefixes", str(prefixes),
            "--output-dir", str(tmp_path)]
    if allow_extra:
        argv.append("--allow-diagnostic-prefixes")
    if augmented:
        argv.append("--include-microban-ii")
    if not interrupt:
        argv.append("--skip-7arm")
    monkeypatch.setattr(sys, "argv", argv)
    if interrupt:
        def stop(*args, **kwargs):
            raise RuntimeError("comparison interrupted")
        monkeypatch.setattr(gate, "search", stop)
        with pytest.raises(RuntimeError, match="comparison interrupted"):
            gate.main()
    else:
        gate.main()
    summary = json.loads((tmp_path / "dev_killgate1_summary.json").read_text())
    assert summary["config"]["include_microban_ii"] == augmented
    assert summary["donor_cohort_mode"] == ("sensitivity_augmented_microban_ii" if augmented
                                            else "prescribed_microban")
    complete = count == 40 and prefixes == 200 and not interrupt
    eligible = complete and not allow_extra
    assert summary["full_cohort_run"] == eligible
    assert summary["formal_gate_eligible"] == eligible
    assert summary["gates"]["Microban"]["distinct_donor_certs"] >= 10
    expected_status = "passed" if eligible else "diagnostic_only"
    assert summary["gates"]["Microban"]["status"] == expected_status
    assert summary["status"] == ("incomplete" if interrupt else expected_status)
    assert summary["gates"]["Microban"]["passed"] == eligible
    assert summary["gates"][gate.COHORTS[1]]["passed"] == (eligible and augmented)


def test_overlong_prefix_screen_requires_explicit_diagnostic_flag():
    with pytest.raises(ValueError, match="--allow-diagnostic-prefixes"):
        gate.run(SimpleNamespace(max_dev_boards=40, max_prefixes=201))


def test_verified_sanity_win_stops_screen(monkeypatch):

    board = engine.board_from_rows(["#######", "#. $ @#", "#     #", "#######"])
    parent = board.initial_state
    children = engine.legal_pushes(board, parent)
    push, child = next((p,s) for p,s in children if p[1] == "L")
    assert len(children) >= 2
    cert = SimpleNamespace(cert_id="planted-false-veto", proof={"local_proof_rank": 0})
    bank = SimpleNamespace(tree=SimpleNamespace(match=lambda b,s,m: [cert] if s == child else []),
                           sources_for=lambda _: (("Microban", 1),))
    monkeypatch.setattr(gate, "forward_branching_prefixes", lambda b,n: [(parent, (), children)])
    monkeypatch.setattr(gate, "min_seed_distance_at_least_3", lambda b,s: (True, {
        "min_seed_depth": ">=3", "seed_type_if_found": None, "ball_states_checked": 1}))
    events = []
    with pytest.raises(gate.UnsoundPruneError):
        gate.screen_board(board, bank, SimpleNamespace(max_prefixes=1, sibling_timeout_s=2,
                          veto_sanity_timeout_s=2), lambda kind, **d: events.append((kind, d)))
    kind, data = events[-1]
    assert kind == "unsound_prune"
    assert engine.is_solved(board, engine.replay_lurd(board, data["sanity"]["solution"], child))


@pytest.fixture
def screen_lane():
    board = engine.board_from_rows(["############", "#          #", "#          #",
                                    "#   $   . @#", "#          #", "#          #",
                                    "############"])
    return board


def _walk_prefix(board, directions):
    state = board.initial_state
    pushes = []
    for direction in directions:
        push = (state.boxes[0], direction)
        state = dict(engine.legal_pushes(board, state))[push]
        pushes.append(push)
    return state, tuple(pushes), engine.legal_pushes(board, state)


def _plant_screen(monkeypatch, board, prefixes, vetoes, strict_vetoes, native_wins):
    cert = SimpleNamespace(cert_id="planted", proof={"local_proof_rank": 3})
    tree = SimpleNamespace(match=lambda b, state, moved: [cert] if state in vetoes else [])
    bank = SimpleNamespace(tree=tree, sources_for=lambda _: (("Microban", 1),))
    monkeypatch.setattr(gate, "forward_branching_prefixes", lambda b, limit: prefixes)
    monkeypatch.setattr(gate, "min_seed_distance_at_least_3",
                        lambda b, state: (state in strict_vetoes, {}))

    def fake_native(b, state, budget, procs):
        if procs == 4 and state in native_wins:
            box, = state.boxes
            goal, = b.goals
            solution = engine.replay_pushes(b, [(pos, "R") for pos in range(box, goal)], state)
            return dict(solved=True, verified=True, status="solved", solution=solution, wall_s=0.25)
        return dict(solved=False, verified=False, status="timeout", solution="", wall_s=0.5)

    monkeypatch.setattr(gate, "solve_state_with_soksolv", fake_native)
    args = SimpleNamespace(max_prefixes=len(prefixes), sibling_timeout_s=8, veto_sanity_timeout_s=3,
                           include_microban_ii=False)
    events = []
    return events, lambda: gate.screen_board(board, bank, args,
                                              lambda kind, **data: events.append((kind, data)))


def test_parent_first_replays_suffix_and_reuses_intermediate_parent(monkeypatch, screen_lane):
    board = screen_lane
    parent = board.initial_state
    prefixes = [_walk_prefix(board, path) for path in ("", "R")]
    vetoes = {_walk_prefix(board, path)[0] for path in ("U", "D", "RU")}
    events, run_screen = _plant_screen(monkeypatch, board, prefixes, vetoes, vetoes, {parent})
    result = run_screen()

    calls = [d for kind, d in events if kind == "native_call"]
    assert [(c["role"], c["timeout_s"], c["procs"]) for c in calls] == [
        ("sanity", 3, 2), ("parent", 8, 4), ("sanity", 3, 2), ("sanity", 3, 2)]
    assert result["native_calls"] == len(calls) == len({c["call_id"] for c in calls})
    assert result["native_wall_s"] == sum(c["result"]["wall_s"] for c in calls)
    assert result["unsound_prunes"] == 0
    assert not result["hits"]["Microban+MicrobanII"]
    assert len(result["hits"]["Microban"]) == 2
    witnessed = [d for kind, d in events if kind == "veto" and "sibling_witness" in d]
    assert [d["parent_probe"]["status"] for d in witnessed] == ["solved", "verified_suffix"]
    for (_, _, children), d in zip(prefixes, witnessed):
        witness = d["sibling_witness"]
        assert witness["push"][1] == "R" and d["push"] != witness["push"]
        assert witness["call_id"] == calls[1]["call_id"]
        sibling = dict(children)[witness["push"]]
        assert engine.is_solved(board, engine.replay_lurd(board, witness["solution"], sibling))


@pytest.mark.parametrize("winning_role", ["parent", "sibling"])
def test_new_native_path_intersects_prior_intermediate_veto(monkeypatch, screen_lane, winning_role):
    board = screen_lane
    original = _walk_prefix(board, "")
    earlier_prefix = _walk_prefix(board, "RRU")
    prior_veto = _walk_prefix(board, "RR")[0]
    current_veto = _walk_prefix(board, "U")[0]
    winning_start = original[0] if winning_role == "parent" else _walk_prefix(board, "R")[0]
    events, run_screen = _plant_screen(monkeypatch, board, [earlier_prefix, original],
                                       {prior_veto, current_veto}, {current_veto}, {winning_start})
    with pytest.raises(gate.UnsoundPruneError):
        run_screen()
    assert not any(kind == "strict_hit" for kind, _ in events)
    assert events[-2][0] == "native_call" and events[-2][1]["role"] == winning_role
    kind, data = events[-1]
    assert kind == "unsound_prune" and data["prefix_index"] == 0 and data["unsound_prunes"] == 1
    assert data["boxes"] == prior_veto.boxes and data["sanity"]["status"] == "timeout"
    assert data["winning_witness"]["call_id"] == events[-2][1]["call_id"]
    assert engine.is_solved(board, engine.replay_lurd(board, data["winning_witness"]["solution"], prior_veto))


@pytest.mark.parametrize("later_path", ["R", "RR", "RRRR"])
def test_new_veto_intersects_cached_win_before_sanity(monkeypatch, screen_lane, later_path):
    board = screen_lane
    first_veto = _walk_prefix(board, "U")[0]
    later_veto = _walk_prefix(board, later_path)[0]
    # Approach the vetoed cell from above, including the solved endpoint case.
    later_prefix = _walk_prefix(board, later_path + "U")
    events, run_screen = _plant_screen(monkeypatch, board, [_walk_prefix(board, ""), later_prefix],
                                       {first_veto, later_veto}, {first_veto}, {board.initial_state})
    with pytest.raises(gate.UnsoundPruneError):
        run_screen()
    record = events[-1][1]
    assert events[-1][0] == "unsound_prune" and record["boxes"] == later_veto.boxes
    assert [d["role"] for kind, d in events if kind == "native_call"] == ["sanity", "parent"]
    assert engine.is_solved(board, engine.replay_lurd(board, record["winning_witness"]["solution"], later_veto))


def test_parent_win_through_veto_stops_before_sibling_credit(monkeypatch, screen_lane):
    board = screen_lane
    veto = _walk_prefix(board, "R")[0]
    events, run_screen = _plant_screen(monkeypatch, board, [_walk_prefix(board, "")],
                                       {veto}, {veto}, {board.initial_state})
    with pytest.raises(gate.UnsoundPruneError):
        run_screen()
    assert events[-1][0] == "unsound_prune" and events[-1][1]["boxes"] == veto.boxes
    assert not any(kind == "strict_hit" for kind, _ in events)


def test_failed_parent_probes_only_top_two_and_skips_known_failures(monkeypatch, screen_lane):
    board = screen_lane
    prefix = _walk_prefix(board, "")
    vetoes = {_walk_prefix(board, path)[0] for path in ("L", "D")}
    events, run_screen = _plant_screen(monkeypatch, board, [prefix], vetoes, vetoes, set())
    result = run_screen()
    veto_records = [d for kind, d in events if kind == "veto"]
    assert len(veto_records) == 2 and not result["verified_sibling_edges"]
    for record in veto_records:
        top_two = sorted(((act, state) for act, state in prefix[2] if act != record["push"]),
                         key=lambda pair: (engine.heuristic(board, pair[1]), pair[0]))[:2]
        assert [a["push"] for a in record["sibling_attempts"]] == [p for p, _ in top_two]
    calls = [d for kind, d in events if kind == "native_call"]
    assert [c["role"] for c in calls] == ["sanity", "parent", "sibling", "sibling", "sanity"]
    assert veto_records[1]["parent_probe"]["cached"]
    assert all(a["status"] == "skipped_dead_or_timed_out" for a in veto_records[1]["sibling_attempts"])


def test_macro_requires_target_goal_for_in_window_tag():
    source = engine.board_from_rows(["#########", "#@ $ .  #", "#########"])
    target = engine.board_from_rows(["#########", "#@ $  . #", "#########"])
    first = (source.initial_boxes[0], "R")
    macros = donor._mine_macros(source, engine.trace_lurd(source, "rRR"))
    index = donor.MacroIndex(macros)
    [(mid, parked)] = index.candidates(source, source.initial_state, first)
    assert engine.is_solved(source, donor.replay_macro(source, source.initial_state, parked))
    [(target_mid, moved_goal)] = index.candidates(target, target.initial_state, first)
    assert target_mid == mid and moved_goal == parked
    end = target.initial_state
    for push in moved_goal:
        end = dict(engine.legal_pushes(target, end))[push]
    assert donor.replay_macro(target, target.initial_state, moved_goal) is None

    # A different donor contract ends its two pushes outside the window.
    exiting = donor.MacroIndex(donor._mine_macros(target, engine.trace_lurd(target, "rRRR")))
    assert any(donor.replay_macro(target, target.initial_state, placement) == end
               for _, placement in exiting.candidates(target, target.initial_state, first)
               if placement.pushes == parked.pushes)


@pytest.mark.parametrize("tamper,reason", [
    ("three_boxes_on_microban_1", "donor extraction box configuration"),
    ("donor_hash", "D4 hash mismatch"),
    ("prime_attribution", "validated raw lineage"),
    ("unrelated_raw_lineage", "invalid prime certificate derivation"),
])
def test_donor_origin_bound_to_live_microban_and_prime_lineage(tmp_path, tamper, reason):
    donors = engine.parse_xsb_file(engine.LEVELS_DIR / "Microban.xsb", "Microban")[:2]
    one, two = donors
    assert len(one.initial_boxes) == 2
    # A real reachable three-tag raw extraction on Microban 2.
    state = two.initial_state
    for push in ((27, "R"), (28, "D")):
        state = dict(engine.legal_pushes(two, state))[push]
    assert len(state.boxes) == 3
    manifest = [(b.pack_name, b.level_id, engine.canonical_board_hash_d4(b)) for b in donors]
    source = (two.pack_name, two.level_id)
    raw, witnesses = [], {}
    for tracked in (state.boxes, (34,)):
        patch = pc.make_patch(two, state, 2, 2, 4, 4, tracked)
        cert = pc.certify_patch(patch, *source, minimize=False)
        assert cert is not None
        raw.append(cert)
        witnesses[cert.cert_id] = [dict(source_pack=two.pack_name, donor_board_id=two.level_id,
                                        donor_d4_hash=manifest[1][2], state_boxes=state.boxes,
                                        player_comp_min=state.player_comp_min, top=2, left=2,
                                        h=4, w=4, tracked_global_ids=tracked)]
    prime = pc.minimize_cert(raw[0])
    prime = replace(prime, patch=pc.oriented_patch(prime.patch, 1))
    lineage = [(raw[0].cert_id, prime.cert_id)]
    bank = donor.DonorBank([], raw, [prime], lineage, {c.cert_id: [source] for c in [*raw, prime]},
                           manifest, {}, False, witnesses)
    cache = tmp_path / "donor_bank.json"
    donor.save_donor_bank(bank, cache)
    assert donor.load_donor_bank(cache, donors, False).links == tuple(lineage)
    data = json.loads(cache.read_text())
    data.pop("digest")
    record = data["raw"][0]
    witness = record["witnesses"][0]
    if tamper == "three_boxes_on_microban_1":
        record["donor_board_id"] = one.level_id
        data["sources"][record["cert_id"]] = [[one.pack_name, one.level_id]]
        witness.update(donor_board_id=one.level_id, donor_d4_hash=manifest[0][2],
                       state_boxes=[19, 20, 21], tracked_global_ids=[19, 20, 21])
    elif tamper == "donor_hash":
        witness["donor_d4_hash"] = manifest[0][2]
    elif tamper == "prime_attribution":
        data["prime"][0]["donor_board_id"] = one.level_id
        data["sources"][prime.cert_id] = [[one.pack_name, one.level_id]]
    else:
        data["prime"][0]["raw_cert_ids"] = [raw[1].cert_id]
    data["digest"] = hashlib.sha256(donor._json_bytes(data)).hexdigest()
    cache.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=reason):
        donor.load_donor_bank(cache, donors, False)


@pytest.mark.parametrize("arm", [dt.STATIC, dt.ADAPTIVE])
def test_union_refits_prove_and_reuse_target_veto(arm, monkeypatch):
    board = engine.board_from_rows(["#######", "# $  .#", "#  @  #", "#######"])
    parent = board.initial_state
    push, child = next((p, c) for p, c in engine.legal_pushes(board, parent) if p[1] == "L")
    target = pc.make_patch(board, child, 0, 0, 4, 4, child.boxes)
    sig = pc.patch_signature(target)
    # Both donor windows require an extra wall. Refitting either yields exactly
    # the same actual target corner, which has an exhaustive dead proof.
    certs = [pc.certify_patch(replace(target, walls=target.walls | {cell}), minimize=False)
             for cell in ((2, 1), (2, 2))]
    tree = pc.CliffAntiTree(certs)
    assert all(tree.guard_misses(board, child, cert.patch, 0, 0) == 1 for cert in certs)
    placements = [(cert, cert.patch, 0, 0) for cert in certs]
    monkeypatch.setattr(tree, "candidates", lambda *args: placements)
    bank = SimpleNamespace(tree=tree, macro_index=donor.MacroIndex([]))
    ctx = dt.Docking(board, arm, bank, time.monotonic()+10, max_checks=6, per_parent=3)
    for _ in range(2):
        vetoed, _ = ctx.run(parent, [(push, child)])
        assert vetoed == {push}
        assert ctx.veto_records[-1]["cert_id"] == sig
    assert ctx.stats["target_proofs"] == ctx.stats["target_cache_hits"] == 1
    assert ctx.stats["checks"] == ctx.stats["guard_checks"] + 2 <= 6
    assert ctx.stats["tplus_to_tminus_refinements"] == 0
    assert ctx.refinements == {sig: True}


def test_only_adaptive_macro_promotes_matching_refit(monkeypatch):
    board = engine.board_from_rows(["########", "#. $ @##", "#    ###", "########"])
    parent = board.initial_state
    children = engine.legal_pushes(board, parent)
    left, child = next((p, c) for p, c in children if p[1] == "L")
    target = pc.make_patch(board, child, 0, 0, 4, 6, child.boxes)
    # Ignoring the target goal makes this complete closed room dead. On the
    # target, the leftward macro places the box on precisely that goal.
    cert = pc.certify_patch(replace(target, non_goals=target.non_goals | {(1, 1)}), minimize=False)
    tree = pc.CliffAntiTree([cert])
    assert tree.guard_misses(board, child, cert.patch, 0, 0) == 1
    monkeypatch.setattr(tree, "candidates", lambda b, s, m: [(cert, cert.patch, 0, 0)] if s == child else [])
    macro = donor.Macro.from_pushes((((0, 0), "L"), ((0, -1), "L")), "Microban", 1)
    bank = SimpleNamespace(tree=tree, macro_index=donor.MacroIndex([macro]))
    for arm in (dt.STATIC, dt.ADAPTIVE):
        ctx = dt.Docking(board, arm, bank, time.monotonic()+10, max_checks=3, per_parent=3)
        vetoed, extensions = ctx.run(parent, children)
        assert not vetoed and any(engine.is_solved(board, state) for _, state in extensions)
        assert ctx.stats["checks"] == 3 and ctx.stats["guard_checks"] == 1
        if arm == dt.STATIC:
            assert ctx.stats["macro_checks"] == 2 and ctx.stats["target_proofs"] == 0
            assert not ctx.events
        else:
            assert ctx.stats["macro_checks"] == ctx.stats["target_proofs"] == 1
            assert ctx.stats["tplus_to_tminus_refinements"] == 1
            event, = ctx.events
            assert (event["macro"], event["action"], event["donor_cert"], event["target_patch"],
                    event["dead"]) == (macro.macro_id, left, cert.cert_id, pc.patch_signature(target), False)


def test_deadline_expires_during_final_replay(monkeypatch):
    board = engine.board_from_rows(["#####", "#@$.#", "#####"])
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(dt, "time", SimpleNamespace(monotonic=lambda: clock.now))
    replay = dt.replay_lurd

    def delayed_replay(board, solution):
        state = replay(board, solution)
        assert engine.is_solved(board, state)
        clock.now = 1
        return state

    monkeypatch.setattr(dt, "replay_lurd", delayed_replay)
    run = dt.search(board, wall_s=1)
    assert run["wall_s"] == 1 and run["status"] == "timeout"
    assert not run["solved"] and not run["verified"] and run["solution"] is None


def test_docking_stops_during_candidate_enumeration(monkeypatch):
    board = engine.board_from_rows(["#####", "#@$.#", "#####"])
    parent = board.initial_state
    children = engine.legal_pushes(board, parent)
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(dt, "time", SimpleNamespace(monotonic=lambda: clock.now))

    def slow_candidates(*args):
        yield "first"
        clock.now = 1
        yield "late"
        pytest.fail("enumeration continued after the deadline")

    monkeypatch.setattr(dt, "candidate_patches", slow_candidates)
    ctx = dt.Docking(board, dt.TARGET, donor.DonorBank.empty(), 1, max_checks=10, per_parent=10)
    assert [job.payload for job in ctx.jobs(parent, children, None)] == [("first",)]
