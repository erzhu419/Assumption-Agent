import hashlib
import json
import subprocess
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


def test_xsb_normalization_and_validation():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "synthetic.xsb"
        path.write_text("; First\n   ######\n   #@-$.#\n   ######\n\n"
                        "; Second\n#######\n#@_$.##   #*#\n#######\n", encoding="utf-8")
        a, b = engine.parse_xsb_file(path, "synthetic")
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
    prefix = ((24, "L"), (23, "L"), (22, "L"), (21, "D"), (33, "U"),
              (24, "L"), (23, "L"), (22, "L"), (21, "R"))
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


def test_exact_gate_threshold_and_unsound_stop(monkeypatch):
    rows = [dict(hits={group: [{"cert_id": str(2*i+j)} for j in range(2)]
                       for group in gate.COHORTS}) for i in range(5)]
    assert all(g["passed"] for g in gate.gate_results(rows, 0).values())
    assert not any(g["passed"] for g in gate.gate_results(rows[:-1], 0).values())
    assert not any(g["passed"] for g in gate.gate_results(rows, 1).values())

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
