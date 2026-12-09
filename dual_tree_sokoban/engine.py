"""Sokoban geometry, primitive loss tests and independently checked native solves."""

from __future__ import annotations

import hashlib
import json
import math
import os
import signal
import subprocess
import tempfile
import time
from collections import Counter, deque
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


DATA_DIR = Path(__file__).resolve().parent.parent / "dual_tree_data"
LEVELS_DIR = DATA_DIR / "soksolv" / "levels" / "Open Test Suite"
SOKSOLV = DATA_DIR / "tools" / "soksolv"
SEALED_TARGET_PACKS = frozenset({"Sokodeal", "Zbigniew Kornas"})
DEV_PACKS = ("Marcus Palstra", "GRIGoRusha Remodel Club")
SOURCE_PACKS = ("Microban", "Microban II")
_XSB_CHARS = frozenset("#@+$*.-_ ")
_GRID_STEPS = ((0, -1), (-1, 0), (0, 1), (1, 0))


@dataclass(frozen=True, order=True)
class PushState:
    boxes: tuple[int, ...]
    player_comp_min: int

    def __post_init__(self):
        if not isinstance(self.boxes, tuple) or any(a >= b for a, b in zip(self.boxes, self.boxes[1:])):
            raise ValueError("boxes must be a sorted tuple of distinct cells")


@dataclass(eq=False, frozen=True)
class Board:
    pack_name: str
    level_id: int
    title: str
    height: int
    width: int
    floor: frozenset[int]
    goals: frozenset[int]
    initial_boxes: tuple[int, ...]
    initial_player: int

    @cached_property
    def floor_bits(self):
        return sum(1 << p for p in self.floor)

    @cached_property
    def steps(self):
        return {"L": -1, "U": -self.width, "R": 1, "D": self.width}

    @cached_property
    def initial_state(self):
        return make_state(self, self.initial_boxes, self.initial_player)

    @cached_property
    def pull_distances(self):
        """dist[g][p] counts pushes in the one-box relaxation with free player access."""
        guard_unsealed(self)
        result = {}
        for goal in sorted(self.goals):
            dist = {goal: 0}
            queue = deque([goal])
            while queue:
                dest = queue.popleft()
                for step in self.steps.values():
                    source = dest - step
                    stance = source - step
                    if source in self.floor and stance in self.floor and source not in dist:
                        dist[source] = dist[dest] + 1
                        queue.append(source)
            result[goal] = dist
        return result

    @cached_property
    def pull_reach(self):
        return {goal: frozenset(dist) for goal, dist in self.pull_distances.items()}

    @cached_property
    def goals_by_box(self):
        return {p: tuple(g for g, dist in self.pull_distances.items() if p in dist)
                for p in self.floor}

    @cached_property
    def dead_squares(self):
        return frozenset(p for p, goals in self.goals_by_box.items() if not goals)


def guard_unsealed(board):
    if board.pack_name in SEALED_TARGET_PACKS:
        raise RuntimeError("SEALED_TARGET_VIOLATION")


def board_from_rows(rows, pack_name="synthetic", level_id=1, title=""):
    rows = [row.rstrip("\r\n") for row in rows]
    if not rows or any(set(row) - _XSB_CHARS for row in rows):
        raise ValueError("empty or invalid XSB geometry")
    spaces, goals, boxes, players = set(), set(), set(), []
    for r, row in enumerate(rows):
        for c, symbol in enumerate(row):
            if symbol == "#":
                continue
            spaces.add((r, c))
            if symbol in "+.*":
                goals.add((r, c))
            if symbol in "*$":
                boxes.add((r, c))
            if symbol in "+@":
                players.append((r, c))
    if len(players) != 1 or not boxes or len(boxes) != len(goals):
        raise ValueError("XSB requires one player and equal positive box and goal counts")

    # Treat boxes as floor for geometric closure. Only the initial player
    # component below (with the boxes in place) is a push-state component.
    start = players[0]
    interior = {start}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc in _GRID_STEPS:
            cell = r + dr, c + dc
            if cell in spaces and cell not in interior:
                interior.add(cell)
                queue.append(cell)
    # Some packs contain decorative, permanently isolated '*' cells. Their
    # obligations are already satisfied. Removing an unsatisfied obligation
    # here would change the puzzle, so reject that case explicitly.
    if (boxes - interior) != (goals - interior):
        raise ValueError("unsatisfied box or goal in a disconnected XSB region")
    boxes.intersection_update(interior)
    goals.intersection_update(interior)
    if not boxes:
        raise ValueError("XSB requires at least one interior box")
    top = min(r for r, c in interior) - 1
    left = min(c for r, c in interior) - 1
    height = max(r for r, c in interior) - top + 2
    width = max(c for r, c in interior) - left + 2

    def flat(rc):
        return (rc[0] - top) * width + rc[1] - left

    return Board(pack_name, level_id, title, height, width, frozenset(map(flat, interior)),
                 frozenset(map(flat, goals)), tuple(sorted(map(flat, boxes))), flat(start))


def parse_xsb_file(path, pack_name):
    path = Path(path)
    if path.stem in SEALED_TARGET_PACKS and path.stem != pack_name:
        raise RuntimeError("SEALED_TARGET_VIOLATION")
    boards, rows, title = [], [], ""

    def finish():
        if rows:
            boards.append(board_from_rows(rows, pack_name, len(boards) + 1, title))
            rows.clear()

    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.lstrip().startswith(";"):
            finish()
            title = line.lstrip()[1:].strip()
        elif not line.strip():
            finish()
        elif set(line) <= _XSB_CHARS:
            rows.append(line)
        else:
            raise ValueError("unexpected XSB record")
    finish()
    return boards


def _component(board, box_bits, player):
    if player not in board.floor or (box_bits >> player) & 1:
        raise ValueError("invalid player anchor")
    allowed = board.floor_bits & ~box_bits
    reached = 1 << player
    while True:
        adjacent = reached << 1 | reached >> 1 | reached << board.width | reached >> board.width
        expanded = reached | (adjacent & allowed)
        if expanded == reached:
            return reached
        reached = expanded


@lru_cache(maxsize=32768)
def _box_bits(boxes):
    return sum(1 << b for b in boxes)


def _minimum(bits):
    return (bits & -bits).bit_length() - 1


def make_state(board, boxes, player):
    ordered = tuple(sorted(boxes))
    if len(ordered) != len(board.goals) or any(b not in board.floor for b in ordered):
        raise ValueError("invalid box configuration")
    return PushState(ordered, _minimum(_component(board, _box_bits(ordered), player)))


def canonical_board_hash_d4(board):
    # Four binary layers packed into each cell. The complete component is
    # transformed; its minimum cell alone does not commute with rotation.
    array = np.zeros((board.height, board.width), dtype=np.uint8)
    cells = array.ravel()
    reachable = _component(board, _box_bits(board.initial_boxes), board.initial_player)
    for p in board.floor:
        cells[p] = (1 | (2 if p in board.goals else 0) |
                    (4 if p in board.initial_boxes else 0) | (8 if (reachable >> p) & 1 else 0))
    candidates = []
    for k in range(4):
        view = np.rot90(array, k)
        for orientation in (view, np.fliplr(view)):
            h, w = orientation.shape
            candidates.append(h.to_bytes(4, "big") + w.to_bytes(4, "big") + orientation.tobytes())
    return hashlib.sha256(min(candidates)).hexdigest()


def audit_splits(levels_dir=LEVELS_DIR):
    levels_dir = Path(levels_dir)
    dev, dev_receipts, donors = [], [], []
    dev_counts, sealed_counts, source_counts = {}, {}, {}
    for pack in DEV_PACKS:
        boards = parse_xsb_file(levels_dir / (pack + ".xsb"), pack)
        keys = {b.level_id: hashlib.sha256(f"{pack}:{b.level_id}".encode()).hexdigest() for b in boards}
        selected = sorted(boards, key=lambda b: keys[b.level_id])[:20]
        if len(selected) != 20:
            raise ValueError("expected twenty selected Dev boards per pack")
        dev.extend(selected)
        dev_receipts.extend(dict(pack=pack, level_id=b.level_id, sha256_selection_key=keys[b.level_id],
                                 d4_hash=canonical_board_hash_d4(b), n_boxes=len(b.initial_boxes),
                                 height=b.height, width=b.width) for b in selected)
        dev_counts[pack] = len(selected)
    dev_hashes = {record["d4_hash"] for record in dev_receipts}

    sealed_hashes = set()
    for pack in sorted(SEALED_TARGET_PACKS):
        sealed = parse_xsb_file(levels_dir / (pack + ".xsb"), pack)
        sealed_counts[pack] = len(sealed)
        sealed_hashes.update(canonical_board_hash_d4(b) for b in sealed)
        del sealed
    if sealed_counts != {"Sokodeal": 100, "Zbigniew Kornas": 48}:
        raise ValueError("unexpected sealed audit cohort size")
    if dev_hashes & sealed_hashes:
        raise AssertionError("Dev/Sealed whole-board D4 overlap")

    seen, donor_hashes = set(), set()
    excluded = Counter()
    official_corpus = levels_dir.resolve() == LEVELS_DIR.resolve()
    for pack in SOURCE_PACKS:
        boards = parse_xsb_file(levels_dir / (pack + ".xsb"), pack)
        source_counts[pack] = len(boards)
        for b in boards:
            key = canonical_board_hash_d4(b)
            if key in seen:
                excluded["duplicate"] += 1
            elif key in dev_hashes:
                excluded["dev"] += 1
            elif key in sealed_hashes:
                excluded["sealed"] += 1
            else:
                donor_hashes.add(key)
                if official_corpus:
                    object.__setattr__(b, "_audited_donor_signature", key)
                donors.append(b)
            seen.add(key)
    overlaps = {"source_dev": len(donor_hashes & dev_hashes),
                "source_sealed": len(donor_hashes & sealed_hashes),
                "dev_sealed": len(dev_hashes & sealed_hashes)}
    if any(overlaps.values()):
        raise AssertionError("cross-split whole-board D4 overlap")
    audit = {
        "source_boards_before_dedup": sum(source_counts.values()), "source_counts": source_counts,
        "source_boards_retained": len(donors), "retained_source_counts": dict(Counter(b.pack_name for b in donors)),
        "excluded_source_duplicates": excluded["duplicate"], "excluded_source_dev": excluded["dev"],
        "excluded_source_sealed": excluded["sealed"], "dev_counts": dev_counts,
        "sealed_counts": sealed_counts, "overlaps_after_dedup": overlaps,
        "dev_boards": dev_receipts,
    }
    return donors, dev, audit


def is_solved(board, state):
    return board.goals == frozenset(state.boxes)


@lru_cache(maxsize=16384)
def legal_pushes(board, state):
    guard_unsealed(board)
    bits = _box_bits(state.boxes)
    component = _component(board, bits, state.player_comp_min)
    empty = board.floor_bits & ~bits
    result = []
    for box in state.boxes:
        for direction, step in board.steps.items():
            stance, dest = box - step, box + step
            if (component >> stance) & 1 and (empty >> dest) & 1:
                child_bits = bits ^ (1 << box) ^ (1 << dest)
                player_min = _minimum(_component(board, child_bits, box))
                child_boxes = tuple(sorted(dest if b == box else b for b in state.boxes))
                result.append(((box, direction), PushState(child_boxes, player_min)))
    return tuple(result)


def _raw_start(board, state):
    if state is None or state == board.initial_state:
        return board.initial_player, set(board.initial_boxes)
    if make_state(board, state.boxes, state.player_comp_min) != state:
        raise ValueError("non-canonical starting state")
    return state.player_comp_min, set(state.boxes)


def _replay_walk(board, lurd_str, state, record):
    guard_unsealed(board)
    player, boxes = _raw_start(board, state)
    pushes = []
    for i, char in enumerate(lurd_str):
        if char not in "lurdLURD":
            raise ValueError(f"invalid LURD symbol at move {i}")
        step = board.steps[char.upper()]
        dest = player + step
        if dest not in board.floor:
            raise ValueError(f"walk into wall at move {i}")
        if (dest in boxes) != char.isupper():
            raise ValueError(f"incorrect push/walk case at move {i}")
        if char.isupper():
            beyond = dest + step
            if beyond not in board.floor or beyond in boxes:
                raise ValueError(f"blocked push at move {i}")
            boxes.remove(dest)
            boxes.add(beyond)
            if record:
                pushes.append(((dest, char), make_state(board, boxes, dest)))
        player = dest
    if boxes != board.goals:
        raise ValueError("incomplete LURD solution")
    return make_state(board, boxes, player), tuple(pushes)


def replay_lurd(board, lurd_str, state=None):
    """Replay case-sensitive native moves on raw geometry; require exact solved boxes."""
    return _replay_walk(board, lurd_str, state, False)[0]


def trace_lurd(board, lurd_str, state=None):
    """Return (push, successor) pairs from a completely replay-verified solution."""
    return _replay_walk(board, lurd_str, state, True)[1]


def replay_pushes(board, push_seq, state=None):
    """Independently route the real player to each stance and check each physical push."""
    guard_unsealed(board)
    player, boxes = _raw_start(board, state)
    moves = []
    for box, direction in push_seq:
        if direction not in board.steps or box not in boxes:
            raise ValueError("invalid push command")
        step = board.steps[direction]
        stance, dest = box - step, box + step
        if dest not in board.floor or dest in boxes:
            raise ValueError("blocked push destination")
        parent = {player: None}
        queue = deque([player])
        while stance not in parent and queue:
            cell = queue.popleft()
            for walk, offset in board.steps.items():
                nxt = cell + offset
                if nxt in board.floor and nxt not in boxes and nxt not in parent:
                    parent[nxt] = (cell, walk.lower())
                    queue.append(nxt)
        if stance not in parent:
            raise ValueError("unreachable push stance")
        walk_back = []
        while stance != player:
            stance, walk = parent[stance]
            walk_back.append(walk)
        moves.extend(reversed(walk_back))
        moves.append(direction)
        boxes.remove(box)
        boxes.add(dest)
        player = box
    if boxes != board.goals:
        raise ValueError("incomplete push solution")
    return "".join(moves)


def _serialize(board, state):
    player, boxes = _raw_start(board, state)
    rows = []
    for r in range(board.height):
        row = []
        for c in range(board.width):
            p = r * board.width + c
            if p not in board.floor:
                tile = "#"
            elif p == player:
                tile = "+" if p in board.goals else "@"
            elif p in boxes:
                tile = "*" if p in board.goals else "$"
            else:
                tile = "." if p in board.goals else " "
            row.append(tile)
        rows.append("".join(row))
    return "; State\n" + "\n".join(rows) + "\n"


def _run_native(args, tmp, deadline):
    # Circular levels can spawn additional solver processes. Give their temporary
    # files and lifetime the same boundaries as the top-level native invocation.
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          cwd=tmp, env={**os.environ, "TMPDIR": tmp}, start_new_session=True) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            raise
        return subprocess.CompletedProcess(args, proc.returncode, stdout, stderr)


def solve_state_with_soksolv(board, state, timeout_s=6.0, procs=2):
    guard_unsealed(board)
    if not math.isfinite(timeout_s) or timeout_s <= 0 or not isinstance(procs, int) or procs < 1:
        raise ValueError("native solver requires positive time and processor budgets")
    started = time.monotonic()
    result = {"solved": False, "verified": False, "status": "error", "solution": "",
              "moves": 0, "pushes": 0, "nodes_expanded": 0, "time_ms": 0}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "state.xsb"
        path.write_text(_serialize(board, state), encoding="ascii")
        try:
            proc = _run_native([str(SOKSOLV), "-t", str(timeout_s), "-procs", str(procs),
                                str(path), "1"], tmp, started + timeout_s)
        except subprocess.TimeoutExpired:
            result.update(status="timeout", reason="wall timeout", time_ms=1000*(time.monotonic() - started))
        except OSError as exc:
            result.update(reason=str(exc))
        else:
            try:
                raw = json.loads(proc.stdout)
            except json.JSONDecodeError:
                result.update(reason=proc.stderr.strip()[-512:] or "missing solver JSON")
            else:
                if not isinstance(raw, dict) or not isinstance(raw.get("solved"), bool):
                    result.update(reason="invalid solver JSON record")
                    result["wall_s"] = time.monotonic() - started
                    return result
                for key in ("time_ms", "nodes_expanded", "moves", "pushes", "reason"):
                    if key in raw:
                        result[key] = raw[key]
                if raw.get("solved") is True:
                    solution = raw.get("solution", "")
                    replay_lurd(board, solution, state)
                    result.update(solved=True, verified=True, status="solved", solution=solution)
                else:
                    reason = str(raw.get("reason", ""))
                    if "timeout" in reason or "time limit" in reason:
                        result["status"] = "timeout"
                    elif "memory" in reason:
                        result["status"] = "memory_limit"
                    elif "failed verification" in reason:
                        result["status"] = "error"
                    elif proc.returncode in (0, 1) and reason:
                        result["status"] = "unsolved"
    result["wall_s"] = time.monotonic() - started
    return result


@lru_cache(maxsize=32768)
def _static_matching_dead(board, boxes):
    choices = board.goals_by_box
    if any(not choices[b] for b in boxes):
        return True
    matching = {}

    def augment(b, seen):
        for g in choices[b]:
            if g in seen:
                continue
            seen.add(g)
            if g not in matching or augment(matching[g], seen):
                matching[g] = b
                return True
        return False

    return any(not augment(b, set()) for b in sorted(boxes, key=lambda p: len(choices[p])))


def is_static_matching_dead(board, boxes):
    guard_unsealed(board)
    return _static_matching_dead(board, tuple(sorted(boxes)))


@lru_cache(maxsize=32768)
def _freeze_dead(board, boxes):
    # Start at the lattice top and descend to the greatest simultaneous
    # fixed point. Cycles of mutually dependent axes are valid obstructions.
    frozen_h = frozen_v = set(boxes)
    fixed_h, fixed_v = set(), set()
    for axis, fixed in ((1, fixed_h), (board.width, fixed_v)):
        for b in boxes:
            a, c = b - axis, b + axis
            if (a not in board.floor or c not in board.floor or
                    (a in board.dead_squares and c in board.dead_squares)):
                fixed.add(b)
    while True:
        h = fixed_h | {b for b in frozen_h if b - 1 in frozen_v or b + 1 in frozen_v}
        v = fixed_v | {b for b in frozen_v if b - board.width in frozen_h or b + board.width in frozen_h}
        if h == frozen_h and v == frozen_v:
            return bool((h & v) - board.goals)
        frozen_h, frozen_v = h, v


def is_freeze_dead(board, boxes):
    guard_unsealed(board)
    return _freeze_dead(board, tuple(sorted(boxes)))


def has_zero_legal_pushes(board, state):
    guard_unsealed(board)
    return not is_solved(board, state) and not legal_pushes(board, state)


def seed_type(board, state):
    guard_unsealed(board)
    if is_static_matching_dead(board, state.boxes):
        return "static_matching"
    if is_freeze_dead(board, state.boxes):
        return "freeze"
    if has_zero_legal_pushes(board, state):
        return "zero_legal_pushes"
    return None


def min_seed_distance_at_least_3(board, state):
    guard_unsealed(board)
    visited = {state}
    queue = deque([(state, 0)])
    first_depth, first_type = ">=3", None
    while queue:
        current, depth = queue.popleft()
        reason = seed_type(board, current)
        if reason and first_type is None:
            first_depth, first_type = depth, reason
        if depth < 2:
            for _, child in legal_pushes(board, current):
                if child not in visited:
                    visited.add(child)
                    queue.append((child, depth + 1))
    return first_type is None and not is_solved(board, state), {
        "min_seed_depth": first_depth, "seed_type_if_found": first_type,
        "ball_states_checked": len(visited)}


@lru_cache(maxsize=32768)
def _assignment_cost(board, boxes):
    costs = np.array([[dist.get(b, math.inf) for dist in board.pull_distances.values()]
                      for b in boxes])
    try:
        rows, cols = linear_sum_assignment(costs)
    except ValueError:  # No finite full assignment
        return math.inf
    return int(costs[rows, cols].sum())


def heuristic(board, state):
    guard_unsealed(board)
    return _assignment_cost(board, state.boxes)


def prepare_search(board):
    """Precompute fixed geometry and start a fresh dynamic cache for a paired arm."""
    guard_unsealed(board)
    for cache in (legal_pushes, _static_matching_dead, _freeze_dead, _assignment_cost, _box_bits):
        cache.cache_clear()
    # These immutable indexes can be reused equally by every arm on this board.
    _ = board.initial_state, board.pull_distances, board.goals_by_box, board.dead_squares
