"""Universal Sokoban patch certificates. Coordinates are relative to the core's top left.

A global walk projects to a relaxed walk. Pushes of untracked boxes stutter,
and a tracked box's first exit discharges its obligation permanently. Thus a
global solution must project to an accepting path, even after guard deletion.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from hashlib import sha256
from time import monotonic
from typing import Optional

from .engine import SEALED_TARGET_PACKS


SHAPES = frozenset({(4, 4), (4, 5), (5, 4), (5, 5), (4, 6),
                    (6, 4), (5, 6), (6, 5), (6, 6)})
EXT = 1 << 64
SEALED_OUTSIDE = 1 << 65
DIRECTIONS = ((-1, 0, "U"), (0, -1, "L"), (0, 1, "R"), (1, 0, "D"))
Cell = tuple[int, int]


def _unsealed(board):
    if board.pack_name in SEALED_TARGET_PACKS:
        raise RuntimeError("SEALED_TARGET_VIOLATION")


@lru_cache(maxsize=None)
def _cells(h, w):
    core = frozenset((r, c) for r in range(h) for c in range(w))
    ring = frozenset([(r, c) for r in (-1, h) for c in range(w)] +
                     [(r, c) for r in range(h) for c in (-1, w)])
    return core, ring


def _bit(w, cell):
    r, c = cell
    return 1 << ((r + 1) * (w + 2) + c + 1)


def _mask(w, cells):
    return sum(_bit(w, p) for p in cells)


def _bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


@dataclass(frozen=True)
class Patch:
    h: int
    w: int
    walls: frozenset[Cell]
    non_goals: frozenset[Cell]
    T_0: frozenset[Cell]
    anchor: Optional[Cell]  # None is any point outside W.

    def __post_init__(self):
        if (self.h, self.w) not in SHAPES:
            raise ValueError("unsupported patch dimensions")
        for name in ("walls", "non_goals", "T_0"):
            cells = getattr(self, name)
            if not isinstance(cells, frozenset):
                object.__setattr__(self, name, frozenset(map(tuple, cells)))
        core, ring = _cells(self.h, self.w)
        if (not self.walls <= core | ring or not self.non_goals <= core
                or not self.T_0 <= core - self.walls or not 1 <= len(self.T_0) <= 3):
            raise ValueError("invalid patch literals or tracked boxes")
        if self.anchor is not None and (self.anchor not in core or
                                        self.anchor in self.walls | self.T_0):
            raise ValueError("invalid player anchor")

    @cached_property
    def masks(self):
        return (_mask(self.w, self.walls), _mask(self.w, self.non_goals),
                _mask(self.w, self.T_0))

    @property
    def geometry(self):
        return _geometry(self.h, self.w, self.masks[0])

    @cached_property
    def comp_0(self):
        return self.geometry.component(self.masks[2], self.anchor_bit)

    @cached_property
    def anchor_bit(self):
        return self.geometry.outside if self.anchor is None else _bit(self.w, self.anchor)


class _Geometry:
    def __init__(self, h, w, walls):
        core, ring = _cells(h, w)
        self.stride = w + 2
        self.core = _mask(w, core) & ~walls
        self.ports = 0
        self.moves = {}
        self.coords = {}
        self.outside = EXT if (_mask(w, ring) & ~walls) else SEALED_OUTSIDE
        for r, c in core:
            b = _bit(w, (r, c))
            if not b & self.core:
                continue
            self.coords[b] = (r, c)
            moves = []
            for dr, dc, name in DIRECTIONS:
                stance = _bit(w, (r - dr, c - dc))
                dest = _bit(w, (r + dr, c + dc))
                if not stance & (self.core | walls):
                    self.ports |= b
                if walls & (stance | dest):
                    continue
                # Every support/destination outside the core here is on the ring.
                moves.append((stance if stance & self.core else EXT,
                              dest if dest & self.core else 0, name))
            self.moves[b] = moves

    def component(self, boxes, seed):
        if seed == SEALED_OUTSIDE:
            return seed
        floor = self.core & ~boxes
        stride = self.stride
        comp = seed
        while True:
            neighbors = (comp << 1) | (comp >> 1) | (comp << stride) | (comp >> stride)
            # Do not shift EXT into the rectangle on 6x6 windows.
            if comp & EXT:
                interior = comp ^ EXT
                neighbors = ((interior << 1) | (interior >> 1) |
                             (interior << stride) | (interior >> stride) | self.ports)
            nxt = comp | (floor & neighbors)
            if comp & self.ports:
                nxt |= EXT
            if nxt == comp:
                return comp
            comp = nxt

    def successors(self, boxes, comp):
        for b in _bits(boxes):
            for stance, dest, direction in self.moves[b]:
                if (stance & comp) and not (dest & boxes):
                    new_boxes = (boxes ^ b) | dest
                    yield (new_boxes, self.component(new_boxes, b)), (self.coords[b], direction)


@lru_cache(maxsize=2048)
def _geometry(h, w, walls):
    return _Geometry(h, w, walls)


def _global_cell(board, r, c):
    if 0 <= r < board.height and 0 <= c < board.width:
        return r * board.width + c
    return -1


def make_patch(board, state, top, left, h, w, tracked_global_ids):
    """Extract an anchored raw guard. Bounds on open cells apply to the source window.

    Subsequent deletion may open further cells in the proof relaxation. Those
    cells, too, must be exhaustively explored before the weaker guard is used.
    """
    _unsealed(board)
    if (h, w) not in SHAPES:
        raise ValueError("unsupported patch dimensions")
    tracked = frozenset(tracked_global_ids)
    if not 1 <= len(tracked) <= 3 or not tracked.issubset(state.boxes):
        return None
    core, ring = _cells(h, w)
    inside = frozenset((b // board.width - top, b % board.width - left) for b in tracked)
    if not inside <= core:
        return None
    walls = set()
    non_goals = set()
    for r, c in core:
        cell = _global_cell(board, top + r, left + c)
        if cell not in board.floor:
            walls.add((r, c))
        if cell not in board.goals:
            non_goals.add((r, c))
    if h * w - len(walls) > (14 if len(inside) == 3 else 22):
        return None
    for r, c in ring:
        if _global_cell(board, top + r, left + c) not in board.floor:
            walls.add((r, c))
    pr, pc = divmod(state.player_comp_min, board.width)
    anchor = (pr - top, pc - left)
    return Patch(h, w, frozenset(walls), frozenset(non_goals), inside,
                 anchor if anchor in core else None)


def _transform(h, w, cell, symmetry):
    """Mirror columns, then rotate clockwise 0..3 times; works on the ring."""
    r, c = cell
    if symmetry >= 4:
        c = w - 1 - c
    for _ in range(symmetry % 4):
        r, c, h, w = c, h - 1 - r, w, h
    return r, c


def oriented_patch(patch, symmetry):
    h, w = patch.h, patch.w
    def orient(p):
        return _transform(h, w, p, symmetry)
    nh, nw = (w, h) if symmetry % 2 else (h, w)
    return Patch(nh, nw, frozenset(map(orient, patch.walls)),
                 frozenset(map(orient, patch.non_goals)), frozenset(map(orient, patch.T_0)),
                 None if patch.anchor is None else orient(patch.anchor))


@lru_cache(maxsize=None)
def _permutation(h, w, symmetry):
    """Lookup tables permute one padded row (up to 8 bits) at a time."""
    nw = h if symmetry % 2 else w
    rows = []
    for r in range(-1, h + 1):
        lookup = [0]
        for c in range(-1, w + 1):
            dest = _bit(nw, _transform(h, w, (r, c), symmetry))
            lookup.extend([v | dest for v in lookup])
        rows.append(lookup)
    return rows


def _remap(mask, stride, rows):
    res = mask & (EXT | SEALED_OUTSIDE)
    mask &= EXT - 1
    row_mask = (1 << stride) - 1
    for lookup in rows:
        res |= lookup[mask & row_mask]
        mask >>= stride
    return res


@lru_cache(maxsize=65536)
def _signature(h, w, walls, non_goals, boxes, comp):
    variants = []
    for sym in range(8):
        rows = _permutation(h, w, sym)
        dims = (w, h) if sym % 2 else (h, w)
        masks = tuple(_remap(m, w + 2, rows) for m in (walls, non_goals, boxes, comp))
        variants.append(dims + masks)
    return sha256(repr(min(variants)).encode("ascii")).hexdigest()


def patch_signature(patch):
    return _signature(patch.h, patch.w, *patch.masks, patch.comp_0)


def _tarjan(adjacency):
    """Iterative Tarjan. A DFS spine can exceed Python's recursion limit."""
    n = len(adjacency)
    order = [-1] * n
    low = [0] * n
    on_stack = [False] * n
    group = [-1] * n
    stack = []
    frames = []
    sizes = []
    counter = 0
    for root in range(n):
        if order[root] != -1:
            continue
        order[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack[root] = True
        frames.append((root, iter(adjacency[root])))
        while frames:
            v, children = frames[-1]
            u = next(children, None)
            if u is not None:
                if order[u] == -1:
                    order[u] = low[u] = counter
                    counter += 1
                    on_stack[u] = True
                    stack.append(u)
                    frames.append((u, iter(adjacency[u])))
                elif on_stack[u]:
                    low[v] = min(low[v], order[u])
                continue
            frames.pop()
            if frames:
                parent = frames[-1][0]
                low[parent] = min(low[parent], low[v])
            if order[v] == low[v]:
                size = 0
                while True:
                    u = stack.pop()
                    group[u] = len(sizes)
                    on_stack[u] = False
                    size += 1
                    if u == v:
                        break
                sizes.append(size)
    return group, sizes


def _dead_proof(adjacency):
    group, sizes = _tarjan(adjacency)
    successors = [set() for _ in sizes]
    for v, outgoing in enumerate(adjacency):
        g = group[v]
        successors[g].update(group[u] for u in outgoing if group[u] != g)
    # Tarjan emits sinks first. Each component is discharged exactly one
    # layer after its LAST unresolved successor, closed sinks at layer zero.
    ranks = []
    for succ in successors:
        ranks.append(1 + max(ranks[c] for c in succ) if succ else 0)
    layers = Counter(ranks)
    return dict(dead=True, status="dead", witness=None, local_proof_rank=ranks[group[0]],
                scc_count=len(sizes), s0_in_cyclic_scc=sizes[group[0]] > 1 or 0 in adjacency[0],
                max_scc_size=max(sizes), reachable_dead_states=len(adjacency),
                states_seen=len(adjacency),
                proof_dag=dict(sinks=layers[0], edges=sum(map(len, successors)),
                               layer_sizes=[layers[i] for i in range(max(ranks) + 1)]))


def verify_relaxed_dead(patch, max_states=4000, *, deadline=None):
    """Exhaust reachable states or return an accepting push witness / unknown."""
    geom = patch.geometry
    _, non_goals, boxes = patch.masks
    start = (boxes, patch.comp_0)
    if not boxes & non_goals:
        return dict(dead=False, status="accepting", witness=[], states_seen=1)
    if max_states < 1:
        return dict(dead=False, status="budget", witness=None, states_seen=1)
    ids = {start: 0}
    states = [start]
    parents = [None]
    adjacency = []
    for v, (boxes, comp) in enumerate(states):
        if deadline is not None and monotonic() >= deadline:
            return dict(dead=False, status="deadline", witness=None, states_seen=len(states))
        outgoing = []
        for nxt, push in geom.successors(boxes, comp):
            u = ids.get(nxt)
            if u is None:
                u = len(states)
                if not nxt[0] & non_goals:
                    witness = [push]
                    prev = v
                    while prev:
                        prev, step = parents[prev]
                        witness.append(step)
                    witness.reverse()
                    return dict(dead=False, status="accepting", witness=witness, states_seen=u + 1)
                if u + 1 > max_states:
                    return dict(dead=False, status="budget", witness=None, states_seen=u + 1)
                ids[nxt] = u
                states.append(nxt)
                parents.append((v, push))
            outgoing.append(u)
        adjacency.append(outgoing)
    return _dead_proof(adjacency)


@dataclass(frozen=True)
class Certificate:
    patch: Patch
    cert_id: str
    proof: dict = field(compare=False)
    source_pack: str = ""
    donor_board_id: int = 0
    prime: bool = False

    @property
    def comp_0(self):
        return self.patch.comp_0

    @property
    def walls(self):
        return self.patch.walls

    @property
    def non_goals(self):
        return self.patch.non_goals

    @property
    def T_0(self):
        return self.patch.T_0

    def to_dict(self):
        p = self.patch
        return dict(h=p.h, w=p.w, walls=sorted(p.walls), non_goals=sorted(p.non_goals),
                    T_0=sorted(p.T_0), anchor=p.anchor, cert_id=self.cert_id,
                    source_pack=self.source_pack, donor_board_id=self.donor_board_id,
                    prime=self.prime, proof=self.proof)

    @classmethod
    def from_dict(cls, data):
        if data["source_pack"] in SEALED_TARGET_PACKS:
            raise RuntimeError("SEALED_TARGET_VIOLATION")
        p = Patch(data["h"], data["w"], data["walls"], data["non_goals"], data["T_0"],
                  None if data["anchor"] is None else tuple(data["anchor"]))
        cert = certify_patch(p, data["source_pack"], data["donor_board_id"], minimize=False)
        if cert is None or cert.cert_id != data["cert_id"]:
            raise ValueError("invalid cached patch certificate")
        if data["prime"]:
            if not verify_prime_escape_twins(cert):
                raise ValueError("invalid cached prime guard")
            cert = replace(cert, prime=True)
        return cert


def _deletions(patch):
    _, ring = _cells(patch.h, patch.w)
    def distance(cell):
        r, c = cell
        return min(abs(r - tr) + abs(c - tc) for tr, tc in patch.T_0)
    def distant_first(cell):
        return (-distance(cell), cell)
    for cell in sorted(patch.walls & ring):
        yield "walls", cell
    for cell in sorted(patch.walls - ring, key=distant_first):
        yield "walls", cell
    for cell in sorted(patch.non_goals, key=distant_first):
        yield "non_goals", cell


def _without(patch, literal, cell):
    return replace(patch, **{literal: getattr(patch, literal) - {cell}})


def verify_prime_escape_twins(cert):
    if cert.source_pack in SEALED_TARGET_PACKS:
        raise RuntimeError("SEALED_TARGET_VIOLATION")
    for literal, cell in _deletions(cert.patch):
        weaker = _without(cert.patch, literal, cell)
        check = verify_relaxed_dead(weaker)
        if check["status"] != "accepting" or check["witness"] is None:
            return False
    return True


def minimize_cert(raw, *, deadline=None):
    """Recompute reachability from the original anchor after every deletion."""
    if raw.source_pack in SEALED_TARGET_PACKS:
        raise RuntimeError("SEALED_TARGET_VIOLATION")
    p, proof = raw.patch, raw.proof
    for literal, cell in _deletions(raw.patch):
        trial = _without(p, literal, cell)
        check = verify_relaxed_dead(trial, deadline=deadline)
        if check["dead"]:
            p, proof = trial, check
        if check["status"] == "deadline":
            return None
    cert = Certificate(p, patch_signature(p), proof, raw.source_pack, raw.donor_board_id)
    # Recheck the final single-literal mutations; a budget exhaustion cannot
    # witness primeness. This also distinguishes irredundancy from soundness.
    for literal, cell in _deletions(p):
        if verify_relaxed_dead(_without(p, literal, cell), deadline=deadline)["status"] != "accepting":
            return None
    return replace(cert, prime=True)


def certify_patch(patch, source_pack="", donor_board_id=0, minimize=True, *, deadline=None):
    if source_pack in SEALED_TARGET_PACKS:
        raise RuntimeError("SEALED_TARGET_VIOLATION")
    proof = verify_relaxed_dead(patch, deadline=deadline)
    if not proof["dead"]:
        return None
    raw = Certificate(patch, patch_signature(patch), proof, source_pack, donor_board_id)
    return minimize_cert(raw, deadline=deadline) if minimize else raw


@lru_cache(maxsize=8192)
def _coords(w, mask):
    return frozenset((i - 1, j - 1) for i, j in
                     (divmod(b.bit_length() - 1, w + 2) for b in _bits(mask)))


class _OrientedGuard:
    """Keep four integers per orientation instead of a copy of its proof graph."""
    __slots__ = ("h", "w", "masks", "comp_0")

    def __init__(self, patch, symmetry):
        rows = _permutation(patch.h, patch.w, symmetry)
        def rotate(m):
            return _remap(m, patch.w + 2, rows)
        self.h, self.w = (patch.w, patch.h) if symmetry % 2 else (patch.h, patch.w)
        self.masks = tuple(rotate(m) for m in patch.masks)
        self.comp_0 = rotate(patch.comp_0)

    @property
    def walls(self):
        return _coords(self.w, self.masks[0])

    @property
    def non_goals(self):
        return _coords(self.w, self.masks[1])

    @property
    def T_0(self):
        return _coords(self.w, self.masks[2])


@lru_cache(maxsize=32768)
def _board_window(board, h, w, top, left):
    core, ring = _cells(h, w)
    walls, non_goals = 0, 0
    for r, c in core | ring:
        p = _global_cell(board, top + r, left + c)
        if p not in board.floor:
            walls |= _bit(w, (r, c))
        if (r, c) in core and p not in board.goals:
            non_goals |= _bit(w, (r, c))
    return walls, non_goals


class CliffAntiTree:
    """Indexed unique guard placements. Provenances and generalization edges survive dedup."""
    def __init__(self, certs=(), exact_raw=False):
        self.exact_raw = exact_raw
        self.certs = {}
        self.provenance = defaultdict(set)
        self.links = set()
        self._index = defaultdict(list)
        for cert in certs:
            self.add(cert)

    def add(self, cert, parent_id=None):
        if cert.source_pack in SEALED_TARGET_PACKS:
            raise RuntimeError("SEALED_TARGET_VIOLATION")
        key = cert.cert_id
        self.provenance[key].add((cert.source_pack, cert.donor_board_id))
        if parent_id is not None and parent_id != key:
            self.links.add((parent_id, key))
        if key in self.certs:
            return
        self.certs[key] = cert
        seen = set()
        for sym in range(8):
            p = _OrientedGuard(cert.patch, sym)
            sig = (p.h, p.w, *p.masks, p.comp_0)
            if sig in seen:
                continue
            seen.add(sig)
            coords = sorted(p.T_0)
            for br, bc in coords:
                other = next((q for q in coords if q != (br, bc)), (br, bc))
                offset = (other[0] - br, other[1] - bc)
                self._index[offset].append((cert, p, br, bc))

    def candidates(self, board, state, moved_box=None):
        """Index both anchors of a box pair. Yield each oriented placement once."""
        _unsealed(board)
        return self._candidates(board, state, moved_box)

    def _candidates(self, board, state, moved_box):
        if moved_box is not None and moved_box not in state.boxes:
            return
        box_ids = state.boxes if moved_box is None else (moved_box,)
        coords = [divmod(b, board.width) for b in state.boxes]
        seen = set()
        for box in box_ids:
            r, c = divmod(box, board.width)
            for rr, cc in coords:
                dr, dc = rr - r, cc - c
                if abs(dr) >= 6 or abs(dc) >= 6:
                    continue
                for cert, p, br, bc in self._index.get((dr, dc), ()):
                    top, left = r - br, c - bc
                    placement = (id(p), top, left)
                    if moved_box is None:
                        if placement in seen:
                            continue
                        seen.add(placement)
                    yield cert, p, top, left

    def guard_work(self, board, state, patch, top, left):
        """Count actual bitmask comparisons and individual occupancy tests."""
        misses, work = self._guard_distance_work(board, state, patch, top, left, 0)
        return misses == 0, work

    @staticmethod
    def _component_matches(board, state, patch, top, left):
        r, c = divmod(state.player_comp_min, board.width)
        r, c = r - top, c - left
        if 0 <= r < patch.h and 0 <= c < patch.w:
            seed = _bit(patch.w, (r, c))
        else:
            # These are disjoint outside representatives. A given component
            # contains at most one and any global exterior position maps to it.
            seed = EXT | SEALED_OUTSIDE
        return bool(patch.comp_0 & seed)

    def matches_at(self, board, state, patch, top, left):
        return self.guard_work(board, state, patch, top, left)[0]

    def guard_distance_work(self, board, state, patch, top, left):
        return self._guard_distance_work(board, state, patch, top, left, 1)

    def _guard_distance_work(self, board, state, patch, top, left, limit):
        _unsealed(board)
        walls, non_goals = _board_window(board, patch.h, patch.w, top, left)
        wguard, nguard, _ = patch.masks
        bad_walls = wguard ^ walls if self.exact_raw else wguard & ~walls
        missed = bad_walls.bit_count()
        if missed > limit:
            return limit + 1, 1
        bad_goals = nguard ^ non_goals if self.exact_raw else nguard & ~non_goals
        missed += bad_goals.bit_count()
        work = 2
        if missed <= limit:
            for r, c in patch.T_0:
                missed += _global_cell(board, top+r, left+c) not in state.boxes
                work += 1
                if missed > limit:
                    break
        if missed <= limit:
            missed += not self._component_matches(board, state, patch, top, left)
            work += 1
        return min(limit + 1, missed), work

    def guard_misses(self, board, state, patch, top, left, limit=1):
        return self._guard_distance_work(board, state, patch, top, left, limit)[0]

    def match(self, board, state, moved_box=None):
        _unsealed(board)
        result = {}
        for cert, p, top, left in self.candidates(board, state, moved_box):
            if cert.cert_id not in result and self.matches_at(board, state, p, top, left):
                result[cert.cert_id] = cert
        return [result[k] for k in sorted(result)]


def prepare_patch_search():
    """Each paired target arm starts with cold board windows and relaxation caches."""
    _geometry.cache_clear()
    _signature.cache_clear()
    _board_window.cache_clear()
    _coords.cache_clear()
