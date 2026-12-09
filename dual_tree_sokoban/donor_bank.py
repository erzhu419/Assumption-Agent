"""Verified local push maneuvers and source-only relaxed patch mining."""

from __future__ import annotations

from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import resource
import tempfile
import time

from .engine import (
    SEALED_TARGET_PACKS, PushState, audit_splits, canonical_board_hash_d4, legal_pushes, make_state,
    solve_state_with_soksolv, trace_lurd,
)
from .patch_certifier import (
    Certificate, CliffAntiTree, certify_patch, make_patch, minimize_cert,
    oriented_patch, patch_signature,
)


DIR = {"L": (0, -1), "U": (-1, 0), "R": (0, 1), "D": (1, 0)}
LETTER = {value: key for key, value in DIR.items()}
SOURCE_PACKS = frozenset(("Microban", "Microban II"))
SCHEMA = 2


def _unsealed(board):
    if board.pack_name in SEALED_TARGET_PACKS:
        raise RuntimeError("SEALED_TARGET_VIOLATION")


def _json_bytes(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True).encode()


def _turn(point, symmetry):
    r, c = point
    if symmetry >= 4:
        c = -c
    for _ in range(symmetry % 4):
        r, c = c, -r
    return r, c


@lru_cache(32768)
def _turn_pushes(pushes, symmetry):
    return tuple((_turn(p, symmetry), LETTER[_turn(DIR[d], symmetry)]) for p, d in pushes)


def _bounds(cells):
    rows, cols = zip(*cells)
    return min(rows), min(cols), max(rows), max(cols)


def _inside(point, window):
    r, c = point
    top, left, bottom, right = window
    return top <= r <= bottom and left <= c <= right


@lru_cache(32768)
def _macro_orientations(pushes, window):
    top, left, bottom, right = window
    corners = ((top, left), (bottom, right))
    return tuple(sorted({(_turn_pushes(pushes, k), _bounds(_turn(p, k) for p in corners))
                         for k in range(8)}))


def _macro_geometry(pushes):
    """Recover the tracked identities even when a box revisits a previous cell."""
    initial, tags, open_cells = set(), {}, set()
    for p, d in pushes:
        r, c = p
        dr, dc = DIR[d]
        dest = (r + dr, c + dc)
        if dest in tags or (r - dr, c - dc) in tags:
            raise ValueError("blocked tracked push")
        if p not in tags:
            if p in initial:
                raise ValueError("pushing a previously vacated cell")
            initial.add(p)
            tags[p] = p
        tag = tags.pop(p)
        tags[dest] = tag
        open_cells.update((p, dest, (r - dr, c - dc)))
    return tuple(sorted(open_cells)), tuple(sorted(initial)), tuple(sorted(tags))


@dataclass(frozen=True)
class Macro:
    macro_id: str
    required_open_cells: tuple
    pre_boxes: tuple
    post_boxes: tuple
    rel_pushes: tuple
    window: tuple  # Inclusive (top, left, bottom, right) relative to the first box.
    source_pack: str
    donor_board_id: int

    @classmethod
    def from_pushes(cls, pushes, pack, level_id, window=None):
        if window is None:
            window = _bounds(_macro_geometry(pushes)[0])
        pushes, window = _macro_orientations(pushes, window)[0]
        open_cells, pre, post = _macro_geometry(pushes)
        top, left, bottom, right = window
        if (not 0 <= bottom-top < 6 or not 0 <= right-left < 6 or
                not all(_inside(p, window) for p in pre)):
            raise ValueError("invalid macro window")
        mid = hashlib.sha256(_json_bytes((pushes, window))).hexdigest()
        return cls(mid, open_cells, pre, post, pushes, window, pack, level_id)

    def to_dict(self):
        return vars(self)

    @classmethod
    def from_dict(cls, data):
        pushes = tuple((tuple(p), d) for p, d in data["rel_pushes"])
        if not 2 <= len(pushes) <= 5 or pushes[0][0] != (0, 0):
            raise ValueError("invalid cached macro")
        macro = cls.from_pushes(pushes, data["source_pack"], data["donor_board_id"], tuple(data["window"]))
        if _json_bytes(macro.to_dict()) != _json_bytes(data) or len(macro.pre_boxes) > 2:
            raise ValueError("invalid cached macro geometry")
        return macro


@dataclass(frozen=True)
class PlacedMacro:
    pushes: tuple
    window: tuple  # Inclusive bounds in target-board coordinates.

    def __iter__(self):
        return iter(self.pushes)


class MacroIndex:
    """Index every distinct orientation by its first action and other tracked box."""
    def __init__(self, macros):
        self.by_key = defaultdict(list)
        for m in sorted(macros, key=lambda m: m.macro_id):
            for pushes, window in _macro_orientations(m.rel_pushes, m.window):
                cells, pre, _ = _macro_geometry(pushes)
                other = next((p for p in pre if p != (0, 0)), (0, 0))
                direction = pushes[0][1]
                self.by_key[direction, other].append((m.macro_id, cells, pushes, window))

    def candidates(self, board, state, first_push):
        _unsealed(board)
        return self._candidates(board, state, first_push)

    def _candidates(self, board, state, first_push):
        source, direction = first_push
        row, col = divmod(source, board.width)
        if source not in state.boxes:
            return
        nearby = sorted((r - row, c - col) for r, c in
                        (divmod(b, board.width) for b in state.boxes))
        for other in nearby:
            for mid, cells, pushes, (top, left, bottom, right) in self.by_key.get((direction, other), ()):
                if all(0 <= row+r < board.height and 0 <= col+c < board.width and
                       (row+r)*board.width+col+c in board.floor for r, c in cells):
                    steps = tuple(((row+r)*board.width+col+c, d) for (r, c), d in pushes)
                    yield mid, PlacedMacro(steps, (row+top, col+left, row+bottom, col+right))


def replay_macro(board, state, macro):
    """Replay the actual pushes, then discharge every moved box's local obligation."""
    _unsealed(board)
    tracked = set()
    for push in macro:
        state = next((child for action, child in legal_pushes(board, state)
                      if action == push), None)
        if state is None:
            return None
        tracked.discard(push[0])
        tracked.add(_destination(board, push))
    # Global legality guarantees distinct final cells. A bare sequence has no
    # declared exit boundary, so each moved box must finish on a target goal.
    for box in tracked - board.goals:
        if not isinstance(macro, PlacedMacro) or _inside(divmod(box, board.width), macro.window):
            return None
    return state


def _mine_macros(board, trace):
    unique = {}
    for start in range(len(trace)-1):
        origin = divmod(trace[start][0][0], board.width)
        pushes = []
        for action, _ in trace[start:start+5]:
            r, c = divmod(action[0], board.width)
            pushes.append(((r-origin[0], c-origin[1]), action[1]))
            if len(pushes) < 2:
                continue
            moves = tuple(pushes)
            opens, pre, post = _macro_geometry(moves)
            if len(pre) > 2:
                break
            if any(max(axis)-min(axis) >= 6 for axis in zip(*opens)):
                break
            # The donor window contains push sources, stances and parked tags.
            # Its final outward push may discharge a tag onto a non-goal.
            core = {p for p, _ in moves}
            core.update((r-DIR[d][0], c-DIR[d][1]) for (r, c), d in moves)
            parked = {p for p in post if (origin[0]+p[0])*board.width+origin[1]+p[1] in board.goals}
            window = _bounds(core | parked)
            if any(_inside(p, window) for p in set(post) - parked):
                continue
            macro = Macro.from_pushes(moves, board.pack_name, board.level_id, window)
            unique.setdefault(macro.macro_id, macro)
    return tuple(unique.values())


SHAPES = ((4, 4), (4, 5), (5, 4), (5, 5), (5, 6), (6, 5), (6, 6))


def candidate_windows(board, state, moved_box):
    """Deterministic compact windows around a touched box and its close partners."""
    _unsealed(board)
    return _windows(board, state, moved_box)


def _windows(board, state, moved_box):
    if moved_box not in state.boxes:
        return
    r, c = divmod(moved_box, board.width)
    pair_list = []
    for b in state.boxes:
        if b != moved_box:
            br, bc = divmod(b, board.width)
            distance = max(abs(r-br), abs(c-bc))
            if distance <= 4:
                pair_list.append((distance, b))
    tracks = [(moved_box, b) for distance, b in sorted(pair_list)]
    tracks.append((moved_box,))
    # Interleave single- and two-box obligations at each shape.
    for h, w in SHAPES:
        for tracked in tracks:
            coords = [divmod(b, board.width) for b in tracked]
            rr, cc = zip(*coords)
            if max(rr)-min(rr) >= h or max(cc)-min(cc) >= w:
                continue
            top = (min(rr)+max(rr)-h+1)//2
            left = (min(cc)+max(cc)-w+1)//2
            patch = make_patch(board, state, top, left, h, w, tracked)
            if patch is not None and h*w - sum(0 <= i < h and 0 <= j < w for i,j in patch.walls) <= 20:
                yield patch, top, left


def candidate_patches(board, state, moved_box):
    _unsealed(board)
    return (p for p, _, _ in candidate_windows(board, state, moved_box))


def _destination(board, push):
    source, direction = push
    dr, dc = DIR[direction]
    return source + dr*board.width + dc


def _spread(seq, limit):
    if len(seq) <= limit:
        return seq
    return [seq[k*(len(seq)-1)//(limit-1)] for k in range(limit)] if limit > 1 else [seq[0]]


def _probe_transitions(board, trace):
    """Stratify a fixed work allowance over the winning trace and a forward BFS."""
    path_states = {board.initial_state, *(s for _, s in trace)}
    parents = [board.initial_state] + [s for _, s in trace]
    first, second, branching = [], [], []
    for i in _spread(range(len(trace)), 16):
        for action, child in legal_pushes(board, parents[i]):
            if child not in path_states:
                first.append((child, _destination(board, action)))
    for state, _ in _spread(first, 16):
        for action, child in legal_pushes(board, state):
            if child not in path_states:
                second.append((child, _destination(board, action)))
    queue, seen = deque([board.initial_state]), {board.initial_state}
    expanded = branch_count = 0
    while queue and expanded < 100 and branch_count < 32:
        state = queue.popleft()
        expanded += 1
        children = legal_pushes(board, state)
        if len(children) >= 2:
            branch_count += 1
            branching.extend((child, _destination(board, a)) for a, child in children
                             if child not in path_states)
        for _, child in children:
            if child not in seen:
                seen.add(child)
                queue.append(child)
    strata = [list(dict.fromkeys(seq)) for seq in (first, second, branching)]
    return strata, branch_count


def _source_worker(board):
    _unsealed(board)
    result = solve_state_with_soksolv(board, board.initial_state, timeout_s=5.0, procs=2)
    # trace_lurd independently validates raw moves, push casing and solved equality.
    trace = trace_lurd(board, result["solution"]) if result["solved"] else ()
    macros = _mine_macros(board, trace)
    strata, branches = _probe_transitions(board, trace)
    proposals = {}
    shapes_seen = defaultdict(int)
    donor_hash = canonical_board_hash_d4(board)
    # Sample the three transition sources separately. Rotate window sizes across
    # boards and states so the cheapest one-box shape cannot monopolize mining.
    for stratum, states in enumerate(strata):
        for i, (state, moved) in enumerate(_spread(states, 8)):
            options = list(candidate_windows(board, state, moved))
            if not options:
                continue
            pick = board.level_id + i + stratum
            for n_tracked in (2, 1):
                patches = [item for item in options if len(item[0].T_0) == n_tracked]
                if not patches:
                    continue
                patch, top, left = patches[pick % len(patches)]
                key = patch_signature(patch)
                if key not in proposals:
                    witness = dict(source_pack=board.pack_name, donor_board_id=board.level_id,
                                   donor_d4_hash=donor_hash, state_boxes=state.boxes,
                                   player_comp_min=state.player_comp_min, top=top, left=left,
                                   h=patch.h, w=patch.w, tracked_global_ids=sorted(
                                       (top+r)*board.width+left+c for r, c in patch.T_0))
                    proposals[key] = patch, witness
                    shapes_seen[f"{patch.h}x{patch.w}"] += 1
    receipt = {key: result[key] for key in ("solved", "verified", "time_ms", "wall_s",
                                            "moves", "pushes", "nodes_expanded", "status", "reason")
               if key in result}
    receipt.update(source_pack=board.pack_name, donor_board_id=board.level_id,
                   winning_pushes=len(trace), branching_states=branches,
                   sibling_depth_1_candidates=len(strata[0]), sibling_depth_2_candidates=len(strata[1]),
                   forward_candidates=len(strata[2]), patch_shapes=dict(shapes_seen),
                   unique_patch_proposals=len(proposals), macros=len(macros))
    return macros, proposals, receipt


def _proof_worker(record):
    patch, source = record
    raw = certify_patch(patch, source_pack=source[0], donor_board_id=source[1], minimize=False)
    return (raw, minimize_cert(raw)) if raw is not None else (None, None)


def _usage():
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime


@lru_cache(1)
def _software_hash():
    directory = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for p in (directory/"engine.py", directory/"patch_certifier.py", Path(__file__),
              directory.parent/"dual_tree_data/tools/soksolv"):
        digest.update(p.read_bytes())
    return digest.hexdigest()


@lru_cache(maxsize=1)
def _approved_sources():
    """Validate ordinary parsed subsets against the same split audit as a full run."""
    return frozenset((board.pack_name, board.level_id, board._audited_donor_signature)
                     for board in audit_splits()[0])


def _select(donors, include_microban_ii):
    if donors is None:
        donors = audit_splits()[0]
    seen = set()
    selected, manifest = [], []
    for board in donors:
        _unsealed(board)
        if board.pack_name not in SOURCE_PACKS:
            raise ValueError("only Microban source packs can supply the donor bank")
        if board.pack_name == "Microban II" and not include_microban_ii:
            continue
        # audit_splits attaches this immutable board's fingerprint only after
        # the sealed/Dev overlap exclusions. Fresh parses and dataclass copies
        # enter through an independent (pack, level, D4 geometry) allowlist.
        signature = getattr(board, "_audited_donor_signature", None)
        if signature is None:
            signature = canonical_board_hash_d4(board)
            if (board.pack_name, board.level_id, signature) not in _approved_sources():
                raise ValueError("donor board outside audited source manifest")
        if signature not in seen:
            seen.add(signature)
            selected.append(board)
            manifest.append((board.pack_name, board.level_id, signature))
    return selected, manifest


class DonorBank:
    def __init__(self, macros, raw, prime, links, sources, manifest, stats, include_ii,
                 raw_witnesses=None):
        self.macros = tuple(macros)
        self.raw = tuple(raw)
        self.prime = tuple(prime)
        self.links = tuple(tuple(x) for x in links)
        self.sources = {k: tuple(sorted(tuple(x) for x in v)) for k,v in sources.items()}
        self.manifest = tuple(tuple(x) for x in manifest)
        self.stats = stats
        self.include_microban_ii = include_ii
        self.raw_witnesses = raw_witnesses or {}
        self.macro_index = MacroIndex(self.macros)
        self.tree = CliffAntiTree(self.prime)
        self.raw_tree = CliffAntiTree(self.raw, exact_raw=True)
        for raw_id, witnesses in self.raw_witnesses.items():
            self.raw_tree.provenance[raw_id].update(
                (w["source_pack"], w["donor_board_id"]) for w in witnesses)
        by_id = {cert.cert_id: cert for cert in self.prime}
        for parent, child in self.links:
            self.tree.add(by_id[child], parent_id=parent)
            self.tree.provenance[child].update(self.raw_tree.provenance[parent])

    @classmethod
    def empty(cls):
        return cls((), (), (), (), {}, (), {}, False)

    def sources_for(self, cert_id):
        if cert_id in self.tree.certs:
            return tuple(sorted(self.tree.provenance[cert_id]))
        return self.sources.get(cert_id, ())


def mine_donor_banks(donors=None, include_microban_ii=True, *, workers=None):
    started, cpu = time.monotonic(), _usage()
    boards, manifest = _select(donors, include_microban_ii)
    nworkers = workers if workers is not None else min(8, max(1, len(os.sched_getaffinity(0))//2), len(boards) or 1)
    if nworkers < 1:
        raise ValueError("workers must be positive")
    pool = ProcessPoolExecutor(nworkers) if nworkers > 1 else None
    sources = defaultdict(set)
    macros, patches, prime, raw = {}, {}, {}, {}
    links, receipts, raw_witnesses = set(), [], {}
    try:
        board_results = pool.map(_source_worker, boards) if pool else map(_source_worker, boards)
        for board, (positive, proposals, receipt) in zip(boards, board_results):
            receipts.append(receipt)
            source = (board.pack_name, board.level_id)
            for macro in positive:
                macros.setdefault(macro.macro_id, macro)
                sources[macro.macro_id].add(source)
            for key, (patch, witness) in proposals.items():
                if key not in patches:
                    patches[key] = (patch, {})
                patches[key][1][source] = witness
        # Global D4 dedup happens before even the first verification or deletion.
        jobs = [(patch, min(origins)) for patch, origins in patches.values()]
        proofs = pool.map(_proof_worker, jobs, chunksize=8) if pool else map(_proof_worker, jobs)
        for (patch, origins), (r, p) in zip(patches.values(), proofs):
            if r is not None:
                raw.setdefault(r.cert_id, r)
                raw_witnesses[r.cert_id] = list(origins.values())
                sources[r.cert_id].update(origins)
            if p is not None:
                prime.setdefault(p.cert_id, p)
                sources[p.cert_id].update(origins)
                links.add((r.cert_id, p.cert_id))
    finally:
        if pool:
            pool.shutdown()
    stats = {"donors": len(boards), "solved_donors": sum(r["solved"] for r in receipts),
             "macros": len(macros), "raw_certs": len(raw), "prime_certs": len(prime),
             "raw_signatures_checked": len(patches), "workers": nworkers,
             "source_receipts": receipts}
    bank = DonorBank(macros.values(), raw.values(), prime.values(), sorted(links),
                     sources, manifest, stats, include_microban_ii, raw_witnesses)
    stats["by_source_pack"] = {
        pack: {"donors": sum(b.pack_name == pack for b in boards),
               "macros": sum(any(p == pack for p, _ in sources[mid]) for mid in macros),
               "raw_certs": sum(any(p == pack for p, _ in origins)
                                for origins in bank.raw_tree.provenance.values()),
               "prime_certs": sum(any(p == pack for p, _ in origins)
                                  for origins in bank.tree.provenance.values())}
        for pack in sorted(SOURCE_PACKS)
    }
    stats.update(mining_cpu_s=_usage()-cpu, mining_wall_s=time.monotonic()-started)
    return bank


def save_donor_bank(bank, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lineage = defaultdict(list)
    for raw_id, prime_id in bank.links:
        lineage[prime_id].append(raw_id)
    data = dict(schema=SCHEMA, software_hash=_software_hash(), include_microban_ii=bank.include_microban_ii,
                manifest=bank.manifest, macros=[m.to_dict() for m in bank.macros],
                raw=[dict(c.to_dict(), witnesses=bank.raw_witnesses[c.cert_id]) for c in bank.raw],
                prime=[dict(c.to_dict(), raw_cert_ids=lineage[c.cert_id]) for c in bank.prime],
                sources=bank.sources, stats=bank.stats)
    data["digest"] = hashlib.sha256(_json_bytes(data)).hexdigest()
    temp = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as f:
            temp = Path(f.name)
            f.write(_json_bytes(data))
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def _validate_raw_origin(witness, raw_id, live_boards):
    source = (witness["source_pack"], witness["donor_board_id"])
    if source not in live_boards:
        raise ValueError("raw extraction outside audited source manifest")
    board, live_hash = live_boards[source]
    if witness["donor_d4_hash"] != live_hash:
        raise ValueError("raw extraction donor D4 hash mismatch")

    boxes = tuple(witness["state_boxes"])
    tracked = tuple(witness["tracked_global_ids"])
    anchor = witness["player_comp_min"]
    if (any(type(n) is not int for n in (*boxes, *tracked, anchor)) or
            len(boxes) != len(board.initial_boxes) or not set(boxes) <= board.floor or
            not 1 <= len(tracked) <= len(boxes) or len(set(tracked)) != len(tracked)):
        raise ValueError("invalid donor extraction box configuration")
    state = PushState(boxes, anchor)
    if make_state(board, boxes, anchor) != state:
        raise ValueError("noncanonical donor extraction player component")
    bounds = tuple(witness[key] for key in ("top", "left", "h", "w"))
    if any(type(n) is not int for n in bounds):
        raise ValueError("invalid donor extraction window")
    extracted = make_patch(board, state, *bounds, tracked)
    if extracted is None or patch_signature(extracted) != raw_id:
        raise ValueError("raw certificate does not match its donor extraction")
    return source


def _is_relaxation(prime, raw):
    for sym in range(8):
        p = oriented_patch(prime, sym)
        if ((p.h, p.w) == (raw.h, raw.w) and p.T_0 == raw.T_0 and
                p.walls <= raw.walls and p.non_goals <= raw.non_goals and
                raw.comp_0 & ~p.comp_0 == 0):
            return True
    return False


def load_donor_bank(path, donors=None, include_microban_ii=True):
    data = json.loads(Path(path).read_bytes())
    try:
        return _load_donor_records(data, donors, include_microban_ii)
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError("malformed donor bank record") from exc


def _load_donor_records(data, donors, include_microban_ii):
    digest = data.pop("digest", None)
    if digest != hashlib.sha256(_json_bytes(data)).hexdigest():
        raise ValueError("donor bank checksum mismatch")
    if (data["schema"] != SCHEMA or data["software_hash"] != _software_hash()
            or data["include_microban_ii"] != include_microban_ii):
        raise ValueError("incompatible donor bank software or source policy")
    boards, manifest = _select(donors, include_microban_ii)
    if tuple(tuple(x) for x in data["manifest"]) != tuple(manifest):
        raise ValueError("donor bank does not match audited source manifest")
    allowed = {(pack, bid) for pack, bid, signature in manifest}
    sources = {k: {tuple(s) for s in origins} for k, origins in data["sources"].items()}
    for records, id_key in ((data["macros"], "macro_id"), (data["raw"]+data["prime"], "cert_id")):
        for rec in records:
            origins = sources.get(rec[id_key], set())
            if not origins <= allowed or (rec["source_pack"], rec["donor_board_id"]) not in origins:
                raise ValueError("cached provenance outside audited source manifest")
    if any(c["prime"] for c in data["raw"]) or any(not c["prime"] for c in data["prime"]):
        raise ValueError("invalid cache certificate category")

    live_boards = {}
    for board, (pack, bid, expected_hash) in zip(boards, manifest):
        live_hash = canonical_board_hash_d4(board)
        if live_hash != expected_hash:
            raise ValueError("live donor does not match the audited geometry")
        live_boards[pack, bid] = board, live_hash
    raw, raw_witnesses, raw_sources = {}, {}, {}
    for record in data["raw"]:
        # Re-certify the cached patch, then bind that verified D4 signature to
        # an actual extraction for every source that can earn gate credit.
        cert = Certificate.from_dict(record)
        cid = cert.cert_id
        validated = {_validate_raw_origin(witness, cid, live_boards)
                     for witness in record["witnesses"]}
        if cid in raw or (cert.source_pack, cert.donor_board_id) not in validated:
            raise ValueError("raw donor provenance disagrees with extraction witnesses")
        raw[cid], raw_witnesses[cid], raw_sources[cid] = cert, record["witnesses"], validated

    prime, links, prime_sources = {}, set(), {}
    for record in data["prime"]:
        # Certificate.from_dict verifies both deadness and all escape twins.
        cert = Certificate.from_dict(record)
        validated = set()
        for raw_id in record["raw_cert_ids"]:
            if raw_id not in raw or not _is_relaxation(cert.patch, raw[raw_id].patch):
                raise ValueError("invalid prime certificate derivation")
            links.add((raw_id, cert.cert_id))
            validated.update(raw_sources[raw_id])
        if cert.cert_id in prime or (cert.source_pack, cert.donor_board_id) not in validated:
            raise ValueError("prime donor provenance disagrees with validated raw lineage")
        prime[cert.cert_id] = cert
        prime_sources[cert.cert_id] = validated
    for cid in raw.keys() | prime.keys():
        if sources[cid] != raw_sources.get(cid, set()) | prime_sources.get(cid, set()):
            raise ValueError("cached provenance disagrees with validated donor origins")
    macros = [Macro.from_dict(m) for m in data["macros"]]
    if set(sources) != (raw.keys() | prime.keys() | {m.macro_id for m in macros}):
        raise ValueError("unrecognized cached source attribution")
    return DonorBank(macros, raw.values(), prime.values(), sorted(links), sources, manifest,
                     data["stats"], include_microban_ii, raw_witnesses)
