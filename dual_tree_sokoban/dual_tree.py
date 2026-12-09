"""Paired push searches. All arms share primitive transitions, seeds and frontier."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count, islice
import time

from .engine import (guard_unsealed, heuristic, is_solved, legal_pushes,
                     prepare_search, replay_lurd, replay_pushes, seed_type)
from .patch_certifier import make_patch, patch_signature, prepare_patch_search, verify_relaxed_dead
from .donor_bank import (DonorBank, candidate_patches, load_donor_bank,
                         mine_donor_banks, replay_macro, save_donor_bank)

ARMS = ("Forward_Only", "T+_Only", "T−_Only", "Flat_Negative_Memory",
        "Target_Only_Patch", "Static_Indexed_Union", "Bidirectional_Adaptive_Docking")
FORWARD, POSITIVE, NEGATIVE, FLAT, TARGET, STATIC, ADAPTIVE = ARMS


def moved_cell(board, action):
    cell, direction = action
    return cell + board.steps[direction]


class Frontier:
    """Greedy-best-first with primitive push length and insertion order as ties."""
    def __init__(self, board):
        self.board = board
        self.heap = []
        self.serial = count()
        self.parents = {}
        self.add(board.initial_state, None, (), 0)

    def add(self, state, parent, actions, depth):
        if state not in self.parents:
            self.parents[state] = parent, actions
            heappush(self.heap, (heuristic(self.board, state), depth, next(self.serial), state))

    def pop(self):
        _, depth, _, state = heappop(self.heap)
        return depth, state

    def path(self, state):
        pieces = []
        while True:
            parent, actions = self.parents[state]
            if parent is None:
                break
            pieces.append(actions)
            state = parent
        return tuple(push for actions in reversed(pieces) for push in actions)


def forward_branching_prefixes(board, max_prefixes=200):
    """First distinct non-seed branching parents popped from the forward-only queue."""
    guard_unsealed(board)

    def generate():
        prepare_search(board)
        frontier = Frontier(board)
        emitted = 0
        while frontier.heap and emitted < max_prefixes:
            depth, parent = frontier.pop()
            if is_solved(board, parent) or seed_type(board, parent):
                continue
            children = legal_pushes(board, parent)
            if len(children) >= 2:
                yield parent, frontier.path(parent), children
                emitted += 1
            for push, child in children:
                if not seed_type(board, child):
                    frontier.add(child, parent, (push,), depth + 1)
    return generate()


@dataclass
class Job:
    kind: str
    action: tuple
    key: tuple
    interface: tuple
    payload: tuple


def _tracked_cells(board, patch, top, left):
    return tuple(sorted((top + r) * board.width + left + c for r, c in patch.T_0))


def _macro_interface(board, pushes):
    """Locate the macro's tracked box identities immediately after its first push."""
    initial = set()
    identity = {}
    for source, direction in pushes:
        origin = identity.pop(source, source)
        initial.add(origin)
        identity[moved_cell(board, (source, direction))] = origin
    initial.remove(pushes[0][0])
    return tuple(sorted(initial | {moved_cell(board, pushes[0])}))


def _shared_guards(interface):
    if len(interface) == 1:
        return (interface,)
    return (interface, *((cell,) for cell in interface))


class Docking:
    """Local check scheduler. A check is one full matcher, proof or macro replay call."""
    def __init__(self, board, arm, bank, deadline, max_checks, per_parent):
        guard_unsealed(board)
        self.board, self.arm, self.bank = board, arm, bank
        self.deadline, self.max_checks, self.per_parent = deadline, max_checks, per_parent
        self.refinements = {}
        self.work_cost = {}
        self.stats = Counter(dict.fromkeys((
            "checks", "check_ns", "guard_predicates", "guard_checks", "macro_checks", "macros_replayed", "vetoes",
            "target_proofs", "target_cache_hits", "veto_to_tplus_reprioritizations",
            "vetoed_macro_candidates", "tplus_to_tminus_refinements"), 0))
        self.events = []
        self.veto_records = []
        self.proof_outcomes = Counter()

    def available(self):
        return self.stats["checks"] < self.max_checks and time.monotonic() < self.deadline

    def patch_check(self, patch):
        key = patch_signature(patch)
        if key in self.refinements:
            self.stats["target_cache_hits"] += 1
            return self.refinements[key]
        self.stats["target_proofs"] += 1
        result = verify_relaxed_dead(patch, deadline=self.deadline)
        self.proof_outcomes[result["status"]] += 1
        if result["dead"] or result.get("witness") is not None:
            self.refinements[key] = result["dead"]
        return result["dead"]

    def jobs(self, parent, children, tree):
        board, arm = self.board, self.arm
        positives = arm in (POSITIVE, STATIC, ADAPTIVE)
        per_action = min(self.per_parent, self.max_checks - self.stats["checks"])
        for push, child in children:
            if not self.available():
                break
            moved = moved_cell(board, push)
            if positives:
                macros = self.bank.macro_index.candidates(board, parent, push)
                for mid, seq in islice(macros, per_action):
                    seq = tuple(seq)
                    yield Job("macro", push, (mid, seq), _macro_interface(board, seq), (seq,))
            if tree is not None:
                for n, (cert, patch, top, left) in enumerate(islice(
                        tree.candidates(board, child, moved), per_action)):
                    interface = _tracked_cells(board, patch, top, left)
                    yield Job("guard", push, (cert.cert_id, top, left, n),
                              interface, (cert, patch, top, left))
            if arm == TARGET:
                for n, patch in enumerate(islice(candidate_patches(board, child, moved), per_action)):
                    yield Job("target", push, (n,), (moved,), (patch,))

    def run(self, parent, children):
        if self.arm == FORWARD or not self.available():
            return set(), []
        board, arm = self.board, self.arm
        nodes = dict(children)
        tree = None
        if arm in (NEGATIVE, STATIC, ADAPTIVE, FLAT):
            tree = self.bank.raw_tree if arm == FLAT else self.bank.tree
        jobs = list(self.jobs(parent, children, tree))
        vetoed, macros = set(), []
        near = defaultdict(list)
        live = Counter(key for job in jobs if job.kind == "macro" for key in _shared_guards(job.interface))

        # Every eligible child carries one live primitive push prefix in addition
        # to the replay candidates sharing its box or box pair.
        # The static arm freezes both demand and costs at their initial estimates.
        def score(job):
            if job.kind == "guard":
                patch = job.payload[1]
                estimate = 3 + patch.masks[2].bit_count()
            elif job.kind == "macro":
                estimate = 12 * len(job.payload[0])
            else:
                estimate = 100000
            cost = self.work_cost.get((job.kind, job.key[0]), estimate) if arm == ADAPTIVE else estimate
            return (-(1 + live[job.interface]) / cost, job.kind, job.key, job.action)

        jobs.sort(key=score)
        promote = None
        local_checks = 0

        def veto(push, cert_id):
            nonlocal promote
            if push in vetoed:
                return
            vetoed.add(push)
            self.stats["vetoes"] += 1
            self.veto_records.append(dict(cert_id=cert_id, parent_boxes=parent.boxes,
                                          player=parent.player_comp_min, action=push))
            removed = [job for job in jobs if job.kind == "macro" and job.action == push]
            if arm == ADAPTIVE:
                self.stats["vetoed_macro_candidates"] += len(removed)
                for job in removed:
                    for key in _shared_guards(job.interface):
                        live[key] -= 1
            jobs[:] = [job for job in jobs if job.action != push]
            if arm == ADAPTIVE and removed:
                siblings = [job for job in jobs if job.kind == "macro"]
                if siblings:
                    promote = (min(siblings, key=score), push, len(removed), cert_id)

        # A fixed one-in-four positive slot prevents cheap negative guards from
        # starving the positive bank. Both union arms use the same allocation.
        while jobs and local_checks < self.per_parent and self.available():
            if arm == ADAPTIVE:
                jobs.sort(key=score)
            nominal = jobs[0]
            if arm in (STATIC, ADAPTIVE) and local_checks % 4 == 3:
                nominal = next((j for j in jobs if j.kind == "macro"), nominal)
            if promote is not None:
                job, lost, released, cert_id = promote
                promote = None
                if nominal is not job:
                    self.stats["veto_to_tplus_reprioritizations"] += 1
                    self.events.append(dict(kind="veto_to_tplus", vetoed=lost, promoted=job.action,
                                            parent_boxes=parent.boxes, player=parent.player_comp_min,
                                            displaced=nominal.kind, released=released,
                                            cert_id=cert_id, macro_id=job.key[0],
                                            live_after=sum(j.kind == "macro" for j in jobs),
                                            live_before=sum(j.kind == "macro" for j in jobs) + released))
                jobs.remove(job)
            else:
                job = nominal
                jobs.remove(job)
            push, child = job.action, nodes[job.action]
            measured_work = None
            started = time.perf_counter_ns()
            self.stats["checks"] += 1
            local_checks += 1
            if job.kind == "guard":
                self.stats["guard_checks"] += 1
                cert, patch, top, left = job.payload
                misses, measured_work = tree.guard_distance_work(board, child, patch, top, left)
                self.stats["guard_predicates"] += measured_work
                if not misses:
                    veto(push, cert.cert_id)
                elif arm == ADAPTIVE and misses == 1:
                    near[push].append((cert, patch, top, left))
            elif job.kind == "target":
                if self.patch_check(job.payload[0]):
                    veto(push, patch_signature(job.payload[0]))
            else:
                self.stats["macro_checks"] += 1
                seq, = job.payload
                result = replay_macro(board, parent, seq)
                if arm == ADAPTIVE:
                    for key in _shared_guards(job.interface):
                        live[key] -= 1
                if result is not None:
                    self.stats["macros_replayed"] += 1
                    macros.append((push, seq, result))
                    # The positive maneuver supplies an actual reachable interface.
                    # Refit the donor's failed guard to the same window on the target.
                    if arm == ADAPTIVE and near[push] and local_checks < self.per_parent and self.available():
                        for cert, old, top, left in near[push]:
                            ids = _tracked_cells(board, old, top, left)
                            if not set(ids).intersection(job.interface):
                                continue
                            patch = make_patch(board, child, top, left, old.h, old.w, ids)
                            if patch is None:
                                continue
                            key = patch_signature(patch)
                            self.stats["checks"] += 1
                            local_checks += 1
                            if key in self.refinements:
                                self.stats["target_cache_hits"] += 1
                                if self.refinements[key]:
                                    veto(push, key)
                                break
                            self.stats["tplus_to_tminus_refinements"] += 1
                            dead = self.patch_check(patch)
                            self.events.append(dict(kind="tplus_to_tminus", macro=job.key[0],
                                                    donor_cert=cert.cert_id, target_patch=key,
                                                    action=push, dead=dead,
                                                    parent_boxes=parent.boxes, player=parent.player_comp_min))
                            if dead:
                                veto(push, key)
                            break
            elapsed = max(1, time.perf_counter_ns() - started)
            cost_key = (job.kind, job.key[0])
            self.stats["check_ns"] += elapsed
            if arm == ADAPTIVE and measured_work is not None:
                # Measured guard predicates give a reproducible check-cost unit.
                previous = self.work_cost.get(cost_key, measured_work)
                self.work_cost[cost_key] = (previous * 3 + measured_work) / 4
        return vetoed, [(seq, state) for push, seq, state in macros if push not in vetoed]


def search(board, arm=FORWARD, bank=None, wall_s=3.0, max_expansions=50000,
           max_checks=40000, checks_per_parent=64):
    guard_unsealed(board)
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    if min(wall_s, max_expansions, max_checks, checks_per_parent) < 0:
        raise ValueError("negative search budget")
    setup_start = time.monotonic()
    # Reset earlier arms' caches before opening this run's clock. Fixed geometry
    # preprocessing is shared by the comparison, and its time is reported.
    prepare_search(board)
    prepare_patch_search()
    started = time.monotonic()
    deadline = started + wall_s
    frontier = Frontier(board)
    ctx = Docking(board, arm, bank or DonorBank.empty(), deadline, max_checks, checks_per_parent)
    expanded = 0
    answer = None
    status = "exhausted"
    while frontier.heap:
        if time.monotonic() >= deadline:
            status = "timeout"
            break
        depth, state = frontier.pop()
        if is_solved(board, state):
            answer = replay_pushes(board, frontier.path(state))
            replay_lurd(board, answer)
            status = "solved"
            break
        if expanded >= max_expansions:
            status = "expansion_budget"
            break
        if seed_type(board, state):
            continue
        expanded += 1
        children = [(p, c) for p, c in legal_pushes(board, state) if not seed_type(board, c)]
        vetoed, macros = ctx.run(state, children)
        for push, child in children:
            if push not in vetoed:
                frontier.add(child, state, (push,), depth + 1)
        for pushes, child in macros:
            if not seed_type(board, child):
                frontier.add(child, state, pushes, depth + len(pushes))
    return dict(arm=arm, solved=answer is not None, verified=answer is not None,
                status=status, solution=answer, nodes_expanded=expanded,
                wall_s=time.monotonic() - started, setup_s=started - setup_start,
                budgets=dict(wall_s=wall_s, max_expansions=max_expansions, max_checks=max_checks,
                             checks_per_parent=checks_per_parent),
                **ctx.stats, interventions=ctx.events, veto_records=ctx.veto_records,
                target_proof_outcomes=dict(ctx.proof_outcomes))
