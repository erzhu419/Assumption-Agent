"""Paired push searches. All arms share primitive transitions, seeds and frontier."""
from bisect import insort
from collections import Counter
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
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

    def patch_check(self, patch, key):
        if key in self.refinements:
            self.stats["target_cache_hits"] += 1
            return self.refinements[key], 1
        self.stats["target_proofs"] += 1
        result = verify_relaxed_dead(patch, deadline=self.deadline)
        self.proof_outcomes[result["status"]] += 1
        if result["dead"] or result.get("witness") is not None:
            self.refinements[key] = result["dead"]
        return result["dead"], result["states_seen"]

    def jobs(self, parent, children, tree):
        board, arm = self.board, self.arm
        positives = arm in (POSITIVE, STATIC, ADAPTIVE)
        per_action = min(self.per_parent, self.max_checks - self.stats["checks"])

        def bounded(candidates):
            iterator = iter(candidates)
            for _ in range(per_action):
                if time.monotonic() >= self.deadline:
                    return
                candidate = next(iterator, None)
                if candidate is None or time.monotonic() >= self.deadline:
                    return
                yield candidate

        for push, child in children:
            if not self.available():
                break
            moved = moved_cell(board, push)
            if positives:
                macros = self.bank.macro_index.candidates(board, parent, push)
                for mid, macro in bounded(macros):
                    seq = macro.pushes
                    yield Job("macro", push, (mid, seq), _macro_interface(board, seq), (macro,))
            if tree is not None:
                for n, (cert, patch, top, left) in enumerate(bounded(
                        tree.candidates(board, child, moved))):
                    interface = _tracked_cells(board, patch, top, left)
                    yield Job("guard", push, (cert.cert_id, top, left, n),
                              interface, (cert, patch, top, left))
            if arm == TARGET:
                for n, patch in enumerate(bounded(candidate_patches(board, child, moved))):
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
        # A D4-equivalent target proof may be proposed by multiple placed guards.
        # Keep the interfaces that can trigger it while charging one check per push.
        refit_guards = {}
        live = Counter(key for job in jobs if job.kind == "macro" for key in _shared_guards(job.interface))

        # Every eligible child carries one live primitive push prefix in addition
        # to the replay candidates sharing its box or box pair.
        # The static arm freezes both demand and costs at their initial estimates.
        def score(job):
            if job.kind == "guard":
                patch = job.payload[1]
                estimate = 3 + patch.masks[2].bit_count()
            elif job.kind == "macro":
                estimate = 12 * len(job.payload[0].pushes)
            elif job.kind == "refit":
                patch, = job.payload
                # Four possible push directions per initial cell and tag.
                estimate = 4 * patch.h * patch.w * len(job.interface)
            else:
                estimate = 100000
            demand, cost = live[job.interface], estimate
            if arm == ADAPTIVE:
                cost = self.work_cost.get((job.kind, job.key[0]), estimate)
                if job.kind == "refit":
                    demand = max(live[i] for i in refit_guards[job.action, job.key[1]])
            return (-(1 + demand) / cost, job.kind, job.key, job.action)

        jobs.sort(key=score)
        promote = None
        triggered_refit = None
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
            trigger = None
            if triggered_refit is not None:
                job, trigger = triggered_refit
                triggered_refit = None
            elif promote is not None:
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
                elif arm in (STATIC, ADAPTIVE) and misses == 1:
                    target = make_patch(board, child, top, left, patch.h, patch.w, job.interface)
                    if target is not None:
                        sig = patch_signature(target)
                        if (push, sig) in refit_guards:
                            refit_guards[push, sig].setdefault(job.interface, cert.cert_id)
                        else:
                            refit_guards[push, sig] = {job.interface: cert.cert_id}
                            refit = Job("refit", push, (cert.cert_id, sig), job.interface, (target,))
                            if arm == STATIC:
                                insort(jobs, refit, key=score)
                            else:
                                jobs.append(refit)
            elif job.kind in ("target", "refit"):
                patch, = job.payload
                sig = job.key[1] if job.kind == "refit" else patch_signature(patch)
                dead, measured_work = self.patch_check(patch, sig)
                if trigger is not None:
                    macro_id, donor_id = trigger
                    self.stats["tplus_to_tminus_refinements"] += 1
                    self.events.append(dict(kind="tplus_to_tminus", macro=macro_id,
                                            donor_cert=donor_id, target_patch=sig,
                                            action=push, dead=dead, parent_boxes=parent.boxes,
                                            player=parent.player_comp_min))
                if dead:
                    veto(push, sig)
            else:
                self.stats["macro_checks"] += 1
                macro, = job.payload
                result = replay_macro(board, parent, macro)
                if arm == ADAPTIVE:
                    for key in _shared_guards(job.interface):
                        live[key] -= 1
                if result is not None:
                    self.stats["macros_replayed"] += 1
                    macros.append((push, macro.pushes, result))
                    if arm == ADAPTIVE:
                        interfaces = _shared_guards(job.interface)
                        pending = (j for j in jobs if j.kind == "refit" and j.action == push
                                   and any(i in refit_guards[push, j.key[1]] for i in interfaces))
                        refit = min(pending, key=score, default=None)
                        if refit is not None:
                            donors = refit_guards[push, refit.key[1]]
                            donor_id = next(donors[i] for i in interfaces if i in donors)
                            triggered_refit = (refit, (job.key[0], donor_id))
            elapsed = max(1, time.perf_counter_ns() - started)
            cost_key = (job.kind, job.key[0])
            self.stats["check_ns"] += elapsed
            if arm == ADAPTIVE and measured_work is not None:
                # Predicates and verifier states give reproducible work measurements.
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
    finished = None
    while frontier.heap:
        if time.monotonic() >= deadline:
            status = "timeout"
            break
        depth, state = frontier.pop()
        if is_solved(board, state):
            solution = replay_pushes(board, frontier.path(state))
            replay_lurd(board, solution)
            finished = time.monotonic()
            if finished >= deadline:
                status = "timeout"
                break
            answer = solution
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
        if time.monotonic() >= deadline:
            status = "timeout"
            break
        for push, child in children:
            if push not in vetoed:
                frontier.add(child, state, (push,), depth + 1)
        for pushes, child in macros:
            if not seed_type(board, child):
                frontier.add(child, state, pushes, depth + len(pushes))
    if finished is None:
        finished = time.monotonic()
    return dict(arm=arm, solved=answer is not None, verified=answer is not None,
                status=status, solution=answer, nodes_expanded=expanded,
                wall_s=finished - started, setup_s=started - setup_start,
                budgets=dict(wall_s=wall_s, max_expansions=max_expansions, max_checks=max_checks,
                             checks_per_parent=checks_per_parent),
                **ctx.stats, interventions=ctx.events, veto_records=ctx.veto_records,
                target_proof_outcomes=dict(ctx.proof_outcomes))
