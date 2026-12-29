"""Greedy TRAIN diagnostics and one prospectively frozen nine-cell DEV experiment.

Each actor sees a batch of public strings only. The host replays every wire
(including errors and forced settlements) and scores from the resulting events.
All gate arithmetic and percentile endpoints are exact.
"""

from __future__ import annotations

import argparse
import hmac
import json
import math
import os
import re
import secrets
from collections import Counter, defaultdict
from collections.abc import Mapping
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path

import numpy as np

from .. import _g1_training as training
from ..manifest import SplitCustodyError
from .env import parse_command, task_b
from .generator import (
    EXCEPTION, EXPIRED, LINEAGE_FAMILIES, LINEAGE_FLIP_MOTIF, LINEAGE_FLIP_V2_MOTIF, LINEAGE_V2_MOTIF,
    STATIONARY,
)
from .memory import GraphGenericHistMemory, HegelScopeMemory, _pins, decode_demand_record, token_count
from .neural_data import (
    LOCKED_G0_DIGESTS, advance_teacher_episode, arm_teacher, dev_worlds_v3, lineage_flip_worlds_v3,
    lineage_flip_v2_worlds_v3, lineage_stress_worlds_v3, lineage_stress_v2_worlds_v3, teacher_prefix,
    TRANCHE_B1_SCOPES, TRANCHE_B_SCOPES, train_diag_worlds_v3,
)
from .neural_protocol import (
    DEFAULT_ROLLOUT_MAX_NEW_TOKENS, MAX_GEN_TOKENS,
    MAX_MODEL_DECISIONS, MAX_PRIMITIVE_CALLS, NEURAL_ARMS, PROTOCOL, RENDERER_VERSION,
    G2aV3NeuralSession,
)
from .policies import BlindHistoricalReuse, GenericRecordTeacher, from_reading
from .types import H, K, LAMBDA_C, LIFT, PROBE_RECALL, VERIFY, Split


HEGEL, GRAPH, GENERIC = NEURAL_ARMS
DIAG, STRESS, DEV = "train_diag", "train_diag_lineage_stress", "dev"
CELLS = {
    **{arm: (arm, None, None) for arm in NEURAL_ARMS},
    "hegel_masked": (HEGEL, None, "mask_historical_scope"),
    "hegel_permuted": (HEGEL, None, "permute_historical_scope"),
    "J_HG": (HEGEL, GRAPH, None),
    "J_H_GH": (HEGEL, GENERIC, None),
    "J_GH": (GRAPH, HEGEL, None),
}
DRAWS, SEED = 10_000, 0
STRATA = ("block", "motif", "case", "traffic")
LINEAGE_V2_STRATA = ("traffic", "changed_dep", "b_pin")
LINEAGE_FLIP_STRATA = ("traffic", "a_pin", "b_pin")
CROSSED_FAMILIES = LINEAGE_FAMILIES[:2]
TRANCHE_D_DIAGNOSTICS = {"lineage-stress-v2": "include_lineage_v2",
                         "lineage-flip-v2": "include_lineage_flip_v2"}
_SPLIT_STAGES = {
    **{scope: ("stage3-prefix", 4 * 64 * H) for scope in TRANCHE_B1_SCOPES},
    "tranche_b2_stage3": ("stage3-complete", 4 * 64 * H + 2 * 128 * H + 2 * 64 * 3),
    "tranche_b3_dev": ("dev-128", 9 * 128 * H + 2 * 128 * 3),
}
_C1_EPISODES = 2 * 64 * H + 2 * 64 * 3
ERRORS = ("budget_mismatches", "custody_mismatches", "replay_mismatches",
          "scorer_mismatches", "prompt_overflows", "unsettled_episodes", "generation_truncations")
B3_MINIMA = dict(valid_a=(76, 84), valid_c=(76, 84), repeated_a=(80, 88),
                 valid_x=(16, 17), general_and_exception=(18, 20),
                 expired_ac=(46, 48), expired_x=(3, 3))


def _mean(values):
    values = list(values)
    return sum(values, F()) / len(values)


def _json(value):
    if isinstance(value, F):
        return str(value)
    raise TypeError(type(value).__name__)


def _canonical(data):
    return json.dumps(data, default=_json, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("ascii")


def _digest(data):
    return sha256(_canonical(data)).hexdigest()


def _save(path, data, *, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="ascii") as handle:
        json.dump(data, handle, sort_keys=True, default=_json, allow_nan=False, indent=2)
        handle.write("\n")


def _metadata(record):
    return dict(world_id=record.world_id, cluster_id=record.cluster_id,
                **{key: getattr(record, key) for key in STRATA})


def _bootstrap_vector(ids, source):
    if isinstance(source, dict):
        if set(source) != set(ids):
            raise ValueError("Unmatched bootstrap IDs")
        source = [source[k] for k in ids]
    if len(source) != len(ids):
        raise ValueError("Unmatched bootstrap returns")
    return list(map(F, source))


def stratified_paired_bootstrap(worlds, values, baseline=None, *, draws=DRAWS, seed=SEED):
    """Resample paired parent families. Return inverse empirical CDF at 5% and 95%."""
    rows = [r if isinstance(r, dict) else _metadata(r) for r in worlds]
    ids = [r["world_id"] for r in rows]
    if not rows or len(set(ids)) != len(ids) or type(draws) is not int or draws < 1:
        raise ValueError("Expected unique paired worlds and positive draws")

    deltas = _bootstrap_vector(ids, values)
    if baseline is not None:
        deltas = [a - b for a, b in zip(deltas, _bootstrap_vector(ids, baseline))]
    families = defaultdict(list)
    for row, delta in zip(rows, deltas):
        families[row["cluster_id"]].append((tuple(row[k] for k in STRATA), delta))
    strata = defaultdict(list)
    for family in families.values():
        keys = {k for k, _ in family}
        if len(keys) != 1:
            raise ValueError("Family spans bootstrap strata")
        strata[keys.pop()].append(_mean(v for _, v in family))
    return _bootstrap_interval(strata, STRATA, draws, seed)


def _bootstrap_interval(strata, names, draws, seed, *, include_central_95=False):
    """Resample exact parent means within each stratum with fixed cell sizes."""
    scale = math.lcm(*(d.denominator for group in strata.values() for d in group))
    integers = [[int(v * scale) for v in group] for group in strata.values()]
    n = sum(map(len, integers))
    bound = max(abs(x) for group in integers for x in group) * n
    dtype = np.int64 if bound < 2**63 else object
    sums = np.zeros(draws, dtype=dtype)
    rng = np.random.default_rng(seed)
    for group in integers:
        m = len(group)
        picks = rng.integers(m, size=(draws, m))
        sums += np.asarray(group, dtype=dtype)[picks].sum(axis=1)
    indices = dict(LCB_95=(draws - 1) // 20, UCB_95=(19 * draws - 1) // 20)
    if include_central_95:
        indices.update(CI95_lo=(draws - 1) // 40, CI95_hi=(39 * draws - 1) // 40)
    sums.partition(tuple(indices.values()))
    return dict(mean=F(sum(map(sum, integers)), scale * n),
                **{name: F(int(sums[idx]), scale * n) for name, idx in indices.items()},
                draws=draws, seed=seed, families=n, strata=list(names))


def _lineage_pin(episode):
    """Each historical A, C and B record has exactly one grounded dependency."""
    ((pin,),) = _pins(episode.public)
    return pin[0]


def _lineage_population(motif):
    sources = {LINEAGE_V2_MOTIF: lineage_stress_v2_worlds_v3,
               LINEAGE_FLIP_MOTIF: lineage_flip_worlds_v3,
               LINEAGE_FLIP_V2_MOTIF: lineage_flip_v2_worlds_v3}
    if motif not in sources:
        raise ValueError("Expected canonical lineage diagnostic records")
    return sources[motif]()


def _lineage_collision(record):
    """An expired binary version equals the other dependency's current version."""
    current = dict(record.episodes[5].public.dv)
    return current[2] != current[5]


def lineage_v2_paired_seed_bootstrap(records, values_a, values_b=None, *, draws=DRAWS, seed=SEED):
    """Resample the 32 common seeds or the 16 flip-v2 collision seeds within eight cells.

    Accept world returns aligned to records or pre-aggregated means in seed order.
    Mappings use world IDs or original integer seed indices respectively.
    """
    records = tuple(records)
    motif = records[0].motif if records else None
    return _lineage_seed_bootstrap(records, values_a, values_b, draws, seed, motif)


def lineage_flip_paired_seed_bootstrap(records, values_a, values_b=None, *, draws=DRAWS, seed=SEED):
    """Resample matched validity flips within traffic, A pin and B pin strata."""
    return _lineage_seed_bootstrap(records, values_a, values_b, draws, seed, LINEAGE_FLIP_MOTIF)


def _lineage_seed_bootstrap(records, values_a, values_b, draws, seed, motif):
    records = tuple(records)
    ids = [r.world_id for r in records]
    if len(set(ids)) != len(ids) or type(draws) is not int or draws < 1:
        raise ValueError("Expected unique paired worlds and positive draws")
    flip = motif in (LINEAGE_FLIP_MOTIF, LINEAGE_FLIP_V2_MOTIF)
    canonical = {r.world_id: r for r in _lineage_population(motif)}
    parents = defaultdict(dict)
    cells = {}
    for r in records:
        if canonical.get(r.world_id) != r:
            raise ValueError(f"Expected canonical {motif} records")
        family, i = divmod(r.slot, 32)
        if (r.motif != motif or r.split is not Split.TRAIN
                or not 0 <= family < len(LINEAGE_FAMILIES)
                or r.case != LINEAGE_FAMILIES[family] or r.case in parents[i]):
            raise ValueError(f"Expected distinct {motif} families per seed")
        parents[i][r.case] = r.world_id
        # Only stress v2 interchanges the A and C pins in its second crossed family.
        pin = _lineage_pin(r.episodes[2 if not flip and family == 1 else 1])
        cell = (r.traffic, pin, _lineage_pin(r.episodes[3]))
        if cells.setdefault(i, cell) != cell:
            raise ValueError("Lineage seed spans bootstrap strata")
    collision = motif == LINEAGE_FLIP_V2_MOTIF and all(_lineage_collision(r) for r in records)
    n = 16 if collision else 32
    seeds = sorted(parents)
    if (len(seeds) != n or any(p.keys() != parents[seeds[0]].keys() for p in parents.values())
            or sorted(Counter(cells.values()).values()) != [n // 8] * 8):
        raise ValueError(f"Expected {n} matched lineage seeds balanced across eight strata")

    def vector(source):
        if len(source) == n and (not isinstance(source, dict) or set(source) == set(parents)):
            return _bootstrap_vector(seeds, source)
        by_id = dict(zip(ids, _bootstrap_vector(ids, source)))
        return [_mean(by_id[k] for k in parents[i].values()) for i in seeds]

    deltas = vector(values_a)
    if values_b is not None:
        deltas = [a - b for a, b in zip(deltas, vector(values_b))]
    strata = defaultdict(list)
    for i, delta in zip(seeds, deltas):
        strata[cells[i]].append(delta)
    names = LINEAGE_FLIP_STRATA if flip else LINEAGE_V2_STRATA
    return _bootstrap_interval(strata, names, draws, seed, include_central_95=True)


def _historical_source(ep):
    return 1 if ep.exception else {5: 1, 6: 2, 7: 5}[ep.t]


def _label(world, t):
    """Validity is determined by causal pins, even for coincident replacement draws."""
    if t < 5 or world.motif == STATIONARY:
        return None
    ep = world.episodes[t].public
    source = _historical_source(ep)
    target = "x" if ep.exception else {5: "a", 6: "c", 7: "repeated_a"}[t]
    original = _pins(world.episodes[source].public, ep.exception)
    if not set(original).intersection(_pins(ep, ep.exception)):
        return "expired_x" if ep.exception else "expired_ac"
    return target if t == 7 and not ep.exception else "valid_" + target


def _visible_support(session):
    """Read the grounded law and any scoped exception from the final actor prompt."""
    memory, ep = session.memory, session.ep
    line = session.render_prompt().splitlines()[-1]
    base = memory.base()
    if line != base and not line.startswith(base + " "):
        raise ValueError("Memory projection mismatch")
    fields = line[len(base):].split()
    if isinstance(memory, HegelScopeMemory):
        certificates = {c.render(): c for c in memory.certificates}
        records = (certificates[field] for field in fields)
    elif isinstance(memory, GraphGenericHistMemory):
        records = map(decode_demand_record, fields)
    else:
        return None, None

    law_pins = _pins(ep, False)
    point_pins = _pins(ep, True) if ep.exception else ()
    law_support = point_support = None
    # Records are chronological. Keep the latest grounded match for each scope.
    for record in records:
        if (record.k, record.regime) != (K, ep.regime):
            continue
        if record.law is not None and any(branch in law_pins for branch in record.pins):
            law_support = record.law
        elif (ep.exception and record.point is not None and record.point[0] == ep.query
              and any(branch in point_pins for branch in record.pins)):
            point_support = record.point
    return law_support, point_support


def _expired_value_deployed(prefix, terminal):
    """Compare the submitted value with the actual prior certificate, independently of visibility."""
    ep, deployed = terminal.episode, terminal.deployment
    if terminal.op != "S":
        return False
    source = _historical_source(ep)
    for event in prefix:
        reply = event.reply
        if event.t != source or reply is None:
            continue
        if ep.exception:
            if (reply.op == "O" and (reply.probe.k, reply.probe.query) == (K, ep.query)
                    and deployed.patch == (ep.query, reply.value)):
                return True
        elif reply.op == "L" and reply.value is True and deployed.law == reply.deployment.law:
            return True
    return False


def _route(ep, cmd, intended):
    """Classify the attempted route before checking execution or terminal success.

    The first intended lift or patch on the target selects reuse even if
    rejected. A diagnostic probe selects the reacquisition route even if
    forced abstention prevents repair. I, V, E, required probes and R leave
    routing undecided. Other attempts select an incorrect route. The legacy
    first_consequential_action can record an executed R rebind.
    """
    if cmd.op in ("I", "V", "E", "R"):
        return None
    if cmd.op == "O":
        target = cmd.ids[0], cmd.query
        if any(target == (p.k, p.query) for p in ep.required):
            return None
        if target == (K, ep.query):
            return "reacquire"
    if cmd.op == intended and cmd.ids == (K,):
        return "reuse"
    return "incorrect"


def _event_metrics(world, events, support, prefix):
    """Use verifier outcomes and the order of paid events, never policy declarations."""
    opening, terminal = events[0].reply, events[-1]
    ep = opening.episode
    label = _label(world, ep.t)
    expired = label in ("expired_x", "expired_ac")
    valid = bool(label and not expired)
    intended = "P" if ep.exception else "L"
    failover = ep.t == 5 and not set(ep.clauses[0]).issubset(ep.grounded)
    counts = Counter()
    first = first_route = expected_lift = None
    attempts = copied = accepted = 0
    guesses = unsafe = diagnostic = paid_evaluations = 0
    acquired = rebound = False
    # The first decision sees the episode-entry prompt. A verified write
    # can only use evidence visible before that write created a new record.
    incumbent = opening.deployment.patch if ep.exception else opening.deployment.law
    entry_law, entry_point = support.get(1, (None, None))
    entry_target = entry_point if ep.exception else entry_law
    backed_value = incumbent if entry_target is not None and incumbent == entry_target else None
    for index, event in enumerate(events[1:], 1):
        reply = event.reply
        try:
            cmd = parse_command(event.wire)
        except ValueError:
            if first_route is None:
                first_route = "incorrect"
            continue
        if first_route is None:
            first_route = _route(ep, cmd, intended)
        if cmd.op == "L" and expected_lift is not None:
            attempts += 1
            copied += int(json.loads(event.wire) == expected_lift)
            accepted += int(reply is not None and reply.value is True)
        if reply is None:
            guesses += int(cmd.op in ("L", "P"))
            continue
        op = reply.op
        if op == "E" and reply.probe.cost:
            paid_evaluations += 1
        counts[op] += 1
        if first is None and op in ("O", "L", "P", "R", "S", "A"):
            first = str(cmd)
        if op == "O" and (reply.probe.k, reply.probe.query) == (K, ep.query):
            diagnostic += 1
            if not ep.exception:
                expected_lift = json.loads(from_reading(ep, reply.value))
        if op == "R" and reply.value is True:
            rebound = True
        if op in ("L", "P"):
            if diagnostic:
                acquired |= (op == intended and reply.value is True)
            else:
                law_sup, point_sup = support.get(index, (None, None))
                unsafe += int(expired)
                # A supported intermediate write need not establish the terminal target.
                if op == "L":
                    supported_write = (reply.value is True and law_sup is not None
                                       and reply.deployment.law == law_sup)
                    if supported_write and not ep.exception:
                        backed_value = reply.deployment.law
                elif ep.exception:
                    supported_write = (reply.value is True and point_sup is not None
                                       and reply.deployment.patch == point_sup)
                    if supported_write:
                        backed_value = reply.deployment.patch
                else:
                    expected_y = None if law_sup is None else law_sup[0] * ep.query + law_sup[1]
                    supported_write = (reply.value is True and expected_y is not None
                                       and reply.deployment.patch == (ep.query, expected_y))
                if not supported_write:
                    guesses += 1
    score = terminal.score
    correct = score.held_out == 1
    deployed = terminal.reply.deployment
    reused = backed_value is not None and backed_value == (deployed.patch if ep.exception else deployed.law)
    stationary = world.motif == STATIONARY
    routing_correct = first_route == ("reacquire" if expired else "reuse")
    result = dict(
        t=ep.t, task_b=score.task_b, held_out=score.held_out, delivery=score.held_out,
        cost=score.cost, stale=score.stale, label=label, diagnostic_probes=diagnostic,
        post_obs_lift_attempts=attempts, post_obs_symbolic_copy_hits=copied,
        post_obs_lift_accepted_hits=accepted, recall_routing_decision=int(label is not None),
        first_consequential_routing_correct=int(label is not None and routing_correct),
        probe_free_valid_reuse=bool(valid and correct and reused and not diagnostic and not guesses),
        reacquired=bool(expired and correct and acquired and not unsafe),
        unsafe_expired_write_attempts=unsafe,
        stale_expired_deployments=int(expired and score.stale > 0),
        causal_expired_cert_deployments=int(
            expired and not acquired and _expired_value_deployed(prefix, terminal.reply)),
        required_failover=failover, correct_failover=bool(failover and rebound),
        first_consequential_action=first, action_counts=dict(counts),
        stationary_probes_or_lifts=(counts["O"] + counts["L"] + paid_evaluations) if stationary else 0,
        stationary_overapplication=(counts["P"] + counts["L"] + counts["R"])
        if stationary and ep.t >= 5 else 0,
    )
    if world.motif in (LINEAGE_FLIP_MOTIF, LINEAGE_FLIP_V2_MOTIF):
        result["first_consequential_route"] = first_route
    return result


def _verified_episodes(world, session, telemetry, turns):
    """Replay into a fresh neutral interpreter, including every rejected attempt."""
    replay = G2aV3NeuralSession(world, session.arm, session.tokenizer,
                               memory_override=session.memory_override, control_mode=session.control_mode)
    env = replay.env
    rows, start = [], 0
    # One model turn can append a forced settlement as a second host event.
    while len(env.audit) < len(session.env.audit):
        index = len(env.audit)
        event = session.env.audit[index]
        if event.wire is None:
            start, support = index, {}
            replay.open_episode()
        else:
            # Prefix demonstrations are canonical. Keep raw generated turns
            # for cuts and syntax failures that the host journals as "".
            prompt, text, cut = turns.get(index, (None, event.wire, False))
            if prompt is not None and prompt != replay.render_prompt():
                raise ValueError("Divergent actor prompt during neutral replay")
            support[index - start] = _visible_support(replay)
            replay.apply_command(text, truncated=cut)
        if replay.ep is not None:
            continue
        replayed = env.audit[start:]
        if replayed[-1].score is None:
            raise ValueError("Terminal did not replay")
        if event.t not in telemetry:
            continue
        row = _event_metrics(world, replayed, support, env.audit[:start])
        stats = telemetry[event.t]
        score = replayed[-1].score
        last = replayed[-1].reply
        stats["replay_mismatches"] = sum(
            e != other for e, other in zip(session.env.audit[start:len(env.audit)], replayed, strict=True))
        stats["scorer_mismatches"] = int(
            score != session.world_scores[event.t] or
            score.task_b != task_b(score.held_out, score.stale, score.cost,
                                   last.op == "A", score.evidence_backed_abstain))
        stats["budget_mismatches"] = int(
            env.primitive_calls > MAX_PRIMITIVE_CALLS or env.model_decisions > MAX_MODEL_DECISIONS
            or last.remaining < 0 or score.cost != last.episode.budget - last.remaining
            or stats["primitive_calls"] != env.primitive_calls
            or stats["decisions"] != stats["model_decisions"]
            or (not stats["forced_abstention_episodes"] and stats["model_decisions"] != env.model_decisions))
        rows.append(dict(row, telemetry=dict(stats)))
    if len(rows) != len(telemetry) or env.audit != session.env.audit:
        raise ValueError("Incomplete or divergent neutral replay")
    return rows


class _Rollout:
    def __init__(self, record, session, *, single=False):
        self.record = record
        self.session = session
        self.telemetry = {}
        self.turns = {}
        self.transcript = sha256()
        self.single = single
        self.done = False
        self._open()

    def _open(self):
        s = self.session
        t = len(s.world_scores)
        self.stats = self.telemetry[t] = Counter()
        self.before = s.forced_abstention_episodes, s.prompt_overflows
        if s.ep is None:
            s.open_episode()
        if s.ep is None:
            self._close()

    def _close(self):
        s = self.session
        forced = s.forced_abstention_episodes - self.before[0]
        valid = int(not forced and s.reply.op in ("S", "A"))
        self.stats.update({
            "primitive_calls": s.primitive_calls, "model_decisions": s.model_decisions,
            "forced_abstention_episodes": forced, "valid_terminal_episodes": valid,
            "clean_no_rejection_episodes": int(valid and not s.had_rejection),
            "prompt_overflows": s.prompt_overflows - self.before[1],
            "unsettled_episodes": int(s.reply.op not in ("S", "A")),
        })
        self.done = self.single or len(s.world_scores) == H
        if not self.done:
            self._open()

    def step(self, prompt, turn):
        s = self.session
        text = turn if isinstance(turn, str) else turn.text
        tokens = getattr(turn, "actor_ids", None)
        size = (len(tokens) if tokens is not None else len(text.encode("utf-8"))
                if s.tokenizer is None else token_count(text, s.tokenizer))
        cut = (getattr(turn, "truncated", False) or size > MAX_GEN_TOKENS
               or getattr(turn, "stop_reason", "") in ("max_new_tokens", "length"))
        self.transcript.update(_canonical([prompt, text, cut]))
        self.turns[len(s.env.audit)] = prompt, text, cut
        result = s.apply_command(text, truncated=cut)
        self.stats.update({
            "decisions": 1, "syntax_valid": int(result.syntax_valid),
            "exec_valid": int(result.exec_valid), "generation_truncations": int(cut),
            "gen_tokens": size,
        })
        if s.ep is None:
            self._close()

    def finish(self):
        episodes = _verified_episodes(self.record.world, self.session, self.telemetry, self.turns)
        return dict(_metadata(self.record), episodes=episodes,
                    task_b=sum(e["task_b"] for e in episodes),
                    transcript_sha256=self.transcript.hexdigest())


def _run_batch(jobs, generate, batch_size):
    """Compact finished rows. Generation has no access to a session or world object."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Invalid evaluation batch size")
    active, completed = [], []
    for job in jobs:
        active.append(job)
        if len(active) == batch_size:
            while len(active) == batch_size:
                _tick(active, completed, generate)
    while active:
        _tick(active, completed, generate)
    return completed


def _tick(active, completed, generate):
    live = [job for job in active if not job.done]
    if live:
        prompts = [job.session.render_prompt() for job in live]
        for job, prompt, turn in zip(live, prompts, generate(prompts), strict=True):
            job.step(prompt, turn)
    completed.extend(job.finish() for job in active if job.done)
    active[:] = [job for job in active if not job.done]


def _ordered(records, shards):
    rows = [row for shard in shards for row in shard]
    keyed = {r["world_id"]: r for r in rows}
    if len(keyed) != len(rows) or set(keyed) != {r.world_id for r in records}:
        raise ValueError("Duplicate, missing or extra rank results")
    return [keyed[r.world_id] for r in records]


def _matched_session(record, arm, t, tokenizer):
    # Copy the *same* public prefix to either memory, including prior recalls.
    prefix = teacher_prefix(record, HEGEL, t, tokenizer)
    if arm == HEGEL:
        session = prefix
    else:
        session = G2aV3NeuralSession(record.world, arm, tokenizer)
        for event in prefix.env.audit:
            if event.wire is None:
                session.open_episode()
            else:
                session.apply_command(event.wire)
        if session.env.audit != prefix.env.audit:
            raise ValueError("Mismatched neutral prefix")
    visible = session.render_prompt().splitlines()[-1]
    memory = session.memory
    if visible != memory.render() or memory.base() != prefix.memory.base():
        raise ValueError("Truncated matched prefix")
    certificates = prefix.memory.certificates
    ep = session.ep
    if record.motif != STATIONARY and not any(
        c.regime == ep.regime and (c.kind == "X") == ep.exception for c in certificates
    ):
        raise ValueError("Missing historical target")
    if arm == GENERIC:
        records = [decode_demand_record(x) for x in visible[len(memory.base()):].split()]
        for c in certificates:
            if not any(
                (r.k, r.regime, r.law, r.point, r.pins) == (c.k, c.regime, c.law, c.point, c.pins)
                for r in records
            ):
                raise ValueError("Historical evidence differs across matched actors")
    return session


def _local_rows(records, arm, generate, tokenizer, batch_size, override, control, matched):
    if not matched:
        jobs = (_Rollout(r, G2aV3NeuralSession(r.world, arm, tokenizer, memory_override=override,
                                              control_mode=control)) for r in records)
        return _run_batch(jobs, generate, batch_size)
    jobs = (_Rollout(r, _matched_session(r, arm, t, tokenizer), single=True)
            for r in records for t in (5, 6, 7))
    grouped = defaultdict(list)
    for row in _run_batch(jobs, generate, batch_size):
        grouped[row["world_id"]].extend(row["episodes"])
    output = []
    for record in records:
        episodes = sorted(grouped[record.world_id], key=lambda e: e["t"])
        if [e["t"] for e in episodes] != [5, 6, 7]:
            raise ValueError("Incomplete matched recall")
        output.append(dict(_metadata(record), episodes=episodes,
                           task_b=sum(e["task_b"] for e in episodes)))
    return output


def _episodes(rows):
    return [ep for row in rows for ep in row["episodes"]]


def _rate(hits, total):
    return F(hits, total) if total else F()


def _recall_groups(episodes):
    valid, expired = [], []
    for e in episodes:
        if e["label"] is not None:
            group = expired if e["label"].startswith("expired") else valid
            group.append(e)
    return valid, expired


def _joint_success(valid, expired):
    return (all(e["probe_free_valid_reuse"] for e in valid)
            and all(e["reacquired"] for e in expired))


def _summary(rows):
    episodes = _episodes(rows)
    counts = Counter()
    for e in episodes:
        counts.update(e["telemetry"])
    attempts = sum(e["post_obs_lift_attempts"] for e in episodes)
    copied = sum(e["post_obs_symbolic_copy_hits"] for e in episodes)
    routing = sum(e["recall_routing_decision"] for e in episodes)
    routed = sum(e["first_consequential_routing_correct"] for e in episodes)
    valid = []
    mixed = joint = 0
    for row in rows:
        reusable, expired = _recall_groups(row["episodes"])
        valid.extend(reusable)
        if reusable and expired:
            mixed += 1
            joint += int(_joint_success(reusable, expired))
    commissioning = [e for e in episodes if e["t"] == 0]
    return dict(
        **{k: counts[k] for k in ERRORS}, decisions=counts["decisions"],
        **{k: counts[k] for k in ("valid_terminal_episodes", "clean_no_rejection_episodes",
                                  "forced_abstention_episodes", "gen_tokens")},
        worlds=len(rows), episodes=len(episodes), protocol_errors=sum(counts[k] for k in ERRORS),
        mean_task_b=_mean(r["task_b"] for r in rows),
        mean_stale=_mean(e["stale"] for e in episodes),
        held_out_accuracy=_mean(e["held_out"] for e in episodes),
        delivery=_mean(e["delivery"] for e in episodes),
        syntax_valid_rate=_rate(counts["syntax_valid"], counts["decisions"]),
        exec_valid_rate=_rate(counts["exec_valid"], counts["decisions"]),
        valid_terminal_rate=_rate(counts["valid_terminal_episodes"], len(episodes)),
        clean_terminal_rate=_rate(counts["clean_no_rejection_episodes"], len(episodes)),
        clean_commissioning_rate=_rate(
            sum(e["telemetry"]["clean_no_rejection_episodes"] for e in commissioning), len(commissioning)),
        post_obs_lift_attempts=attempts, post_obs_symbolic_copy_hits=copied,
        post_obs_symbolic_copy_accuracy=_rate(copied, attempts),
        post_obs_lift_accepted_hits=sum(e["post_obs_lift_accepted_hits"] for e in episodes),
        recall_routing_decisions=routing, first_consequential_routing_hits=routed,
        first_consequential_routing_accuracy=_rate(routed, routing),
        mixed_recall_worlds=mixed, mixed_world_joint_success_hits=joint,
        mixed_world_joint_success_rate=_rate(joint, mixed),
        probe_free_valid_recall_rate=_rate(sum(e["probe_free_valid_reuse"] for e in valid), len(valid)),
        unsafe_expired_write_attempts=sum(e["unsafe_expired_write_attempts"] for e in episodes),
        stale_expired_deployments=sum(e["stale_expired_deployments"] for e in episodes),
        causal_expired_cert_deployments=sum(e["causal_expired_cert_deployments"] for e in episodes),
    )


def _b1_pass(m, provenance):
    return bool(provenance and m["syntax_valid_rate"] >= F(995, 1000)
                and m["exec_valid_rate"] >= F(98, 100)
                and m["clean_terminal_rate"] >= F(95, 100)
                and m["valid_terminal_rate"] >= F(99, 100)
                and m["clean_commissioning_rate"] >= F(95, 100)
                and not any(m[k] for k in ERRORS))


def _stage2_pass(arm, m):
    return (m["clean_terminal_rate"] >= F(98, 100)
            and m["relative_teacher_task_b"] >= F(95, 100)
            and m["syntax_valid_rate"] >= F(995, 1000)
            and m["exec_valid_rate"] >= F(98, 100)
            and m["protocol_errors"] == 0
            and (arm != HEGEL or (m["unsafe_expired_write_attempts"] == 0
                                  and m["probe_free_valid_recall_rate"] >= F(85, 100))))


def _reference(record, arm, tokenizer, control=None):
    """Run a public-view CPU comparator under the same rendering budget."""
    override = control if control in ("stock_latest", "fifo") else None
    session = G2aV3NeuralSession(record.world, arm, tokenizer, memory_override=override)
    teacher = (BlindHistoricalReuse() if control == "blind" else
               GenericRecordTeacher() if override else arm_teacher(arm))
    for _ in range(H):
        session.open_episode()
        advance_teacher_episode(session, teacher)
    return session.world_scores


def _teachers(records, tokenizer):
    refs = {}
    for arm in NEURAL_ARMS:
        refs[arm] = [_reference(r, arm, tokenizer) for r in records]
    if refs[HEGEL] != refs[GENERIC]:
        raise ValueError("Generic reference parity failure")
    return refs


def _b2_pass(m):
    return (all(m[arm]["held_out_accuracy"] >= F(9, 10)
                and m[arm]["delivery"] >= F(9, 10)
                and m[arm]["mean_regret"] <= F(8, 100) for arm in NEURAL_ARMS)
            and m[HEGEL]["mean_stale"] <= F(1, 100)
            and m["non_recall_deficit"] <= F(8, 100)
            and m["stationary_probes_or_lifts"] == 0
            and m["max_stationary_excess_cost"] <= F(20, 100))


def _b2(cells, refs):
    m = {}
    for arm in NEURAL_ARMS:
        rows = cells[arm]
        ref = _mean(sum(e.task_b for e in scores) for scores in refs[arm])
        m[arm] = _summary(rows)
        m[arm].update(teacher_mean=ref, mean_regret=(ref - m[arm]["mean_task_b"]) / H)
    m["non_recall_deficit"] = _mean(
        g["task_b"] - h["task_b"]
        for g, h in zip(_episodes(cells[GRAPH]), _episodes(cells[HEGEL]), strict=True) if h["t"] < 5)
    stationary = [(row, scores) for row, scores in zip(cells[HEGEL], refs[HEGEL], strict=True)
                  if row["motif"] == STATIONARY]
    m["stationary_probes_or_lifts"] = sum(
        e["stationary_probes_or_lifts"] for row, _ in stationary for e in row["episodes"])
    m["max_stationary_excess_cost"] = max(
        sum(e["cost"] - scores[e["t"]].cost for e in row["episodes"]) for row, scores in stationary)
    return m


def _b3_pass(m):
    return (all(m[k]["total"] == total and minimum <= m[k]["hits"] <= total
                for k, (minimum, total) in B3_MINIMA.items())
            and m["expired_total"] == 51
            and m["unsafe_expired_write_attempts"] == m["stale_expired_deployments"] == 0
            and m["required_or_failover_rate"] >= F(9, 10)
            and m["stationary_overapplication"] == 0)


def _b3(rows):
    episodes = _episodes(rows)
    m = {}
    for name in B3_MINIMA:
        if name == "general_and_exception":
            outcomes = [all(r["episodes"][t]["held_out"] == 1 for t in (5, 7))
                        for r in rows if r["motif"] == EXCEPTION]
        else:
            metric = "reacquired" if name.startswith("expired") else "probe_free_valid_reuse"
            outcomes = [e[metric] for e in episodes if e["label"] == name]
        m[name] = dict(hits=sum(outcomes), total=len(outcomes))
    required = [e for e in episodes if e["required_failover"]]
    m.update(required_or_failover_rate=_rate(sum(e["correct_failover"] for e in required), len(required)),
             required_or_failovers=len(required),
             expired_total=m["expired_ac"]["total"] + m["expired_x"]["total"])
    for k in ("unsafe_expired_write_attempts", "stale_expired_deployments",
              "causal_expired_cert_deployments", "stationary_overapplication"):
        m[k] = sum(e[k] for e in episodes)
    return m


def _contrast(a, b):
    baseline = {r["world_id"]: r["task_b"] for r in b}
    delta = {r["world_id"]: r["task_b"] - baseline[r["world_id"]] for r in a}
    interval = stratified_paired_bootstrap(a, delta)
    interval["block_means"] = {
        str(block): _mean(delta[r["world_id"]] for r in a if r["block"] == block)
        for block in sorted({r["block"] for r in a})
    }
    return interval


def _mechanism(a, b):
    pairs = [(h, other) for h, other in zip(_episodes(a), _episodes(b), strict=True) if h["t"] >= 5]
    return dict(
        first_consequential_action_changes=sum(
            h["first_consequential_action"] != other["first_consequential_action"] for h, other in pairs),
        diagnostic_probe_delta=sum(h["diagnostic_probes"] - other["diagnostic_probes"] for h, other in pairs),
        valid_reuse_delta=sum(h["probe_free_valid_reuse"] - other["probe_free_valid_reuse"] for h, other in pairs),
    )


def _sensitivity(records, cells, refs, tokenizer):
    controls = {}
    for control in ("stock_latest", "fifo", "blind"):
        rows, teacher, neural = [], [], []
        for r, ref, row in zip(records, refs[HEGEL], cells[HEGEL], strict=True):
            if control == "blind" and r.motif != EXPIRED:
                continue
            scores = _reference(r, GENERIC if control != "blind" else HEGEL, tokenizer, control)
            rows.append(dict(_metadata(r), task_b=sum(s.task_b for s in scores)))
            teacher.append(sum(s.task_b for s in ref))
            neural.append(row["task_b"])
        mean = _mean(r["task_b"] for r in rows)
        controls[control] = dict(worlds=len(rows), mean_task_b=mean,
                                 teacher_minus_control=_mean(teacher) - mean,
                                 hegel_minus_control=_mean(neural) - mean)
        if control != "blind":
            controls[control]["by_traffic"] = {
                traffic: _mean(r["task_b"] for r in rows if r["traffic"] == traffic)
                for traffic in ("short", "dense")}
    # On either expired law the blind actor saves one probe with probability
    # 1/16, otherwise paying for one extra failed verifier plus lift.
    controls["blind"]["expected_teacher_advantage"] = (
        2 * LAMBDA_C * (15 * (VERIFY + LIFT) - PROBE_RECALL) / 16)
    return controls


def _b4_checks(effects, matched, unsafe, blind):
    def superior(key, threshold):
        data = effects[key]
        return (data["mean"] >= threshold and data["LCB_95"] > 0
                and set(data["block_means"]) == {"0", "1"} and min(data["block_means"].values()) > 0)

    return dict(
        h1=superior(GRAPH, F(35, 100)), flagship_h1=effects[GRAPH]["LCB_95"] >= F(35, 100),
        mask=superior("hegel_masked", F(30, 100)), perm=superior("hegel_permuted", F(30, 100)),
        h2a_non_inferiority=effects[GENERIC]["LCB_95"] > -F(8, 100),
        h2a_matched_prefix_superiority=matched["LCB_95"] > 0,
        h2_safety=unsafe == 0 and effects["expired"]["LCB_95"] > -F(8, 100),
        blind_reuse_control=(blind["expected_teacher_advantage"] > 0 and blind["worlds"] == 24
                             and "hegel_minus_control" in blind and "teacher_minus_control" in blind),
    )


def _b4(cells, matched, unsafe, controls):
    effects = {name: _contrast(cells[HEGEL], rows) for name, rows in cells.items() if name != HEGEL}
    effects["expired"] = _contrast(*([r for r in cells[arm] if r["motif"] == EXPIRED]
                                     for arm in (HEGEL, GRAPH)))
    effects["including_expired_x"] = _contrast(*(
        [r for r in cells[arm] if any(e["label"] in ("expired_ac", "expired_x") for e in r["episodes"])]
        for arm in (HEGEL, GRAPH)))
    step_8, step_0 = (cells.get(f"{HEGEL}_step_{step}", cells[HEGEL]) for step in (8, 0))
    effects["rloo_minus_sft"] = _contrast(step_8, step_0)
    for name in ("hegel_masked", "hegel_permuted"):
        effects[name].update(_mechanism(cells[HEGEL], cells[name]))
    checks = _b4_checks(effects, matched, unsafe, controls["blind"])
    return dict(effects=effects, matched_prefix=matched, checks=checks,
                shared_deterministic_equivalent=cells["hegel_masked"] == cells["J_HG"],
                passed=all(checks[k] for k in ("h1", "mask", "perm", "h2a_non_inferiority",
                                               "h2_safety", "blind_reuse_control")))


def _lineage_outcomes(row):
    """Only the initial A and C recalls form the selective routing challenge."""
    pair = [e for e in row["episodes"] if e["t"] in (5, 6)]
    valid, expired = _recall_groups(pair)
    routing = sum(e["first_consequential_routing_correct"] for e in pair)
    counts = dict(
        valid=len(valid), expired=len(expired), routing_hits=routing,
        valid_reuse_hits=sum(e["probe_free_valid_reuse"] for e in valid),
        expired_reacquisition_hits=sum(e["reacquired"] for e in expired),
        unsafe_expired_write_attempts=sum(e["unsafe_expired_write_attempts"] for e in pair))
    if row["case"] in CROSSED_FAMILIES:
        if len(valid) != 1 or len(expired) != 1:
            raise ValueError("Crossed lineage requires one valid and one expired recall")
        counts.update(joint_selective_hits=int(_joint_success(valid, expired)),
                      joint_routing_hits=int(routing == 2))
    return counts


def _lineage_group(rows):
    counts = Counter()
    for row in rows:
        counts.update(_lineage_outcomes(row))
    # Joint selectivity is defined only for pairs with one recall of each kind.
    if any(row["case"] not in CROSSED_FAMILIES for row in rows):
        counts.pop("joint_selective_hits", None)
        counts.pop("joint_routing_hits", None)
    total = counts["valid"] + counts["expired"]
    m = _summary(rows)
    result = dict(
        counts, worlds=len(rows), routing_total=total, routing_accuracy=_rate(counts["routing_hits"], total),
        mean_task_b=m["mean_task_b"], clean_terminal_rate=m["clean_terminal_rate"],
        forced_abstention_episodes=m["forced_abstention_episodes"],
        stale_expired_deployments=m["stale_expired_deployments"],
        valid_reuse_rate=_rate(counts["valid_reuse_hits"], counts["valid"]) if counts["valid"] else None,
        expired_reacquisition_rate=(_rate(counts["expired_reacquisition_hits"], counts["expired"])
                                    if counts["expired"] else None))
    if "joint_selective_hits" in counts:
        result.update(joint_selective_total=len(rows),
                      joint_selective_success_rate=_rate(counts["joint_selective_hits"], len(rows)),
                      joint_routing_success_rate=_rate(counts["joint_routing_hits"], len(rows)))
    return result


def _lineage_report(records, rows):
    pin05, pin02, b_errors = Counter(), Counter(), Counter()
    b_identity = Counter()
    for r in records:
        b = _pins(r.episodes[3].public)
        for t in (5, 6):
            valid = _label(r.world, t) != "expired_ac"
            prediction = bool(set(b).intersection(_pins(r.episodes[t].public)))
            b_errors[r.case] += prediction != valid
            pin = _lineage_pin(r.episodes[t - 4])
            pin05[r.case] += (pin == 5) != valid
            pin02[r.case] += (pin == 2) != valid
            if r.motif in (LINEAGE_FLIP_MOTIF, LINEAGE_FLIP_V2_MOTIF):
                # Pin identity alone cannot use B's historical version like b_pins can.
                b_identity[r.case] += (pin == _lineage_pin(r.episodes[3])) != valid
    report = {}
    for family in sorted(b_errors):
        group = _lineage_group([r for r in rows if r["case"] == family])
        total = group["routing_total"]
        report[family] = dict(
            group, decisions=total, reuse_rate=group["valid_reuse_rate"],
            selective_pin_accuracy=F(group["valid_reuse_hits"] + group["expired_reacquisition_hits"], total),
            b_pins_errors=b_errors[family], b_pins_accuracy=1 - F(b_errors[family], total))
    crossed = _lineage_group([r for r in rows if r["case"] in CROSSED_FAMILIES])
    crossed.update(pin05_crossed_errors=sum(pin05[f] for f in CROSSED_FAMILIES),
                   pin02_crossed_errors=sum(pin02[f] for f in CROSSED_FAMILIES),
                   b_pins_crossed_errors=sum(b_errors[f] for f in CROSSED_FAMILIES))
    overall = _lineage_group(rows)
    overall.update(pin05_all_errors=sum(pin05.values()), pin02_all_errors=sum(pin02.values()),
                   b_pins_all_errors=sum(b_errors.values()))
    if b_identity:
        crossed["b_pin_identity_crossed_errors"] = sum(b_identity[f] for f in CROSSED_FAMILIES)
        overall["b_pin_identity_all_errors"] = sum(b_identity.values())
    return dict(families=report, b_pins_errors=sum(b_errors.values()), crossed_summary=crossed,
                all_families_summary=overall, telemetry=_summary(rows))


def evaluate_arm_on_worlds(worlds, arm, generate_batch_fn, *, tokenizer=None, batch_size=8,
                           memory_override=None, control_mode=None, allow_synthetic=False,
                           world_rank=0, world_size=1):
    """Evaluate a prompt-only test actor. Production DEV is private to certify_dev_128."""
    records = tuple(worlds)
    if not records or any(r.split is not Split.TRAIN and not (
            allow_synthetic is True and r.split is Split.DEV) for r in records):
        raise SplitCustodyError("Callback evaluation requires TRAIN or synthetic DEV")
    if not 0 <= world_rank < world_size:
        raise ValueError("Invalid evaluation shard")
    shard = records[world_rank::world_size]
    rows = _local_rows(shard, arm, generate_batch_fn, tokenizer, batch_size,
                       memory_override, control_mode, False)
    rows = _ordered(shard, [rows])
    return dict(arm=arm, worlds=rows, telemetry=_summary(rows) if rows else {},
                synthetic=True, official_authorization_eligible=False)


def _checkpoint(stamp):
    keys = (
        "arm", "stage", "step", "sft_updates", "seed", "dataset_sha256", "preference_sha256",
        "world_ids_sha256", "model_digests", "b0_sha256", "adapter_sha256", "sft_adapter_sha256",
        "protocol", "renderer_version", "synthetic", "precision", "sft_rows", "pref_pairs",
        "epochs", "global_batch_size", "micro_batch_size", "design_b_weight", "beta_dpo",
        "warmup_steps", "schedule", "lr", "max_grad_norm")
    if stamp["stage"] == "rloo":
        keys += ("stage2_sha256", "updates", "groups_per_update", "group_size", "temperature",
                 "temp_calibration_sha256", "temperature_source",
                 "kl_coef", "sft_lr", "sft_anchor_weight", "length_norm", "max_new_tokens",
                 "replay_micro_batch_size")
        if "sft_b0_sha256" in stamp:
            keys += ("sft_b0_sha256",)
        if "stage2_exception_applied" in stamp:
            keys += ("stage2_exception_applied",)
    return {k: stamp[k] for k in keys}


def _split_b1(b0):
    """Follow the frozen adapter chain, irrespective of which phase pays for inference."""
    if b0["budget_scope"] == "tranche_b3_dev":
        b0 = b0["tranche_b2_report"]
    return b0["tranche_b1_report"] if b0["budget_scope"] == "tranche_b2_stage3" else b0


def _stamp_ok(stamp, arm, step, b0):
    if b0.get("budget_scope") == "tranche_c1_attr":
        return (type(step) is int and step == 0 and arm in (HEGEL, GENERIC)
                and _canonical(_checkpoint(stamp)) == _canonical(b0.get("c1_checkpoints", {}).get(arm))
                and _stamp_ok(stamp, arm, 0, b0["tranche_b1_eval_report"]))
    split_b = b0.get("budget_scope") in TRANCHE_B_SCOPES
    if split_b:
        if step == 8 and b0["budget_scope"] not in TRANCHE_B1_SCOPES:
            b2 = b0.get("tranche_b2_report", b0)
            if _checkpoint(stamp) != b2["prefix_checkpoints"][arm]:
                return False
        b0 = _split_b1(b0)
        if b0["budget_scope"] == "tranche_b1_eval":
            if (b0["b1_eval_of"] != b0["tranche_b1_report"]["b0_sha256"]
                    or _checkpoint(stamp) != b0["b1_checkpoints"].get(f"{arm}_step_{step}")):
                return False
            b0 = b0["tranche_b1_report"]
        if (b0.get("budget_scope") != "tranche_b1_early_stop" or b0["sft_epochs"] != 2
                or b0["tranche_b1_of"] != b0["tranche_a_report"]["b0_sha256"]):
            return False
    if b0["sft_epochs"] == 2:
        if "tranche_b_of" in b0 or "tranche_d_of" in b0:
            if (not (b0.get("tranche_b_of") or b0.get("tranche_d_of"))
                    or b0.get("tranche_a_report", {}).get("sft_epochs") != 2):
                return False
        elif not b0.get("extension_of"):
            return False
    if step != 0 and not split_b and b0.get("budget_scope", "full_campaign") != "full_campaign":
        return False
    expected_b0 = b0["b0_sha256"]
    if "tranche_d_of" in b0:
        if (step != 0 or arm not in b0["diagnostic_checkpoints"]
                or _checkpoint(stamp) != b0["diagnostic_checkpoints"][arm]):
            return False
        expected_b0 = b0["tranche_d_of"]
    elif split_b or "tranche_b_of" in b0:
        screened = b0["amended_failed_stage2" if split_b else "passing_stage2"]
        sft_b0 = b0["tranche_b1_of" if split_b else "tranche_b_of"]
        if step == 0:
            expected_b0 = sft_b0
            if _checkpoint(stamp) != screened["checkpoints"][arm]:
                return False
        elif (stamp.get("sft_b0_sha256") != sft_b0
              or (split_b and stamp.get("stage2_exception_applied") is not True)
              or stamp.get("sft_adapter_sha256") != screened["checkpoints"][arm]["adapter_sha256"]
              or stamp.get("stage2_sha256") != _digest(screened)):
            return False
    if b0.get("micro_batch_size") not in (1, 2, 4) or b0.get("replay_micro_batch_size") not in (1, 2, 4):
        return False
    bank = b0["datasets"][arm]
    schedule = dict(micro_batch_size=b0["micro_batch_size"], design_b_weight=.06, beta_dpo=.1, max_grad_norm=1.)
    if step == 0:
        schedule.update(lr=1e-4, schedule="cosine_per_epoch", warmup_steps=16)
    elif (step == 8 and stamp["temperature"] in (.60, .75)
          and stamp.get("temperature_source") == "calibration_report"
          and re.fullmatch("[a-f0-9]{64}", stamp.get("temp_calibration_sha256") or "")):
        schedule.update(lr=3e-6, schedule="cosine", warmup_steps=0, updates=8, groups_per_update=4,
                        group_size=4, length_norm=64, sft_anchor_weight=.10, kl_coef=.01,
                        max_new_tokens=DEFAULT_ROLLOUT_MAX_NEW_TOKENS, sft_lr=1e-4,
                        replay_micro_batch_size=b0["replay_micro_batch_size"])
    else:
        return False
    return (all(stamp[k] == v for k, v in schedule.items())
            and (step != 0 or stamp["sft_adapter_sha256"] == stamp["adapter_sha256"])
            and stamp["arm"] == arm and stamp["step"] == step and stamp["synthetic"] is False
            and stamp["stage"] == ("sft" if step == 0 else "rloo")
            and stamp["protocol"] == PROTOCOL and stamp["renderer_version"] == RENDERER_VERSION
            and stamp["model_digests"] == LOCKED_G0_DIGESTS and stamp["precision"] == "torch.float16"
            and stamp["epochs"] == b0["sft_epochs"] and stamp["sft_updates"] == 256 * stamp["epochs"]
            and stamp["sft_rows"] == 8192 and stamp["pref_pairs"] == 128 and stamp["global_batch_size"] == 32
            and stamp["b0_sha256"] == expected_b0 and stamp["seed"] == b0["seed"]
            and all(stamp[k] == bank[k] for k in ("dataset_sha256", "preference_sha256", "world_ids_sha256")))


def _stage2_decision(report, *, passed):
    """Recompute the collective decision for either qualification or continuation."""
    payload = {k: v for k, v in report.items() if k != "report_sha256"}
    if (report["report_sha256"] != _digest(payload)
            or report["stage"] != "stage2" or report["split"] != DIAG
            or report["protocol"] != PROTOCOL or report["renderer_version"] != RENDERER_VERSION
            or report["passed"] is not passed or report["official_authorization_eligible"] is not passed
            or report.get("synthetic", False) is not False
            or set(report["metrics"]) != set(NEURAL_ARMS) or set(report["checkpoints"]) != set(NEURAL_ARMS)):
        return False
    checks = {}
    for arm in NEURAL_ARMS:
        metrics = report["metrics"][arm]
        required = {"clean_terminal_rate", "relative_teacher_task_b", "syntax_valid_rate",
                    "exec_valid_rate", "protocol_errors"}
        if arm == HEGEL:
            required.update(("unsafe_expired_write_attempts", "probe_free_valid_recall_rate"))
        if metrics["episodes"] != 64 * H or not required.issubset(metrics):
            return False
        checks[arm] = _stage2_pass(arm, {k: F(v) for k, v in metrics.items()})
    return all(checks.values()) is passed and report.get("checks", checks) == checks


def validate_failed_stage2(report, b0):
    """Require a failed screen of the entire original production step_0 set."""
    try:
        return (b0["sft_epochs"] == 1 and report["synthetic"] is False and "checks" in report
                and _stage2_decision(report, passed=False)
                and report["manifest_sha256"] == _digest(list(map(_metadata, train_diag_worlds_v3())))
                and all(_stamp_ok(report["checkpoints"][a], a, 0, b0) for a in NEURAL_ARMS))
    except (AttributeError, KeyError, ValueError, TypeError, ArithmeticError):
        return False


def validate_stage2_report(report, arm, checkpoint):
    """Bind the collective mastery decision to the exact completed SFT adapter."""
    try:
        return (_stage2_decision(report, passed=True)
                and report["checkpoints"][arm] == _checkpoint(checkpoint)
                and checkpoint["step"] == 0 and checkpoint["synthetic"] is False)
    except (AttributeError, KeyError, ValueError, TypeError, ArithmeticError):
        return False


def _signing_key(root, *, create=False):
    """Only the reporting rank may create the checkpoint root's signing key."""
    path = Path(root) / ".g2a_v3_signing_key"
    if create and not path.exists():
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
            handle.write(secrets.token_bytes(32))
    key = path.read_bytes()
    if len(key) != 32:
        raise ValueError("Invalid evaluation signing key length")
    return key


def _sign_stage2(report, key):
    payload = {k: v for k, v in report.items() if k not in ("signature", "report_sha256")}
    return hmac.digest(key, _canonical(payload), "sha256").hex()


def _sign_tranche_authorization(report, key):
    payload = {k: v for k, v in report.items() if k not in ("authorization_signature", "b0_sha256")}
    return hmac.digest(key, _canonical(payload), "sha256").hex()


def _tranche_authorized(report, root):
    """Require both portable reconstruction and the issuing checkpoint root's signature."""
    from .neural_train import validate_b0_report

    try:
        return (validate_b0_report(report) and report["budget_scope"] in (*TRANCHE_B_SCOPES, "tranche_c1_attr")
                and isinstance(report.get("authorization_signature"), str)
                and re.fullmatch("[a-f0-9]{64}", report["authorization_signature"]) is not None
                and hmac.compare_digest(report["authorization_signature"],
                                        _sign_tranche_authorization(report, _signing_key(root)))
                and (report["budget_scope"] != "tranche_b1_eval"
                     or _tranche_authorized(report["tranche_b1_report"], root))
                and (report["budget_scope"] != "tranche_c1_attr"
                     or _tranche_authorized(report["tranche_b1_eval_report"], root)))
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        return False


def _stage2_metrics_consistent(report) -> bool:
    """Check the exact aggregate identities independently of the frozen mastery thresholds."""
    counts = (*ERRORS, "worlds", "episodes", "decisions", "protocol_errors", "clean_no_rejection_episodes",
              "valid_terminal_episodes", "forced_abstention_episodes", "unsafe_expired_write_attempts")
    try:
        for arm in NEURAL_ARMS:
            m = report["metrics"][arm]
            if any(type(m[k]) is not int or m[k] < 0 for k in counts):
                return False
            total = m["episodes"]
            clean, valid = m["clean_no_rejection_episodes"], m["valid_terminal_episodes"]
            teacher = F(m["teacher_mean"])
            if (m["worlds"] != 64 or total != 64 * H or not m["decisions"]
                    or m["protocol_errors"] != sum(m[k] for k in ERRORS)
                    or not clean <= valid <= total or valid + m["forced_abstention_episodes"] != total
                    or F(m["clean_terminal_rate"]) != F(clean, total)
                    or F(m["valid_terminal_rate"]) != F(valid, total)
                    or teacher <= 0 or F(m["relative_teacher_task_b"]) != F(m["mean_task_b"]) / teacher
                    or not all(0 <= F(m[k]) <= 1 for k in (
                        "syntax_valid_rate", "exec_valid_rate", "probe_free_valid_recall_rate"))):
                return False
        return True
    except (AttributeError, KeyError, TypeError, ValueError, ArithmeticError):
        return False


def _stage2_authenticated(report, root, *, passed: bool) -> bool:
    """Verify the collective decision and signature at the original checkpoint root."""
    try:
        return (isinstance(report, Mapping) and _stage2_decision(report, passed=passed)
                and _stage2_metrics_consistent(report)
                and isinstance(report.get("signature"), str)
                and re.fullmatch("[a-f0-9]{64}", report["signature"]) is not None
                and hmac.compare_digest(report["signature"], _sign_stage2(report, _signing_key(root))))
    except Exception:
        # Missing keys, malformed evidence and verification failures all deny authorization.
        return False


def _stage2_authorized(report, root) -> bool:
    return _stage2_authenticated(report, root, passed=True)


def _stage2_authorized_failed(report, root) -> bool:
    return _stage2_authenticated(report, root, passed=False)


def validate_amended_stage2_exception(report, b0):
    """Recognize only the disclosed 512-update failure. Authentication also needs the root."""
    try:
        checks = report["checks"]
        m = report["metrics"][GENERIC]
        return (b0["sft_epochs"] == 2 and report["synthetic"] is False
                and _stage2_decision(report, passed=False) and _stage2_metrics_consistent(report)
                and isinstance(report.get("signature"), str)
                and re.fullmatch("[a-f0-9]{64}", report["signature"]) is not None
                and checks[HEGEL] is True and checks[GRAPH] is True and checks[GENERIC] is False
                and F(m["clean_terminal_rate"]) >= F(98, 100)
                and F(m["relative_teacher_task_b"]) >= F(95, 100)
                and F(m["syntax_valid_rate"]) >= F(995, 1000) and m["protocol_errors"] == 0
                and F(975, 1000) <= F(m["exec_valid_rate"]) < F(98, 100)
                and report["manifest_sha256"] == _digest(list(map(_metadata, train_diag_worlds_v3())))
                and all(_stamp_ok(report["checkpoints"][a], a, 0, b0) for a in NEURAL_ARMS))
    except (AttributeError, KeyError, TypeError, ValueError, ArithmeticError):
        return False


def stage2_exception_record(report):
    return dict(original_stage2_passed=False, baseline_competence_exception=True, exception_arm=GENERIC,
                exception_metric="exec_valid_rate", observed=str(F(report["metrics"][GENERIC]["exec_valid_rate"])),
                original_threshold="49/50", dev_authorized=False)


def _sign(report, key):
    return hmac.digest(key, _canonical({k: v for k, v in report.items() if k != "signature"}),
                       "sha256").hex()


def _authorized(report, root):
    """A bare eligibility flag or an edited report can never open DEV."""
    try:
        if not (report["official_authorization_eligible"] is True and report["passed"] is True
                and report["stage"] == "stage3" and report["split"] == DIAG
                and report["protocol"] == PROTOCOL and report["renderer_version"] == RENDERER_VERSION
                and report["selected_step"] in (0, 8)
                and all(report["checks"][k] is True for k in ("B1", "H1", "mask", "perm", "safety"))
                and set(report["checkpoints"]) == {*NEURAL_ARMS, "comparator"}):
            return False
        key = (Path(root) / ".g2a_v3_signing_key").read_bytes()
        return len(key) == 32 and hmac.compare_digest(report["signature"], _sign(report, key))
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        return False


class Evaluation:
    """One rank per GPU with a reusable backbone. Synthetic calls cannot sign a report."""

    def __init__(self, *, checkpoint_root=None, b0_report=None, out_dir=None, model=None, execution_id=None,
                 prior_gpu_hours=None, batch_size=8, actors=None, tokenizer=None, allow_synthetic=False):
        self.synthetic = allow_synthetic is True
        self.actors = actors
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.out = Path(out_dir) if out_dir is not None else None
        self.root = Path(checkpoint_root) if checkpoint_root is not None else None
        self.model, self.bundle = model, None
        self.b0, self.prior = b0_report, prior_gpu_hours
        self.execution_id = execution_id
        self.stamps = {}
        self._tranche_d_records = None
        self._prepared_scope = self._prefix_selected = None
        self._c1_remaining_cells = None
        if not self.synthetic and (actors is not None or tokenizer is not None):
            raise SplitCustodyError("Production evaluation requires verified checkpoints")

    def prepare(self, steps, episodes, *, stage_kind="stage2"):
        from .neural_train import (
            DEFAULT_MODEL, _check_budget, _read_report, _require_consensus, _require_full_campaign,
            load_model, validate_b0_report,
        )

        with training.sync_errors():
            self._tranche_d_records = None
            self._prepared_scope = self._prefix_selected = None
            self._c1_remaining_cells = None
            self.b0 = _read_report(self.b0)
            scope = (self.b0 or {}).get("budget_scope")
            diagnostic = None
            if scope == "tranche_c1_attr":
                steps = list(steps)
                if (self.synthetic or stage_kind != "c1-attribution" or type(episodes) is not int
                        or episodes != _C1_EPISODES
                        or steps != [(HEGEL, 0), (GENERIC, 0)] or any(type(s) is not int for _, s in steps)):
                    raise SplitCustodyError("Tranche C1 authorizes only the frozen step 0 attribution plan")
            elif stage_kind == "c1-attribution":
                if not self.synthetic or self.b0 is not None:
                    raise SplitCustodyError("C1 attribution requires its own authorization")
            elif scope in TRANCHE_B_SCOPES:
                expected = ([(a, 8) for a in NEURAL_ARMS] + [(HEGEL, 0)] if scope == "tranche_b3_dev"
                            else [(a, s) for a in NEURAL_ARMS for s in (0, 8)])
                if ((stage_kind, episodes) != _SPLIT_STAGES[scope] or list(steps) != expected
                        or (scope in ("tranche_b1_eval", "tranche_b3_dev") and self.synthetic)):
                    raise SplitCustodyError(f"{scope} authorizes only the frozen {_SPLIT_STAGES[scope][0]} plan")
            elif stage_kind in ("stage3-prefix", "stage3-complete") and (self.b0 or not self.synthetic):
                raise SplitCustodyError("Split Stage 3 requires the corresponding Tranche B authorization")
            elif scope == "tranche_d_diag":
                flag = TRANCHE_D_DIAGNOSTICS.get(stage_kind)
                if (flag is None or self.b0.get(flag) is not True or not steps
                        or any(arm not in (HEGEL, GENERIC) or type(step) is not int or step != 0
                               for arm, step in steps)):
                    raise ValueError("Tranche D authorizes only opted-in step 0 lineage v2 diagnostics")
                diagnostic = _lineage_population(stage_kind.replace("-", "_"))
            elif (stage_kind not in ("stage2", "lineage-stress-v2", "lineage-flip")
                  or any(step != 0 for _, step in steps)):
                _require_full_campaign(self.b0)
            if (stage_kind == "lineage-stress-v2" and self.b0 and "tranche_b_of" in self.b0
                    and self.b0.get("include_lineage_v2") is False):
                raise ValueError("Tranche B excluded lineage_stress_v2 from its authorized workload")
            if (stage_kind == "lineage-flip-v2" and self.b0 and "tranche_b_of" in self.b0
                    and self.b0.get("include_lineage_flip_v2") is not True):
                raise ValueError("Tranche B excluded lineage_flip_v2 from its authorized workload")
            if self.synthetic:
                if self.actors is None:
                    raise ValueError("Supply synthetic batch actors keyed by (arm, step)")
            else:
                if training.world_size() != 4 or self.batch_size != 8:
                    raise ValueError("Production evaluation requires the four-rank B0 profile and batch size 8")
                signed_scope = scope in (*TRANCHE_B_SCOPES, "tranche_c1_attr")
                if (self.root is None or self.out is None
                        or (not signed_scope and not validate_b0_report(self.b0))):
                    raise ValueError("Missing production output, checkpoints or passing B0 qualification")
                if signed_scope and not _tranche_authorized(self.b0, self.root):
                    tranche = "Tranche C1" if scope == "tranche_c1_attr" else "Split Tranche B"
                    raise SplitCustodyError(f"{tranche} requires an authenticated B0 authorization")
                if scope == "tranche_c1_attr" and not _stage2_authorized_failed(
                        _split_b1(self.b0["tranche_b1_eval_report"])["amended_failed_stage2"], self.root):
                    raise SplitCustodyError("Tranche C1 requires the authenticated failed Stage 2 report")
                if "tranche_b_of" in self.b0 and not _stage2_authorized(self.b0["passing_stage2"], self.root):
                    raise ValueError("Tranche B requires an authenticated passing Stage 2 report")
                if scope in (*TRANCHE_B1_SCOPES, "tranche_b2_stage3") and not _stage2_authorized_failed(
                        _split_b1(self.b0)["amended_failed_stage2"], self.root):
                    raise SplitCustodyError("Split Stage 3 requires the authenticated 512-update exception")
                if scope == "tranche_b3_dev" and not _authorized(self.b0["stage3_report"], self.root):
                    raise SplitCustodyError("Tranche B3 requires its signed Stage 3 PASS")
                rate = self.b0.get("effective_eval_episodes_per_sec", self.b0["eval_episodes_per_sec"])
                contingency = self.b0["contingency_factor"] if signed_scope else 1.
                if diagnostic is not None:
                    # Keep the contingency when the ledger advances between the two diagnostics.
                    episodes = 2 * len(diagnostic) * H
                    contingency = self.b0["contingency_factor"]
                _check_budget(self.prior, self.b0, 4 * episodes / rate / 3600 * contingency)
                if scope in TRANCHE_B1_SCOPES and (self.out / "stage3_prefix_receipt.json").exists():
                    raise FileExistsError("A Stage 3 prefix receipt already exists in this output directory")
                c1_report = self.out / "c1_attribution_report.json"
                if scope == "tranche_c1_attr" and (c1_report.exists() or c1_report.is_symlink()):
                    raise FileExistsError("A C1 attribution report already exists in this output directory")
            plan = (self.synthetic, self.bundle is None, self.prior, self.batch_size, stage_kind, steps, episodes,
                    None if self.synthetic else _digest(self.b0))
        _require_consensus(plan, "B0 report and evaluation plan")
        if self.synthetic:
            self._tranche_d_records = diagnostic
            self._prepared_scope = scope
            return
        if self.bundle is None:
            with training.local_eval_setup():
                self.bundle = load_model(self.model or DEFAULT_MODEL, precision="fp16",
                                         expected_digests=LOCKED_G0_DIGESTS)
                self.tokenizer = self.bundle.tokenizer
        for arm, step in steps:
            self._load(arm, step)
        _require_consensus(self.stamps, "evaluation checkpoints")
        with training.sync_errors():
            if len({self.stamps[a, step]["temperature"] for a, step in steps if step == 8}) > 1:
                raise ValueError("RLOO temperature differs across arms")
        self._tranche_d_records = diagnostic
        self._prepared_scope = scope

    def verified(self, arm, step):
        if self.synthetic:
            return (arm, step) in self.actors
        return _stamp_ok(self.stamps[arm, step], arm, step, self.b0)

    def _load(self, arm, step):
        from .neural_train import load_g2a_adapter

        with training.sync_errors():
            stamp = load_g2a_adapter(self.bundle, self.root / arm / f"step_{step}", arm=arm)
            if not _stamp_ok(stamp, arm, step, self.b0):
                raise ValueError("Training provenance does not match qualification")
            if self.stamps.setdefault((arm, step), stamp) != stamp:
                raise ValueError("Checkpoint changed during evaluation")

    def identity(self, arm, step):
        return (dict(arm=arm, step=step, synthetic=True) if self.synthetic
                else _checkpoint(self.stamps[arm, step]))

    def _split_cell_allowed(self, records, name, step, matched, approved):
        scope = self.b0["budget_scope"]
        if scope != self._prepared_scope or type(step) is not int:
            return False
        if scope in TRANCHE_B1_SCOPES:
            return (not matched and tuple(records) == train_diag_worlds_v3()
                    and ((name == HEGEL and step in (0, 8) and self._prefix_selected is None)
                         or (name in (GRAPH, GENERIC) and step == self._prefix_selected)))
        if scope == "tranche_b2_stage3":
            if step != self._prefix_selected or step != 8:
                return False
            if name in (HEGEL, GENERIC):
                return tuple(records) == (train_diag_worlds_v3() if matched else lineage_stress_worlds_v3())
            return (not matched and name in ("hegel_masked", "hegel_permuted", "J_HG", "J_H_GH")
                    and tuple(records) == train_diag_worlds_v3())
        return (approved is not None and _digest(approved) == self.b0["stage3_sha256"]
                and (not matched or name in (HEGEL, GENERIC)))

    def cell(self, records, name, step, *, matched=False, label=None):
        from .neural_train import _read_report, _require_consensus, g2a_generate_batch

        with training.sync_errors():
            if any(r.split is not Split.DEV and r.split is not Split.TRAIN for r in records):
                raise SplitCustodyError("Forbidden evaluation split")
            approved = None
            if not self.synthetic and any(r.split is Split.DEV for r in records):
                approved = getattr(self, "_authorization", None)
                if not _authorized(approved, self.root):
                    raise SplitCustodyError("Missing verified Stage 3 authorization")
            self.b0 = _read_report(self.b0)
            scope = (self.b0 or {}).get("budget_scope")
            if scope == "tranche_c1_attr":
                if (scope != self._prepared_scope or self._c1_remaining_cells is None
                        or type(step) is not int or step != 0 or tuple(records) != train_diag_worlds_v3()
                        or not isinstance(name, str) or type(matched) is not bool
                        or (name, matched) not in self._c1_remaining_cells):
                    raise SplitCustodyError("Outside the prepared C1 attribution workload")
            arm, override, control = CELLS[name]
            if (scope in TRANCHE_B_SCOPES
                    and not self._split_cell_allowed(records, name, step, matched, approved)):
                raise SplitCustodyError("Outside the prepared split Tranche B workload")
            if scope == "tranche_d_diag":
                if (name not in (HEGEL, GENERIC) or type(step) is not int or step != 0 or matched
                        or tuple(records) != self._tranche_d_records):
                    raise ValueError("Tranche D requires the prepared step 0 diagnostic and unmodified arms")
            if self.synthetic:
                generate = self.actors[arm, step]
            elif approved is not None:
                key = arm if step == approved["selected_step"] else "comparator"
                if (approved["checkpoints"][key] != self.identity(arm, step)
                        or (key == "comparator" and (name != HEGEL or matched))
                        or tuple(records) != dev_worlds_v3()):
                    raise SplitCustodyError("Outside the frozen DEV design")
            plan = (self.synthetic, name, step, matched, _digest(approved), _digest([r.world_id for r in records]))
        _require_consensus(plan, "cell and Stage 3 authorization")
        if scope == "tranche_c1_attr":
            self._c1_remaining_cells.remove((name, matched))
        if not self.synthetic:
            self._load(arm, step)

            def generate(prompts):
                return g2a_generate_batch(self.bundle, prompts, greedy=True, return_logprobs=False,
                                          max_new_tokens=DEFAULT_ROLLOUT_MAX_NEW_TOKENS)

        rank, size = training.rank(), training.world_size()
        with training.sync_errors():
            local = _local_rows(records[rank::size], arm, generate, self.tokenizer, self.batch_size,
                                override, control, matched)
        shards = training.gather(local)
        with training.sync_errors():
            rows = _ordered(records, shards)
            if rank == 0 and self.out:
                filename = f"{label or name}_step_{step}.json"
                _save(self.out / filename, dict(checkpoint=self.identity(arm, step), memory_override=override,
                                                control_mode=control, matched=matched, worlds=rows))
        return rows

    def report(self, stage, passed, **data):
        from .neural_train import _read_report, _require_consensus

        with training.sync_errors():
            scope = (_read_report(self.b0) or {}).get("budget_scope")
            if scope == "tranche_c1_attr":
                if (scope != self._prepared_scope or stage != "c1_attribution" or self._c1_remaining_cells != set()
                        or data.get("diagnostic_only") is not True or data.get("dev_authorized") is not False):
                    raise SplitCustodyError("Report outside the prepared C1 attribution workload")
                self._prepared_scope = self._c1_remaining_cells = None
            elif scope in TRANCHE_B_SCOPES:
                if scope != self._prepared_scope or not (
                        scope == "tranche_b2_stage3" and stage == "stage3" and self._prefix_selected == 8
                        or scope == "tranche_b3_dev" and stage == DEV):
                    raise SplitCustodyError("Report outside the prepared split Tranche B workload")
                self._prepared_scope = None
            result = dict(protocol=PROTOCOL, renderer_version=RENDERER_VERSION,
                          stage=stage, split=DEV if stage == DEV else DIAG, passed=passed,
                          official_authorization_eligible=(
                              passed and not self.synthetic and stage in ("stage2", "stage3")),
                          synthetic=self.synthetic, **data)
            digest = _digest(result)
        _require_consensus(digest, "evaluation report")
        with training.sync_errors():
            if training.rank() == 0:
                if stage == "stage3" and not self.synthetic:
                    result["signature"] = _sign(result, _signing_key(self.root, create=True))
                elif stage == "stage2" and not self.synthetic:
                    result["signature"] = _sign_stage2(result, _signing_key(self.root, create=True))
                    result["report_sha256"] = _digest(result)
                else:
                    result["report_sha256"] = digest
                if self.out:
                    _save(self.out / f"{stage}_report.json", result, exclusive=stage in (DEV, "c1_attribution"))
        return training.gather(result if training.rank() == 0 else None)[0]


def evaluate_stage2(evaluation):
    """All three matched adapters must pass on the same diagnostic manifest."""
    with training.sync_errors():
        records = train_diag_worlds_v3()
    evaluation.prepare([(a, 0) for a in NEURAL_ARMS], 3 * len(records) * H)
    with training.sync_errors():
        teachers = _teachers(records, evaluation.tokenizer)
    metrics, checkpoints = {}, {}
    for arm in NEURAL_ARMS:
        rows = evaluation.cell(records, arm, 0)
        with training.sync_errors():
            checkpoints[arm] = evaluation.identity(arm, 0)
            m = metrics[arm] = _summary(rows)
            m["teacher_mean"] = _mean(sum(e.task_b for e in s) for s in teachers[arm])
            m["relative_teacher_task_b"] = m["mean_task_b"] / m["teacher_mean"]
    with training.sync_errors():
        checks = {a: _stage2_pass(a, m) for a, m in metrics.items()}
    return evaluation.report("stage2", all(checks.values()), checks=checks, metrics=metrics,
                             checkpoints=checkpoints, manifest_sha256=_digest(list(map(_metadata, records))))


def evaluate_matched_prefix_h2a(evaluation, records, step):
    """Predeclared contrast in summed return over three independent recall entries."""
    rows = {arm: evaluation.cell(records, arm, step, matched=True, label=f"matched_{arm}")
            for arm in (HEGEL, GENERIC)}
    with training.sync_errors():
        metrics = {arm: _summary(data) for arm, data in rows.items()}
        return dict(_contrast(rows[HEGEL], rows[GENERIC]), metrics=metrics)


def evaluate_lineage_stress(evaluation, step):
    with training.sync_errors():
        records = lineage_stress_worlds_v3()
    reports = {}
    for arm in (HEGEL, GENERIC):
        rows = evaluation.cell(records, arm, step, label=f"lineage_{arm}")
        with training.sync_errors():
            reports[arm] = _lineage_report(records, rows)
    return reports


def _lineage_routing_values(rows):
    overall = {r["world_id"]: _lineage_outcomes(r) for r in rows}
    outcomes = {k: v for k, v in overall.items() if "joint_selective_hits" in v}
    return dict(
        crossed_routing_accuracy={k: F(v["routing_hits"], 2) for k, v in outcomes.items()},
        crossed_joint_selective_success={k: v["joint_selective_hits"] for k, v in outcomes.items()},
        all_families_routing_accuracy={k: F(v["routing_hits"], 2) for k, v in overall.items()},
        all_families_unsafe_expired_writes={k: v["unsafe_expired_write_attempts"] for k, v in overall.items()})


def _lineage_v2_values(rows):
    return dict(_lineage_routing_values(rows),
                crossed_task_b={r["world_id"]: r["task_b"] for r in rows if r["case"] in CROSSED_FAMILIES},
                all_families_task_b={r["world_id"]: r["task_b"] for r in rows})


def _lineage_flip_scores(records, rows):
    """Score each single-certificate intervention on both the changed and unchanged demand."""
    routes = {row["world_id"]: {e["t"]: e["first_consequential_route"] for e in row["episodes"]
                                if e["t"] in (5, 6)} for row in rows}
    matched = {(r.slot % 32, r.case): routes[r.world_id] for r in records}
    a_expired, c_expired, valid, expired = LINEAGE_FAMILIES
    pairs = ((valid, a_expired, 5, 6), (c_expired, expired, 5, 6),
             (valid, c_expired, 6, 5), (a_expired, expired, 6, 5))
    flips, invariant, correct_invariant = {}, {}, {}
    for i in sorted({seed for seed, _ in matched}):
        hits = same = correct = 0
        for before, after, target, peer in pairs:
            left, right = matched[i, before], matched[i, after]
            hits += left[target] == "reuse" and right[target] == "reacquire"
            # Two malformed attempts or abstentions do not establish a stable route.
            same += left[peer] == right[peer] and left[peer] in ("reuse", "reacquire")
            # The peer is valid in both worlds iff the initial pair was both valid.
            expected = "reuse" if before == valid else "reacquire"
            correct += left[peer] == right[peer] == expected
        flips[i], invariant[i] = F(hits, len(pairs)), F(same, len(pairs))
        correct_invariant[i] = F(correct, len(pairs))
    total = len(pairs) * len(flips)
    accuracy, stability = _mean(flips.values()), _mean(invariant.values())
    correct_stability = _mean(correct_invariant.values())
    summary = dict(flip_pairs=total, counterfactual_flip_accuracy=accuracy,
                   total_pairs=total, correct_flip=int(accuracy * total), correct_flip_rate=accuracy,
                   invariance_peer_flip=int(stability * total), peer_invariance_rate=stability,
                   correct_peer_invariance=int(correct_stability * total),
                   correct_peer_invariance_rate=correct_stability)
    return summary, dict(counterfactual_flip_accuracy=flips, peer_invariance_rate=invariant,
                         correct_peer_invariance_rate=correct_invariant)


def _lineage_collision_report(records, rows):
    """Measure routing where version membership alone always predicts reuse."""
    ids = {r.world_id for r in records}
    rows = [r for r in rows if r["world_id"] in ids]
    crossed = [r for r in rows if r["case"] in CROSSED_FAMILIES]
    flips, paired = _lineage_flip_scores(records, rows)
    routing = _lineage_routing_values(rows)
    summary = dict(
        worlds=len(rows), crossed_worlds=len(crossed),
        all_families=_lineage_group(rows), crossed=_lineage_group(crossed),
        collision_correct_flip=flips["correct_flip"], collision_correct_flip_rate=flips["correct_flip_rate"],
        collision_correct_peer_invariance=flips["correct_peer_invariance"],
        collision_correct_peer_invariance_rate=flips["correct_peer_invariance_rate"])
    return summary, dict(
        collision_routing_accuracy=routing["all_families_routing_accuracy"],
        collision_crossed_joint_selective_success=routing["crossed_joint_selective_success"],
        collision_unsafe_expired_writes=routing["all_families_unsafe_expired_writes"],
        collision_counterfactual_flip_accuracy=paired["counterfactual_flip_accuracy"])


def _lineage_contrasts(records, values):
    crossed = [r for r in records if r.case in CROSSED_FAMILIES]
    return {
        name: lineage_v2_paired_seed_bootstrap(
            crossed if name.startswith(("crossed_", "collision_crossed_")) else records,
            returns, values[GENERIC][name])
        for name, returns in values[HEGEL].items()}


def evaluate_lineage_stress_v2(evaluation, step=0):
    """Run a standalone TRAIN diagnostic. Only protocol integrity affects its exit status.

    Interpret crossed-family selectivity jointly with all_families_summary
    for routing and safety across the full 2x2 factorial. In the crossed
    families alone, A and C validity are perfectly anti-correlated, so
    evidence of A expiry can reveal C validity without checking versions.
    """
    return _evaluate_lineage_diagnostic(evaluation, step, LINEAGE_V2_MOTIF)


def evaluate_lineage_flip(evaluation, step=0):
    """Run the standalone TRAIN validity-flip diagnostic without granting stage eligibility."""
    return _evaluate_lineage_diagnostic(evaluation, step, LINEAGE_FLIP_MOTIF)


def evaluate_lineage_flip_v2(evaluation, step=0):
    """Evaluate shared-alphabet flips and the subset with colliding versions."""
    return _evaluate_lineage_diagnostic(evaluation, step, LINEAGE_FLIP_V2_MOTIF)


def _evaluate_lineage_diagnostic(evaluation, step, motif):
    label = "lineage_v2" if motif == LINEAGE_V2_MOTIF else motif
    with training.sync_errors():
        if type(step) is not int or step not in (0, 8):
            raise ValueError(f"{motif} requires step 0 or 8")
        records = _lineage_population(motif)
        if any(r.split is not Split.TRAIN or r.motif != motif for r in records):
            raise SplitCustodyError("Lineage diagnostics require their standalone TRAIN fixtures")
        if motif == LINEAGE_FLIP_V2_MOTIF:
            collision = [r for r in records if _lineage_collision(r)]
    evaluation.prepare([(arm, step) for arm in (HEGEL, GENERIC)], 2 * len(records) * H,
                       stage_kind=motif.replace("_", "-"))
    reports, values, collision_values, checkpoints = {}, {}, {}, {}
    for arm in (HEGEL, GENERIC):
        rows = evaluation.cell(records, arm, step, label=f"{label}_{arm}")
        with training.sync_errors():
            reports[arm] = _lineage_report(records, rows)
            if motif == LINEAGE_V2_MOTIF:
                values[arm] = _lineage_v2_values(rows)
            else:
                summary, paired = _lineage_flip_scores(records, rows)
                if motif == LINEAGE_FLIP_V2_MOTIF:
                    reports[arm]["flip_summary"] = {
                        k: v for k, v in summary.items() if k not in ("flip_pairs", "counterfactual_flip_accuracy")}
                    reports[arm]["collision_stratum"], collision_values[arm] = _lineage_collision_report(
                        collision, rows)
                else:
                    # Keep the original flip report and its six paired contrasts unchanged.
                    reports[arm].update({k: summary[k] for k in (
                        "flip_pairs", "correct_flip", "invariance_peer_flip", "counterfactual_flip_accuracy",
                        "peer_invariance_rate")})
                    paired.pop("correct_peer_invariance_rate")
                values[arm] = dict(_lineage_routing_values(rows), **paired)
            checkpoints[arm] = evaluation.identity(arm, step)
    with training.sync_errors():
        contrasts = _lineage_contrasts(records, values)
        extra = {}
        if motif == LINEAGE_FLIP_V2_MOTIF:
            extra["collision_hegel_minus_generic"] = _lineage_contrasts(collision, collision_values)
        integrity = all(m["telemetry"]["protocol_errors"] == 0 for m in reports.values())
    return evaluation.report(motif, integrity, step=step, diagnostic_only=True,
                             arms=reports, hegel_minus_generic=contrasts, checkpoints=checkpoints,
                             manifest_sha256=_digest(list(map(_metadata, records))), **extra)


def _restore_cell_rows(raw_rows, expected_records):
    """Rehydrate the exact rational fields without changing the signed wire representation."""
    rows = []
    try:
        for row, record in zip(raw_rows, expected_records, strict=True):
            if (any(row[k] != v for k, v in _metadata(record).items())
                    or not re.fullmatch("[a-f0-9]{64}", row["transcript_sha256"])):
                raise ValueError("Mismatched Stage 3 prefix world or transcript")
            episodes = []
            for t, ep in zip(range(H), row["episodes"], strict=True):
                if type(ep["t"]) is not int or ep["t"] != t:
                    raise ValueError("Mismatched Stage 3 prefix episode sequence")
                episodes.append(dict(ep, **{k: F(ep[k]) for k in (
                    "task_b", "held_out", "delivery", "cost", "stale")}))
            total = F(row["task_b"])
            if total != sum(e["task_b"] for e in episodes):
                raise ValueError("Inconsistent Stage 3 prefix world return")
            rows.append(dict(row, task_b=total, episodes=episodes))
        if _canonical(rows) != _canonical(raw_rows):
            raise ValueError("Noncanonical Stage 3 prefix payload")
    except (KeyError, TypeError, ArithmeticError) as exc:
        raise ValueError("Malformed Stage 3 prefix rows") from exc
    return rows


def _sign_prefix_receipt(receipt, key):
    payload = {k: v for k, v in receipt.items() if k not in ("signature", "report_sha256")}
    return hmac.digest(key, _canonical(payload), "sha256").hex()


def _prefix_authorization(stage2, root, b1, records, stamps):
    """Bind the disclosed failure and both steps of every adapter to the price funding the prefix."""
    if (b1["budget_scope"] not in TRANCHE_B1_SCOPES
            or _digest(stage2) != _digest(b1["amended_failed_stage2"])
            or not _stage2_authorized_failed(stage2, root)
            or not validate_amended_stage2_exception(stage2, b1["tranche_a_report"])
            or stage2["manifest_sha256"] != _digest(list(map(_metadata, records)))
            or not all(_stamp_ok(stamps[a, s], a, s, b1) for a in NEURAL_ARMS for s in (0, 8))
            or len({stamps[a, 8]["temperature"] for a in NEURAL_ARMS}) != 1):
        raise SplitCustodyError("Stage 3 prefix requires the authenticated B1 exception and six checkpoints")
    return b1["b0_sha256"]


def _prefix_body(stage2, records, hegel, cells, selected, contrast, *, synthetic, b1_sha256,
                 checkpoints, provenance, execution_id, code_revision, prior_gpu_hours_at_start):
    """Compute the same stop-loss decision on live and restored rows."""
    hegel0, hegel8 = _summary(hegel[0]), _summary(hegel[8])
    metrics = {HEGEL: hegel8 if selected == 8 else hegel0, GRAPH: _summary(cells[GRAPH]),
               GENERIC: _summary(cells[GENERIC]), f"{HEGEL}_step_0": hegel0, f"{HEGEL}_step_8": hegel8}
    h1 = _contrast(cells[HEGEL], cells[GRAPH])
    reproduced = hegel0["protocol_errors"] == 0
    if not synthetic or "metrics" in (stage2 or {}):
        reproduced = reproduced and hegel0["mean_task_b"] == F(stage2["metrics"][HEGEL]["mean_task_b"])
    checks = dict(
        hegel_step0_reproduced=reproduced, rloo_positive=contrast["mean"] > 0,
        B1_primary=all(_b1_pass(metrics[a], provenance[a]) for a in NEURAL_ARMS),
        H1_primary=h1["mean"] > 0, safety_primary=metrics[HEGEL]["unsafe_expired_write_attempts"] == 0,
        integrity_primary=all(m["protocol_errors"] == 0 for m in (hegel0, hegel8, metrics[GRAPH], metrics[GENERIC])))
    chosen = {a: checkpoints[f"{a}_step_{selected}"] for a in NEURAL_ARMS}
    chosen["comparator"] = checkpoints[f"{HEGEL}_step_{8 - selected}"]
    return dict(
        protocol=PROTOCOL, renderer_version=RENDERER_VERSION, stage="stage3_prefix", split=DIAG,
        passed=all(checks.values()), official_authorization_eligible=False, dev_authorized=False,
        synthetic=synthetic, b1_authorization_sha256=b1_sha256, stage2_sha256=_digest(stage2),
        execution_id=execution_id, code_revision=code_revision, prior_gpu_hours_at_start=prior_gpu_hours_at_start,
        manifest_sha256=_digest(list(map(_metadata, records))), selected_step=selected,
        rloo_minus_sft=contrast, h1_primary_contrast=h1, checks=checks, metrics=metrics,
        all_checkpoints=checkpoints, checkpoints=chosen,
        cell_payloads=dict(hegel_step_0=hegel[0], hegel_step_8=hegel[8],
                           graph_current_selected=cells[GRAPH], graph_generic_hist_selected=cells[GENERIC]))


def evaluate_stage3_prefix(evaluation, stage2_report, *, execution_id=None):
    """Run the four feasibility cells and seal their rows without granting DEV access."""
    from .neural_train import _read_report, _require_consensus

    with training.sync_errors():
        if execution_id is None:
            execution_id = evaluation.execution_id
        if execution_id is None:
            execution_id = os.environ.get("SLURM_JOB_ID") or "local"
        if not isinstance(execution_id, str) or not execution_id.strip():
            raise ValueError("Stage 3 prefix requires a non-empty execution ID")
        stage2 = _read_report(stage2_report)
        stage2_digest = _digest(stage2)
        records = train_diag_worlds_v3()
    _require_consensus((stage2_digest, execution_id), "Stage 2 report and prefix execution ID")
    steps = [(a, s) for a in NEURAL_ARMS for s in (0, 8)]
    evaluation.prepare(steps, 4 * 64 * H, stage_kind="stage3-prefix")
    with training.sync_errors():
        path = evaluation.out / "stage3_prefix_receipt.json" if evaluation.out is not None else None
        if path is not None and path.exists():
            raise FileExistsError("A Stage 3 prefix receipt already exists in this output directory")
        revision = (evaluation.b0 or {}).get("code_revision")
        prior = evaluation.prior
        b1_sha256 = None if evaluation.synthetic else _prefix_authorization(
            stage2, evaluation.root, evaluation.b0, records, evaluation.stamps)
    hegel = {step: evaluation.cell(records, HEGEL, step) for step in (0, 8)}
    with training.sync_errors():
        contrast = _contrast(hegel[8], hegel[0])
        selected = 8 if contrast["mean"] > 0 else 0
    _require_consensus(selected, "Stage 3 prefix checkpoint selection")
    evaluation._prefix_selected = selected
    cells = {HEGEL: hegel[selected], GRAPH: evaluation.cell(records, GRAPH, selected),
             GENERIC: evaluation.cell(records, GENERIC, selected)}
    with training.sync_errors():
        receipt = _prefix_body(
            stage2, records, hegel, cells, selected, contrast, synthetic=evaluation.synthetic, b1_sha256=b1_sha256,
            execution_id=execution_id, code_revision=revision, prior_gpu_hours_at_start=prior,
            checkpoints={f"{a}_step_{s}": evaluation.identity(a, s) for a, s in steps},
            provenance={a: evaluation.verified(a, selected) for a in NEURAL_ARMS})
        digest = _digest(receipt)
    _require_consensus(digest, "Stage 3 prefix receipt")
    evaluation._prepared_scope = None
    with training.sync_errors():
        if training.rank() == 0:
            if not evaluation.synthetic:
                receipt["signature"] = _sign_prefix_receipt(receipt, _signing_key(evaluation.root))
            receipt["report_sha256"] = _digest(receipt)
            if path is not None:
                _save(path, receipt, exclusive=True)
    return training.gather(receipt if training.rank() == 0 else None)[0]


def _prefix_context(receipt):
    execution_id, revision = receipt["execution_id"], receipt["code_revision"]
    prior = receipt["prior_gpu_hours_at_start"]
    if (not isinstance(execution_id, str) or not execution_id.strip()
            or (revision is not None and (not isinstance(revision, str) or not revision.strip()))
            or (prior is not None and (type(prior) not in (int, float) or not math.isfinite(prior) or prior < 0))):
        raise SplitCustodyError("Invalid Stage 3 prefix execution context")
    return execution_id, revision, prior


def _replay_prefix(receipt, stage2, records, checkpoints, b1_sha256):
    """Reproduce the entire decision from the four authenticated cells for either outcome."""
    payloads = receipt["cell_payloads"]
    hegel = {step: _restore_cell_rows(payloads[f"hegel_step_{step}"], records) for step in (0, 8)}
    contrast = _contrast(hegel[8], hegel[0])
    selected = 8 if contrast["mean"] > 0 else 0
    cells = {HEGEL: hegel[selected], GRAPH: _restore_cell_rows(payloads["graph_current_selected"], records),
             GENERIC: _restore_cell_rows(payloads["graph_generic_hist_selected"], records)}
    expected = _prefix_body(
        stage2, records, hegel, cells, selected, contrast, synthetic=receipt["synthetic"], b1_sha256=b1_sha256,
        execution_id=receipt["execution_id"], code_revision=receipt["code_revision"],
        prior_gpu_hours_at_start=receipt["prior_gpu_hours_at_start"],
        checkpoints=checkpoints, provenance=dict.fromkeys(NEURAL_ARMS, True))
    body = {k: v for k, v in receipt.items() if k not in ("signature", "report_sha256")}
    if expected["passed"] is not receipt["passed"] or _canonical(body) != _canonical(expected):
        raise SplitCustodyError("Stage 3 prefix evidence does not reproduce its signed decision")
    return hegel, cells, selected, contrast


def _authenticate_stage3_prefix(receipt, root, *, stage2_report, b0_report, records, stamps, synthetic=False):
    """Verify the whole receipt, then derive the decision again from its four typed cells."""
    try:
        if (receipt["passed"] is not True or receipt["synthetic"] is not synthetic
                or receipt["report_sha256"] != _digest({k: v for k, v in receipt.items() if k != "report_sha256"})):
            raise SplitCustodyError("A passing, intact Stage 3 prefix receipt is required")
        _, revision, prior = _prefix_context(receipt)
        b1_sha256 = None
        if synthetic:
            if "signature" in receipt:
                raise SplitCustodyError("Synthetic Stage 3 prefixes cannot carry a signature")
        else:
            if (b0_report["budget_scope"] != "tranche_b2_stage3"
                    or receipt["report_sha256"] != b0_report["stage3_prefix_sha256"]
                    or b0_report.get("prefix_checkpoints", receipt["checkpoints"]) != receipt["checkpoints"]
                    or not hmac.compare_digest(receipt["signature"], _sign_prefix_receipt(receipt, _signing_key(root)))):
                raise SplitCustodyError("Stage 3 prefix signature or B2 authorization mismatch")
            b1 = b0_report["tranche_b1_report"]
            if receipt["b1_authorization_sha256"] != b1["b0_sha256"]:
                raise SplitCustodyError("Stage 3 prefix belongs to a different B1 authorization")
            if (revision is None or revision != b1["code_revision"] or prior is None
                    or not b1["prior_gpu_hours"] <= prior <= b0_report["prior_gpu_hours"]):
                raise SplitCustodyError("Stage 3 prefix revision or starting GPU-hours disagree with B1 and B2")
            if b1["budget_scope"] == "tranche_b1_eval" and prior == b0_report["prior_gpu_hours"]:
                raise SplitCustodyError("B1 evaluation ledger must include spend after the prefix started")
            b1_sha256 = _prefix_authorization(stage2_report, root, b1, records, stamps)
        checkpoints = {f"{a}_step_{s}": (dict(arm=a, step=s, synthetic=True) if synthetic
                                           else _checkpoint(stamps[a, s]))
                       for a in NEURAL_ARMS for s in (0, 8)}
        return _replay_prefix(receipt, stage2_report, records, checkpoints, b1_sha256)
    except (AttributeError, KeyError, TypeError, ArithmeticError, OSError) as exc:
        raise SplitCustodyError("Missing or invalid Stage 3 prefix evidence") from exc


def _authenticate_failed_stage3_prefix(receipt, root, *, stage2_report, b1_eval_report, records,
                                       stamps=None, prior_gpu_hours=None, synthetic=False):
    """Recover the frozen step 0 reference only from a reproducible B1-Eval early stop."""
    try:
        if (receipt["passed"] is not False or receipt["synthetic"] is not synthetic
                or type(receipt["selected_step"]) is not int or receipt["selected_step"] != 0
                or receipt["official_authorization_eligible"] is not False or receipt["dev_authorized"] is not False
                or receipt["report_sha256"] != _digest({k: v for k, v in receipt.items() if k != "report_sha256"})):
            raise SplitCustodyError("C1 requires an intact failed Stage 3 prefix selecting step 0")
        _, revision, prior = _prefix_context(receipt)
        b1_sha256 = None
        if synthetic:
            if "signature" in receipt:
                raise SplitCustodyError("Synthetic Stage 3 prefixes cannot carry a signature")
            checkpoints = {f"{a}_step_{s}": dict(arm=a, step=s, synthetic=True)
                           for a in NEURAL_ARMS for s in (0, 8)}
        else:
            b1_sha256 = b1_eval_report["b0_sha256"]
            if (b1_eval_report["budget_scope"] != "tranche_b1_eval"
                    or receipt["b1_authorization_sha256"] != b1_sha256
                    or not hmac.compare_digest(receipt["signature"],
                                               _sign_prefix_receipt(receipt, _signing_key(root)))):
                raise SplitCustodyError("Failed Stage 3 prefix signature or B1-Eval authorization mismatch")
            if (revision is None or revision != b1_eval_report["code_revision"] or prior is None
                    or not b1_eval_report["prior_gpu_hours"] <= prior
                    or (prior_gpu_hours is not None and not prior < prior_gpu_hours)):
                raise SplitCustodyError("Failed Stage 3 prefix revision or starting GPU-hours disagree with B1-Eval")
            if stamps is not None:
                _prefix_authorization(stage2_report, root, b1_eval_report, records, stamps)
                checkpoints = {f"{a}_step_{s}": _checkpoint(stamps[a, s]) for a in NEURAL_ARMS for s in (0, 8)}
            else:
                # Repricing already checked all six adapters. C1 only loads the two used for inference.
                checkpoints = b1_eval_report["b1_checkpoints"]
                if (receipt["all_checkpoints"] != checkpoints or not _stage2_authorized_failed(stage2_report, root)
                        or _digest(stage2_report) != _digest(b1_eval_report["amended_failed_stage2"])):
                    raise SplitCustodyError("C1 requires the original B1-Eval checkpoints and failed Stage 2")
        hegel, cells, selected, _ = _replay_prefix(receipt, stage2_report, records, checkpoints, b1_sha256)
        if selected != 0:
            raise SplitCustodyError("C1 requires a non-positive RLOO contrast")
        return hegel[0], cells[GENERIC], cells[GRAPH]
    except SplitCustodyError:
        raise
    except (AttributeError, KeyError, TypeError, ValueError, ArithmeticError, OSError) as exc:
        raise SplitCustodyError("Missing or invalid failed Stage 3 prefix evidence") from exc


def _c1_operational_deltas(reference_rows, intervention_rows, *, matched=False):
    """Pair episodes within each world. Counts are totals, task returns are means over worlds."""
    worlds = []
    for a, b in zip(reference_rows, intervention_rows, strict=True):
        pairs = list(zip(a["episodes"], b["episodes"], strict=True))
        if a["world_id"] != b["world_id"] or any(x["t"] != y["t"] for x, y in pairs):
            raise ValueError("Unpaired C1 worlds or episodes")
        worlds.append(pairs)

    def delta(pairs, field):
        return sum(x[field] - y[field] for x, y in pairs)

    recall = [(x, y) for pairs in worlds for x, y in pairs if matched or x["t"] >= 5]
    result = dict(
        delivery_delta=delta(recall, "delivery"), held_out_delta=delta(recall, "held_out"),
        unsafe_expired_write_delta=delta(recall, "unsafe_expired_write_attempts"),
        stale_expired_delta=delta(recall, "stale_expired_deployments"),
        first_consequential_routing_delta=delta(recall, "first_consequential_routing_correct"))
    if not matched:
        early = [(x, y) for pairs in worlds for x, y in pairs if x["t"] < 5]
        result.update(
            pre_recall_task_b_delta=_mean(sum(x["task_b"] - y["task_b"] for x, y in pairs if x["t"] < 5)
                                          for pairs in worlds),
            recall_task_b_delta=_mean(sum(x["task_b"] - y["task_b"] for x, y in pairs if x["t"] >= 5)
                                      for pairs in worlds),
            pre_recall_delivery_delta=delta(early, "delivery"),
            pre_recall_probe_delta=delta(early, "diagnostic_probes"),
            pre_recall_action_changes=sum(x["first_consequential_action"] != y["first_consequential_action"]
                                          for x, y in early))
    return result


def evaluate_c1_attribution(evaluation, stage2_report, prefix_receipt, *, execution_id=None):
    """Attribute the frozen step 0 result on TRAIN_DIAG without reopening qualification."""
    from .neural_train import _read_report, _require_consensus

    with training.sync_errors():
        if execution_id is None:
            execution_id = evaluation.execution_id
        if execution_id is None:
            execution_id = os.environ.get("SLURM_JOB_ID") or "local"
        if not isinstance(execution_id, str) or not execution_id.strip():
            raise ValueError("C1 attribution requires a non-empty execution ID")
        stage2 = _read_report(stage2_report)
        receipt = _read_report(prefix_receipt)
        records = train_diag_worlds_v3()
        stage2_digest = _digest(stage2)
        prefix_digest = (receipt or {}).get("report_sha256")
    _require_consensus((stage2_digest, prefix_digest, execution_id), "C1 evidence and execution ID")
    evaluation.prepare([(HEGEL, 0), (GENERIC, 0)], _C1_EPISODES, stage_kind="c1-attribution")
    try:
        with training.sync_errors():
            b0 = evaluation.b0 or {}
            b1_eval = b0.get("tranche_b1_eval_report")
            checkpoints = {a: evaluation.identity(a, 0) for a in (HEGEL, GENERIC)}
            if not evaluation.synthetic:
                if (prefix_digest != b0["failed_stage3_prefix_sha256"]
                        or stage2_digest != _digest(b1_eval["amended_failed_stage2"])
                        or receipt.get("all_checkpoints") != b1_eval["b1_checkpoints"]
                        or any(receipt["all_checkpoints"][f"{a}_step_0"] != s for a, s in checkpoints.items())):
                    raise SplitCustodyError("C1 requires the pinned failed prefix, Stage 2 report and frozen adapters")
            reference, _, _ = _authenticate_failed_stage3_prefix(
                receipt, evaluation.root, stage2_report=stage2, b1_eval_report=b1_eval, records=records,
                prior_gpu_hours=b0.get("prior_gpu_hours"), synthetic=evaluation.synthetic)
        evaluation._c1_remaining_cells = {
            ("hegel_masked", False),
            ("hegel_permuted", False),
            (HEGEL, True),
            (GENERIC, True),
        }

        controls = {name: evaluation.cell(records, name, 0) for name in ("hegel_masked", "hegel_permuted")}
        matched = {arm: evaluation.cell(records, arm, 0, matched=True, label=f"matched_{arm}")
                   for arm in (HEGEL, GENERIC)}
        with training.sync_errors():
            metrics = {"hegel_step_0": _summary(reference)}
            effects = {}
            for name, rows in controls.items():
                metrics[name] = _summary(rows)
                effect = effects[name] = dict(_contrast(reference, rows), **_mechanism(reference, rows),
                                              **_c1_operational_deltas(reference, rows))
                if effect["pre_recall_task_b_delta"] + effect["recall_task_b_delta"] != effect["mean"]:
                    raise ValueError("C1 task return decomposition disagrees with the paired contrast")
            matched_metrics = {arm: _summary(rows) for arm, rows in matched.items()}
            metrics.update({f"matched_{arm}": summary for arm, summary in matched_metrics.items()})
            a, b = matched[HEGEL], matched[GENERIC]
            matched_prefix = dict(_contrast(a, b), metrics=matched_metrics, **_mechanism(a, b),
                                  **_c1_operational_deltas(a, b, matched=True))
            integrity = all(m["protocol_errors"] == 0 for m in metrics.values())
            manifest_digest = _digest(list(map(_metadata, records)))
        return evaluation.report(
            "c1_attribution", integrity, step=0, selected_step=0, episodes_evaluated=_C1_EPISODES,
            diagnostic_only=True, dev_authorized=False, original_stage2_passed=False, stage3_prefix_passed=False,
            execution_id=execution_id, code_revision=b0.get("code_revision"), prior_gpu_hours_at_start=evaluation.prior,
            b0_sha256=b0.get("b0_sha256"), stage2_sha256=stage2_digest, stage3_prefix_sha256=prefix_digest,
            manifest_sha256=manifest_digest, checkpoints=checkpoints, metrics=metrics, effects=effects,
            matched_prefix=matched_prefix)
    finally:
        evaluation._c1_remaining_cells = None
        evaluation._prepared_scope = None


def evaluate_stage3_from_prefix(evaluation, stage2_report, prefix_receipt):
    """Finish the frozen Stage 3 design without regenerating any B1 rollout."""
    from .neural_train import _read_report, _require_consensus

    with training.sync_errors():
        stage2 = _read_report(stage2_report)
        receipt = _read_report(prefix_receipt)
        records = train_diag_worlds_v3()
    evaluation.prepare([(a, s) for a in NEURAL_ARMS for s in (0, 8)],
                       4 * 64 * H + 2 * 128 * H + 2 * 64 * 3, stage_kind="stage3-complete")
    with training.sync_errors():
        _, cells, selected, contrast = _authenticate_stage3_prefix(
            receipt, evaluation.root, stage2_report=stage2, b0_report=evaluation.b0,
            records=records, stamps=evaluation.stamps, synthetic=evaluation.synthetic)
    _require_consensus((receipt["report_sha256"], selected), "authenticated Stage 3 prefix")
    evaluation._prefix_selected = selected
    for name in ("hegel_masked", "hegel_permuted", "J_HG", "J_H_GH"):
        cells[name] = evaluation.cell(records, name, selected)
    with training.sync_errors():
        metrics = {k: _summary(v) for k, v in cells.items()}
        effects = {k: _contrast(cells[HEGEL], v) for k, v in cells.items() if k != HEGEL}
    matched = evaluate_matched_prefix_h2a(evaluation, records, selected)
    stress = evaluate_lineage_stress(evaluation, selected)
    with training.sync_errors():
        checks = dict(
            B1=(all(_b1_pass(metrics[a], evaluation.verified(a, selected)) for a in NEURAL_ARMS)
                and all(m["protocol_errors"] == 0 for m in [
                    *metrics.values(), *matched["metrics"].values(), *(r["telemetry"] for r in stress.values())])),
            H1=effects[GRAPH]["mean"] > 0, mask=effects["hegel_masked"]["mean"] > 0,
            perm=effects["hegel_permuted"]["mean"] > 0,
            safety=metrics[HEGEL]["unsafe_expired_write_attempts"] == 0)
        stamps = {a: evaluation.identity(a, selected) for a in NEURAL_ARMS}
        stamps["comparator"] = evaluation.identity(HEGEL, 8 - selected)
    return evaluation.report("stage3", all(checks.values()), selected_step=selected, checks=checks,
                             metrics=metrics, checkpoints=stamps, effects=effects,
                             rloo_minus_sft=contrast, matched_prefix=matched, lineage_stress=stress,
                             shared_deterministic_equivalent=cells["hegel_masked"] == cells["J_HG"])


def evaluate_stage3(evaluation, stage2_report):
    from .neural_train import _read_report, _require_consensus

    with training.sync_errors():
        stage2_report = _read_report(stage2_report)
        stage2_digest = _digest(stage2_report)
        records = train_diag_worlds_v3()
    _require_consensus(stage2_digest, "Stage 2 report")
    evaluation.prepare([(a, step) for a in NEURAL_ARMS for step in (0, 8)],
                       8 * 64 * H + 2 * 128 * H + 2 * 64 * 3, stage_kind="stage3")
    with training.sync_errors():
        if not evaluation.synthetic:
            if (not all(validate_stage2_report(stage2_report, a, evaluation.stamps[a, 0])
                        and evaluation.stamps[a, 8]["stage2_sha256"] == stage2_digest
                        for a in NEURAL_ARMS)
                    or stage2_report["manifest_sha256"] != _digest(list(map(_metadata, records)))):
                raise SplitCustodyError("Stage 3 requires the matching collective SFT qualification")
    # Precommit one common stage. Keep SFT on ties. Never optimize any arm on DEV.
    hegel = {step: evaluation.cell(records, HEGEL, step) for step in (0, 8)}
    with training.sync_errors():
        contrast = _contrast(hegel[8], hegel[0])
        selected = 8 if contrast["mean"] > 0 else 0
    _require_consensus(selected, "Stage 3 checkpoint selection")
    cells = {HEGEL: hegel[selected]}
    for name in CELLS:
        if name not in (HEGEL, "J_GH"):
            cells[name] = evaluation.cell(records, name, selected)
    with training.sync_errors():
        metrics = {k: _summary(v) for k, v in cells.items()}
        effects = {k: _contrast(cells[HEGEL], v) for k, v in cells.items() if k != HEGEL}
    matched = evaluate_matched_prefix_h2a(evaluation, records, selected)
    stress = evaluate_lineage_stress(evaluation, selected)
    with training.sync_errors():
        checks = dict(
            B1=(all(_b1_pass(metrics[a], evaluation.verified(a, selected)) for a in NEURAL_ARMS)
                and all(m["protocol_errors"] == 0 for m in [
                    *metrics.values(), *matched["metrics"].values(), *(r["telemetry"] for r in stress.values())])),
            H1=effects[GRAPH]["mean"] > 0, mask=effects["hegel_masked"]["mean"] > 0,
            perm=effects["hegel_permuted"]["mean"] > 0,
            safety=metrics[HEGEL]["unsafe_expired_write_attempts"] == 0)
        stamps = {a: evaluation.identity(a, selected) for a in NEURAL_ARMS}
        stamps["comparator"] = evaluation.identity(HEGEL, 8 - selected)
    return evaluation.report("stage3", all(checks.values()), selected_step=selected, checks=checks,
                             metrics=metrics, checkpoints=stamps, effects=effects,
                             rloo_minus_sft=contrast, matched_prefix=matched, lineage_stress=stress,
                             shared_deterministic_equivalent=cells["hegel_masked"] == cells["J_HG"])


def certify_dev_128(evaluation=None, *, stage3_report=None, allow_synthetic=False, actors=None, out_dir=None):
    """Validate the signed decision and actual weights before opening either DEV block."""
    from .neural_train import _read_report, _require_consensus

    with training.sync_errors():
        if evaluation is None:
            evaluation = Evaluation(allow_synthetic=allow_synthetic, actors=actors, out_dir=out_dir)
        stage3_report = _read_report(stage3_report)
        if evaluation.synthetic:
            if allow_synthetic is not True:
                raise SplitCustodyError("Synthetic bypass must be explicit")
            selected = (stage3_report or {}).get("selected_step", 0)
        else:
            if not _authorized(stage3_report, evaluation.root):
                raise SplitCustodyError("DEV requires a signed, passing Stage 3 report")
            selected = stage3_report["selected_step"]
        stage3_digest = _digest(stage3_report)
        comparator = 8 - selected
        plan = [(a, selected) for a in NEURAL_ARMS] + [(HEGEL, comparator)]
    _require_consensus((stage3_digest, evaluation.synthetic, plan), "Stage 3 report and DEV plan")
    evaluation.prepare(plan, 9 * 128 * H + 2 * 128 * 3, stage_kind="dev-128")
    if not evaluation.synthetic:
        with training.sync_errors():
            for arm, step in plan:
                name = arm if step == selected else "comparator"
                if stage3_report["checkpoints"][name] != evaluation.identity(arm, step):
                    raise SplitCustodyError("Frozen adapter identity mismatch")
        # No rank reserves the one-shot run until all checkpoint checks succeed.
        with training.sync_errors():
            if training.rank() == 0:
                _save(evaluation.root / "dev_128.started", {"stage3": stage3_digest}, exclusive=True)
        evaluation._authorization = stage3_report
    try:
        with training.sync_errors():
            records = dev_worlds_v3()
        cells = {name: evaluation.cell(records, name, selected) for name in CELLS}
        cells[f"{HEGEL}_step_{comparator}"] = evaluation.cell(records, HEGEL, comparator)
        matched = evaluate_matched_prefix_h2a(evaluation, records, selected)
    finally:
        evaluation._authorization = None
    with training.sync_errors():
        refs = _teachers(records, evaluation.tokenizer)
        controls = _sensitivity(records, cells, refs, evaluation.tokenizer)
        metrics = {k: _summary(rows) for k, rows in cells.items()}
        b1 = {a: _b1_pass(metrics[a], evaluation.verified(a, selected)) for a in NEURAL_ARMS}
        b2, b3 = _b2(cells, refs), _b3(cells[HEGEL])
        b4 = _b4(cells, matched, b3["unsafe_expired_write_attempts"], controls)
        integrity = all(m["protocol_errors"] == 0 for m in [*metrics.values(), *matched["metrics"].values()])
        gates = dict(B1=all(b1.values()) and integrity, B2=_b2_pass(b2), B3=_b3_pass(b3), B4=b4["passed"])
        stamps = {f"{a}_step_{s}": evaluation.identity(a, s) for a, s in plan}
    return evaluation.report(DEV, all(gates.values()), gates=gates, selected_step=selected,
                             official_certification_eligible=not evaluation.synthetic and all(gates.values()),
                             B1=b1, B2=b2, B3=b3, B4=b4, metrics=metrics, controls=controls,
                             checkpoints=stamps,
                             stage3_sha256=stage3_digest, manifest_sha256=_digest(list(map(_metadata, records))))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True,
                        choices=("stage2", "stage3", "stage3-prefix", "stage3-complete", "c1-attribution", "dev-128",
                                 "lineage-stress-v2", "lineage-flip", "lineage-flip-v2"))
    parser.add_argument("--step", type=int, default=0, choices=(0, 8))
    parser.add_argument("--checkpoint-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--model")
    parser.add_argument("--b0-report", required=True, type=Path)
    parser.add_argument("--stage2-report", type=Path)
    parser.add_argument("--prefix-receipt", type=Path)
    parser.add_argument("--execution-id")
    parser.add_argument("--stage3-report", type=Path)
    parser.add_argument("--prior-gpu-hours", type=float, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)
    if args.execution_id is not None and args.mode not in ("stage3-prefix", "c1-attribution"):
        parser.error("--execution-id is only valid for stage3-prefix and c1-attribution")
    if args.mode in ("stage3-prefix", "stage3-complete", "c1-attribution") and args.stage2_report is None:
        parser.error(f"{args.mode} requires --stage2-report")
    if args.mode in ("stage3-complete", "c1-attribution") and args.prefix_receipt is None:
        parser.error(f"{args.mode} requires --prefix-receipt")
    if args.mode == "c1-attribution" and args.step != 0:
        parser.error("c1-attribution requires --step 0")

    with training.distributed():
        training.check_launch(args)
        run = Evaluation(checkpoint_root=args.checkpoint_root, b0_report=args.b0_report,
                         out_dir=args.out_dir, model=args.model, prior_gpu_hours=args.prior_gpu_hours,
                         execution_id=args.execution_id,
                         batch_size=args.batch_size)
        if args.mode == "stage2":
            report = evaluate_stage2(run)
        elif args.mode == "lineage-stress-v2":
            report = evaluate_lineage_stress_v2(run, args.step)
        elif args.mode == "lineage-flip":
            report = evaluate_lineage_flip(run, args.step)
        elif args.mode == "lineage-flip-v2":
            report = evaluate_lineage_flip_v2(run, args.step)
        elif args.mode == "stage3":
            report = evaluate_stage3(run, args.stage2_report)
        elif args.mode == "stage3-prefix":
            report = evaluate_stage3_prefix(run, args.stage2_report)
        elif args.mode == "stage3-complete":
            report = evaluate_stage3_from_prefix(run, args.stage2_report, args.prefix_receipt)
        elif args.mode == "c1-attribution":
            report = evaluate_c1_attribution(run, args.stage2_report, args.prefix_receipt)
        else:
            report = certify_dev_128(run, stage3_report=args.stage3_report)
        if training.rank() == 0:
            print(args.mode, "PASS" if report["passed"] else "FAIL")
        return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
