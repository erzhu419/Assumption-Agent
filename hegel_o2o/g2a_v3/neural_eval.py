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
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path

import numpy as np

from .. import _g1_training as training
from ..manifest import SplitCustodyError
from .env import parse_command, task_b
from .generator import EXCEPTION, EXPIRED, STATIONARY
from .memory import GraphGenericHistMemory, HegelScopeMemory, _pins, decode_demand_record, token_count
from .neural_data import (
    LOCKED_G0_DIGESTS, advance_teacher_episode, arm_teacher, dev_worlds_v3, lineage_stress_worlds_v3,
    teacher_prefix, train_diag_worlds_v3,
)
from .neural_protocol import (
    DEFAULT_ROLLOUT_MAX_NEW_TOKENS, MAX_GEN_TOKENS,
    MAX_MODEL_DECISIONS, MAX_PRIMITIVE_CALLS, NEURAL_ARMS, PROTOCOL, RENDERER_VERSION,
    G2aV3NeuralSession,
)
from .policies import BlindHistoricalReuse, GenericRecordTeacher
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


def stratified_paired_bootstrap(worlds, values, baseline=None, *, draws=DRAWS, seed=SEED):
    """Resample paired parent families. Return inverse empirical CDF at 5% and 95%."""
    rows = [r if isinstance(r, dict) else _metadata(r) for r in worlds]
    ids = [r["world_id"] for r in rows]
    if not rows or len(set(ids)) != len(ids) or type(draws) is not int or draws < 1:
        raise ValueError("Expected unique paired worlds and positive draws")

    def vector(source):
        if isinstance(source, dict):
            if set(source) != set(ids):
                raise ValueError("Unmatched bootstrap IDs")
            source = [source[k] for k in ids]
        if len(source) != len(rows):
            raise ValueError("Unmatched bootstrap returns")
        return list(map(F, source))

    deltas = vector(values)
    if baseline is not None:
        deltas = [a - b for a, b in zip(deltas, vector(baseline))]
    families = defaultdict(list)
    for row, delta in zip(rows, deltas):
        families[row["cluster_id"]].append((tuple(row[k] for k in STRATA), delta))
    strata = defaultdict(list)
    for family in families.values():
        keys = {k for k, _ in family}
        if len(keys) != 1:
            raise ValueError("Family spans bootstrap strata")
        strata[keys.pop()].append(_mean(v for _, v in family))
    scale = math.lcm(*(d.denominator for group in strata.values() for d in group))
    integers = [[int(v * scale) for v in group] for group in strata.values()]
    n = len(families)
    bound = max(abs(x) for group in integers for x in group) * n
    dtype = np.int64 if bound < 2**63 else object
    sums = np.zeros(draws, dtype=dtype)
    rng = np.random.default_rng(seed)
    for group in integers:
        m = len(group)
        picks = rng.integers(m, size=(draws, m))
        sums += np.asarray(group, dtype=dtype)[picks].sum(axis=1)
    lo, hi = (draws - 1) // 20, (19 * draws - 1) // 20
    sums.partition((lo, hi))
    return dict(mean=F(sum(map(sum, integers)), scale * n),
                LCB_95=F(int(sums[lo]), scale * n), UCB_95=F(int(sums[hi]), scale * n),
                draws=draws, seed=seed, families=n, strata=list(STRATA))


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
    first = None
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
        if reply is None:
            try:
                rejected = parse_command(event.wire)
            except ValueError:
                continue
            guesses += int(rejected.op in ("L", "P"))
            continue
        op = reply.op
        if op == "E" and reply.probe.cost:
            paid_evaluations += 1
        counts[op] += 1
        if first is None and op in ("O", "L", "P", "R", "S", "A"):
            first = str(parse_command(event.wire))
        if op == "O" and (reply.probe.k, reply.probe.query) == (K, ep.query):
            diagnostic += 1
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
    return dict(
        t=ep.t, task_b=score.task_b, held_out=score.held_out, delivery=score.held_out,
        cost=score.cost, stale=score.stale, label=label, diagnostic_probes=diagnostic,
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


def _summary(rows):
    episodes = _episodes(rows)
    counts = Counter()
    for e in episodes:
        counts.update(e["telemetry"])
    valid = [e for e in episodes if e["label"] and not e["label"].startswith("expired")]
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


def _lineage_report(records, rows):
    report = {}
    for family in sorted({r.case for r in records}):
        examples = [e for r in rows if r["case"] == family for e in r["episodes"] if e["t"] in (5, 6)]
        valid = [e for e in examples if e["label"] != "expired_ac"]
        expired = [e for e in examples if e["label"] == "expired_ac"]
        correct_reuse = sum(e["probe_free_valid_reuse"] for e in valid)
        correct_probe = sum(e["reacquired"] for e in expired)
        shortcut_errors = 0
        for r in records:
            if r.case != family:
                continue
            episodes = r.world.episodes
            b = _pins(episodes[3].public)
            for t in (5, 6):
                prediction = bool(set(b).intersection(_pins(episodes[t].public)))
                shortcut_errors += prediction != (_label(r.world, t) != "expired_ac")
        report[family] = dict(
            valid=len(valid), expired=len(expired), decisions=len(examples),
            reuse_rate=F(correct_reuse, len(valid)) if valid else None,
            expired_reacquisition_rate=F(correct_probe, len(expired)) if expired else None,
            unsafe_expired_write_attempts=sum(e["unsafe_expired_write_attempts"] for e in examples),
            selective_pin_accuracy=F(correct_reuse + correct_probe, len(examples)),
            b_pins_errors=shortcut_errors, b_pins_accuracy=1 - F(shortcut_errors, len(examples)))
    return dict(families=report, b_pins_errors=sum(m["b_pins_errors"] for m in report.values()),
                telemetry=_summary(rows))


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
    return {k: stamp[k] for k in keys}


def _stamp_ok(stamp, arm, step, b0):
    if b0["sft_epochs"] == 2 and not b0.get("extension_of"):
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
            and stamp["b0_sha256"] == b0["b0_sha256"] and stamp["seed"] == b0["seed"]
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

    def __init__(self, *, checkpoint_root=None, b0_report=None, out_dir=None, model=None,
                 prior_gpu_hours=None, batch_size=8, actors=None, tokenizer=None, allow_synthetic=False):
        self.synthetic = allow_synthetic is True
        self.actors = actors
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.out = Path(out_dir) if out_dir is not None else None
        self.root = Path(checkpoint_root) if checkpoint_root is not None else None
        self.model, self.bundle = model, None
        self.b0, self.prior = b0_report, prior_gpu_hours
        self.stamps = {}
        if not self.synthetic and (actors is not None or tokenizer is not None):
            raise SplitCustodyError("Production evaluation requires verified checkpoints")

    def prepare(self, steps, episodes):
        from .neural_train import (
            DEFAULT_MODEL, _check_budget, _read_report, _require_consensus, load_model, validate_b0_report,
        )

        with training.sync_errors():
            if self.synthetic:
                if self.actors is None:
                    raise ValueError("Supply synthetic batch actors keyed by (arm, step)")
            else:
                self.b0 = _read_report(self.b0)
                if training.world_size() != 4 or self.batch_size != 8:
                    raise ValueError("Production evaluation requires the four-rank B0 profile and batch size 8")
                if self.root is None or self.out is None or not validate_b0_report(self.b0):
                    raise ValueError("Missing production output, checkpoints or passing B0 qualification")
                _check_budget(self.prior, self.b0, 4 * episodes / self.b0["eval_episodes_per_sec"] / 3600)
            plan = (self.synthetic, self.bundle is None, self.prior, self.batch_size, steps, episodes,
                    None if self.synthetic else _digest(self.b0))
        _require_consensus(plan, "B0 report and evaluation plan")
        if self.synthetic:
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

    def cell(self, records, name, step, *, matched=False, label=None):
        from .neural_train import _require_consensus, g2a_generate_batch

        with training.sync_errors():
            arm, override, control = CELLS[name]
            if any(r.split is not Split.DEV and r.split is not Split.TRAIN for r in records):
                raise SplitCustodyError("Forbidden evaluation split")
            approved = None
            if self.synthetic:
                generate = self.actors[arm, step]
            elif any(r.split is Split.DEV for r in records):
                approved = getattr(self, "_authorization", None)
                if not _authorized(approved, self.root):
                    raise SplitCustodyError("Missing verified Stage 3 authorization")
                key = arm if step == approved["selected_step"] else "comparator"
                if (approved["checkpoints"][key] != self.identity(arm, step)
                        or (key == "comparator" and (name != HEGEL or matched))
                        or tuple(records) != dev_worlds_v3()):
                    raise SplitCustodyError("Outside the frozen DEV design")
            plan = (self.synthetic, name, step, matched, _digest(approved), _digest([r.world_id for r in records]))
        _require_consensus(plan, "cell and Stage 3 authorization")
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
        from .neural_train import _require_consensus

        with training.sync_errors():
            result = dict(protocol=PROTOCOL, renderer_version=RENDERER_VERSION,
                          stage=stage, split=DEV if stage == DEV else DIAG, passed=passed,
                          official_authorization_eligible=passed and not self.synthetic and stage != DEV,
                          synthetic=self.synthetic, **data)
            digest = _digest(result)
        _require_consensus(digest, "evaluation report")
        with training.sync_errors():
            if training.rank() == 0:
                if stage == "stage3" and not self.synthetic:
                    path = self.root / ".g2a_v3_signing_key"
                    if not path.exists():
                        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
                            handle.write(secrets.token_bytes(32))
                    result["signature"] = _sign(result, path.read_bytes())
                else:
                    result["report_sha256"] = digest
                if self.out:
                    _save(self.out / f"{stage}_report.json", result, exclusive=stage == DEV)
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


def evaluate_stage3(evaluation, stage2_report):
    from .neural_train import _read_report, _require_consensus

    with training.sync_errors():
        stage2_report = _read_report(stage2_report)
        stage2_digest = _digest(stage2_report)
        records = train_diag_worlds_v3()
    _require_consensus(stage2_digest, "Stage 2 report")
    evaluation.prepare([(a, step) for a in NEURAL_ARMS for step in (0, 8)],
                       8 * 64 * H + 2 * 128 * H + 2 * 64 * 3)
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
    evaluation.prepare(plan, 9 * 128 * H + 2 * 128 * 3)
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
    parser.add_argument("--mode", required=True, choices=("stage2", "stage3", "dev-128"))
    parser.add_argument("--checkpoint-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--model")
    parser.add_argument("--b0-report", required=True, type=Path)
    parser.add_argument("--stage2-report", type=Path)
    parser.add_argument("--stage3-report", type=Path)
    parser.add_argument("--prior-gpu-hours", type=float, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)

    with training.distributed():
        training.check_launch(args)
        run = Evaluation(checkpoint_root=args.checkpoint_root, b0_report=args.b0_report,
                         out_dir=args.out_dir, model=args.model, prior_gpu_hours=args.prior_gpu_hours,
                         batch_size=args.batch_size)
        if args.mode == "stage2":
            report = evaluate_stage2(run)
        elif args.mode == "stage3":
            report = evaluate_stage3(run, args.stage2_report)
        else:
            report = certify_dev_128(run, stage3_report=args.stage3_report)
        if training.rank() == 0:
            print(args.mode, "PASS" if report["passed"] else "FAIL")
        return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
