"""Frozen G1a releases, train-only wire trajectories and live Design B contrasts."""

from __future__ import annotations

import hashlib
import inspect
import json
from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from fractions import Fraction as F
from pathlib import Path
from random import Random
from threading import Lock

from ._g1_families import (
    LAMBDA_C_GRID, REGIMES, DomainReleaseManifest, FamilySpec, ReleaseManifest,
    build_release_manifest, canonical_semantic_signature, dev_families, iter_split,
    load_release_manifest, make_family_spec, save_release_manifest, training_families,
)
from .g1_env import (
    EpisodeOutcome, PublicReferenceSolver, commit_action, make_episode, repair_action,
    run_episode, serialize_episode_prompt,
)
from .kernel import BudgetExceeded
from .manifest import Split, SplitCustodyError, _assignment, family_hash
from .reward_and_replay import CounterfactualForkReplay
from .types import (
    ActionVerb as V, EpisodeState, EvidenceKind, ProbeQuery, WireAction,
    format_wire_action, parse_wire_actions,
)

__all__ = (
    'LAMBDA_C_GRID', 'REGIMES', 'FamilySpec', 'make_family_spec', 'canonical_semantic_signature',
    'DomainReleaseManifest', 'ReleaseManifest', 'build_release_manifest', 'save_release_manifest',
    'load_release_manifest', 'iter_split', 'training_families', 'dev_families',
    'build_sft_dataset', 'dataset_summary', 'save_jsonl', 'load_jsonl',
    'GlobalForkBudget', 'LiveCounterfactualForkReplay', 'ForkPairRecord',
    'build_design_b_dataset', 'preference_rows', 'dialectical_sft_rows',
)


def _train(spec):
    if (type(spec) is not FamilySpec or spec.split is not Split.TRAIN
            or _assignment(family_hash(spec.parent_id)) is not Split.TRAIN):
        raise SplitCustodyError("Only a canonical training parent can supply training data")


def _parents(source, split):
    if split is not Split.TRAIN:
        raise SplitCustodyError("Training data requires TRAIN")
    if isinstance(source, ReleaseManifest):
        return training_families(source)
    if isinstance(source, FamilySpec):
        source = (source,)
    specs = tuple(source)
    for spec in specs:
        _train(spec)
    return specs


def _plain(obj):
    """Emit exact rationals as strings in training metadata, never floats."""
    if isinstance(obj, F):
        return str(obj)
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, WireAction):
        return format_wire_action(obj, compact=True)
    if isinstance(obj, Mapping):
        return {k: _plain(v) for k, v in obj.items()}
    if is_dataclass(obj):
        return {f.name: _plain(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, (tuple, list)):
        return [_plain(v) for v in obj]
    return obj


def _student_probes(state):
    """An unassisted distractor-first policy. It has the same view as the expert."""
    menu = [q for q in state.probes if state.observed(q) is None]
    if not menu:
        return commit_action(state)
    return min(menu, key=lambda q: (bool(q.inputs), q.kind, q.inputs)).action()


def build_sft_dataset(source, *, split=Split.TRAIN, tokenizer=None,
                      student_prefix_turns=0, student_policy=None, include_reference=True,
                      max_turns=24, allow_sensor_patch=True):
    """One row per real kernel turn, optionally adding a student-prefix rollout.

    A supplied student is called only on its own public states. Student actions
    are marked separately so their loss can be masked during supervised recovery.
    Regime labels and sealed rewards live only in metadata, never in messages.
    """
    specs = _parents(source, split)
    if type(student_prefix_turns) is not int or student_prefix_turns < 0:
        raise ValueError("Invalid student prefix length")
    student = student_policy or _student_probes
    lengths = ([0] if include_reference else []) + ([student_prefix_turns] if student_prefix_turns else [])
    rows = []
    for spec in specs:
        for length in lengths:
            episode = make_episode(spec, allow_sensor_patch=allow_sensor_patch)
            turns = []

            def capture(messages, wire, sizes, unassisted):
                action, = parse_wire_actions(wire)
                metadata = dict(
                    parent_id=spec.parent_id, split=spec.split.value, domain=spec.domain,
                    regime=spec.regime, lambda_c=str(spec.lambda_c), turn=len(turns),
                    rollout='student_prefix' if length else 'reference',
                    student=unassisted, verb=action.verb.value, **sizes,
                )
                turns.append(dict(prompt_messages=messages, assistant_wire_action=wire,
                                  turn_metadata=metadata))

            prefix = (student(episode.public_state()) for _ in range(length))
            outcome = run_episode(episode, prefix=prefix, tokenizer=tokenizer, on_turn=capture,
                                  max_turns=max_turns)
            if not outcome.parse_ok or not outcome.exec_ok or outcome.truncated:
                raise ValueError(f"Incomplete or invalid trajectory for {spec.parent_id}")
            for turn in turns:
                turn['episode_outcome'] = _plain(outcome)
            rows.extend(turns)
    return rows


def _line(row):
    return (json.dumps(_plain(row), sort_keys=True, separators=(',', ':'),
                       ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')


def dataset_summary(rows):
    """Length histograms use tokenizer counts when supplied, otherwise UTF-8 bytes."""
    hist = {key: Counter() for key in ('domain', 'regime', 'verb', 'lambda_c',
                                        'prefix_tokens', 'actor_tokens', 'total_tokens')}
    digest = hashlib.sha256()
    count = 0
    for row in rows:
        digest.update(_line(row))
        count += 1
        if isinstance(row, Mapping) and 'turn_metadata' in row:
            for key, counts in hist.items():
                if key in row['turn_metadata']:
                    counts[str(row['turn_metadata'][key])] += 1
    return {'sha256': digest.hexdigest(), 'rows': count,
            'histograms': {key: dict(counts) for key, counts in hist.items()}}


def save_jsonl(rows, path):
    rows = tuple(rows)
    with Path(path).open('wb') as stream:
        for row in rows:
            stream.write(_line(row))
    return dataset_summary(rows)


def load_jsonl(path, *, expected_sha256=None):
    raw = Path(path).read_bytes()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Dataset digest mismatch")
    return [json.loads(line) for line in raw.splitlines()]


class GlobalForkBudget:
    """One atomic pair allowance for the entire build, shared across parents."""

    def __init__(self, limit=256):
        if type(limit) is not int or not 0 <= limit <= 256:
            raise ValueError("A build may request at most 256 pairs")
        self._limit = limit
        self._used = 0
        self._lock = Lock()

    @property
    def limit(self):
        return self._limit

    @property
    def used(self):
        return self._used

    def consume(self):
        with self._lock:
            if self.used >= self.limit:
                raise ValueError("Global train fork limit exceeded")
            self._used += 1


@dataclass(frozen=True)
class ForkPairRecord:
    parent_id: str
    domain: str
    regime: str
    lambda_c: F
    contrast: str
    prompt: str
    left_action: WireAction
    right_action: WireAction
    left: EpisodeOutcome
    right: EpisodeOutcome
    left_trace: tuple[str, ...]
    right_trace: tuple[str, ...]
    delta_utility: F | None
    preferred_action: WireAction | None
    evidence_kind: EvidenceKind

    @property
    def delta(self):
        return self.delta_utility

    def preference_row(self):
        if self.preferred_action is None:
            return None
        chosen, rejected = ((self.left_trace, self.right_trace) if self.delta_utility > 0 else
                            (self.right_trace, self.left_trace))
        return dict(prompt_messages=[dict(role='user', content=self.prompt)],
                    chosen=chosen[0], rejected=rejected[0], chosen_trace=list(chosen),
                    rejected_trace=list(rejected), margin=str(abs(self.delta_utility)),
                    parent_id=self.parent_id, contrast=self.contrast,
                    evidence_kind=self.evidence_kind.value)

    def sft_row(self):
        row = self.preference_row()
        if row is None:
            return None
        actor = len(row['chosen'].encode())
        prefix = len(self.prompt.encode())
        return dict(prompt_messages=row['prompt_messages'], assistant_wire_action=row['chosen'],
                    turn_metadata=dict(parent_id=self.parent_id, contrast=self.contrast,
                                       split=Split.TRAIN.value, domain=self.domain,
                                       regime=self.regime, lambda_c=str(self.lambda_c),
                                       verb=self.preferred_action.verb.value,
                                       prefix_tokens=prefix, actor_tokens=actor,
                                       total_tokens=prefix + actor,
                                       margin=row['margin'], evidence_kind=row['evidence_kind']),
                    episode_outcome=_plain(self.left if self.delta_utility > 0 else self.right))


def _actions(value):
    if isinstance(value, ProbeQuery):
        value = WireAction(V.PROBE, payload=value)
    if isinstance(value, str):
        value = parse_wire_actions(value)
    actions = (value,) if isinstance(value, WireAction) else tuple(value)
    if not actions or any(type(a) is not WireAction for a in actions):
        raise ValueError("A fork requires at least one typed action")
    return actions


class LiveCounterfactualForkReplay(CounterfactualForkReplay):
    """Paired continuations from one immutable training prefix.

    For the stateless public solver, deep copy the complete host graph for
    each branch. Supplied policies use G0 process snapshots too, so class
    state, function defaults, closures and globals cannot couple the branches.
    A custom mu accepts (state) or (state, rng) and returns an action per turn.
    """

    def __init__(self, episode, rng=None, mu=None, *, budget=None, max_turns=24, tokenizer=None):
        _train(episode.spec)
        if episode.kernel.state is not EpisodeState.ACTIVE:
            raise ValueError("Cannot fork a sealed episode")
        self.budget = budget if budget is not None else GlobalForkBudget()
        self._snapshot = deepcopy(episode)
        self._rng_state = (rng or Random(0)).getstate()
        self._max_turns = max_turns
        self._tokenizer = tokenizer
        self._prompt = serialize_episode_prompt(self._snapshot.public_state(), tokenizer)
        self._closed = False
        self._custom = mu is not None
        if self._custom:
            signature = inspect.signature(mu)
            try:
                signature.bind(None, None)
                self._takes_rng = True
            except TypeError:
                signature.bind(None)
                self._takes_rng = False
            self._start_snapshot(mu)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self._custom and not self._closed:
            super().close()
        self._closed = True

    def _branch(self, actions):
        episode = deepcopy(self._snapshot)
        rng = Random(0)
        rng.setstate(self._rng_state)
        trace = []

        def capture(messages, wire, lengths, forced):
            trace.append(wire)

        policy = PublicReferenceSolver()
        if self._custom:
            policy = (lambda s: self._policy(s, rng)) if self._takes_rng else self._policy
        outcome = run_episode(episode, policy, prefix=actions, max_turns=self._max_turns,
                              tokenizer=self._tokenizer, on_turn=capture)
        supported = (len(trace) >= len(actions) and outcome.parse_ok and outcome.exec_ok
                     and not outcome.truncated and not outcome.budget_exhausted
                     and outcome.state is not EpisodeState.ACTIVE)
        return outcome, tuple(trace), supported

    def fork(self, a, b, *, contrast='custom'):
        if self._closed:
            raise ValueError("Replay closed")
        _train(self._snapshot.spec)
        a, b = _actions(a), _actions(b)
        self.budget.consume()
        if self._custom:
            with self._lock:
                left, lt, left_ok = self._isolated_branch(a)
                right, rt, right_ok = self._isolated_branch(b)
        else:
            left, lt, left_ok = self._branch(a)
            right, rt, right_ok = self._branch(b)
        delta, preferred, evidence = None, None, EvidenceKind.UNKNOWN
        if left_ok and right_ok:
            delta = left.net_utility - right.net_utility
            preferred = a[0] if delta > 0 else b[0] if delta < 0 else None
            evidence = EvidenceKind.FINITE_WITNESS
        spec = self._snapshot.spec
        return ForkPairRecord(spec.parent_id, spec.domain, spec.regime, spec.lambda_c,
                              contrast, self._prompt,
                              a[0], b[0], left, right, lt, rt, delta, preferred, evidence)


def _step(episode, action):
    return episode.step_wire(format_wire_action(action, compact=True))


def _expose_clients(episode, *, step=_step):
    for client in sorted(episode.public_state().obligations, key=lambda o: o.obligation_id):
        if client.target_handle not in episode.public_state().exposed:
            step(episode, WireAction(V.ROUTE_TREE, client.target_handle))


def _informative(state):
    """Use only inputs when selecting alternatives, never the observed answer."""
    if state.probes[0].kind == 'bit':
        return sorted(state.probes, key=lambda p: p.inputs)
    if state.domain == 'D3':
        return sorted(state.probes, key=lambda p: (-abs(p.inputs[1]-p.inputs[0]), p.inputs))
    return sorted(state.probes, key=lambda p: (
        p.kind == 'audit' or not p.inputs, p.kind, p.inputs))


def _force_repair(episode):
    """Build a multi-action intervention. Both branches pay from the fork point."""
    actions = []
    while (action := repair_action(episode.public_state(), force=True)) is not None:
        if action.verb is V.ABSTAIN or len(actions) >= 8:
            return ()
        if _step(episode, action) is False:
            return ()
        actions.append(action)
    return tuple(actions)


def _contrast(episode, name, *, step=_step):
    """Allow a training recorder to observe the shared paid setup, excluding either fork."""
    menu = _informative(episode.public_state())
    if name == 'probe_vs_probe':
        return menu[0].action(), menu[1].action()
    if name == 'abstain_vs_active':
        return WireAction(V.ABSTAIN), menu[0].action()
    _expose_clients(episode, step=step)
    if name == 'stop_vs_probe':
        return commit_action(episode.public_state()), menu[0].action()
    if menu[0].kind == 'bit':
        return None
    if episode.domain == 'D2':
        # Shared, paid polynomial repair isolates the marginal rank acquisition.
        step(episode, menu[0].action())
        step(episode, menu[1].action())
        state = episode.public_state()
        if any(q.kind == 'sort' and state.observed(q) != tuple(sorted(q.inputs, key=lambda r: r[0]))
               for q in menu):
            while (action := repair_action(episode.public_state(), force=True)) is not None:
                if action.target_id != state.targets['poly']:
                    break
                if step(episode, action) is False:
                    return None
    else:
        step(episode, menu[0].action())
        if episode.domain == 'D3':
            step(episode, menu[1].action())
    action = repair_action(episode.public_state(), force=True)
    if action is not None and action.verb is V.ROUTE_TREE:
        step(episode, action)
    plan = _force_repair(deepcopy(episode))
    if not plan:
        return None
    return plan, commit_action(episode.public_state())


_CONTRASTS = ('stop_vs_probe', 'probe_vs_probe', 'repair_vs_commit', 'abstain_vs_active')


def build_design_b_dataset(source, *, split=Split.TRAIN, budget=None, limit=256, mu=None,
                           seed=0, tokenizer=None, allow_sensor_patch=True):
    """Rotate contrasts across parents until the shared allowance is exhausted.

    The two alternatives share all paid setup actions. A low-budget parent
    can support a pair even when it cannot fund every possible contrast.
    """
    specs = _parents(source, split)
    if type(limit) is not int or not 0 <= limit <= 256:
        raise ValueError("At most 256 training pairs are allowed")
    budget = budget if budget is not None else GlobalForkBudget(limit)
    rng = Random(seed)
    pairs = []
    for spec in specs:
        for name in _CONTRASTS:
            if budget.used >= budget.limit or len(pairs) >= limit:
                return pairs
            episode = make_episode(spec, allow_sensor_patch=allow_sensor_patch)
            try:
                actions = _contrast(episode, name)
            except BudgetExceeded:
                continue
            if actions is None:
                continue
            with LiveCounterfactualForkReplay(episode, Random(rng.getrandbits(64)), mu,
                                               budget=budget, tokenizer=tokenizer) as replay:
                pairs.append(replay.fork(*actions, contrast=name))
    return pairs


def preference_rows(pairs):
    return [row for pair in pairs if (row := pair.preference_row()) is not None]


def dialectical_sft_rows(pairs):
    return [row for pair in pairs if (row := pair.sft_row()) is not None]
