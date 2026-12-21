"""Continuation state must be fixed before any branch or subsequent parent call."""

from fractions import Fraction as F
from multiprocessing import active_children
from random import Random

import pytest

from hegel_o2o.domains import D1Contracts
from hegel_o2o.reward_and_replay import CounterfactualForkReplay


class _ClassPolicy:
    calls = 0

    def __call__(self, view, receipts, rng, remaining):
        flip = type(self).calls % 2
        type(self).calls += 1
        return (receipts[-1][1] ^ flip,)


def _toggle(history=[]):
    history.append(1)
    return (len(history) - 1) % 2


def _helper_policy(view, receipts, rng, remaining):
    return (receipts[-1][1] ^ _toggle(),)


@pytest.mark.parametrize("policy", (_ClassPolicy(), _helper_policy), ids=("class", "helper"))
def test_parent_policy_calls_cannot_change_paired_continuations(policy, monkeypatch):
    monkeypatch.setattr(_ClassPolicy, "calls", 0)
    monkeypatch.setattr(_toggle, "__defaults__", ([],))
    env = D1Contracts(world=2)
    view = env.observe("nuisance")
    tests = env.decision_family("nuisance").tests
    a, b = sorted(view.probes, key=lambda q: tests[q.name][2], reverse=True)
    replay = CounterfactualForkReplay(env, "nuisance", Random(7), policy, cached_queries=(a, b))

    assert replay.fork(a, a).delta == 0
    forward = replay.fork(a, b)
    assert forward.delta == 1 and replay.fork(b, a).delta == -1
    assert policy(view, ((a, 1),), Random(7), None) == (1,)
    assert replay.fork(a, b) == forward

    run = replay._isolated_branch
    branches = []

    def interleaved(action):
        branch = run(action)
        branches.append(branch)
        if len(branches) == 1:
            assert policy(view, ((a, 1),), Random(7), None) == (0,)
        return branch

    monkeypatch.setattr(replay, "_isolated_branch", interleaved)
    same = replay.fork(a, a)
    assert same.delta == 0 and same.left.value == same.right.value == F(9, 10)
    assert len(branches) == 2


def test_snapshot_includes_state_before_first_parent_interleaving(monkeypatch):
    monkeypatch.setattr(_ClassPolicy, "calls", 1)
    env = D1Contracts(world=2)
    view = env.observe("nuisance")
    policy = _ClassPolicy()
    a, b = view.probes
    replay = CounterfactualForkReplay(env, "nuisance", Random(4), policy, cached_queries=(a, b))
    assert policy(view, ((a, 1),), Random(4), None) == (0,)
    expected = 1 - env.decision_family("nuisance").tests[a.name][2]
    assert replay.fork(a, b).left.value == expected - F(1, 10)
    assert _ClassPolicy.calls == 2


def test_replay_close_reaps_snapshot_and_prevents_reuse():
    env = D1Contracts(world=2)
    a, b = env.observe("nuisance").probes
    previous = set(active_children())
    replay = CounterfactualForkReplay(env, "nuisance", Random(0), _ClassPolicy(),
                                      cached_queries=(a, b))
    replay.close()
    replay.close()
    assert set(active_children()) <= previous
    with pytest.raises(ValueError, match="Replay closed"):
        replay.fork(a, b)
