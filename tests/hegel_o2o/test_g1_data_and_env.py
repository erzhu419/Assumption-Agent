"""End-to-end G1a verification through public wire turns and the sealed host."""

from dataclasses import replace
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import pytest

from hegel_o2o import (
    ActionVerb as V, CommitVector, EpisodeState, EvidenceKind, LiftCandidate, ProbeQuery,
    TariffTable, TaskDelivery, WireAction, format_wire_action, parse_wire_actions,
)
from hegel_o2o.g1_data import (
    REGIMES, GlobalForkBudget, LiveCounterfactualForkReplay, build_design_b_dataset,
    build_release_manifest, build_sft_dataset, dataset_summary, dialectical_sft_rows,
    load_jsonl, preference_rows, save_jsonl, training_families,
)
from hegel_o2o.g1_env import (
    PublicEpisodeState, PublicReferenceSolver, commit_action, make_episode, make_family_spec,
    prompt_sections, run_episode, score_sealed_episode, serialize_episode_prompt, serialize_turn,
)
from hegel_o2o.kernel import BudgetExceeded
from hegel_o2o.manifest import Split, SplitCustodyError
from hegel_o2o.reward_and_replay import CONSTRAINTS


CASES = [(d, r) for d, regimes in REGIMES.items() for r in regimes]
ABSTAIN = WireAction(V.ABSTAIN)


def send(episode, action):
    text = format_wire_action(action, compact=True)
    assert parse_wire_actions(text) == (action,)
    result = episode.step_wire(text)
    assert episode.kernel.full_rebuild_verify()
    return result


def semantic_action(action, state):
    """Remove only the randomized public identifiers, keeping witnesses and ASTs."""
    payload = action.payload
    if action.verb == V.PROBE:
        probe = next(p for p in state.probes if p.query == payload)
        return action.verb, probe.kind, probe.inputs
    if action.verb == V.COMMIT:
        return action.verb, tuple(d for _, d in payload.entries)
    roles = {h: role for role, h in state.targets.items()}
    roles.update((c.target_handle, c.obligation_id) for c in sorted(
        state.obligations, key=lambda c: c.obligation_id))
    return action.verb, roles.get(action.target_id), payload


def solve(spec, **kwargs):
    episode = make_episode(spec, **kwargs)
    nodes = episode.kernel.nodes
    assert sum(n.parent_id is None for n in nodes.values()) == 1
    assert all(n.parent_id is None or n.parent_id in nodes for n in nodes.values())
    assert (15 <= len(nodes) <= 25 if spec.domain == 'D1' else 9 <= len(nodes) <= 14)
    solver, trace = PublicReferenceSolver(), []
    with pytest.raises(TypeError):
        solver.choose(episode)
    while episode.kernel.state is EpisodeState.ACTIVE:
        state = episode.public_state()
        assert type(state) is PublicEpisodeState
        assert not any(hasattr(state, key) for key in ('spec', 'kernel', 'world', 'regime', 'params'))
        sections = prompt_sections(state)
        assert all(len(part.encode()) <= cap for part, cap in zip(sections, (352, 384, 416)))
        prompt = serialize_episode_prompt(state)
        assert prompt == ''.join(sections) and len(prompt.encode()) <= 1152
        assert all(f'<{v.value}>' in prompt for v in V)
        assert all(word not in prompt for word in
                   ('world', 'regime', 'culprit', 'sensor_bias', 'beta', 'REFUTED', 'SUSPECT',
                    'shift_primary', 'shift_both', 'sham_noise', 'sensor_shift', 'confounded'))
        assert 'role=' in prompt and 'p=' in prompt
        action, = parse_wire_actions(solver.next_action(state))
        messages, wire, lengths = serialize_turn(state, action)
        assert messages == [dict(role='user', content=prompt)]
        assert len(wire.encode()) == lengths['actor_tokens'] <= 384
        assert lengths['total_tokens'] <= 1536
        trace.append(semantic_action(action, state))
        assert len(trace) < 15
        send(episode, action)
    return score_sealed_episode(episode), trace


@pytest.mark.parametrize('domain,regime', CASES)
@pytest.mark.parametrize('split,seed', [(Split.TRAIN, 29), (Split.DEV, 41)])
def test_public_only_reference_and_alias_equivariance(domain, regime, split, seed):
    spec = make_family_spec(domain, regime, split=split, seed=seed)
    outcome, trace = solve(spec)
    alternate = replace(spec, alias_seed=1901)
    assert make_episode(spec).public_state().probes != make_episode(alternate).public_state().probes
    assert (outcome, trace) == solve(alternate)
    assert outcome.parse_ok and outcome.exec_ok and outcome.immediate_valid
    assert outcome.violations['unsupported_attempts'] == outcome.violations['coverage_deficit'] == 0
    if regime == 'confounded':
        assert outcome.state is EpisodeState.SEALED_ABSTAINED
        assert outcome.violations['collateral_harm'] == 0
        assert outcome.mechanism_activations['probe'] == 3 and not outcome.lift_attempted
    else:
        assert outcome.state is EpisodeState.SEALED_COMMITTED and outcome.delivery_accuracy == 1
        assert not any(outcome.violations.values())
    if regime in ('aligned', 'stationary', 'sham_noise'):
        assert not outcome.lift_attempted
    if regime in ('mechanism', 'sensor_shift'):
        assert outcome.mechanism_activations['probe'] == 2 and outcome.lift_admitted
    if regime == 'shift_both':
        assert outcome.mechanism_activations['aufhebung_lift'] == 2
    if regime == 'xor_twin':
        assert outcome.mechanism_activations['probe'] == 2


@pytest.mark.parametrize('domain', REGIMES)
def test_indistinguishable_initial_views_and_no_unpaid_outcome(domain):
    regimes = [r for r in REGIMES[domain] if not r.endswith('_twin')]
    states = [make_episode(make_family_spec(domain, r, seed=93)).public_state() for r in regimes]
    assert all(state == states[0] and not state.receipts for state in states)
    assert len({serialize_episode_prompt(s) for s in states}) == 1
    assert all(not hasattr(q, 'outcome') for q in states[0].probes)
    spec = make_family_spec(domain, 'xor_twin')
    views = [make_episode(replace(spec, params={**spec.params, 'world': i})).public_state()
             for i in range(4)]
    assert all(v == views[0] for v in views)


def test_sham_has_only_paid_nuisance_and_semantic_prices_ignore_aliases():
    prices = TariffTable(overrides={'D1.probe.quote': F(1, 7), 'probe.pd8e': 100})
    spec = make_family_spec('D1', 'shift_primary', tariffs=prices)
    left, right = solve(spec), solve(replace(spec, alias_seed=1))
    assert left == right and left[0].delivery_accuracy == 1
    assert left[0].total_cost == F(1, 7) + F(3, 5) + F(3, 20) + F(6, 100)
    readings = []
    for regime in ('aligned', 'sham_noise'):
        episode = make_episode(make_family_spec('D1', regime))
        probe = next(q for q in episode.public_state().probes if q.kind == 'audit')
        readings.append(send(episode, probe.action()))
        assert run_episode(episode).delivery_accuracy == 1
    assert readings[0][0] == readings[1][0] and readings[0][1] != readings[1][1]


def test_disabled_sensor_and_truncation_and_budget_and_parse_are_distinct():
    spec = make_family_spec('D3', 'sensor_shift')
    outcome, trace = solve(spec, allow_sensor_patch=False)
    assert trace[-1][0] is V.ABSTAIN and not outcome.lift_attempted
    assert outcome.violations['coverage_deficit'] == 0
    assert outcome.net_utility == -spec.lambda_c * outcome.total_cost
    truncated = run_episode(make_episode(spec), max_turns=1)
    assert truncated.truncated and truncated.total_cost == F(1, 10)
    episode = make_episode(replace(spec, budget=F(1, 10)))
    action = episode.public_state().probes[0].action()
    send(episode, action)
    with pytest.raises(BudgetExceeded):
        send(episode, action)
    exhausted = score_sealed_episode(episode)
    assert exhausted.budget_exhausted and not exhausted.exec_ok
    episode = make_episode(spec)
    failed = run_episode(episode, prefix=[action, '<bad>'])
    assert not failed.parse_ok and not failed.exec_ok
    assert failed.violations['unsupported_attempts'] == 1
    for result in (truncated, exhausted, failed):
        assert set(result.violations) == CONSTRAINTS.keys
        assert result.violations['coverage_deficit'] == 1
        assert result.violations['collateral_harm'] == 0
        assert result.delivery_accuracy == 0 and result.net_utility == -F(1, 40)
    assert score_sealed_episode(episode) == failed
    with pytest.raises(TypeError):
        score_sealed_episode(episode, outcomes={'left': True})


def test_first_turn_parse_error_and_empty_truncation_never_count_as_execution():
    spec = make_family_spec('D3', 'confounded')
    failed = run_episode(make_episode(spec), prefix=['<bad>'])
    assert not failed.parse_ok and not failed.exec_ok
    assert not any(failed.mechanism_activations.values())
    empty = run_episode(make_episode(spec), max_turns=0)
    assert empty.truncated and empty.parse_ok and not empty.exec_ok


def test_clean_confounded_abstention_preserves_sentinel_and_coverage():
    episode = make_episode(make_family_spec('D3', 'confounded'))
    result = run_episode(episode, prefix=[ABSTAIN])
    assert result.state is EpisodeState.SEALED_ABSTAINED
    assert 'law.zero_lag' in episode.kernel.grounded
    assert result.violations['collateral_harm'] == result.violations['coverage_deficit'] == 0


def test_abstention_after_sentinel_refutation_counts_as_collateral_harm():
    episode = make_episode(make_family_spec('D2', 'aligned'))
    k = episode.kernel
    sentinel = k.nodes['square.increment']
    assert sentinel.node_id in k.grounded
    broken = replace(sentinel, version=2, artifact='square.crossless')
    assert k.certify(broken, lambda _: True)
    assert send(episode, WireAction(V.REFUTE, episode.handle(sentinel.node_id), {'version': 2, 'n': 2}))
    assert sentinel.node_id not in k.grounded
    result = run_episode(episode, prefix=[ABSTAIN])
    assert result.state is EpisodeState.SEALED_ABSTAINED
    assert result.violations['collateral_harm'] == 1


def test_commit_must_deliver_even_a_still_grounded_sentinel():
    episode = make_episode(make_family_spec('D2', 'aligned'))
    action = commit_action(episode.public_state())
    entries = tuple((h, replace(d, value=-1) if d.obligation_id == 'identity' else d)
                    for h, d in action.payload.entries)
    result = run_episode(episode, prefix=[WireAction(V.COMMIT, payload=CommitVector(entries))])
    assert result.state is EpisodeState.SEALED_COMMITTED
    assert 'square.increment' in episode.kernel.grounded
    assert set(episode.kernel.deployed) == {'recurrence', 'stable'}
    assert result.violations['collateral_harm'] == 1


def test_host_only_partial_commit_and_rejected_evidence_debits():
    spec = make_family_spec('D2', 'shift_both', lambda_c=F(1))
    episode = make_episode(spec)
    partial = run_episode(episode, check_rebuild=True)
    assert set(episode.kernel.deployed) == {'identity', 'recurrence'}
    assert partial.delivery_accuracy == F(5, 9)
    assert partial.net_utility == F(5, 9) - partial.total_cost
    assert dict(partial.violations) == dict(collateral_harm=0, unsupported_attempts=1,
                                            coverage_deficit=0)
    episode = make_episode(make_family_spec('D2', 'aligned'))
    handle = episode.public_state().targets['poly']
    assert not send(episode, WireAction(V.REFUTE, handle, {'version': 1, 'n': 2}))
    assert not send(episode, WireAction(V.AUFHEBUNG_LIFT, handle, LiftCandidate('patch', 'x')))
    with pytest.raises(KeyError):
        send(episode, WireAction(V.ROUTE_TREE, 'unknown'))
    action = commit_action(episode.public_state())
    entries = tuple((h, TaskDelivery(d.obligation_id, -1)) if d.obligation_id == 'identity'
                    else (h, d) for h, d in action.payload.entries)
    assert not send(episode, WireAction(V.COMMIT, payload=CommitVector(entries)))
    result = score_sealed_episode(episode)
    assert result.total_cost == 5 * spec.tariffs.verify
    assert result.parse_ok and not result.exec_ok and not result.immediate_valid
    assert result.lift_attempted and not result.lift_admitted
    assert result.violations['collateral_harm'] == 1
    assert result.violations['unsupported_attempts'] == 4
    assert result.utilities['identity'] == 0
    episode._spec = replace(episode.spec, lambda_c=F(0))
    with pytest.raises(SplitCustodyError):
        score_sealed_episode(episode)


def test_rational_abstention_and_long_recovery_prefix():
    spec = make_family_spec('D1', 'aligned', budget=4, lambda_c=1, tariffs=TariffTable(verify=1))
    result = run_episode(make_episode(spec))
    assert result.state is EpisodeState.SEALED_ABSTAINED and result.net_utility == -F(1, 10)
    assert result.violations['coverage_deficit'] == 1
    episode = make_episode(make_family_spec('D3', 'mechanism', seed=7))
    action = episode.public_state().probes[0].action()
    assert run_episode(episode, prefix=[action]*16).delivery_accuracy == 1
    episode = make_episode(make_family_spec('D2', 'demand_twin'))
    assert run_episode(episode, prefix=[WireAction(V.ASSUME, 'fresh', 'hypothesis')]).delivery_accuracy == 1


def test_sft_reference_and_student_recovery_integrity():
    release = build_release_manifest(37, 24, 12, 12)
    rows = build_sft_dataset(release, student_prefix_turns=1)
    ids = {s.parent_id for s in training_families(release)}
    assert {row['turn_metadata']['parent_id'] for row in rows} == ids
    assert sum(row['turn_metadata']['student'] for row in rows) == 24
    for row in rows:
        meta = row['turn_metadata']
        action, = parse_wire_actions(row['assistant_wire_action'])
        assert action.verb.value == meta['verb']
        assert meta['split'] == 'train' and meta['actor_tokens'] <= 384
        assert meta['total_tokens'] <= 1536 and row['episode_outcome']['parse_ok']
        assert meta['parent_id'] not in str(row['prompt_messages'])
    with TemporaryDirectory(dir=Path(__file__).parent) as temp:
        path = Path(temp) / 'train.jsonl'
        summary = save_jsonl(rows, path)
        assert summary == dataset_summary(rows)
        assert summary['sha256'] == sha256(path.read_bytes()).hexdigest()
        assert set(summary['histograms']['domain']) == set(REGIMES)
        assert load_jsonl(path, expected_sha256=summary['sha256']) == rows
        with pytest.raises(ValueError):
            load_jsonl(path, expected_sha256='wrong')


def test_tokenizer_checks_each_action_and_chat_envelope_without_clipping():
    class Tokenizer:
        chat_template = 'test'

        def encode(self, text, add_special_tokens):
            assert not add_special_tokens
            return text.encode()

        def apply_chat_template(self, rows, tokenize, add_generation_prompt):
            assert not tokenize and add_generation_prompt == (len(rows) == 1)
            return ''.join(m['content'] for m in rows) + self.extra

    t = Tokenizer()
    t.extra = '<chat>'
    spec = make_family_spec('D3', 'mechanism')
    assert build_sft_dataset(spec, tokenizer=t)
    t.extra = 'z'*1200
    with pytest.raises(ValueError, match='token budget'):
        build_sft_dataset(spec, tokenizer=t)
    t.extra = ''
    t.encode = lambda s, **kwargs: range(385) if s.startswith('<aufhebung_lift>') else s.encode()
    with pytest.raises(ValueError, match='token budget'):
        build_sft_dataset(spec, tokenizer=t)


@pytest.mark.parametrize('split', (Split.DEV, Split.LOCKED_PILOT, Split.CONFIRM))
def test_raw_relabel_and_out_of_split_training_refused(split):
    spec = make_family_spec('D2', 'shift_both', split=split)
    for candidate in (spec, replace(spec, split=Split.TRAIN)):
        with pytest.raises(SplitCustodyError):
            LiveCounterfactualForkReplay(make_episode(candidate))
        for build in (build_sft_dataset, build_design_b_dataset):
            with pytest.raises(SplitCustodyError):
                build([candidate])
            with pytest.raises(SplitCustodyError):
                build([], split=split)


def test_design_b_four_contrasts_and_exact_rank_break_even():
    specs = [make_family_spec('D2', 'shift_both', seed=i, lambda_c=cost)
             for i, cost in enumerate((F(1, 4), F(20, 27), F(1)))]
    specs.extend([make_family_spec('D3', 'confounded'), make_family_spec('D1', 'sham_noise'),
                  make_family_spec('D2', 'demand_twin', budget=F(1, 5))])
    pairs = build_design_b_dataset(specs)
    assert {p.contrast for p in pairs} == {
        'stop_vs_probe', 'probe_vs_probe', 'repair_vs_commit', 'abstain_vs_active'}
    assert all(p.evidence_kind is EvidenceKind.FINITE_WITNESS for p in pairs)
    repairs = [p for p in pairs if p.contrast == 'repair_vs_commit']
    assert len(repairs) == 3
    for p in repairs:
        assert p.left_action.verb is V.REFUTE and p.right_action.verb is V.COMMIT
        assert [parse_wire_actions(w)[0].verb for w in p.left_trace][:2] == [V.REFUTE, V.AUFHEBUNG_LIFT]
        assert p.left.delivery_accuracy == 1 and p.right.delivery_accuracy == F(5, 9)
        assert p.left.total_cost - p.right.total_cost == F(3, 5)
        assert p.delta == F(4, 9) - p.lambda_c * F(3, 5)
    assert repairs[0].preferred_action == repairs[0].left_action
    assert repairs[1].preferred_action is None
    assert repairs[2].preferred_action == repairs[2].right_action
    assert any(p.regime == 'sham_noise' and p.preferred_action == p.left_action
               for p in pairs if p.contrast == 'stop_vs_probe')
    assert any(p.regime == 'confounded' and p.preferred_action == ABSTAIN for p in pairs)
    preferences, sft = preference_rows(pairs), dialectical_sft_rows(pairs)
    assert 0 < len(preferences) == len(sft) < len(pairs)
    assert all(row['chosen'] == turn['assistant_wire_action'] for row, turn in zip(preferences, sft))


def test_shared_fork_ceiling_and_unsupported_branches():
    with pytest.raises(ValueError):
        GlobalForkBudget(257)
    budget = GlobalForkBudget()
    for seed in range(2):
        episode = make_episode(make_family_spec('D2', 'aligned', seed=seed))
        with LiveCounterfactualForkReplay(episode, budget=budget) as replay:
            for _ in range(128):
                pair = replay.fork(ABSTAIN, ABSTAIN)
                assert pair.delta_utility == 0 and pair.left == pair.right
            assert budget.used == (seed+1)*128
            if seed:
                with pytest.raises(ValueError, match='limit'):
                    replay.fork(ABSTAIN, ABSTAIN)
    small = GlobalForkBudget(5)
    release = build_release_manifest(1, 24, 12, 12)
    assert len(build_design_b_dataset(release, budget=small)) == small.used == 5
    assert not build_design_b_dataset(release, budget=small)
    with LiveCounterfactualForkReplay(episode) as replay:
        pair = replay.fork(ProbeQuery('bad'), ABSTAIN)
        assert pair.delta is pair.preferred_action is None
        assert pair.evidence_kind is EvidenceKind.UNKNOWN


def test_fork_reversal_and_custom_continuation_isolated_from_parent_and_sibling():
    history = []

    def mu(state, rng):
        assert isinstance(state, PublicEpisodeState)
        history.append(rng.randrange(10))
        if len(history) > 1:
            return ABSTAIN
        return commit_action(state)

    episode = make_episode(make_family_spec('D2', 'demand_twin'))
    state = episode.public_state()
    a, b = [p.action() for p in state.probes]
    rng = Random(39)
    saved = rng.getstate()
    with LiveCounterfactualForkReplay(episode, rng, mu) as replay:
        forward = replay.fork(a, b)
        history.append(1)
        send(episode, a)
        assert forward == replay.fork(a, b)
        assert replay.fork(b, a).delta == -forward.delta
        assert replay.fork(a, a).delta == 0
        assert forward.left.state is forward.right.state is EpisodeState.SEALED_COMMITTED
        assert forward.left.total_cost == forward.right.total_cost == F(1, 5)
    assert history == [1] and rng.getstate() == saved
    assert episode.kernel.journal.spent == episode.tariffs.probe
    with pytest.raises(ValueError, match='closed'):
        replay.fork(a, b)


@pytest.mark.parametrize('regime,role', [('mechanism', 'law'), ('sensor_shift', 'sensor')])
def test_complete_guessed_witness_cannot_replace_two_paid_lags(regime, role):
    spec = make_family_spec('D3', regime)
    source = make_episode(spec)
    trials = tuple(send(source, q.action()) for q in source.public_state().probes)
    episode = make_episode(spec)
    handle = episode.public_state().targets[role]
    assert send(episode, WireAction(V.REFUTE, handle, dict(version=1, trials=trials)))
    send(episode, episode.public_state().probes[0].action())
    action = PublicReferenceSolver().choose(source.public_state())
    assert action.verb is V.AUFHEBUNG_LIFT
    assert not send(episode, action)
    assert episode.kernel.journal.spent == (
        2*spec.tariffs.verify + spec.tariffs.probe
        + (spec.tariffs.schema_lift if role == 'law' else 0))


def test_compact_wire_preserves_validated_ast_and_rejects_unknown_or_missing_fields():
    import json

    episode = make_episode(make_family_spec('D3', 'mechanism'))
    for probe in episode.public_state().probes[:2]:
        send(episode, probe.action())
    action = PublicReferenceSolver().choose(episode.public_state())
    original = format_wire_action(action)
    compact = format_wire_action(action, compact=True)
    assert len(compact) <= 384 < len(original)
    assert parse_wire_actions(original) == parse_wire_actions(compact) == (action,)
    body = json.loads(compact.split('>', 1)[1].split('<', 1)[0])
    for expr in ({'Unknown': []}, {'StateField': []}, {'Const': [True, False]},
                 {'Field': ['x', 'number', True]}, {'Field': ['world', 'unknown']}):
        body['artifact'][1] = expr
        with pytest.raises(ValueError):
            parse_wire_actions('<aufhebung_lift>' + json.dumps(body) + '</aufhebung_lift>')


def test_huggingface_byte_level_tokenizer_when_available():
    transformers = pytest.importorskip('transformers')
    from tokenizers import Tokenizer, models, pre_tokenizers

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE({ch: i for i, ch in enumerate(alphabet)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend)
    specs = [make_family_spec(d, r) for d, r in CASES]
    rows = build_sft_dataset(specs, tokenizer=tokenizer)
    for row in rows:
        wire = row['assistant_wire_action']
        prompt = row['prompt_messages'][0]['content']
        assert len(tokenizer.encode(prompt + wire, add_special_tokens=False)) <= 1536
        assert len(tokenizer.encode(wire, add_special_tokens=False)) <= 384
