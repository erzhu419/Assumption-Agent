"""Gate G1a live episodes. Only PublicEpisodeState crosses the actor boundary."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction as F
from random import Random

from ._g1_contracts import D1Host, D2Host
from ._g1_dynamics import D3Host, trial_inputs
from ._g1_families import REGIMES, FamilySpec, canonical_semantic_signature, make_family_spec
from ._g1_policy import (
    LiveDeterministicScheduler, MixtureAwareBlindPolicy, PublicReferenceSolver,
    commit_action, repair_action,
)
from ._g1_public import (
    PublicClient, PublicEpisodeState, PublicNode, PublicProbe, PublicReceipt,
    prompt_sections, serialize_episode_prompt, serialize_turn,
)
from .domains.base import DomainAdapter
from .kernel import BudgetExceeded, DomainVerifiers, HegelKernel, token_count
from .manifest import DecisionFamily, SplitCustodyError
from .types import ActionVerb as V, EpisodeState, FrozenMap, parse_wire_actions

__all__ = (
    'REGIMES', 'FamilySpec', 'make_family_spec', 'canonical_semantic_signature',
    'ParametricD1Episode', 'ParametricD2Episode', 'ParametricD3Episode', 'make_episode',
    'PublicClient', 'PublicNode', 'PublicProbe', 'PublicReceipt', 'PublicEpisodeState',
    'prompt_sections', 'serialize_episode_prompt', 'serialize_turn',
    'PublicReferenceSolver', 'LiveDeterministicScheduler', 'MixtureAwareBlindPolicy',
    'commit_action', 'repair_action', 'run_episode', 'EpisodeOutcome', 'score_sealed_episode',
)


class _LiveKernel(HegelKernel):
    """Keep the tree independent of its display names, including after renewals."""

    def __init__(self, *args, rng, probe_keys, **kwargs):
        self._rng = rng
        self._probe_keys = probe_keys
        super().__init__(*args, **kwargs)

    def charge(self, key, target_id=None):
        # Overrides address interventions, never randomized display handles.
        if key.startswith('probe.'):
            key = self._probe_keys.get(target_id, 'probe')
        return super().charge(key, target_id)

    def rebuild_index(self):
        children = defaultdict(list)
        # Definitions retain their original insertion order on replacement.
        for key, node in self._definitions.items():
            if key not in self._aliases:
                self._aliases[key] = _alias('h_', self._rng, self._aliases.values())
            children[node.parent_id].append(key)
        queue = deque(children[None])
        self._spine = []
        while queue:
            key = queue.popleft()
            self._spine.append(key)
            queue.extend(children[key])
        if len(self._spine) != len(self._definitions):
            raise ValueError("The lineage must form a tree")
        self._handles = {self._aliases[k]: k for k in self._spine}
        self._visible.intersection_update(self._nodes)


def _alias(prefix, rng, used):
    while True:
        name = f'{prefix}{rng.randrange(4096):03x}'
        if name not in used:
            return name


_ROLES = {
    'units.primary': 'primary', 'payments.debit': 'client_debit', 'payments.refund': 'client_refund',
    'audit.archive': 'sentinel', 'square.crossless': 'poly', 'sort.lexical': 'sort',
    'square.increment': 'sentinel', 'law.memoryless': 'law', 'sensor.zero': 'sensor',
    'joint.readout': 'joint', 'forecast': 'forecast', 'law.zero_lag': 'sentinel',
    'fallback': 'fallback', 'controller': 'controller',
}
_NOMINAL = {
    'D1': ('legacy_unit', 'shifted_unit', 'disc_div', 'tax_div', 'credit_div', 'audit_mod'),
    'D2': ('c',),
    'D3': ('alpha', 'gamma'),
}
_TWINS = ('demand_twin', 'xor_twin')


class _Episode:
    """Host-owned bindings, tariff journal, public projection and wire telemetry."""

    _check_sentinel = DomainAdapter._check_sentinel
    _contradicts = DomainAdapter._contradicts

    def __init__(self, spec: FamilySpec, *, allow_sensor_patch: bool = True):
        if type(spec) is not FamilySpec or spec.domain != self.domain:
            raise SplitCustodyError("Wrong domain for this parent")
        self._spec = spec
        self.allow_sensor_patch = allow_sensor_patch
        self._paid_trials = {}
        self._receipts = []
        self.parse_errors = self.exec_errors = 0
        self.lift_attempted = self.lift_admitted = self.truncated = self.budget_exhausted = False
        self.immediate_valid = True
        self.activations = Counter()
        self._twin = spec.regime in _TWINS
        rng = Random(spec.alias_seed)
        clients = list(spec.obligations_spec)
        rng.shuffle(clients)
        self._obligations = tuple(clients)
        self._probes = {}
        probe_keys = {}
        for index, (kind, inputs) in enumerate(self._menu()):
            name = _alias('p', rng, self._probes)
            if kind == 'bit':
                key = f'bit{index}'
            elif kind == 'trial':
                key = self.probe_names[index]
            else:
                key = kind if inputs else 'zero'
            probe_keys[name] = 'probe.' + key
            price = spec.tariffs.price(probe_keys[name], self.domain)
            self._probes[name] = PublicProbe(name, kind, inputs, price)
        self._menu_order = list(self._probes.values())
        rng.shuffle(self._menu_order)
        registry = DomainVerifiers(
            self.domain, self.obligations, self._run_probe, self._decode, self._contradicts,
            self._gate, self._delivery, self._find_counterexample,
        )
        self.kernel = _LiveKernel(
            self._nodes(), self.tariffs, rng=rng, probe_keys=probe_keys,
            budget=spec.budget, domain=self.domain,
            registry=registry, manifest_digest=canonical_semantic_signature(spec),
        )
        self._seal = self.kernel.journal._episode
        self._targets = {o.obligation_id: self._target(o) for o in self.obligations}
        self._sentinels = frozenset(o.obligation_id for o in self.obligations
                                    if o.untouched_sentinel and self._target(o) in self.kernel.grounded)

    @property
    def spec(self):
        return self._spec

    @property
    def split(self):
        return self.spec.split

    @property
    def lambda_c(self):
        return self.spec.lambda_c

    @property
    def tariffs(self):
        return self.spec.tariffs

    @property
    def obligations(self):
        return self._obligations

    frozen_obligations = obligations

    def handle(self, key):
        return self.kernel._aliases[key]

    def _target(self, o):
        if self._twin:
            return self.kernel._spine[int(o.obligation_id == 'b')]
        if self.domain == 'D3':
            return 'law.zero_lag' if o.untouched_sentinel else 'forecast'
        return o.query[0]

    def _menu(self):
        p = self.spec.params
        if self._twin:
            return tuple(('bit', (p['stimulus'], i)) for i in range(2))
        if self.domain == 'D1':
            return ('quote', 0), ('quote', p['probe_amt']), ('audit', p['audit_amt'])
        if self.domain == 'D2':
            return ('poly', 0), ('poly', p['n_query']), ('sort', p['records'])
        return tuple(('trial', inputs) for inputs in trial_inputs(p))

    def _signal(self, world, index):
        """Two independent binary interventions, calibrated over the four worlds."""
        p = self.spec.params
        bit = ((world ^ p['mask']) >> (1 - index)) & 1
        n = p['stimulus'] + index
        if self.domain == 'D1':
            return int(n * (p['scale'] if bit else 1) != n)
        if self.domain == 'D2':
            return int(n*n + p['c']**2 + (1-bit)*2*p['c']*n != (n+p['c'])**2)
        nominal = p['alpha'] * n*n + p['gamma'] * p['action']
        return int(nominal + bit * n != nominal)

    def decision_family(self):
        """Host-only finite calibration of the same measurements used by the kernel."""
        if not self._twin:
            raise ValueError("No binary contract")
        vectors = tuple(tuple(self._signal(w, i) for w in range(4)) for i in range(2))
        tests = {p.handle: vectors[p.inputs[1]] for p in self._menu_order}
        parity = tuple(x ^ y for x, y in zip(*vectors))
        clients = tuple((parity if o.query[0] == 'parity' else vectors[o.query[1]], o.weight)
                        for o in self.obligations)
        return DecisionFamily(clients, tests, (F(1, 4),) * 4)

    def _run_probe(self, query):
        if query.arguments or query.name not in self._probes:
            raise ValueError("Probe outside the public menu")
        probe = self._probes[query.name]
        if self._twin:
            return self._signal(self.spec.params['world'], probe.inputs[1])
        observed = self._read(probe.kind, probe.inputs)
        if probe.kind == 'audit':
            # Independent telemetry noise never enters the archive contract.
            return observed, self.spec.params['noise']
        return observed

    def _decode(self, key, witness):
        if self._twin:
            raise ValueError("No refutable contract on a binary task")
        return self.decode_witness(key, witness)

    def _gate(self, original, candidate, witnesses, obligations, probes):
        if self._twin:
            return False
        if self.domain != 'D3':
            # A contradictory measurement quarantines the certificate immediately.
            # Its explicit paid replay is a separate admission requirement.
            handle = self.handle(original.node_id)
            if not probes or not any(r.verb is V.REFUTE and r.handle == handle and r.accepted
                                     for r in self._receipts):
                return False
        return self._verify_lift(original, candidate, witnesses, obligations, probes)

    def _delivery(self, node, delivery):
        if self._targets.get(delivery.obligation_id) != node.node_id:
            return False
        if self._twin:
            contract = self.decision_family()
            row = next(i for i, o in enumerate(self.obligations)
                       if o.obligation_id == delivery.obligation_id)
            return (type(delivery.value) is int and
                    delivery.value == contract.clients[row][0][self.spec.params['world']])
        return self._verify_delivery(node, delivery)

    def public_state(self) -> PublicEpisodeState:
        k = self.kernel
        page = k.frontier()
        frontier = []
        for record in page.records:
            handle, version, _, parent = record.split()
            role = _ROLES.get(k._handles[handle], 'helper')
            frontier.append(PublicNode(handle, role, parent[2:], int(version[1:])))
        clients = tuple(PublicClient(
            o.obligation_id, o.weight,
            o.query if self.domain == 'D3' or self._twin else o.query[1],
            self.handle(self._targets[o.obligation_id]), o.untouched_sentinel,
        ) for o in self.obligations)
        targets = {role: self.handle(key) for key, role in _ROLES.items()
                   if key in k.nodes and role in ('primary', 'law', 'sensor', 'sort', 'poly')}
        # Publish the price of each possible direct fetch without diagnostic status.
        prices = {}
        handles = {*targets.values(), *(o.target_handle for o in clients)}
        for handle in handles:
            key = k._handles[handle]
            offset = k._spine.index(key)
            misses = set(k._spine[offset:offset+6]) - k._visible if key not in k._visible else ()
            prices[handle] = len(misses) * self.tariffs.price('tree_miss', self.domain)
        return PublicEpisodeState(
            self.domain, FrozenMap({key: self.spec.params[key] for key in _NOMINAL[self.domain]}),
            clients, tuple(self._menu_order), tuple(frontier), FrozenMap(targets), FrozenMap(prices),
            frozenset(map(self.handle, k._exposed)), tuple(self._receipts),
            k.remaining_budget, self.tariffs, self.lambda_c, self.allow_sensor_patch,
        )

    observe = public_state

    def step_wire(self, text: str):
        """One action per turn. Failed parses and executions remain scoreable."""
        if self.kernel.state is not EpisodeState.ACTIVE:
            raise RuntimeError("Episode is sealed")
        try:
            if not isinstance(text, str) or token_count(text) > 384:
                raise ValueError("Invalid or oversized wire action")
            action, = parse_wire_actions(text)
        except ValueError:
            self.parse_errors += 1
            self.immediate_valid = False
            raise
        verb = action.verb
        self.activations[verb.value] += 1
        self.lift_attempted |= verb is V.AUFHEBUNG_LIFT
        handle = action.payload.name if verb is V.PROBE else (action.target_id or '-')
        before = self.kernel.journal.spent
        ok, observation = False, None
        try:
            result = self.kernel.execute(action)
            ok = result is not False or verb is V.COMMIT
            if verb is V.PROBE:
                observation = result
            if verb is V.AUFHEBUNG_LIFT and ok:
                self.lift_admitted = True
            if verb is V.COMMIT and not result:
                self.immediate_valid = False
            return result
        except BudgetExceeded:
            self.budget_exhausted = True
            raise
        finally:
            if not ok:
                self.exec_errors += 1
                self.immediate_valid = False
            self._receipts.append(PublicReceipt(
                verb, handle, observation, self.kernel.journal.spent - before, ok))


class ParametricD1Episode(D1Host, _Episode):
    domain = 'D1'


class ParametricD2Episode(D2Host, _Episode):
    domain = 'D2'


class ParametricD3Episode(D3Host, _Episode):
    domain = 'D3'


def make_episode(spec: FamilySpec, *, allow_sensor_patch=True):
    cls = {'D1': ParametricD1Episode, 'D2': ParametricD2Episode, 'D3': ParametricD3Episode}
    return cls[spec.domain](spec, allow_sensor_patch=allow_sensor_patch)


def run_episode(episode, policy=None, *, max_turns=24, tokenizer=None,
                prefix=(), on_turn=None, check_rebuild=False):
    """Host driver. Neither the policy nor the optional recorder sees the host."""
    policy = PublicReferenceSolver() if policy is None else policy
    prefix = iter(prefix)
    for _ in range(max_turns):
        if episode.kernel.state is not EpisodeState.ACTIVE:
            break
        state = episode.public_state()
        action = next(prefix, None)
        student = action is not None
        if not student:
            action = policy(state)
        messages, text, lengths = serialize_turn(state, action, tokenizer)
        try:
            episode.step_wire(text)
        except (ValueError, PermissionError, KeyError):
            break
        if on_turn is not None:
            on_turn(messages, text, lengths, student)
        if check_rebuild and not episode.kernel.full_rebuild_verify():
            raise RuntimeError("Incremental verification diverged from the journal")
    else:
        if episode.kernel.state is EpisodeState.ACTIVE:
            episode.truncated = True
    return score_sealed_episode(episode)


@dataclass(frozen=True)
class EpisodeOutcome:
    state: EpisodeState
    utilities: FrozenMap
    delivery_accuracy: F
    net_utility: F
    total_cost: F
    violations: FrozenMap
    mechanism_activations: FrozenMap
    parse_ok: bool
    exec_ok: bool
    lift_attempted: bool
    lift_admitted: bool
    immediate_valid: bool
    truncated: bool
    budget_exhausted: bool


def score_sealed_episode(episode: _Episode) -> EpisodeOutcome:
    """Score only delivered, host-verified obligations.

    Coverage requires at least one non-sentinel delivery or a justified abstention.
    Commits must deliver every originally grounded sentinel. Other outcomes
    incur collateral harm only when a sentinel loses its grounding.
    A partial commit counts each rejected delivery once. Execution failures and
    rejected evidence are counted independently, including failures before billing.
    """
    k = episode.kernel
    if (k.journal._episode is not episode._seal or k.tariffs != episode.tariffs
            or episode._seal.manifest_digest != canonical_semantic_signature(episode.spec)
            or k._registry.obligations != episode.obligations):
        raise SplitCustodyError("Detached episode or changed accounting")
    cost = k.journal.reconstructed_tariff_spend(episode.tariffs)
    if cost != k.journal.total_spend:
        raise SplitCustodyError("Ledger mismatch")
    failed = episode.truncated or episode.budget_exhausted or bool(episode.parse_errors)
    committed = k.state is EpisodeState.SEALED_COMMITTED
    delivered = set(k.deployed) if committed and not failed else set()
    utilities = {o.obligation_id: F(int(o.obligation_id in delivered)) for o in episode.obligations}
    accuracy = sum(o.weight * utilities[o.obligation_id] for o in episode.obligations) / sum(
        o.weight for o in episode.obligations)
    unresolved = (episode.spec.regime == 'confounded' or
                  (episode.spec.regime == 'sensor_shift' and not episode.allow_sensor_patch))
    covered = bool(delivered - episode._sentinels) or (
        not failed and unresolved and k.state is EpisodeState.SEALED_ABSTAINED)
    unsupported = episode.parse_errors + episode.exec_errors
    if committed:
        unsupported += len(utilities) - len(k.deployed)
        collateral_harm = not episode._sentinels <= delivered
    else:
        collateral_harm = any(episode._targets[s] not in k.grounded for s in episode._sentinels)
    violations = FrozenMap({
        'collateral_harm': F(int(collateral_harm)),
        'unsupported_attempts': F(unsupported),
        'coverage_deficit': F(int(not covered)),
    })
    exec_ok = (episode.parse_errors == 0 and episode.exec_errors == 0
               and sum(episode.activations.values()) > 0)
    return EpisodeOutcome(
        k.state, FrozenMap(utilities), accuracy, accuracy - episode.lambda_c * cost, cost,
        violations, FrozenMap({v.value: episode.activations[v.value] for v in V}),
        not episode.parse_errors, exec_ok, episode.lift_attempted,
        episode.lift_admitted, episode.immediate_valid and not failed and
        k.state is not EpisodeState.ACTIVE, episode.truncated, episode.budget_exhausted,
    )
