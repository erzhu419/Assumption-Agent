"""The complete actor interface. No episode, verifier, or world references."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F

from .kernel import token_count
from .types import ActionVerb, FrozenMap, ProbeQuery, TariffTable, WireAction, format_wire_action


@dataclass(frozen=True)
class PublicClient:
    obligation_id: str
    weight: F
    query: object
    target_handle: str
    sentinel: bool


@dataclass(frozen=True)
class PublicProbe:
    handle: str
    kind: str
    inputs: object
    price: F

    @property
    def query(self):
        return ProbeQuery(self.handle)

    def action(self):
        return WireAction(ActionVerb.PROBE, payload=self.query)


@dataclass(frozen=True)
class PublicNode:
    handle: str
    role: str
    parent: str
    version: int


@dataclass(frozen=True)
class PublicReceipt:
    verb: ActionVerb
    handle: str
    value: object
    cost: F
    accepted: bool


@dataclass(frozen=True)
class PublicEpisodeState:
    domain: str
    nominal: FrozenMap
    obligations: tuple[PublicClient, ...]
    probes: tuple[PublicProbe, ...]
    frontier: tuple[PublicNode, ...]
    targets: FrozenMap  # static role -> routable handle
    route_costs: FrozenMap
    exposed: frozenset[str]
    receipts: tuple[PublicReceipt, ...]
    remaining_budget: F
    tariffs: TariffTable
    lambda_c: F
    allow_sensor_patch: bool

    def price(self, name):
        return self.tariffs.price(name, self.domain)

    def observed(self, probe):
        for receipt in reversed(self.receipts):
            if (receipt.accepted and receipt.verb is ActionVerb.PROBE
                    and receipt.handle == probe.handle):
                return receipt.value
        return None


def _short(value):
    if isinstance(value, tuple):
        if value and isinstance(value[0], tuple) and isinstance(value[0][-1], str):
            return ','.join(f'{key}{label}' for key, label in value)
        return ','.join(map(_short, value))
    return str(value)


def _formula(state):
    p = state.nominal
    if state.domain == 'D1':
        return (f"unit={p['legacy_unit']}|{p['shifted_unit']} amount"
                f" -//{p['disc_div']} +//{p['tax_div']} -//{p['credit_div']} return=-net audit%{p['audit_mod']}")
    if state.domain == 'D2':
        return f"square.increment=(n+{p['c']})^2 stable(key,rank)"
    patch = int(state.allow_sensor_patch)
    return f"{p['alpha']}*x^2+{p['gamma']}*a lag=x-prev_x sensorPatch={patch}"


_GRAMMAR = (
    '<v>{JSON}</v> T=target_id\n'
    '<route_tree>T <assume>T,claim <probe>query.name <refute>T,witness.version\n'
    '<invalidate_blanket>T <aufhebung_lift>T,mode,artifact '
    '<commit>deliveries[T,obligation_id,value] <abstain>{}'
)
_RATES = ('probe', 'tree_miss', 'verify', 'rebuild', 'schema_lift', 'abstain')
_VERBS = dict(zip(ActionVerb, ('route', 'assume', 'probe', 'refute', 'blanket', 'lift', 'commit', 'abstain')))


def _menu(probe, default):
    field = {'quote': 'amount', 'audit': 'audit', 'poly': 'n', 'sort': 'records',
             'trial': '', 'bit': 'bit'}[probe.kind]
    price = '' if probe.price == default else f'@{probe.price}'
    return f'{probe.handle}{price}:{field + "=" if field else ""}{_short(probe.inputs)}'


def prompt_sections(state: PublicEpisodeState, tokenizer=None) -> tuple[str, str, str]:
    """Serialize exact numbers and all paid observations, with no clipping."""
    if type(state) is not PublicEpisodeState:
        raise TypeError("A public episode state is required")
    rates = ','.join(str(state.price(k)) for k in _RATES)
    header = (f'{state.domain} L={state.lambda_c} B={state.remaining_budget} '
              f'probe/tree/verify/rebuild/lift/abs={rates}\n{_formula(state)}\n{_GRAMMAR}\n')

    def client(o):
        fetch = '' if o.target_handle in state.exposed else f'!{state.route_costs[o.target_handle]}'
        mark = '*' if o.sentinel else ''
        return f'{o.obligation_id}{mark}:{o.weight}@{o.target_handle}{fetch}({_short(o.query)})'

    clients = ' '.join(map(client, state.obligations))
    nodes = [f'{n.handle} v{n.version} role={n.role} p={n.parent}' for n in state.frontier]
    visible = {n.handle for n in state.frontier}
    routes = ' '.join(f'{r}={h}!{state.route_costs[h]}' for r, h in state.targets.items()
                      if h not in visible)
    label = '(prev_x,x,a)' if state.probes[0].kind == 'trial' else ''
    menu = ' '.join(_menu(q, state.price('probe')) for q in state.probes)
    frontier = '\n'.join(line for line in (clients, *nodes, routes, label + menu) if line) + '\n'
    history, seen = [], {}
    for row in state.receipts:
        result = _short(row.value) if row.verb is ActionVerb.PROBE and row.accepted else (
            'ok' if row.accepted else 'fail')
        line = f'{_VERBS[row.verb]} {row.handle}={result}@{row.cost}'
        if line in seen:
            history.append(f'#{seen[line]}')
        else:
            seen[line] = len(history) + 1
            history.append(line)
    receipts = '\n'.join(history)
    sections = header, frontier, receipts
    for part, bound in zip(sections, (352, 384, 416)):
        if token_count(part, tokenizer) > bound:
            raise ValueError(f"Prompt section exceeds {bound} tokens")
    if token_count(''.join(sections), tokenizer) > 1152:
        raise ValueError("Prefix exceeds 1152 tokens")
    return sections


def serialize_episode_prompt(state: PublicEpisodeState, tokenizer=None) -> str:
    return ''.join(prompt_sections(state, tokenizer))


class TokenBudgetError(ValueError):
    """A public prompt or actor action violates the locked turn budget."""


def _encode(tokenizer, text):
    if tokenizer is None:
        return tuple(text.encode('utf-8'))
    return tuple(tokenizer.encode(text, add_special_tokens=False))


def encode_prompt(tokenizer, messages):
    """Render exactly the prefix used by cached generation."""
    if getattr(tokenizer, 'chat_template', None):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = '\n'.join(m['content'] for m in messages)
    ids = _encode(tokenizer, text)
    if not 0 < len(ids) <= 1152:
        raise TokenBudgetError(f"Prefix violates token budget (expected 1–1152, got {len(ids)})")
    return text, ids


def validate_turn_tokens(prefix_ids, actor_ids):
    prefix, actor = len(prefix_ids), len(actor_ids)
    if not 0 < prefix <= 1152 or not 0 < actor <= 384 or prefix + actor > 1536:
        raise TokenBudgetError(f"Invalid turn token budget ({prefix}, {actor}, {prefix + actor})")


def encode_turn(tokenizer, messages, wire):
    """Encode a fixed continuation without Qwen's completed-turn reasoning envelope."""
    _, prefix = encode_prompt(tokenizer, messages)
    actor = _encode(tokenizer, wire)
    if not wire or not actor:
        raise TokenBudgetError("Empty wire action has no actor tokens")
    eos = getattr(tokenizer, 'eos_token_id', None)
    if eos is not None and actor[-1] != eos:
        actor += (eos,)
    validate_turn_tokens(prefix, actor)
    return prefix, actor


def serialize_turn(state: PublicEpisodeState, action: WireAction | str, tokenizer=None):
    prompt = serialize_episode_prompt(state, tokenizer)
    wire = action if isinstance(action, str) else format_wire_action(action, compact=True)
    messages = [{'role': 'user', 'content': prompt}]
    prefix, actor = encode_turn(tokenizer, messages, wire)
    return messages, wire, {'prefix_tokens': len(prefix), 'actor_tokens': len(actor),
                            'total_tokens': len(prefix) + len(actor)}
