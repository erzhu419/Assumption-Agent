"""Turn 20 Q2 wire types, fixture substreams and comparison dependencies."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, fields, replace
from fractions import Fraction
from itertools import product

from hegel_dual.core.schema import (
    EPISODE_BUDGET_CAP,
    canonical_json,
    canonical_semantic_hash as canonical_sha256,
)

Q2_SCHEMA_VERSION = "hegel_dual.q2.v2_8"
OFFICIAL_SEED_EXECUTION_AUTHORIZED = False
OFFICIAL_MATERIALIZATION_AUTHORIZED = False
STUDY_RUN_AUTHORIZED = False
V2_7_DRAFT_SHA256 = "00a187f860c574a003391f8d1cd7e8b6115c6f7538e543d0faa8109d92e34e0a"
V2_8_ADDENDUM_SHA256 = "c8fda509e9cde78af264e77340a2457b6a80370b18c244a434ca117b6a2845ce"
TURN20_RULING_SHA256 = "42a066271500897c053d65506ed4663d128b8550559000b661ec80abb75a8a2e"
TURN20_CHECKER_SHA256 = "5ba312f446c7ea98139accc4769be4a849f32c21ee58bfdd34d3b4b3b2c679f7"

FORMALISMS = ("M-FSM", "M-CFG")
ADVICE_VIEWS = ("Valid", "Scope", "Corrupt", "None")
PRIOR_CONDITIONS = ("Aligned", "Withheld", "Permuted")
REPRESENTATION_CONDITIONS = (
    "Paid-Enlarged", "Fixed-Old", "Failed-Sham", "Enlarged-From-Start",
)
SCHEDULES = ("Recursive", "Open-Loop")
MASKS = (1, 0)
CONTROL_WORLD_ROLES = (
    "ROUTINE", "CHANGED_INTERFACE", "COMPOSED_GUARD", "NO_TRANSFER",
    "NO_ENLARGEMENT", "CORRUPT_PRIOR", "ANSWER_CODED_TRAP", "STALE_REVOCATION",
)


def _require_fixture(namespace: str) -> None:
    if type(namespace) is not str or namespace != "fixture":
        raise PermissionError("Q2 is restricted to the fixture namespace")


def _require_canonical_str(value: str, field_name: str) -> None:
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"invalid {field_name}")
    value.encode("utf-8", errors="strict")


def _require_int(value: int, minimum: int, maximum: int) -> None:
    if type(value) is not int or not minimum <= value <= maximum or value > 2**63 - 1:
        raise ValueError("expected a bounded native integer")


def _require_tuple(values: tuple, length: int | None = None) -> None:
    if type(values) is not tuple or (length is not None and len(values) != length):
        raise ValueError("expected immutable tuple of the specified size")


def _labels(**values: str) -> None:
    for name, value in values.items():
        _require_canonical_str(value, name)


def _require_digest(value: str) -> None:
    if type(value) is not str or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("expected SHA-256 digest")


def derive_substream_seed(
    *, master_seed: str, namespace: str, formalism: str, group: str, family: str,
    stage: str, slot: str, purpose: str, version: str = Q2_SCHEMA_VERSION,
) -> str:
    """Hash length-framed UTF-8 labels. Exogenous keys are independent of policy calls."""
    _require_fixture(namespace)
    _labels(version=version, formalism=formalism, group=group, family=family,
            stage=stage, slot=slot, purpose=purpose, master_seed=master_seed)
    if formalism not in FORMALISMS or not purpose.startswith(("exo:", "policy:")):
        raise ValueError("unknown formalism or substream purpose")
    if purpose.startswith("policy:"):
        parts = purpose.split(":")
        if len(parts) != 3:
            raise ValueError("expected policy:<arm_id>:<step_key>")
        _labels(arm_id=parts[1], step_key=parts[2])
    else:
        _require_canonical_str(purpose[4:], "exogenous purpose")
    values = (namespace, version, formalism, group, family, stage, slot, purpose, master_seed)
    frames = (value.encode("utf-8") for value in values)
    return hashlib.sha256(b"|".join(f"{len(b)}:".encode() + b for b in frames)).hexdigest()


def _indices(values: tuple[int, ...], size: int, *, ordered: bool = False) -> None:
    _require_tuple(values)
    seen = set()
    previous = -1
    for value in values:
        _require_int(value, 0, size - 1)
        if value in seen or (ordered and value <= previous):
            raise ValueError("duplicate or out-of-order index")
        seen.add(value)
        previous = value


def _presentation_order(*, master_seed: str, namespace: str, formalism: str, group: str) -> tuple[int, ...]:
    """Unrank one of the 8! - 1 noncanonical orders without inspecting any root."""
    _require_fixture(namespace)
    seed = derive_substream_seed(master_seed=master_seed, namespace=namespace, formalism=formalism,
                                group=group, family="Eval/bases", stage="Eval", slot="bases",
                                purpose="exo:presentation_order")
    remaining = list(range(len(CONTROL_WORLD_ROLES)))
    rank = 1 + int(seed, 16) % (math.factorial(len(remaining)) - 1)
    order = []
    while remaining:
        index, rank = divmod(rank, math.factorial(len(remaining) - 1))
        order.append(remaining.pop(index))
    return tuple(order)


@dataclass(frozen=True, slots=True)
class MFSMInstance:
    instance_id: str
    state_bits: int
    input_bits: int
    init_states: tuple[int, ...]
    bad_states: tuple[int, ...]
    transitions: tuple[tuple[int, int, int, int], ...]
    observables: tuple[int, ...]
    version_tag: str
    family_id: str

    def __post_init__(self) -> None:
        _labels(instance_id=self.instance_id, version_tag=self.version_tag, family_id=self.family_id)
        _require_int(self.state_bits, 4, 8)
        _require_int(self.input_bits, 2, 2)
        size = 1 << self.state_bits
        _indices(self.init_states, size, ordered=True)
        if not self.init_states:
            raise ValueError("missing initialized state")
        _indices(self.bad_states, size, ordered=True)
        _indices(self.observables, self.state_bits, ordered=True)
        _require_tuple(self.transitions, size)
        for row in self.transitions:
            _require_tuple(row, 4)
            for state in row:
                _require_int(state, 0, size - 1)


@dataclass(frozen=True, slots=True)
class MCFGHardTable:
    table_id: str
    scope: tuple[int, ...]
    forbidden_tuples: tuple[tuple[int, ...], ...]

    def __post_init__(self, *, option_domains: tuple[int, ...] = (4,) * 8, charge=None) -> None:
        """A containing instance supplies the actual domains for the same cell pass."""
        _require_tuple(self.scope)
        if charge is not None:
            charge("typed table", "tuple_inspect", 1 + len(self.scope))
        _require_canonical_str(self.table_id, "table_id")
        _indices(self.scope, len(option_domains))
        _require_int(len(self.scope), 1, 4)
        _require_tuple(self.forbidden_tuples)
        previous = None
        for row in self.forbidden_tuples:
            if charge is not None:
                charge("typed table", "tuple_inspect", 1)
            _require_tuple(row, len(self.scope))
            increasing = previous is None
            for j, (option, value) in enumerate(zip(self.scope, row)):
                if charge is not None:
                    charge("typed table", "tuple_inspect", 1)
                _require_int(value, 0, option_domains[option] - 1)
                if not increasing and value != previous[j]:
                    if value < previous[j]:
                        raise ValueError("forbidden tuples must be sorted and unique")
                    increasing = True
            if not increasing:
                raise ValueError("forbidden tuples must be sorted and unique")
            previous = row


@dataclass(frozen=True, slots=True)
class MCFGInstance:
    instance_id: str
    option_domains: tuple[int, ...]
    defaults: tuple[int, ...]
    visible_options: tuple[int, ...]
    request_pins: tuple[tuple[int, int], ...]
    hard_tables: tuple[MCFGHardTable, ...]
    version_tag: str
    family_id: str

    def __post_init__(self, *, charge=None) -> None:
        if charge is not None:
            charge("typed header", "map_check", 3)
        _labels(instance_id=self.instance_id, version_tag=self.version_tag, family_id=self.family_id)
        domains = self.option_domains
        _require_tuple(domains)
        n = len(domains)
        _require_int(n, 4, 8)
        _require_tuple(self.defaults, n)
        for size, default in zip(domains, self.defaults):
            if charge is not None:
                charge("typed header", "map_check", 2)
            _require_int(size, 2, 4)
            _require_int(default, 0, size - 1)
        _require_tuple(self.visible_options)
        if charge is not None and self.visible_options:
            charge("typed header", "map_check", len(self.visible_options))
        _indices(self.visible_options, n)
        _require_tuple(self.request_pins)
        pinned = set()
        for pin in self.request_pins:
            if charge is not None:
                charge("typed header", "map_check", 3)
            _require_tuple(pin, 2)
            option, value = pin
            _require_int(option, 0, n - 1)
            _require_int(value, 0, domains[option] - 1)
            if option in pinned:
                raise ValueError("an option can have only one request pin")
            pinned.add(option)
        _require_tuple(self.hard_tables)
        _require_int(len(self.hard_tables), 0, 24)
        table_ids = set()
        for table in self.hard_tables:
            if type(table) is not MCFGHardTable:
                raise ValueError("expected a typed hard table")
            table.__post_init__(option_domains=domains, charge=charge)
            if table.table_id in table_ids:
                raise ValueError("duplicate table ID")
            table_ids.add(table.table_id)


def semantic_instance_digest(instance: MFSMInstance | MCFGInstance) -> str:
    """Identify a problem independently of names, versions and table presentation."""
    if type(instance) is MFSMInstance:
        instance.__post_init__()
        return canonical_sha256((instance.state_bits, instance.init_states, instance.bad_states,
                                 instance.transitions, instance.observables))
    if type(instance) is not MCFGInstance:
        raise ValueError("expected a Q2 instance")
    instance.__post_init__()
    # Each ban is a conjunction of option/value pairs. Sorting each row
    # and taking their union also handles reordered, split or repeated tables.
    bans = {tuple(sorted(zip(table.scope, row))) for table in instance.hard_tables
            for row in table.forbidden_tuples}
    return canonical_sha256((instance.option_domains, instance.defaults, sorted(instance.visible_options),
                             sorted(instance.request_pins), sorted(bans)))


def _require_opaque_tables(instance: MCFGInstance) -> None:
    tables = instance.hard_tables
    if {t.table_id for t in tables} != {f"t{i}" for i in range(len(tables))}:
        raise ValueError("expected opaque fixture table IDs")


@dataclass(frozen=True, slots=True)
class PaidProbeReceipt:
    menu_id: str
    episode_id: str
    trace_event_sha256: str
    action_op: str
    charged: int
    semantic_source_digest: str
    semantic_target_digest: str
    reply: str
    o1_o5_verified: bool

    def __post_init__(self) -> None:
        _labels(menu_id=self.menu_id, episode_id=self.episode_id, action_op=self.action_op,
                reply=self.reply)
        _require_int(self.charged, 2, 2)
        for digest in (self.trace_event_sha256, self.semantic_source_digest, self.semantic_target_digest):
            _require_digest(digest)
        if (self.action_op != "REQUEST_PROBE" or type(self.o1_o5_verified) is not bool
                or self.reply not in ("PRESERVED", "COUNTEREXAMPLE", "UNKNOWN", "ERASED")):
            raise ValueError("invalid paid probe receipt")


@dataclass(frozen=True, slots=True)
class PermutationStratum:
    formalism: str
    fold_id: int
    group_id: str
    stratum_id: str
    conditioning_signature: str
    menu_ids: tuple[str, ...]
    linked_menu_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _labels(formalism=self.formalism, group_id=self.group_id, stratum_id=self.stratum_id,
                conditioning_signature=self.conditioning_signature)
        _require_int(self.fold_id, 1, 6)
        if self.formalism not in FORMALISMS or self.group_id != f"G{self.fold_id - 1}":
            raise ValueError("invalid suite or fold/group binding")
        for ids in (self.menu_ids, self.linked_menu_ids):
            _require_tuple(ids)
            for name in ids:
                _require_canonical_str(name, "menu_id")
            if len(set(ids)) != len(ids):
                raise ValueError("duplicate menu ID")
        if not self.linked_menu_ids or not set(self.linked_menu_ids) < set(self.menu_ids):
            raise ValueError("linked menus must be a nonempty proper subset")

    @property
    def effective_orbit_size(self) -> int:
        return math.comb(len(self.menu_ids), len(self.linked_menu_ids))


@dataclass(frozen=True, slots=True)
class TwoWorldPair:
    pair_id: str
    formalism: str
    fold_id: int
    shared_prefix_digest: str
    hidden_param_id: str
    menu_id: str
    world_positive_id: str
    world_negative_id: str
    world_positive_reply: str
    world_negative_reply: str
    eval_roots_digest: str
    positive_instance: MFSMInstance | MCFGInstance
    negative_instance: MFSMInstance | MCFGInstance
    positive_world_digest: str
    negative_world_digest: str

    def __post_init__(self) -> None:
        _labels(pair_id=self.pair_id, formalism=self.formalism, hidden_param_id=self.hidden_param_id,
                menu_id=self.menu_id, world_positive_id=self.world_positive_id,
                world_negative_id=self.world_negative_id, world_positive_reply=self.world_positive_reply,
                world_negative_reply=self.world_negative_reply)
        _require_int(self.fold_id, 1, 6)
        for digest in (self.shared_prefix_digest, self.eval_roots_digest,
                       self.positive_world_digest, self.negative_world_digest):
            _require_digest(digest)
        if (self.fold_id not in (1, 4) or self.world_positive_id == self.world_negative_id
                or self.world_positive_reply != "PRESERVED"
                or self.world_negative_reply != "COUNTEREXAMPLE"):
            raise ValueError("invalid two-world intervention")
        kind = {"M-FSM": MFSMInstance, "M-CFG": MCFGInstance}.get(self.formalism)
        pos, neg = self.positive_instance, self.negative_instance
        if type(pos) is not kind or type(neg) is not kind:
            raise ValueError("world types disagree with formalism")
        pos.__post_init__()
        neg.__post_init__()
        if (canonical_sha256(pos) != self.positive_world_digest
                or canonical_sha256(neg) != self.negative_world_digest):
            raise ValueError("world digest mismatch")
        # Rebuild the only lawful contrary world, including the original
        # endpoint identity. A fresh receipt cannot authorize another edit.
        if kind is MFSMInstance:
            row, *rest = pos.transitions
            # Bit 3 is the low bit of the lifted parity coordinate.
            expected = replace(pos, transitions=((row[0] ^ 8, *row[1:]), *rest))
            if self.hidden_param_id != "step[0][0]" or neg != expected:
                raise ValueError("expected exactly the step[0][0] parity flip")
        else:
            _require_opaque_tables(pos)
            closing = [t for t in pos.hard_tables if t.scope == (3, 0)]
            if len(closing) != 1 or closing[0].table_id != self.hidden_param_id:
                raise ValueError("invalid closing-edge binding")
            edge = closing[0]
            domain = product(range(pos.option_domains[3]), range(pos.option_domains[0]))
            complement = tuple(row for row in domain if row not in edge.forbidden_tuples)
            if not complement or not edge.forbidden_tuples:
                raise ValueError("degenerate closing edge")
            opposite = replace(edge, forbidden_tuples=complement)
            tables = tuple(opposite if t is edge else t for t in pos.hard_tables)
            if neg != replace(pos, hard_tables=tables):
                raise ValueError("expected the exact closing-edge complement")


@dataclass(frozen=True, slots=True)
class Q2ExposureRecord:
    ledger_id: str
    study_track: str
    suite: str
    item_id: str
    exposure_kind: str
    exposed_at_stage: str
    viewer: str
    eligible_for_future_confirmation: bool = False

    def __post_init__(self) -> None:
        _labels(ledger_id=self.ledger_id, study_track=self.study_track, suite=self.suite,
                item_id=self.item_id, exposure_kind=self.exposure_kind,
                exposed_at_stage=self.exposed_at_stage, viewer=self.viewer)
        if (self.study_track != "Q2" or self.suite not in FORMALISMS
                or self.viewer not in ("LEARNER", "EVALUATOR", "FIXTURE_TEST")
                or self.eligible_for_future_confirmation is not False):
            raise ValueError("invalid or confirmation-eligible Q2 exposure")

    def canonical_json(self) -> str:
        self.__post_init__()
        return canonical_json(self)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Q2ExposureLedger:
    """Immutable append-order prefixes. Every exported prefix is rechecked."""

    records: tuple[Q2ExposureRecord, ...] = ()

    def __post_init__(self) -> None:
        _require_tuple(self.records)
        for record in self.records:
            if type(record) is not Q2ExposureRecord:
                raise ValueError("expected a Q2 exposure record")
            record.__post_init__()
            if record.ledger_id != self.records[0].ledger_id:
                raise ValueError("mixed ledger IDs")

    def append(self, record: Q2ExposureRecord) -> Q2ExposureLedger:
        _require_tuple(self.records)
        return Q2ExposureLedger(self.records + (record,))

    def canonical_json(self) -> str:
        self.__post_init__()
        return canonical_json(self.records)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ExposureCommitment:
    ledger_id: str
    suite: str
    expected_record_count: int
    ledger_sha256: str
    permutation_seed_digests: tuple[tuple[int, str], ...]
    suite_content_digest: str

    def __post_init__(self) -> None:
        _labels(ledger_id=self.ledger_id, suite=self.suite)
        if self.suite not in FORMALISMS:
            raise ValueError("invalid suite")
        _require_int(self.expected_record_count, 1, 2**63 - 1)
        _require_tuple(self.permutation_seed_digests, 2)
        for entry, fold in zip(self.permutation_seed_digests, (1, 4)):
            _require_tuple(entry, 2)
            _require_int(entry[0], fold, fold)
        for digest in (self.ledger_sha256, self.suite_content_digest,
                       *(d for _, d in self.permutation_seed_digests)):
            _require_digest(digest)


def _suite_content_digest(suite: dict) -> str:
    """Commit to the live fixture, including every blind and evaluator projection.

    The ordinary semantic wire drops transient keys and requires string keys.
    Preserve all keys here, including tuple-keyed O5 witnesses and integer
    folds. Type tags separate maps, records, byte prefixes and rationals.
    """
    def wire(value):
        if value is None or type(value) in (str, int, bool):
            return value
        if type(value) is tuple:
            return tuple(map(wire, value))
        if type(value) is dict:
            return {"map": tuple((wire(k), wire(v)) for k, v in sorted(value.items()))}
        if type(value) is bytes:
            return {"bytes": value.hex()}
        if type(value) is Fraction:
            return {"fraction": (value.numerator, value.denominator)}
        if type(value) in (MFSMInstance, MCFGInstance, MCFGHardTable, PermutationStratum, TwoWorldPair):
            return {type(value).__name__: {f.name: wire(getattr(value, f.name)) for f in fields(value)}}
        raise TypeError("unsupported fixture content")

    content = {k: v for k, v in suite.items() if k not in ("exposure_ledger", "exposure_commitment")}
    raw = json.dumps(wire(content), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


_RESERVE_STAGES = ("T1", "T2", "P1", "U1", "U2", "P2", "Cal", "Nested-Tuning")


def _reserve_key(stage):
    return {"Cal": "cal", "Nested-Tuning": "nested_tuning"}.get(stage, stage)


def _group_learner_view(group):
    """Only stage-local projections may enter the public schedule."""
    visible = {_reserve_key(s): group[_reserve_key(s)]["learner_view"] for s in _RESERVE_STAGES}
    visible["twins"] = {k: tuple(t["learner_view"] for t in group["twins"][k]) for k in ("I1", "R1")}
    for panel in ("d1_positions", "d2_menus", "bases", "stream_slots"):
        visible[panel] = tuple(item["learner_view"] for item in group[panel])
    return visible


def _matched_slots(bases):
    """Expose no fixed advice ordinal in the aggregate blind slot inventory."""
    return tuple(sorted((v for b in bases for v in b["views"]), key=lambda v: v["slot_id"]))


def _fixture_ledger(suite: dict, ledger_id: str) -> Q2ExposureLedger:
    """Reconstruct the complete ordered inventory without trusting recorded counts."""
    formalism = suite["formalism"]
    sealed = suite["evaluator_sealed"]
    records = []

    def log(item, stage, kind="FIXTURE"):
        records.append(Q2ExposureRecord(ledger_id, "Q2", formalism, item,
                                        kind, stage, "FIXTURE_TEST"))

    def log_root(root, stage, kind="FIXTURE"):
        if type(root) is not (MCFGInstance if formalism == "M-CFG" else MFSMInstance):
            raise ValueError("wrong fixture formalism")
        if formalism == "M-CFG":
            _require_opaque_tables(root)
        log(root.instance_id, stage, kind)

    def log_position(position, stage):
        if position["learner_view"]["instance"] != position["instance"]:
            raise ValueError("unbound visible root")
        log_root(position["instance"], stage)

    _require_tuple(suite["groups"], 6)
    _require_tuple(suite["strata"], 2)
    _require_tuple(sealed["two_world_pairs"], 2)
    for fold, group in enumerate(suite["groups"], 1):
        _require_int(group["fold_id"], fold, fold)
        if (group["group_id"] != f"G{fold - 1}" or group["learner_view"] != _group_learner_view(group)
                or suite["learner_view"]["groups"][fold - 1] != group["learner_view"]):
            raise ValueError("unbound group")
        log(group["group_id"], "setup", "GROUP")
        for panel in ("I1", "R1"):
            _require_tuple(group["twins"][panel], 10)
            for twin in group["twins"][panel]:
                if twin["learner_view"]["pair_id"] != twin["pair_id"]:
                    raise ValueError("unbound twin pair")
                log(twin["pair_id"], panel, "TWIN_PAIR")
                _require_tuple(twin["roots"], 2)
                for root in twin["roots"]:
                    log_root(root, panel)
        for stage in _RESERVE_STAGES:
            log_position(group[_reserve_key(stage)], stage)
        _require_tuple(group["d1_positions"], 20)
        for i, position in enumerate(group["d1_positions"]):
            if position["learner_view"]["pair_id"] != position["pair_id"]:
                raise ValueError("unbound D1 pair")
            if i % 2 == 0:
                log(position["pair_id"], "D1", "D1_PAIR")
            elif position["pair_id"] != group["d1_positions"][i - 1]["pair_id"]:
                raise ValueError("split D1 pair")
            log_position(position, "D1")
        _require_tuple(group["d2_menus"], 10)
        for menu in group["d2_menus"]:
            visible = menu["learner_view"]
            if (set(visible) != {"menu_id", "interface", "guard", "costs", "alternatives"}
                    or menu["source"] != group["d1_positions"][0]["instance"]
                    or menu["menu_id"] != visible["menu_id"]
                    or tuple((a["slot_id"], a["kind"]) for a in menu["alternatives"])
                    != visible["alternatives"]):
                raise ValueError("unbound menu")
            log(menu["menu_id"], "D2", "MENU")
            log_root(menu["target"], "D2")
            _require_tuple(menu["alternatives"], 2)
            for alternative in menu["alternatives"]:
                log(alternative["slot_id"], "D2", "MENU_ALTERNATIVE")
        _require_tuple(group["bases"], 8)
        log(canonical_sha256(group["evaluator_sealed"]["presentation_order"]),
            "Eval", "PRESENTATION_ORDER")
        for base in group["bases"]:
            if base["learner_view"] != dict(base_id=base["base_id"], instance=base["target"]):
                raise ValueError("unbound visible base")
            log(base["base_id"], "Eval", "BASE")
            log_root(base["source"], "Eval-source")
            log_root(base["target"], "Eval")
            log(base["evaluator_sealed"]["corrupt_certificate"]["certificate_id"],
                "C1", "CORRUPT_CERTIFICATE")
            _require_tuple(base["views"], 4)
            for view in base["views"]:
                if (view["instance"] != base["target"]
                        or view["learner_view"] != {k: view[k] for k in ("slot_id", "instance", "offer")}):
                    raise ValueError("unbound advice root")
                log(view["slot_id"], "Eval", "ADVICE_VIEW")
        _require_tuple(group["stream_slots"], 2)
        for slot in group["stream_slots"]:
            log_position(slot, "Stream")
        if fold in (1, 4):
            log(canonical_sha256(group["permutation_seeds"]), "permutation", "SUBSTREAM_COMMITMENT")
            index = (1, 4).index(fold)
            stratum = suite["strata"][index]
            pair = sealed["two_world_pairs"][index]
            evidence = sealed["pair_evidence"][pair.pair_id]
            pair.__post_init__()
            stratum.__post_init__()
            moving = tuple(m for m in group["d2_menus"] if m["movable"])
            linked = tuple(m for m in moving if m["evaluator_sealed"]["checked_neg_link"])
            if (pair.fold_id != fold or pair.formalism != formalism or stratum.fold_id != fold
                    or stratum.formalism != formalism or len(moving) != 5 or len(linked) != 2
                    or len({semantic_instance_digest(m["target"]) for m in linked}) != 2
                    or stratum.menu_ids != tuple(m["menu_id"] for m in moving)
                    or stratum.linked_menu_ids != tuple(m["menu_id"] for m in linked)
                    or evidence["positive_prefix"] != evidence["negative_prefix"]
                    or hashlib.sha256(evidence["positive_prefix"]).hexdigest() != pair.shared_prefix_digest
                    or evidence["negative_menu"]["target"] != pair.negative_instance
                    or evidence["negative_menu"]["menu_id"] != pair.menu_id
                    or pair.menu_id != linked[0]["menu_id"] or linked[0]["target"] != pair.positive_instance
                    or group["evaluator_sealed"]["query_index"] != group["d2_menus"].index(linked[0])):
                raise ValueError("wrong causal pair")
            log(stratum.stratum_id, "D2", "STRATUM")
            log(pair.pair_id, "D2", "TWO_WORLD_PAIR")
            log(pair.shared_prefix_digest, "D2", "WORLD_PREFIX")
            for side in ("positive", "negative"):
                world = getattr(pair, f"world_{side}_id")
                digest = getattr(pair, f"{side}_world_digest")
                receipt = evidence[f"{side}_receipt"]
                if (receipt["world_id"] != world or receipt["target_digest"] != digest
                        or receipt["menu_id"] != pair.menu_id
                        or receipt["reply"] != getattr(pair, f"world_{side}_reply")):
                    raise ValueError("unbound receipt")
                log(world, "D2", "WORLD_RECEIPT")
                log(digest, "D2", "WORLD_CONTENT")
    if formalism == "M-CFG":
        hard = suite["hard_fixture"]
        if hard["learner_view"]["instance"] != hard["target"]:
            raise ValueError("unbound hard fixture")
        for side in ("source", "target"):
            if hard["solver_input"][side] != hard[side]:
                raise ValueError("unbound transfer endpoint")
            log_root(hard[side], "saturation", "SATURATION_PROBE")
    return Q2ExposureLedger(tuple(records))


def verify_exposure_and_permutation_commitments(
    suite: dict, *, master_seed: str | None = None, namespace: str = "fixture",
) -> bool:
    """Bind both tapes, contents and ordered inventory. A seed also checks provenance."""
    _require_fixture(namespace)
    try:
        _require_fixture(suite["namespace"])
        c, ledger = suite["exposure_commitment"], suite["exposure_ledger"]
        if type(c) is not ExposureCommitment or type(ledger) is not Q2ExposureLedger:
            return False
        c.__post_init__()
        args = dict(master_seed=master_seed, namespace=namespace, formalism=suite["formalism"])
        if (suite["schema_version"] != Q2_SCHEMA_VERSION or c.suite != suite["formalism"]
                or len(ledger.records) != c.expected_record_count or ledger.sha256 != c.ledger_sha256):
            return False
        if master_seed is not None and c.ledger_id != derive_substream_seed(
                **args, group="panel", family="fixture", stage="setup", slot="ledger", purpose="exo:ledger"):
            return False
        groups = suite["groups"]
        _require_tuple(groups, 6)
        _require_tuple(suite["learner_view"]["groups"], 6)
        if suite["evaluator_sealed"]["corrupt_certificates"] != tuple(
                b["evaluator_sealed"]["corrupt_certificate"] for g in groups for b in g["bases"]):
            return False
        for fold, digest in c.permutation_seed_digests:
            actual = groups[fold - 1]["permutation_seeds"]
            _require_tuple(actual, 99)
            for seed in actual:
                _require_digest(seed)
                if len(set(seed)) == 1:
                    return False
            if len(set(actual)) != 99 or canonical_sha256(actual) != digest:
                return False
            if master_seed is not None:
                expected = tuple(derive_substream_seed(
                    **args, group=f"G{fold - 1}", family=f"permutation/{i}",
                    stage="permutation", slot=str(i), purpose="exo:routing") for i in range(1, 100))
                if actual != expected:
                    return False
        for fold, group in enumerate(groups, 1):
            order = group["evaluator_sealed"]["presentation_order"]
            _require_tuple(order, len(CONTROL_WORLD_ROLES))
            _indices(order, len(CONTROL_WORLD_ROLES))
            if (("permutation_seeds" in group) != (fold in (1, 4))
                    or (master_seed is not None and order != _presentation_order(**args, group=group["group_id"]))
                    or tuple(b["evaluator_sealed"]["canonical_base_index"]
                             for b in group["bases"]) != order
                    or group["matched_slots"] != _matched_slots(group["bases"])):
                return False
        return (ledger == _fixture_ledger(suite, c.ledger_id)
                and c.suite_content_digest == _suite_content_digest(suite)
                and all(suite[k] == tuple(s for g in groups for s in g[k])
                        for k in ("matched_slots", "stream_slots")))
    except (KeyError, TypeError, AttributeError, ValueError, IndexError, RecursionError):
        return False


def _cell_id(prior: str = "Aligned", representation: str = "Paid-Enlarged",
             schedule: str = "Recursive", mask: int = 1) -> str:
    return f"{prior}|{representation}|{schedule}|z{mask}"


# Each nonfactorial policy changes the indicated right relative to the aligned
# paid descendant. Named aliases below share the underlying factorial record.
_POLICIES = {
    "Flat-Strong": "independently_tuned_unrestricted_flat",
    "Direct Proof-First": "direct_every_root_without_negative_library",
    "Local-Only": "local_learning_without_cross_client_negative_reuse",
    "Same-Pool Refit": "one_refit_identical_order_and_multiplicities",
    "Source-Ablation": "empty_source_before_transfer_recompute_all_descendants",
    "P000": "frozen_full_policy",
    "Batch": "nonadaptive_batch_acquisition",
    "Positive-Only": "positive_reuse_only",
    "D1-Only": "train_only_on_D1",
    "Predecessor": "pre_update_checkpoint",
    "Cache-Equality": "cache_only_equality",
    "Cache-Containment": "cache_only_exact_containment",
    "Cache-Incremental": "cache_only_unrestricted_incremental_reuse",
    "Local-CEGIS": "local_cegis_search",
    "CTMR-Style": "bridge_macro_search",
    "Trinity-Routing": "capability_routing",
    "Dream-RSI-Replay": "replay",
    "Equal-Cost-Dummy": "matched_price_dummy",
    "Forced-Common-Decisions": "force_common_decisions",
    "Paid-Value-Withholding": "erase_at_first_learner_read_keep_invoice",
    "Direct-Decoder": "balanced_paid_direct_routine_decoder",
    "Inverse-Decoder": "balanced_paid_inverse_routine_decoder",
    "Stat-Field-Mask": "suppress_statistical_fields",
    "Twin-Panel": "isolated_P000_and_Flat_Exact_scripted_and_blind",
    "Post-Seal-Auditor": "offline_after_phase2_trace_sealed",
}


def _arm(cell_id: str, prior: str, representation: str, schedule: str, mask: int) -> dict:
    factorial = cell_id not in _POLICIES
    invariant = None
    if factorial and schedule == "Open-Loop":
        invariant = _cell_id(prior, representation, schedule, 1 - mask)
    outputs = ("queries", "replies", "invoices", "fit", "deployment", "outcomes",
               "solve_rate", "net_utility")
    if cell_id == "Twin-Panel":
        outputs = ("pre_probe_actions", "invoices", "impossible_unknown", "resolvable_distinguished")
    elif cell_id == "Post-Seal-Auditor":
        outputs = ("sealed_online_trace", "all_accept", "all_reject", "mixed")
    return {
        "cell_id": cell_id,
        "policy": "Paid-Descendant" if factorial else cell_id,
        "prior": prior,
        "representation": representation,
        "schedule": schedule,
        "mask": mask,
        "advice_views": ADVICE_VIEWS,
        "training_rights": {
            "intervention": _POLICIES.get(cell_id, "factorial"),
            "temporary_terminal_proofs": "unrestricted",
            "cold_deployment": "parameters_and_frozen_background_only",
            # Open-loop purchases are sealed before any link can be read.
            "mask_link_and_derivatives_at_acquisition": schedule == "Open-Loop" or mask == 0,
            "purchases_fixed_before_D1": schedule == "Open-Loop",
            "prior_offer": {
                "Aligned": "relevant_ordering",
                "Withheld": "paid_null_no_content_or_access",
                "Permuted": "paid_type_compatible_derangement",
            }[prior],
            "transition": {
                "Paid-Enlarged": "one_paid_verified_extension_per_fit",
                "Fixed-Old": "retain_old",
                "Failed-Sham": "pay_for_failed_O3_retain_old",
                "Enlarged-From-Start": "start_enlarged_no_discovery",
            }[representation],
        },
        "tuning_set": ("Cal", "Nested-Tuning"),
        "bill": "ordered_paid_pool_full_invoice" if cell_id == "Same-Pool Refit"
                else "all_actual_charges",
        "budget_matched": 800_000,
        "budget_stream": 200_000,
        "k2_budget": 300_000,
        "core_episode_cap": EPISODE_BUDGET_CAP,
        "expected_output_keys": outputs,
        "structurally_invariant_with": invariant,
    }


def build_comparison_manifest() -> dict:
    """Index named contrasts by canonical arm ID. Hash every field except sha256."""
    cells = [
        _arm(_cell_id(*args), *args)
        for args in product(PRIOR_CONDITIONS, REPRESENTATION_CONDITIONS, SCHEDULES, MASKS)
    ]
    primary = {
        "Flat-Strong": "Flat-Strong",
        "Direct Proof-First": "Direct Proof-First",
        "Local-Only": "Local-Only",
        "Withheld-Prior": _cell_id(prior="Withheld"),
        "Permuted-Prior": _cell_id(prior="Permuted"),
        "Same-Pool Refit": "Same-Pool Refit",
        "Source-Ablation": "Source-Ablation",
    }
    ancillary = {
        "P000": "P000",
        "Open-Loop": _cell_id(schedule="Open-Loop"),
        "Batch": "Batch",
        "Masked-Links": _cell_id(mask=0),
        "Positive-Only": "Positive-Only",
        **{name: _cell_id(representation=name) for name in REPRESENTATION_CONDITIONS[1:]},
    }
    additional = {name: name for name in _POLICIES if name not in primary and name not in ancillary}
    arms = {cell["cell_id"]: cell for cell in cells}
    for name in _POLICIES:
        schedule = "Open-Loop" if name == "Batch" else "Recursive"
        arms[name] = _arm(name, "Aligned", "Paid-Enlarged", schedule, 1)
    manifest = {
        "schema_version": Q2_SCHEMA_VERSION,
        "factorial_cells": cells,
        "primary_comparators": primary,
        "ancillary_controls": ancillary,
        "additional_controls": additional,
        "aligned_paid_descendant": _cell_id(),
        "frozen_full_policy": "P000",
        "arms": arms,
        "fit_isolation_keys": ("formalism", "group", "cell_id", "panel", "advice_view"),
        "core_episodes": ("one_per_D2_menu", "one_per_cold_root"),
        "matched_prefix_cap": 400_000,
        "stream_prefix_cap": 100_000,
        "k2_caps": {"setup": 100_000, "U1": 100_000, "U2": 100_000},
        "cold_cap": 50_000,
        "proof_symbol_cap": 16_384,
    }
    manifest["sha256"] = canonical_sha256(manifest)
    return manifest
