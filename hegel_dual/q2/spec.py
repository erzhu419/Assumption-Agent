"""Turn 20 Q2 wire types, fixture substreams and comparison dependencies."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, fields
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
V2_8_ADDENDUM_SHA256 = "15363c33833f9d816ceb0ced7e98d248e498c23b8d0c796568f94bddf849c492"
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
    values = (namespace, version, formalism, group, family, stage, slot, purpose, master_seed)
    frames = (value.encode("utf-8") for value in values)
    return hashlib.sha256(b"|".join(f"{len(b)}:".encode() + b for b in frames)).hexdigest()


def _indices(values: tuple[int, ...], size: int, *, ordered: bool = False) -> None:
    _require_tuple(values)
    for value in values:
        _require_int(value, 0, size - 1)
    if len(set(values)) != len(values) or (ordered and values != tuple(sorted(values))):
        raise ValueError("duplicate or out-of-order index")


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

    def __post_init__(self) -> None:
        _require_canonical_str(self.table_id, "table_id")
        _indices(self.scope, 8)
        _require_int(len(self.scope), 1, 4)
        _require_tuple(self.forbidden_tuples)
        previous = None
        for row in self.forbidden_tuples:
            _require_tuple(row, len(self.scope))
            for value in row:
                _require_int(value, 0, 3)
            if previous is not None and row <= previous:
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

    def __post_init__(self) -> None:
        _labels(instance_id=self.instance_id, version_tag=self.version_tag, family_id=self.family_id)
        domains = self.option_domains
        _require_tuple(domains)
        n = len(domains)
        _require_int(n, 4, 8)
        _require_tuple(self.defaults, n)
        for size, default in zip(domains, self.defaults):
            _require_int(size, 2, 4)
            _require_int(default, 0, size - 1)
        _indices(self.visible_options, n)
        _require_tuple(self.request_pins)
        pinned = set()
        for pin in self.request_pins:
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
            table.__post_init__()
            if table.table_id in table_ids:
                raise ValueError("duplicate table ID")
            table_ids.add(table.table_id)
            _indices(table.scope, n)
            for row in table.forbidden_tuples:
                for option, value in zip(table.scope, row):
                    _require_int(value, 0, domains[option] - 1)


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

    def __post_init__(self) -> None:
        _labels(pair_id=self.pair_id, formalism=self.formalism, hidden_param_id=self.hidden_param_id,
                menu_id=self.menu_id, world_positive_id=self.world_positive_id,
                world_negative_id=self.world_negative_id, world_positive_reply=self.world_positive_reply,
                world_negative_reply=self.world_negative_reply)
        _require_int(self.fold_id, 1, 6)
        for digest in (self.shared_prefix_digest, self.eval_roots_digest):
            _require_canonical_str(digest, "digest")
            if not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError("expected SHA-256 digest")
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
        # The two supported hidden parameters are one transition cell or
        # one relation on a fixed option scope. A whole table replacement
        # must not hide changes to multiple independent parameters.
        changes = [f.name for f in fields(pos) if f.name != "instance_id"
                   and getattr(pos, f.name) != getattr(neg, f.name)]
        if kind is MFSMInstance:
            if changes != ["transitions"] or sum(
                a != b for left, right in zip(pos.transitions, neg.transitions)
                for a, b in zip(left, right)
            ) != 1:
                raise ValueError("expected a single changed transition")
        else:
            if changes != ["hard_tables"] or len(pos.hard_tables) != len(neg.hard_tables):
                raise ValueError("expected a single changed relation")
            changed = [(a, b) for a, b in zip(pos.hard_tables, neg.hard_tables) if a != b]
            if len(changed) != 1:
                raise ValueError("expected a single changed relation")
            a, b = changed[0]
            if a.scope != b.scope or a.table_id != b.table_id:
                raise ValueError("changed relation binding")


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
