"""Public arithmetic, strict actor boundaries and the matched TRAIN ledger."""

from array import array
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from fractions import Fraction as F
from math import lcm
from types import SimpleNamespace

import pytest
import torch

from hegel_o2o import (
    ActionVerb as V, _g1_families, _g1_option_a as option, format_wire_action,
    parse_wire_actions, train_sft,
)
from hegel_o2o._g1_model import _wire_complete
from hegel_o2o._g1_policy import _commit_cost, commit_action
from hegel_o2o._g1_rivals import RivalSession, build_offline_flat_memory_bank
from hegel_o2o.g1_data import (
    ReleaseManifest, build_release_manifest, canonical_semantic_signature, make_family_spec,
    training_families,
)
from hegel_o2o.g1_env import PublicEpisodeState, make_episode
from hegel_o2o.g1_eval import _demand_values, _swap_demand
from hegel_o2o.manifest import Split, SplitCustodyError


ARMS = ("hegel_o2o", "flat_memory", "standard_r1")
ABSTAIN = "<abstain>{}</abstain>"
MEM = '<mem>{"op":"NOOP"}</mem>'
PROTOCOL = "closed_menu_v2"
DATASET_SHA256 = "3ae2f1ecd3f3476213f4331ccf10366cf211182e18e0f0ed91883176fa1b2697"


class ByteTokenizer:
    eos_token_id = 256

    def encode(self, text, *, add_special_tokens=False):
        return text.encode("utf-8")


class BytePairTokenizer:
    """Pack two bytes per token so full calculations round-trip in the CPU fixture."""

    eos_token_id = 65536

    def encode(self, text, *, add_special_tokens=False):
        data = text.encode("utf-8")
        return array("H", data + b"\0" * (len(data) % 2))

    def decode(self, ids):
        return array("H", ids).tobytes().rstrip(b"\0").decode("utf-8")


def test_strict_wire_templates_are_shared_across_closed_menu_arms():
    templates = (
        '<probe>{"query":{"name":"<handle>","arguments":{}}}</probe>\n'
        '<route_tree>{"target_id":"<node>"}</route_tree>\n'
        '<refute>{"target_id":"<node>","witness":{"version":1,...}}</refute>\n'
        '<aufhebung_lift>{"target_id":"<node>","mode":"patch"|"schema_lift","artifact":...}</aufhebung_lift>\n'
        '<commit>{"deliveries":[{"obligation_id":"<id>","target_id":"<node>","value":<val>},...]}</commit>\n'
        '<abstain>{}</abstain>'
    )
    suffix = " then ONE strict XML wire tag (no prose, no markdown):\n" + templates
    instructions = option.INSTRUCTIONS
    assert instructions["hegel_o2o"] == instructions["frozen_hegel_tree"]
    assert instructions["hegel_o2o"] == "Output ONLY optional <calc>...</calc>" + suffix
    assert instructions["standard_r1"] == instructions["base_cot"]
    assert instructions["standard_r1"] == "Output ONLY brief <reason>...</reason>" + suffix
    assert instructions["flat_memory"] == (
        'Output ONLY optional <calc>...</calc>, then <mem>{"op":"ADD"|"UPDATE"|"DELETE"|"NOOP",...}</mem>,'
        + suffix)


@pytest.fixture(scope="module")
def canonical():
    # No default release builder and no sealed fixtures, even for negative tests.
    with pytest.MonkeyPatch.context() as patch:
        original_split = _g1_families.iter_split
        original_make = option.make_episode
        visited = set()

        def public_only(manifest, split, **kwargs):
            assert split in (Split.TRAIN, Split.DEV)
            visited.add(split)
            return original_split(manifest, split, **kwargs)

        def train_only(spec):
            assert spec.split is Split.TRAIN
            return original_make(spec)

        patch.setattr(_g1_families, "iter_split", public_only)
        patch.setattr(option, "make_episode", train_only)
        manifest = build_release_manifest(seed=0, train_count=1024, dev_count=256,
                                          locked_pilot_count=0, confirm_count=0)
        rows, digest = option.build_option_a_shared_decisions(manifest)
        pairs = option.build_option_a_design_b(manifest)
        assert visited == {Split.TRAIN, Split.DEV}
    return manifest, rows, digest, pairs


def test_canonical_lineages_and_fresh_public_paths(canonical):
    manifest, rows, digest, _ = canonical
    assert len(rows) == 9216 and digest == DATASET_SHA256
    assert Counter(r.source_kind for r in rows) == {
        "reference": 3764, "recovery": 3202, "demand_swap": 182, "binding_demand": 728,
        "fresh_alias_D1": 500, "fresh_alias_D3": 680, "fresh_alias_D2": 160,
    }
    parents = {s.parent_id: s for s in training_families(manifest)}
    assert {r.lineage_parent_id for r in rows if r.source_kind == "recovery"} == parents.keys()
    reference = {(r.lineage_parent_id, len(r.prefix)): r for r in rows if r.source_kind == "reference"}
    for row in rows:
        spec = parents[row.lineage_parent_id]
        state = row.state
        assert (row.domain, row.regime) == (spec.domain, spec.regime)
        assert len(row.prefix) == len(state.receipts)
        if row.source_kind == "recovery":
            assert row.prefix and row.prefix[0].action == option._student_probes(row.prefix[0].state)
        if row.source_kind.startswith("fresh_alias"):
            assert not spec.regime.endswith("_twin")
            original = reference[spec.parent_id, len(row.prefix)]
            assert row.calc_fields == original.calc_fields and row.action.verb == original.action.verb
            assert state.nominal == original.state.nominal and state.tariffs == original.state.tariffs
            assert state.remaining_budget == original.state.remaining_budget
            assert set(state.targets.values()).isdisjoint(original.state.targets.values())
            assert {q.handle for q in state.probes}.isdisjoint(q.handle for q in original.state.probes)
            assert all(receipt.accepted for receipt in state.receipts)


def test_fresh_alias_quotas_and_distinct_seeds(canonical):
    _, rows, _, _ = canonical
    d1, d2, d3 = ([r for r in rows if r.source_kind == "fresh_alias_" + domain]
                  for domain in ("D1", "D2", "D3"))
    assert Counter(r.action.verb for r in d1[:340]) == {V.COMMIT: 206, V.REFUTE: 67, V.AUFHEBUNG_LIFT: 67}
    assert Counter(r.action.verb for r in d1[340:]) == {V.COMMIT: 60, V.REFUTE: 50, V.AUFHEBUNG_LIFT: 50}
    assert {r.regime for r in d1[340:]} == {"shift_primary"}
    assert Counter(r.action.verb for r in d2) == {V.REFUTE: 60, V.AUFHEBUNG_LIFT: 60, V.COMMIT: 40}
    assert {r.regime for r in d2} == {"shift_sort", "shift_both"}
    for part in (d3[:340], d3[340:]):
        assert Counter((r.action.verb, getattr(r.action.payload, "mode", None)) for r in part) == {
            (V.COMMIT, None): 171, (V.AUFHEBUNG_LIFT, "schema_lift"): 57,
            (V.AUFHEBUNG_LIFT, "patch"): 57, (V.ABSTAIN, None): 55,
        }
    for domain_rows in (d1, d3):
        first = {r.lineage_parent_id: {q.handle for q in r.state.probes} for r in domain_rows[:340]}
        for row in domain_rows[340:]:
            assert first[row.lineage_parent_id].isdisjoint(q.handle for q in row.state.probes)


def test_binding_demand_stops_after_one_paid_probe_in_both_orientations(canonical):
    manifest, rows, _, _ = canonical
    binding = [r for r in rows if r.source_kind == "binding_demand"]
    orientations = Counter()
    for probe, commit in zip(binding[::2], binding[1::2], strict=True):
        assert not probe.prefix and probe.state.remaining_budget == F(1, 5)
        high = max(probe.state.obligations, key=lambda c: c.weight).query[1]
        assert _demand_values(probe.state)[1] == (high,)
        query = next(q for q in probe.state.probes if q.inputs[1] == high)
        assert probe.action == query.action()
        assert commit.lineage_parent_id == probe.lineage_parent_id
        assert commit.prefix == (option.PublicStep(probe.state, probe.action),)
        assert commit.state.remaining_budget == _commit_cost(commit.state) == F(1, 10)
        observed = commit.state.observed(query)
        assert type(observed) is int and observed in (0, 1)
        assert commit.action == commit_action(commit.state)
        assert commit.calc_fields == f"B=1/10 obs={high}:{observed} commit"
        orientations[probe.lineage_parent_id, high] += 1
    assert orientations == Counter((s.parent_id, i) for s in training_families(manifest)
                                   if s.regime == "demand_twin" for i in (0, 1))

    receipt, = commit.state.receipts
    inconsistent = replace(commit.state, receipts=(replace(receipt, value=1 - observed),))
    with pytest.raises(ValueError, match="deliveries"):
        option.compute_calc_fields(inconsistent, commit.action)


def test_augmented_semantic_collision_and_small_manifest():
    spec = make_family_spec("D1", "demand_twin", seed=91)
    dev = make_family_spec("D1", "demand_twin", seed=92, split=Split.DEV)
    collision = replace(_swap_demand(spec), parent_id=dev.parent_id, split=dev.split, alias_seed=123)
    assert canonical_semantic_signature(spec) != canonical_semantic_signature(collision)
    with pytest.raises(SplitCustodyError, match="collides"):
        option.build_option_a_shared_decisions(ReleaseManifest("collision", 0, (spec, collision)))
    with pytest.raises(SplitCustodyError):
        option.build_option_a_shared_decisions(ReleaseManifest("dev", 0, (dev,)))
    small = ReleaseManifest("partial", 0, (make_family_spec("D1", "shift_primary"),
                                           make_family_spec("D3", "confounded")))
    paths, digest = option.build_option_a_shared_decisions(small)
    assert sum(r.source_kind.startswith("fresh_alias") for r in paths) == 8
    assert (paths, digest) == option.build_option_a_shared_decisions(small)
    assert option.shared_dataset_sha256(paths[::-1]) != digest


def _expected_d1_commit(st):
    quote = next(q for q in st.probes if q.kind == "quote" and q.inputs)
    scale = F(st.observed(quote), quote.inputs)
    assert scale.denominator == 1
    clients = {o.obligation_id: o.query for o in st.obligations}
    audit, mod = clients["audit"], st.nominal["audit_mod"]
    parts = [f"q={quote.inputs} y={st.observed(quote)} s={scale}", f"A={audit}%{mod}={audit % mod}"]
    for name in ("checkout", "return"):
        chain = [int(scale) * clients[name]]
        for sign, divisor in ((-1, "disc_div"), (1, "tax_div"), (-1, "credit_div")):
            amount = chain[-1]
            quotient, _ = divmod(amount, st.nominal[divisor])
            chain.extend([quotient, amount + sign * quotient])
        if name == "return":
            chain[-1] *= -1
        parts.append(name[0].upper() + "=" + ",".join(map(str, chain)))
    return " ".join(parts)


def _expected_d3_fields(st, action):
    # Check the displayed arithmetic against the public solver's fit and answers.
    from hegel_o2o._g1_policy import _answer, _coefficients
    beta, bias = _coefficients(st)
    fields, residuals = [], {}
    for receipt in st.receipts:
        if receipt.accepted and receipt.verb == V.PROBE:
            prev, x, a, y = receipt.value
            lag = x - prev
            ax2, ga = st.nominal["alpha"] * x**2, st.nominal["gamma"] * a
            nom = ax2 + ga
            residuals[lag] = y - nom
            d = lcm(y.denominator, nom.denominator)
            diff = f"{y*d}/{d}-{nom*d}/{d}=" if d > 1 else ""
            fields.append(f"t{len(fields)+1}:dx={lag},ax2={ax2},ga={ga},nom={nom},r={diff}{y-nom}")
    if action.verb == V.ABSTAIN:
        assert len(residuals) < 2
        fields.append("rank<2")
    else:
        if len(residuals) == 1:
            fields.append("nominal")
        else:
            u, v = list(residuals)[:2]
            dr = residuals[u] - residuals[v]
            assert F(dr, u - v) == beta
            fields.append(f"dr={dr} ddx={u-v}")
        fields.append(f"beta={beta} bias={bias}")
    if action.verb == V.COMMIT:
        clients = {o.obligation_id: o for o in st.obligations}
        for name in ("left", "reset", "right"):
            client = clients[name]
            prev, x, a = client.query
            ax2, ga = st.nominal["alpha"] * x**2, st.nominal["gamma"] * a
            value = _answer(st, client)
            nom = ax2 + ga
            terms = f"ax2={ax2},ga={ga},nom={nom}"
            addition = ""
            if name != "reset":
                adj = value - nom
                terms = f"dx={x-prev},{terms},adj={adj}"
                d = lcm(nom.denominator, adj.denominator)
                if adj and d > 1:
                    addition = f"{nom*d}/{d}{'+' if adj > 0 else ''}{adj*d}/{d}="
            fields.append(f"{name}:{terms},v={addition}{value}")
    return " ".join(fields)


def test_d3_common_denominator_examples_in_train(canonical):
    _, rows, _, _ = canonical
    fields = [r.calc_fields for r in rows if r.domain == "D3" and r.calc_fields]
    assert any("r=79/4-80/4=-1/4" in s and "dr=0 ddx=-2 beta=0 bias=-1/4" in s for s in fields)
    assert any("r=39/16-24/16=15/16 dr=-35/16 ddx=-7/2 beta=5/8 bias=0" in s for s in fields)
    assert any("nom=9,adj=-3/8,v=72/8-3/8=69/8" in s for s in fields)


def test_calc_fields_match_independent_review_for_all_training_regimes(canonical):
    _, rows, _, _ = canonical
    for row in rows:
        st, action, fields = row.state, row.action, row.calc_fields
        assert type(st) is PublicEpisodeState
        assert fields == option.compute_calc_fields(st, action)
        if row.regime == "demand_twin" and not row.prefix:
            weights = {o.query[1]: o.weight for o in st.obligations}
            assert fields == f"w0={weights[0]} w1={weights[1]} pick={max(weights, key=weights.get)}"
        elif row.regime == "demand_twin" and action.verb == V.COMMIT and len(row.prefix) == 1:
            q, = (q for q in st.probes if st.observed(q) is not None)
            assert fields == f"B={st.remaining_budget} obs={q.inputs[1]}:{st.observed(q)} commit"
        elif row.regime == "xor_twin" and action.verb == V.COMMIT:
            a, b = [st.observed(q) for q in sorted(st.probes, key=lambda q: q.inputs[1])]
            assert fields == f"b0={a} b1={b} xor={a ^ b}"
        elif row.regime.endswith("_twin") or row.domain == "D2":
            assert fields is None
        elif row.domain == "D1" and action.verb == V.COMMIT:
            assert fields == _expected_d1_commit(st)
        elif row.domain == "D1" and action.verb in (V.REFUTE, V.AUFHEBUNG_LIFT):
            q = next(q for q in st.probes if q.kind == "quote" and q.inputs)
            assert fields == f"s={st.observed(q)//q.inputs} q={q.inputs} y={st.observed(q)}"
        elif row.domain == "D3" and action.verb in (V.COMMIT, V.AUFHEBUNG_LIFT, V.ABSTAIN):
            assert fields == _expected_d3_fields(st, action)
        else:
            assert fields is None


def test_teacher_rejects_unpaid_inconsistent_or_private_inputs(canonical):
    _, rows, _, _ = canonical
    for regime in ("shift_primary", "mechanism", "sensor_shift"):
        commit = next(r for r in rows if r.regime == regime and r.action.verb == V.COMMIT)
        with pytest.raises(TypeError):
            option.compute_calc_fields(make_episode(make_family_spec(commit.domain, regime)), commit.action)
        with pytest.raises(ValueError):
            option.compute_calc_fields(replace(commit.state, receipts=()), commit.action)
        entries = list(commit.action.payload.entries)
        handle, delivery = entries[0]
        entries[0] = handle, replace(delivery, value=delivery.value + 1)
        with pytest.raises(ValueError, match="deliveries"):
            option.compute_calc_fields(commit.state, replace(
                commit.action, payload=replace(commit.action.payload, entries=tuple(entries))))
    sensor = next(r for r in rows if r.regime == "sensor_shift" and r.action.verb == V.AUFHEBUNG_LIFT)
    with pytest.raises(ValueError, match="offset"):
        option.compute_calc_fields(sensor.state, replace(
            sensor.action, payload=replace(sensor.action.payload, artifact=F(7, 8))))
    receipt = next(r for r in sensor.state.receipts if r.verb == V.PROBE)
    bad = replace(receipt, value=(*receipt.value[:-1], receipt.value[-1] + 1))
    with pytest.raises(ValueError, match="repeated lag"):
        option.compute_calc_fields(replace(sensor.state, receipts=(*sensor.state.receipts, bad)), sensor.action)


@pytest.mark.parametrize("regime, obligation, cast", [
    ("xor_twin", "parity", bool), ("demand_twin", "a", bool),
    ("shift_primary", "audit", F), ("shift_primary", "checkout", F),
])
def test_teacher_rejects_equal_but_mistyped_integer_deliveries(canonical, regime, obligation, cast):
    _, rows, _, _ = canonical
    row = next(r for r in rows if r.regime == regime and r.action.verb == V.COMMIT
               and any(d.obligation_id == obligation and (cast is F or d.value == 0)
                       for _, d in r.action.payload.entries))
    entries = tuple((h, replace(d, value=cast(d.value)) if d.obligation_id == obligation else d)
                    for h, d in row.action.payload.entries)
    bad = replace(row.action, payload=replace(row.action.payload, entries=entries))
    assert bad == row.action  # Numeric equality is exactly the unsafe comparison here.
    with pytest.raises(ValueError, match="deliveries"):
        option.compute_calc_fields(row.state, bad)


def test_teacher_requires_exact_d1_witness_and_scale_types(canonical):
    _, rows, _, _ = canonical
    refute = next(r for r in rows if r.regime == "shift_primary" and r.action.verb == V.REFUTE)
    for key, cast in (("version", bool), ("amount", F), ("observed", F)):
        payload = dict(refute.action.payload)
        payload[key] = cast(payload[key])
        assert payload == refute.action.payload
        with pytest.raises(ValueError, match="witness"):
            option.compute_calc_fields(refute.state, replace(refute.action, payload=payload))
    lift = next(r for r in rows if r.regime == "shift_primary" and r.action.verb == V.AUFHEBUNG_LIFT)
    p = lift.state.nominal
    scale = lift.action.payload.artifact.root.scale.entries[1][1]
    program = option.unit_program(p["legacy_unit"], p["shifted_unit"], F(scale))
    with pytest.raises(ValueError, match="unit program"):
        option.compute_calc_fields(lift.state, replace(
            lift.action, payload=replace(lift.action.payload, artifact=program)))


def test_d3_teacher_accepts_exact_zero_as_fraction_or_int_but_rejects_bool():
    row = option._trajectory(make_family_spec("D3", "mechanism", seed=21), "reference")[-1]
    assert any(type(d.value) is F and d.value == 0 for _, d in row.action.payload.entries)

    def with_zero(value):
        entries = tuple((h, replace(d, value=value) if d.value == 0 else d)
                        for h, d in row.action.payload.entries)
        return replace(row.action, payload=replace(row.action.payload, entries=entries))

    assert option.compute_calc_fields(row.state, with_zero(0)) == row.calc_fields
    with pytest.raises(ValueError, match="deliveries"):
        option.compute_calc_fields(row.state, with_zero(False))


def test_d3_teacher_rejects_inexact_or_boolean_public_arithmetic():
    row = option._trajectory(make_family_spec("D3", "mechanism", seed=21), "reference")[-1]
    st = row.state
    trial, *rest = st.receipts
    for index, value in enumerate(trial.value):
        bad = list(trial.value)
        bad[index] = False if value == 0 else float(value)
        assert tuple(bad) == trial.value
        with pytest.raises(ValueError):
            option.compute_calc_fields(replace(st, receipts=(replace(trial, value=tuple(bad)), *rest)), row.action)
    client, *others = st.obligations
    prev, x, a = client.query
    bad_client = replace(client, query=(prev, float(x), a))
    with pytest.raises(ValueError):
        option.compute_calc_fields(replace(st, obligations=(bad_client, *others)), row.action)


@pytest.mark.parametrize("arm", (*ARMS, "frozen_hegel_tree", "hegel_o2o_no_lift",
                                  "hegel_o2o_no_quarantine", "base_cot"))
def test_one_envelope_one_wire_and_stopping_parity(arm):
    tag = "reason" if arm in ("standard_r1", "base_cot") else "calc"
    block = f"<{tag}>rank<2</{tag}>"
    suffix = (MEM if arm == "flat_memory" else "") + ABSTAIN
    for valid in (suffix, block + suffix, block + " \r\n\t" + suffix):
        op, wire, ok = option.parse_closed_menu_v2_output(arm, valid)
        assert ok and wire == ABSTAIN and op == ({"op": "NOOP"} if arm == "flat_memory" else None)
        assert _wire_complete(valid, protocol=PROTOCOL, arm=arm)
    invalid = [block + suffix + "extra", block + suffix + ABSTAIN, block + block + suffix,
               f"<{tag}>  </{tag}>" + suffix, f"<{tag}>oops" + suffix, block + "\n" + block + suffix,
               "<think>x</think>" + suffix, block + MEM + suffix, block + "<abstain>{}"]
    invalid.extend(f"<{tag}><{nested}>1</{nested}></{tag}>" + suffix
                   for nested in ("calc", "think", "mem", "reason", "probe"))
    if arm == "flat_memory":
        invalid.extend((ABSTAIN, block + ABSTAIN, '<mem>{"op":"NOOP"}' + ABSTAIN))
    for raw in invalid:
        assert option.parse_closed_menu_v2_output(arm, raw) == (None, "", False)
        assert not _wire_complete(raw, protocol=PROTOCOL, arm=arm)


@pytest.mark.parametrize("arm, envelope", [
    ("hegel_o2o", "<calc>1</calc>"),
    ("frozen_hegel_tree", "<calc>1</calc>"),
    ("standard_r1", "<reason>1</reason>"),
    ("base_cot", "<reason>1</reason>"),
    ("flat_memory", MEM),
    ("flat_memory", "<calc>1</calc>\n" + MEM),
])
def test_newline_before_probe_stops_on_closing_tag(arm, envelope):
    wire = '<probe>{"query":{"name":"p1","arguments":{}}}</probe>'
    raw = envelope + "\n" + wire
    op = {"op": "NOOP"} if arm == "flat_memory" else None
    assert option.parse_closed_menu_v2_output(arm, raw) == (op, wire, True)
    assert not _wire_complete(raw[:-1], protocol=PROTOCOL, arm=arm)
    assert _wire_complete(raw, protocol=PROTOCOL, arm=arm)
    for extra in ("text", "\n" + ABSTAIN):
        assert option.parse_closed_menu_v2_output(arm, raw + extra) == (None, "", False)
        assert not _wire_complete(raw + extra, protocol=PROTOCOL, arm=arm)


def test_memory_json_and_utf8_host_limit():
    parse = option.parse_closed_menu_v2_output
    for invalid in ("broken", '{"op":"NOOP","op":"ADD"}', '{"op":"INVALID"}'):
        response = f"<calc>x</calc><mem>{invalid}</mem>" + ABSTAIN
        assert parse("flat_memory", response) == (None, ABSTAIN, False)
        assert _wire_complete(response, protocol=PROTOCOL, arm="flat_memory")
    assert not parse("flat_memory", '<mem>{"text":"</mem>' + ABSTAIN)[1]
    quoted = '<mem>{"op":"ADD","text":"literal </mem> here"}</mem>' + ABSTAIN
    assert parse("flat_memory", quoted)[1:] == (ABSTAIN, True)
    wire = '<assume>{"claim":"VALUE","target_id":"h_123"}</assume>'
    size = 384 - len(wire.replace("VALUE", "").encode())
    wire = wire.replace("VALUE", "é" + "x" * (size - 2))
    assert len(wire.encode()) == 384
    for arm, prefix in (("hegel_o2o", ""), ("hegel_o2o", "<calc>x</calc>\n"),
                        ("flat_memory", MEM + "\n")):
        assert parse(arm, prefix + wire)[1:] == (wire, True)
        assert not parse(arm, prefix + wire.replace("é", "éx"))[2]


def test_short_lift_expands_only_at_host_boundary(canonical):
    _, rows, _, _ = canonical
    lift = next(r for r in rows if r.regime == "mechanism" and r.action.verb == V.AUFHEBUNG_LIFT)
    short = format_wire_action(lift.action, compact=True, short_schema=True)
    with pytest.raises(ValueError):
        parse_wire_actions(short)
    # Force the short-schema fallback with one token per byte and a small envelope.
    messages = [dict(role="user", content=option.INSTRUCTIONS["flat_memory"])]
    _, (actor,), _ = option._encode_choices("flat_memory", messages, (lift.action,),
                                            f"B={lift.state.remaining_budget}", {"op": "NOOP"}, ByteTokenizer())
    raw = bytes(actor[:-1]).decode()
    assert short in raw and actor[-1] == ByteTokenizer.eos_token_id
    op, wire, valid = option.parse_closed_menu_v2_output("flat_memory", raw)
    assert valid and op and len(wire.encode()) <= 384 and parse_wire_actions(wire) == (lift.action,)


def test_stratified_ledger_is_fixed_before_attempts_and_skips_ties(canonical):
    manifest, _, _, pairs = canonical
    assert len(pairs) == option.option_a_design_b_attempts(manifest) == 256
    assert option.shared_dataset_sha256(pairs) == "c2df9b1e32ab432384be9a8e2b1b1359572c13e613a0c50fa51355493e9bbd93"
    assert len({p.parent_id for p in pairs}) == 256
    assert [p.domain for p in pairs] == ["D1"] * 64 + ["D2"] * 96 + ["D3"] * 96
    assert [p.regime for p in pairs[-96:]] == ["mechanism"] * 48 + ["sensor_shift"] * 48
    assert sum(p.lambda_c > F(20, 27) for p in pairs if p.domain == "D2") == 48
    assert sum(p.delta < 0 for p in pairs if p.domain == "D2") == 38
    parents = {s.parent_id: s for s in training_families(manifest)}
    for pair in pairs:
        assert pair.contrast == "repair_vs_commit" and "twin" not in pair.regime
        assert pair.delta and pair.preferred_action == option.PublicReferenceSolver().choose(pair.state)
        assert all(o.target_handle in pair.state.exposed for o in pair.state.obligations)
        episode = make_episode(parents[pair.parent_id])
        for step in pair.prefix:
            assert episode.public_state() == step.state
            episode.step_wire(format_wire_action(step.action, compact=True))
        assert episode.public_state() == pair.state
    tie = make_family_spec("D2", "shift_sort", lambda_c=F(20, 27))
    small = ReleaseManifest("tie", 0, (tie,), lambda_c_grid=(F(1, 4), F(20, 27), F(1)))
    assert option.option_a_design_b_attempts(small) == 1
    assert not option.build_option_a_design_b(small)


@pytest.mark.parametrize("arm", ARMS)
def test_all_rendered_rows_share_the_frozen_decisions_and_preferences(canonical, arm):
    manifest, rows, digest, pairs = canonical
    bank = build_offline_flat_memory_bank(manifest) if arm == "flat_memory" else None
    before = bank.bank_sha256() if bank else None
    tokenizer = BytePairTokenizer()
    examples = option.render_option_a_examples(rows, pairs, arm, tokenizer=tokenizer, memory_bank=bank)
    assert digest == DATASET_SHA256 and len(examples) == len(rows) + len(pairs)
    assert sum(not e.preference_only for e in examples) == 9216
    for i, example in enumerate(examples):
        prompt = tokenizer.decode(example.prefix_ids)
        assert prompt.startswith(option.INSTRUCTIONS[arm] + "\n")
        assert "<v>{JSON}</v>" not in prompt
        assert (" p=" in prompt) == (arm == "hegel_o2o")
        assert 0 < len(example.prefix_ids) <= 1152
        if i < len(rows):
            assert not example.rejected_ids and not example.preference_only
            targets = [(example.actor_ids, rows[i].action)]
        else:
            pair = pairs[i - len(rows)]
            rejected = pair.right_action if pair.delta > 0 else pair.left_action
            assert example.preference_only
            targets = [(example.actor_ids, pair.preferred_action), (example.rejected_ids, rejected)]
        envelopes = []
        for ids, action in targets:
            assert 0 < len(ids) <= 384 and ids[-1] == tokenizer.eos_token_id
            raw = tokenizer.decode(ids[:-1])
            if i < len(rows) and rows[i].calc_fields:
                tag = "reason" if arm == "standard_r1" else "calc"
                assert raw.startswith(f"<{tag}>{rows[i].calc_fields}</{tag}>")
            _, wire, valid = option.parse_closed_menu_v2_output(arm, raw)
            assert valid and len(wire.encode("utf-8")) <= 384 and parse_wire_actions(wire) == (action,)
            envelopes.append(raw.partition("<" + action.verb.value + ">")[0])
        assert len(set(envelopes)) == 1
    if bank:
        assert bank.bank_sha256() == before
        # Independently replay memory operations for a reference path with a repair.
        session = RivalSession(arm, bank, protocol=PROTOCOL)
        parent = next(r.lineage_parent_id for r in rows if r.regime == "shift_primary")
        for row, example in zip(rows, examples):
            if row.source_kind == "reference" and row.lineage_parent_id == parent:
                assert session.messages(row.state, tokenizer)[0]["content"] == tokenizer.decode(example.prefix_ids)
                assert session.consume(row.state, tokenizer.decode(example.actor_ids[:-1]))[2]


def test_only_ce_tokens_and_pairs_enter_their_own_denominators(monkeypatch):
    ce = train_sft.SFTExample((1,), (2, 3, 4))
    preference = train_sft.SFTExample((1,), (4, 4), rejected_ids=(5,), preference_only=True)
    observed = []

    def backward(bundle, scaler, example, args, ce_weight, pair_weight):
        observed.append((ce_weight, pair_weight))
        return torch.tensor(0.)

    monkeypatch.setattr(train_sft, "_backward_example", backward)
    bundle = SimpleNamespace(device="cpu", no_sync=nullcontext)
    _, tokens = train_sft._backward_batch(bundle, None, [ce, preference, preference], None)
    assert tokens == 3 and observed == [(1/3, 1/2)] * 3


def test_preference_slots_do_not_extend_the_canonical_epoch(tmp_path, monkeypatch):
    """Exercise the real scheduler and cursor at full size with a scalar CPU adapter."""
    args = train_sft._parse_args(["--protocol", PROTOCOL, "--design-b-weight", "0.25",
                                  "--ckpt-dir", str(tmp_path)])
    examples = [train_sft.SFTExample((i,), (1,)) for i in range(9216)]
    examples.extend(train_sft.SFTExample((i,), (1, 2), rejected_ids=(3,), preference_only=True)
                    for i in range(256))
    ce_ids, preference_ids = [], []
    model = torch.nn.Linear(1, 1, bias=False)
    bundle = SimpleNamespace(model=model, trainable=dict(model.named_parameters()),
                             device=torch.device("cpu"), dtype=torch.float32, digests={},
                             verify_reference=lambda: None, export=lambda *a, **kw: None)

    def batch_step(bundle, scaler, batch, args):
        assert sum(not e.preference_only for e in batch) == 32
        assert len(batch) in (32, 33)
        for example in batch:
            (preference_ids if example.preference_only else ce_ids).append(example.prefix_ids[0])
        scaler.scale(model.weight.sum()).backward()
        return 0., 32

    monkeypatch.setattr(train_sft, "_backward_batch", batch_step)
    manifest = build_release_manifest(0, 1, 0, 0)
    result = train_sft._fit_examples(bundle, manifest, args, examples, dict(
        protocol=PROTOCOL, shared_dataset_sha256=DATASET_SHA256))
    assert result["steps"] == 288 and result["config"]["warmup_steps"] == 12
    assert result["config"]["design_b_pairs_applied"] == 256
    assert sorted(ce_ids) == list(range(9216))
    assert sorted(preference_ids) == list(range(256))
    assert result["tokens"] == 9216 and result["preference_tokens"] == 768
    state = torch.load(tmp_path / "latest.pt", weights_only=True)
    assert (state["epoch"], state["dataset_cursor"], state["global_step"]) == (1, 0, 288)


def test_precision_bridge_preserves_bare_wire_and_matches_the_v2_prompt():
    from hegel_o2o._g1_bridge import _replay
    spec = make_family_spec("D1", "aligned")
    prefix = option.serialize_episode_prompt(make_episode(spec).public_state())
    turns, result = _replay(spec, {"prefix": prefix}, [ABSTAIN], ByteTokenizer(), protocol=PROTOCOL)
    (prompt_ids, actor_ids), = turns
    assert bytes(prompt_ids).decode() == option.closed_menu_prompt("hegel_o2o", prefix)
    assert result.parse_ok and bytes(actor_ids[:-1]).decode() == ABSTAIN
