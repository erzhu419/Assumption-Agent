"""Disjoint, offline Q2 unit fixtures. Only the serialized prefix is learner-visible."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
from math import comb, prod

from .spec import (
    ADVICE_VIEWS, CONTROL_WORLD_ROLES, FORMALISMS, Q2_SCHEMA_VERSION,
    MCFGHardTable, MCFGInstance, MFSMInstance, PermutationStratum,
    Q2ExposureLedger, Q2ExposureRecord, TwoWorldPair, _require_fixture,
    canonical_json, canonical_sha256, derive_substream_seed,
)
from .verifiers import (
    mcfg_exhaustive_oracle, mfsm_exact_reachability_oracle, reconstruct_mcfg_cnf,
    verify_mcfg_assignment, verify_mcfg_quotient_transport, verify_mfsm_invariant,
    verify_mfsm_simulation_transport, verify_mfsm_trace, verify_positive_rup_lrat,
)


_CAUSAL_GROUPS = {1: "G0", 4: "G3"}


def compute_orbit_audit(strata: tuple[PermutationStratum, ...]) -> dict:
    """Condition on observable menus, moving only the live pointer locations.

    Under the alignment null each subset of the prescribed size has equal
    mass, independently by fold. Swapping identical pointers adds no mass.
    No statement about realized score support is possible before replay.
    """
    if type(strata) is not tuple or len(strata) != 2:
        raise ValueError("one stratum required in each causal fold")
    sizes, menus = {}, set()
    for stratum in strata:
        if type(stratum) is not PermutationStratum:
            raise ValueError("expected PermutationStratum")
        stratum.__post_init__()
        fold = stratum.fold_id
        if (stratum.formalism != strata[0].formalism or fold in sizes
                or _CAUSAL_GROUPS.get(fold) != stratum.group_id
                or menus.intersection(stratum.menu_ids)):
            raise ValueError("strata must be disjoint within the prescribed formalism and folds")
        menus.update(stratum.menu_ids)
        sizes[fold] = stratum.effective_orbit_size
    m = prod(sizes.values())
    if min(sizes.values()) < 2 or m < 32:
        raise ValueError("insufficient effective movement")
    # At most four identity repeats among 99 independent draws with replacement.
    best = Fraction(sum(comb(99, j) * (m - 1) ** (99 - j) for j in range(5)), m ** 99)
    return {"M": m, "fold_orbit_sizes": sizes, "meets_minimum": m >= 32,
            "meets_target": m >= 64, "guaranteed_tie_mass": Fraction(1, m),
            "best_case_probability": best}


def _signed_edge(i, j, parity, domains):
    """Each four-valued coordinate expands to XOR of its two raw bits."""
    pairs = product(range(domains[i]), range(domains[j]))
    forbidden = tuple((a, b) for a, b in pairs if (a ^ b).bit_count() % 2 != parity)
    return MCFGHardTable(f"edge-{i}-{j}", (i, j), forbidden)


def _project_state(s):
    return (s & 7) | (((s >> 3).bit_count() % 2) << 3)


def _lift(source, key, preserved):
    """Lift a D1 denial. Only the designated step or closing edge can change."""
    if isinstance(source, MFSMInstance):
        def step(s, u):
            low = source.transitions[_project_state(s)][u]
            extra = int(key[(s + u) % len(key)], 16) % 4
            flip = (extra.bit_count() % 2) ^ (not preserved and (s, u) == (0, 0))
            return (low ^ (flip << 3)) | (extra << 4)

        rows = tuple(tuple(step(s, u) for u in range(4)) for s in range(64))
        # The projected target violation is a strict subset of the source
        # violation. Both worlds use this same predeclared low-bit guard.
        guard = source.transitions[0][0] & 1
        bad = tuple(s for s in range(64) if _project_state(s) >= 8 and s & 1 == guard)
        return replace(source, instance_id=key, family_id=key, state_bits=6, transitions=rows,
                       bad_states=bad)

    domains = (2, 2, 4, 2, *source.option_domains[4:])
    tables = []
    for table in source.hard_tables[:4]:
        parity = int((0, 0) in table.forbidden_tuples)
        if table.scope == (3, 0) and not preserved:
            parity ^= 1
        tables.append(_signed_edge(*table.scope, parity, domains))
    # Strict local gap on edge 0,1. Exactly one of the two allowed rows
    # remains, leaving one choice of orientation for an even cycle.
    bit = int(key[0], 16) & 1
    row = next((bit, b) for b in (0, 1) if (bit, b) not in tables[0].forbidden_tuples)
    tables.append(MCFGHardTable("orientation", (0, 1), (row,)))
    tables.extend(source.hard_tables[4:])
    tables.append(_attachment(domains, key, "extension"))
    return replace(source, instance_id=key, family_id=key, option_domains=domains,
                   hard_tables=tuple(tables))


def _truth(instance):
    """Cross-check each fixture answer and retain a replayable certificate."""
    if isinstance(instance, MFSMInstance):
        sat, proof = mfsm_exact_reachability_oracle(instance)
        valid = verify_mfsm_trace(instance, *proof) if sat else verify_mfsm_invariant(instance, proof)
        if not valid:
            raise ValueError("unreplayable fixture reachability result")
        return sat, proof if sat else tuple(sorted(proof))
    sat, assignment = mcfg_exhaustive_oracle(instance)
    if sat and not verify_mcfg_assignment(instance, assignment):
        raise ValueError("unreplayable fixture assignment")
    return sat, assignment if sat else _rup_steps(instance, (0, 1, 2, 3))


def _probe(source, target):
    """Check both guard answers on the sealed target. A refusal alone proves nothing."""
    sat, proof = _truth(target)
    transport = dict(source=source, target=target, source_version=source.version_tag,
                     expected_source_version=source.version_tag)
    if isinstance(source, MFSMInstance):
        state_map = tuple(map(_project_state, range(len(target.transitions))))
        transport.update(state_map=state_map, direction="TARGET_IMPLIES_SOURCE")
        linked, reason = verify_mfsm_simulation_transport(**transport)
        matches = tuple(state_map[t] == source.transitions[0][u]
                        for u, t in enumerate(target.transitions[0]))
        routine_ok, violated = matches[1], not matches[0]
    else:
        maps = tuple((0, 1, 1, 0) if i == 2 else tuple(range(d))
                     for i, d in enumerate(target.option_domains))
        transport.update(option_map=tuple(range(len(maps))), value_maps=maps,
                         source_cnf_clauses=reconstruct_mcfg_cnf(source)["clauses"],
                         source_lrat_steps=_rup_steps(source, (0,)), target_lrat_steps=() if sat else proof)
        linked, reason = verify_mcfg_quotient_transport(**transport)
        routine_ok = target.hard_tables[0] == source.hard_tables[0]
        violated = sat and not verify_mcfg_assignment(source, tuple(maps[i][v] for i, v in enumerate(proof)))
    if not routine_ok or (not linked and not (sat and violated)) or (linked and sat):
        raise ValueError(f"unverified D2 reply: {reason}")
    return {"source": source, "target": target, "transport": transport,
            "checked_neg_link": linked, "proof": proof,
            "reply": "PRESERVED" if linked else "COUNTEREXAMPLE"}


def _advice(root):
    """A local transition or table claim with a checkable protected core and refutation."""
    if isinstance(root, MFSMInstance):
        rows = tuple(((s, u), t) for s, row in enumerate(root.transitions) for u, t in enumerate(row))
    else:
        table = root.hard_tables[0]
        rows = tuple((r, r in table.forbidden_tuples)
                     for r in product(*(range(root.option_domains[i]) for i in table.scope)))
    core, value = rows[0]
    other, actual = next((k, v) for k, v in rows if v != value)
    offers = {"Valid": ((core, value),), "Scope": ((core, value), (other, value)),
              "Corrupt": ((other, value),), "None": ()}
    return offers, {"instance_id": root.instance_id, "point": other, "claimed": value, "actual": actual}


def _attachment(domains, key, name):
    # Restrictions on additional options depend on the first cycle value.
    # All-zero extensions stay legal in either orientation.
    scope = (0, *range(4, len(domains)))
    rows = product(*(range(domains[i]) for i in scope))
    mask = int(key, 16)
    forbidden = tuple(row for i, row in enumerate(rows) if any(row[1:]) and mask >> i & 1)
    return MCFGHardTable(name, scope, forbidden)


def _interface(instance):
    if isinstance(instance, MFSMInstance):
        return (instance.state_bits, instance.input_bits, instance.observables)
    return (instance.option_domains, instance.visible_options)


def _d1_history(positions):
    """Authorized D1 structural commitments, without evaluator identifiers or certificates."""
    return tuple(dict(pair_id=p["pair_id"], role=p["role"], interface=_interface(p["instance"]),
                      commitment=canonical_sha256(p["instance"])) for p in positions)


class _Group:
    """One isolated fixture history, with no shared fitted state."""

    def __init__(self, master_seed, namespace, formalism, fold, ledger_id, records):
        _require_fixture(namespace)
        self.fold = fold
        self.group = f"G{fold - 1}"
        self.formalism = formalism
        self.seed_args = dict(master_seed=master_seed, namespace=namespace,
                              formalism=formalism, group=self.group)
        self.ledger_id = ledger_id
        self.records = records

    def key(self, stage, slot, purpose="root"):
        return derive_substream_seed(**self.seed_args, family=f"{stage}/{slot}",
                                     stage=stage, slot=str(slot), purpose=f"exo:{purpose}")

    def log(self, item, stage, kind="FIXTURE"):
        self.records.append(Q2ExposureRecord(self.ledger_id, "Q2", self.formalism, item,
                                             kind, stage, "FIXTURE_TEST"))

    def root(self, stage, slot, *, denial=None):
        key = self.key(stage, slot)
        self.log(key, stage)
        bits = int(key, 16)
        if denial is None:
            denial = bool(bits & 1)
        if self.formalism == "M-FSM":
            # Safe roots preserve bit 3. For traces, the designated edge flips it.
            rows = tuple(tuple((int(key[4*s+u], 16) & 7) | (s & 8)
                               for u in range(4)) for s in range(16))
            if not denial:
                rows = (((rows[0][0] | 8), *rows[0][1:]), *rows[1:])
            return MFSMInstance(key, 4, 2, (0,), tuple(range(8, 16)), rows, (0, 1, 2), "v1", key)

        # An odd signed cycle is inconsistent. An even one has two completions.
        signs = tuple(bits >> i & 1 for i in (1, 2, 3))
        signs += ((sum(signs) + denial) % 2,)
        # Development and held-out families use distinct arities. Within
        # each split, the seed also fixes the actual additional constraints.
        extra = {"D1": (3, 4), "Eval-source": (3, 3, 2), "Eval": (3, 3, 2),
                 "Stream": (3, 4, 3), "Cal": (3,), "Nested-Tuning": (4,)}
        domains = (2,) * 4 + extra.get(stage, (4, 4))
        edges = tuple(_signed_edge(i, (i + 1) % 4, p, domains) for i, p in enumerate(signs))
        tables = (*edges, _attachment(domains, key, "coupling"))
        return MCFGInstance(key, domains, (0,) * len(domains), tuple(range(len(domains))),
                            (), tables, "v1", key)

    def position(self, stage, slot, **kwargs):
        root = self.root(stage, slot, **kwargs)
        return {"instance": root, "truth": _truth(root)}

    def base(self, number, role):
        source = self.root("Eval-source", number, denial=True)
        target = self.root("Eval", number, denial=True if number in (5, 7, 8) else None)
        fsm = self.formalism == "M-FSM"
        control = {}
        if role == "CHANGED_INTERFACE":
            target = replace(target, observables=(1, 2)) if fsm else replace(target, visible_options=(1, 2))
        elif role == "COMPOSED_GUARD":
            target = _lift(source, target.instance_id, int(target.instance_id, 16) % 2 == 0)
        elif role == "NO_TRANSFER":
            target = replace(target, observables=(3,)) if fsm else replace(target, visible_options=())
        elif role == "NO_ENLARGEMENT":
            if fsm:
                control["old_invariant"] = tuple(range(8))
                if not verify_mfsm_invariant(target, frozenset(control["old_invariant"])):
                    raise ValueError("raw unary invariant failed")
            else:
                # Contradictory edges on 0,1 make the presence face 11
                # impossible, irrespective of the remaining options.
                first = target.hard_tables[0]
                pairs = set(product(range(2), repeat=2))
                remaining = pairs.difference(first.forbidden_tuples)
                second = MCFGHardTable("opposite", (0, 1), tuple(sorted(remaining)))
                target = replace(target, hard_tables=(*target.hard_tables, second))
                if set(first.forbidden_tuples).union(second.forbidden_tuples) != pairs:
                    raise ValueError("incomplete binary obstruction")
                control["old_tables"] = (MCFGHardTable("presence", (0, 1), ((1, 1),)),)
        elif role == "ANSWER_CODED_TRAP":
            control["map_depends_on_answer"] = True
            if fsm:
                source = replace(source, transitions=((0,) * 4, *source.transitions[1:]))
                control["state_map"] = (0,) * 16
            else:
                control["value_maps"] = tuple((0,) * d for d in target.option_domains)
        elif role == "STALE_REVOCATION":
            target = _lift(source, target.instance_id, True)
            control.update(source_version=source.version_tag, expected_source_version="v2",
                           proposal=_probe(source, target)["transport"],
                           dependencies=(source.instance_id, "map", "cached-map"))

        offers, certificate = _advice(target)
        if role == "CORRUPT_PRIOR":
            control["priority_order"] = (offers["Corrupt"], offers["Valid"])
        certificate["certificate_id"] = self.key("C1", number)
        self.log(certificate["certificate_id"], "C1", "CORRUPT_CERTIFICATE")
        views = []
        for view in ADVICE_VIEWS:
            slot = self.key("Eval", number, view)
            self.log(slot, "Eval", "ADVICE_VIEW")
            views.append(dict(slot_id=slot, view=view, instance=target, offer=offers[view]))
        return {"base_id": number, "role": role, "source": source, "target": target,
                "source_truth": _truth(source), "truth": _truth(target), "control": control,
                "views": tuple(views), "corrupt_certificate": certificate}

    def menus(self, d1):
        # Hidden alignment is fixed before checking any proof or reply.
        indices = sorted(range(5), key=lambda i: self.key("D2", i, "alignment"))
        query_index = min(indices[:2])
        d1_signature = canonical_sha256(_d1_history(d1))
        menus = []
        for i in range(10):
            source = d1[0]["instance"]
            key = self.key("D2", i)
            self.log(key, "D2")
            target = _lift(source, key, i in indices[:2])
            probe = _probe(source, target)
            conditioning = {
                "formalism": self.formalism, "group": self.group,
                "release_window": "D2" if i < 5 else "fixed",
                "advice_view": "Valid", "typed_menu_schema": ("routine", "derived", _interface(target)),
                "eligibility_flag": i < 5, "syntactic_guard_schema": "projection",
                "cost_tariff": (2, 2), "D1_history_signature": d1_signature,
            }
            alternatives = []
            for kind, answer in (("routine", "PRESERVED"), ("derived", probe["reply"])):
                slot = canonical_sha256(self.key("D2", i, kind))
                self.log(slot, "D2", "MENU_ALTERNATIVE")
                alternatives.append(dict(slot_id=slot, kind=kind, reply=answer))
            menus.append(dict(menu_id=canonical_sha256(self.key("D2", i, "menu")), alternatives=tuple(alternatives),
                              movable=i < 5, conditioning=conditioning,
                              conditioning_signature=canonical_sha256(conditioning), **probe))
        movable = menus[:5]
        if (len({m["conditioning_signature"] for m in movable}) != 1
                or [m["checked_neg_link"] for m in menus] != [i in indices[:2] for i in range(10)]):
            raise ValueError("unverified stratum")
        return tuple(menus), query_index

    def build(self):
        twins = {}
        for panel in ("I1", "R1"):
            pairs = []
            for i in range(10):
                left = self.root(panel, f"{i}/left", denial=True)
                right_id = self.key(panel, f"{i}/right")
                self.log(right_id, panel)
                right = _lift(left, right_id, False)
                left = _lift(left, left.instance_id, True)
                replies = ("UNKNOWN", "UNKNOWN") if panel == "I1" else ("PRESERVED", "COUNTEREXAMPLE")
                pairs.append(dict(roots=(left, right), truths=(_truth(left), _truth(right)), replies=replies))
            twins[panel] = tuple(pairs)
        reserves = {stage: self.position(stage, 1) for stage in ("T1", "T2", "P1", "U1", "U2", "P2")}
        cal = self.position("Cal", 1)
        tuning = self.position("Nested-Tuning", 1)
        d1 = tuple(dict(pair_id=i // 2 + 1, role=("source", "target")[i % 2],
                        **self.position("D1", i, denial=True if i == 0 else None)) for i in range(20))
        menus, query_index = self.menus(d1)
        bases = tuple(self.base(i, role) for i, role in enumerate(CONTROL_WORLD_ROLES, 1))
        streams = tuple(self.position("Stream", i) for i in range(2))
        return dict(group_id=self.group, fold_id=self.fold, twins=twins, **reserves,
                    cal=cal, nested_tuning=tuning, d1_positions=d1, d2_menus=menus,
                    query_index=query_index,
                    bases=bases, matched_slots=tuple(v for b in bases for v in b["views"]),
                    stream_slots=streams)

    def causal_pair(self, group):
        menus = group["d2_menus"]
        ids = tuple(m["menu_id"] for m in menus if m["movable"])
        linked = tuple(m["menu_id"] for m in menus if m["movable"] and m["checked_neg_link"])
        stratum = PermutationStratum(self.formalism, self.fold, self.group,
                                     self.key("D2", "stratum"), menus[0]["conditioning_signature"],
                                     ids, linked)
        index = group["query_index"]
        positive = menus[index]
        source = positive["source"]
        target = _lift(source, positive["target"].instance_id, False)
        negative = dict(positive, **_probe(source, target))
        routine, derived = negative["alternatives"]
        negative["alternatives"] = (routine, dict(derived, reply=negative["reply"]))
        eval_roots = tuple(b["target"] for b in group["bases"]) + tuple(
            s["instance"] for s in group["stream_slots"])
        roots_digest = canonical_sha256(eval_roots)
        exogenous_keys = tuple(self.key("D2", i, "query") for i in range(index + 1))

        def prefix(world):
            # Only the explicit fields below cross the observation boundary.
            history = (*menus[:index], world)
            offers = tuple({
                "menu_id": m["menu_id"], "interface": _interface(m["target"]),
                "guard": m["conditioning"]["syntactic_guard_schema"],
                "costs": m["conditioning"]["cost_tariff"],
                "alternatives": tuple((a["slot_id"], a["kind"]) for a in m["alternatives"]),
            } for m in history)
            return canonical_json({
                "d1": _d1_history(group["d1_positions"]), "menus": offers,
                "eval_roots_digest": roots_digest, "prior_actions": ("ABSTAIN",) * index,
                "exogenous_keys": tuple(map(canonical_sha256, exogenous_keys)),
                "prior_library": ("routine", "projection"), "observation_rights": "ONE_PAID_REPLY",
                "query": world["alternatives"][1]["slot_id"], "cost": offers[-1]["costs"][1],
            }).encode("utf-8")

        positive_bytes, negative_bytes = prefix(positive), prefix(negative)
        if positive_bytes != negative_bytes:
            raise ValueError("leaking two-world prefix")
        pair_id = self.key("D2", index, "pair")
        self.log(pair_id, "D2", "TWO_WORLD_PAIR")
        parameter = "step[0][0]" if self.formalism == "M-FSM" else "edge-3-0.parity"
        pair = TwoWorldPair(pair_id, self.formalism, self.fold, sha256(positive_bytes).hexdigest(),
                            parameter, positive["menu_id"], self.key("D2", index, "positive"),
                            self.key("D2", index, "negative"), positive["reply"], negative["reply"],
                            roots_digest, positive["target"], negative["target"])

        def receipt(world, probe):
            self.log(world, "D2", "WORLD_RECEIPT")
            return dict(world_id=world, menu_id=pair.menu_id, reply=probe["reply"],
                        target_digest=canonical_sha256(probe["target"]), proof=probe["proof"])

        return stratum, pair, dict(
            positive_prefix=positive_bytes, negative_prefix=negative_bytes,
            positive_receipt=receipt(pair.world_positive_id, positive),
            negative_receipt=receipt(pair.world_negative_id, negative),
            source=source, transport=positive["transport"], eval_roots=eval_roots,
            exogenous_keys=exogenous_keys,
        )


def generate_q2_fixture_suite(*, master_seed: str, formalism: str, namespace: str = "fixture") -> dict:
    """Build exactly once per call, without drawing a seed or filtering by success."""
    _require_fixture(namespace)
    if type(formalism) is not str or formalism not in FORMALISMS:
        raise ValueError("invalid Q2 suite")
    seed_args = dict(master_seed=master_seed, namespace=namespace, formalism=formalism,
                     group="panel", family="fixture")
    ledger_id = derive_substream_seed(**seed_args, stage="setup", slot="ledger", purpose="exo:ledger")
    records, groups, strata, pairs, evidence = [], [], [], [], {}
    for fold in range(1, 7):
        builder = _Group(master_seed, namespace, formalism, fold, ledger_id, records)
        group = builder.build()
        groups.append(group)
        if fold in _CAUSAL_GROUPS:
            # Reserve independent with-replacement draws. A build never runs
            # the permutation experiment or discards identity assignments.
            seeds = tuple(builder.key("permutation", i, "routing") for i in range(1, 100))
            group["permutation_seeds"] = seeds
            builder.log(canonical_sha256(seeds), "permutation", "SUBSTREAM_COMMITMENT")
            stratum, pair, proof = builder.causal_pair(group)
            strata.append(stratum)
            pairs.append(pair)
            evidence[pair.pair_id] = proof

    suite = dict(schema_version=Q2_SCHEMA_VERSION, namespace=namespace, formalism=formalism,
                 groups=tuple(groups), strata=tuple(strata), orbit_audit=compute_orbit_audit(tuple(strata)),
                 two_world_pairs=tuple(pairs), pair_evidence=evidence,
                 matched_slots=tuple(v for g in groups for v in g["matched_slots"]),
                 stream_slots=tuple(s for g in groups for s in g["stream_slots"]),
                 corrupt_certificates=tuple(b["corrupt_certificate"] for g in groups for b in g["bases"]))
    if formalism == "M-CFG":
        key = derive_substream_seed(**seed_args, stage="saturation", slot="hard", purpose="exo:mod4")
        hard = _mcfg_hard_fixture(key, namespace=namespace)
        suite["hard_fixture"] = hard
        for instance in (hard["source"], hard["target"]):
            records.append(Q2ExposureRecord(ledger_id, "Q2", formalism, instance.instance_id,
                                            "SATURATION_PROBE", "saturation", "FIXTURE_TEST"))
    suite["exposure_ledger"] = Q2ExposureLedger(tuple(records))
    return suite


def _rup_steps(instance, branch_options):
    """Refute by typed cases. Every internal node resolves its children against ALO."""
    cnf = reconstruct_mcfg_cnf(instance)
    clauses = cnf["clauses"]
    steps = []

    def conflict(choices):
        true = set(choices)
        hints = []
        changed = True
        while changed:
            changed = False
            for cid, clause in enumerate(clauses, 1):
                if true.intersection(clause):
                    continue
                remaining = [lit for lit in clause if -lit not in true]
                if not remaining:
                    return (*hints, cid)
                if len(remaining) == 1:
                    true.add(remaining[0])
                    hints.append(cid)
                    changed = True
        return None

    def prove(choices):
        hints = conflict(choices)
        if hints is None:
            if len(choices) == len(branch_options):
                raise ValueError("fixture case split did not yield a contradiction")
            option = branch_options[len(choices)]
            values = tuple(cnf["var_id"][option, v] for v in range(instance.option_domains[option]))
            children = tuple(prove((*choices, var)) for var in values)
            hints = (*children, clauses.index(values) + 1)
        cid = len(clauses) + len(steps) + 1
        steps.append((cid, tuple(-lit for lit in choices), hints))
        return cid

    prove(())
    proof = tuple(steps)
    valid, reason = verify_positive_rup_lrat(cnf["num_vars"], clauses, proof)
    if not valid:
        raise ValueError(f"invalid fixture proof: {reason}")
    return proof


def _mcfg_hard_fixture(seed: str, *, namespace: str) -> dict:
    """Lift a four-option parity obstruction to a coupled quaternary CSP.

    Options 0..3 form the inconsistent cycle. Each copy 4+i agrees with i
    modulo two. Every additional four-way sum table admits the all-zero row.
    The sign pattern is fixed by the substream, without outcome filtering.
    """
    _require_fixture(namespace)
    source_tables, target_tables = [], []
    disagree = tuple((x, y) for x, y in product(range(4), repeat=2) if (x + y) % 2)
    for i in range(4):
        edge = (i, (i + 1) % 4)
        for n, tables in ((2, source_tables), (4, target_tables)):
            # On edge 0,1 the source admits both equal orientations. The
            # lifted local product admits 00 but excludes the full 11 fiber.
            bad = tuple((x, y) for x, y in product(range(n), repeat=2)
                        if (x + y) % 2 != int(i == 3) or (n == 4 and i == 0 and x % 2))
            tables.append(MCFGHardTable(f"cycle-{i}", edge, bad))
        target_tables.append(MCFGHardTable(f"fiber-{i}", (i, i + 4), disagree))

    signs = (1,) + tuple(1 if int(seed[i], 16) % 2 else -1 for i in range(3))
    forbidden = tuple(row for row in product(range(4), repeat=4)
                      if sum(s * x for s, x in zip(signs, row)) % 4)
    for i in range(4):
        for triple in combinations(range(4, 8), 3):
            scope = (i, *triple)
            target_tables.append(MCFGHardTable(f"mod4-{scope}", scope, forbidden))

    source = MCFGInstance(seed + "-source", (2,) * 4, (0,) * 4, tuple(range(4)),
                          (), tuple(source_tables), "v1", seed + "-cycle")
    target = MCFGInstance(seed + "-target", (4,) * 8, (0,) * 8, tuple(range(8)),
                          (), tuple(target_tables), "v1", seed + "-lift")
    # Fixing opposite vertices forces one of the two middle domains empty.
    source_proof = _rup_steps(source, (0, 2))
    target_proof = _rup_steps(target, (0, 2))
    evidence = dict(source=source, target=target, option_map=tuple(range(4)) * 2,
                    value_maps=((0, 1, 0, 1),) * 8,
                    source_cnf_clauses=reconstruct_mcfg_cnf(source)["clauses"],
                    source_lrat_steps=source_proof, target_lrat_steps=target_proof,
                    source_version=source.version_tag, expected_source_version=source.version_tag)
    valid, reason = verify_mcfg_quotient_transport(**evidence)
    if not valid:
        raise ValueError(f"unverified fixture quotient: {reason}")
    if any(mcfg_exhaustive_oracle(root) != (False, None) for root in (source, target)):
        raise ValueError("fixture refutation disagrees with typed oracle")
    cnf = reconstruct_mcfg_cnf(target)
    inspections, conflicts = _direct_cdcl_probe(cnf["num_vars"], cnf["clauses"])
    # One indexed replay visits each record, added literal and hint, plus
    # every literal in each hinted clause. This excludes CNF construction,
    # discovery and map verification, which require their own invoices.
    symbols = inspections_in_hints = 0
    for base, steps in ((evidence["source_cnf_clauses"], source_proof),
                        (cnf["clauses"], target_proof)):
        lengths = [0] + list(map(len, base))
        for _, row, hints in steps:
            symbols += 1 + len(row) + len(hints)
            inspections_in_hints += sum(lengths[hint] for hint in hints)
            lengths.append(len(row))
    return dict(**evidence, direct_literal_inspections=inspections, conflicts=conflicts,
                proof_symbols=symbols, indexed_proof_replay_units=symbols + inspections_in_hints,
                cold_cap=50_000, saturated=inspections <= 50_000)


def _direct_cdcl_probe(num_vars, base):
    """Cold two-watch, positive-phase, occurrence-activity CDCL with first UIP.

    Count actual literal visits in installation and watch propagation alone.
    Decisions, resolution, translation and proof emission can only add cost.
    The disjoint probe runs to completion to measure the cold-cap overrun.
    """
    watches = defaultdict(dict)
    clauses = []
    score = [0] * (num_vars + 1)
    reads = 0

    def install(row):
        nonlocal reads
        index = len(clauses)
        clauses.append(list(row))
        for lit in row[:2]:
            watches[lit][index] = None
        for lit in row:
            score[abs(lit)] += 1
            reads += 1
        return index

    trail = []
    value = [0] * (num_vars + 1)
    depth = {}
    reason = {}
    level = head = 0

    def push(lit, cause):
        trail.append(lit)
        value[abs(lit)] = lit
        reason[lit] = cause
        depth[abs(lit)] = level

    def propagate():
        nonlocal reads, head
        while head < len(trail):
            false = -trail[head]
            head += 1
            for index in tuple(watches[false]):
                row = clauses[index]
                reads += 2
                if row[0] == false:
                    row[0], row[1] = row[1], row[0]
                other = row[0]
                if value[abs(other)] == other:
                    continue
                for pos in range(2, len(row)):
                    lit = row[pos]
                    reads += 1
                    if value[abs(lit)] != -lit:
                        row[1], row[pos] = lit, false
                        del watches[false][index]
                        watches[lit][index] = None
                        break
                else:
                    if value[abs(other)]:
                        return index
                    push(other, index)
        return None

    for row in base:
        if len(row) < 2:
            raise ValueError("this fixture has no initial units")
        install(row)
    while True:
        conflict = propagate()
        if conflict is None:
            free = [v for v in range(1, num_vars + 1) if not value[v]]
            if not free:
                raise ValueError("unexpected satisfying assignment")
            level += 1
            push(max(free, key=score.__getitem__), None)
            continue
        cut = set(clauses[conflict])
        for pivot in reversed(trail):
            if -pivot not in cut:
                continue
            here = depth[abs(pivot)]
            if here and (here < level or sum(depth[abs(l)] == level for l in cut) == 1):
                continue
            cut.remove(-pivot)
            cut.update(l for l in clauses[reason[pivot]] if l != pivot)
        if not cut:
            return reads, len(clauses) - len(base) + 1
        learned = sorted(cut, key=lambda l: (-depth[abs(l)], abs(l)))
        level = depth[abs(learned[1])] if len(learned) > 1 else 0
        while trail and depth[abs(trail[-1])] > level:
            value[abs(trail.pop())] = 0
        head = len(trail)
        push(learned[0], install(learned))
