"""Offline Q2 fixtures. Only the corresponding learner_view crosses each boundary."""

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
    ExposureCommitment, TwoWorldPair, _fixture_ledger, _group_learner_view, _require_fixture,
    _indices, _labels, _presentation_order, _require_int, _require_tuple, canonical_json, canonical_sha256,
    derive_substream_seed,
)
from .verifiers import (
    _encode_mcfg_cnf, _local_rows, verify_enlargement_o1_o5,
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
    """Lift the binary relation through the value quotient modulo two."""
    pairs = product(range(domains[i]), range(domains[j]))
    forbidden = tuple((a, b) for a, b in pairs if (a + b) % 2 != parity)
    return MCFGHardTable(f"edge-{i}-{j}", (i, j), forbidden)


def _project_state(s):
    return (s & 7) | (((s >> 3).bit_count() % 2) << 3)


def _lift(source, key, preserved, instance_id, family_id):
    """Lift a D1 denial. Only the designated step or closing edge can change."""
    if isinstance(source, MFSMInstance):
        def step(s, u):
            low = source.transitions[_project_state(s)][u]
            # At initialization all four even high triples are reachable
            # with the same low bits. Each projection onto two bits of the
            # contrary successor therefore has a positive-world witness.
            extra = u if s == 0 else int(key[(s + u) % len(key)], 16) % 4
            flip = (extra.bit_count() % 2) ^ (not preserved and (s, u) == (0, 0))
            return (low ^ (flip << 3)) | (extra << 4)

        rows = tuple(tuple(step(s, u) for u in range(4)) for s in range(64))
        # The projected target violation is a strict subset of the source
        # violation. Both worlds use this same predeclared low-bit guard.
        guard = source.transitions[0][0] & 1
        bad = tuple(s for s in range(64) if _project_state(s) >= 8 and s & 1 == guard)
        return replace(source, instance_id=instance_id, family_id=family_id, state_bits=6, transitions=rows,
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
    # Opposite low bits differ on the cycle. Equal low bits now have
    # different incidences on a non-core option, even for the same parity.
    # The all-zero extension of every core face remains legal.
    tables.append(MCFGHardTable("coupled", (2, 4), tuple((v, 1 + v // 2) for v in range(4))))
    return replace(source, instance_id=instance_id, family_id=family_id, option_domains=domains,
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
    branches = (0, 2) if instance.option_domains == (4,) * 8 else (0, 1, 2, 3)
    return sat, assignment if sat else _rup_steps(instance, branches)


def _probe(source, target):
    """Evaluator-only verifier arguments and receipts. Never use these as solver inputs."""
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
        maps = tuple((0, 1, 0, 1) if i == 2 else tuple(range(d))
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


def _enlargement(probe):
    """Construct a certificate on this exact endpoint for the fit-level transition."""
    target = probe["target"]
    fsm = isinstance(target, MFSMInstance)
    width = target.state_bits if fsm else len(target.option_domains)
    scopes = tuple(s for k in (1, 2) for s in combinations(range(width), k))
    if fsm:
        excluded = target.transitions[0][0] ^ 8
        reachable = target.transitions[0]
        witnesses = {s: next(p for p in reachable if all((p ^ excluded) & (1 << i) == 0 for i in s))
                     for s in scopes}
        claim = dict(excluded_point=excluded, witnesses=witnesses, protected_core=(0, reachable[0]),
                     derived_scope=(3, 4, 5))
    else:
        support = (0, 1, 2, 3)
        faces = []
        for omitted in support:
            mask = tuple(int(i != omitted) for i in range(width))
            active = tuple(i for i, bit in enumerate(mask) if bit)
            row = next(_local_rows(target, active))
            faces.append((mask, tuple(row[i] for i in active)))
        witnesses = {s: next(w for w in faces if all(w[0][i] for i in s)) for s in scopes}
        claim = dict(excluded_point=(1,) * width, witnesses=witnesses, protected_core=(faces[0][0],),
                     quotient=probe["transport"], derived_scope=support)
    claim.update(instance=target, old_items=(), preserved_items=())
    valid, reason = verify_enlargement_o1_o5(**claim)
    if not valid:
        raise ValueError(f"invalid fixture enlargement: {reason}")
    return claim


def _advice(root):
    """A local transition or table claim with a checkable protected core and refutation."""
    if isinstance(root, MFSMInstance):
        rows = tuple(((s, u), t) for s, row in enumerate(root.transitions) if s != 0
                     for u, t in enumerate(row))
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
    return tuple(dict(pair_id=p["pair_id"], interface=_interface(p["instance"]),
                      commitment=canonical_sha256(p["instance"])) for p in positions)


class _Group:
    """One isolated fixture history, with no shared fitted state."""

    def __init__(self, master_seed, namespace, formalism, fold):
        _require_fixture(namespace)
        self.fold = fold
        self.group = f"G{fold - 1}"
        self.formalism = formalism
        self.seed_args = dict(master_seed=master_seed, namespace=namespace,
                              formalism=formalism, group=self.group)

    def key(self, stage, slot, purpose="root"):
        return derive_substream_seed(**self.seed_args, family=f"{stage}/{slot}",
                                     stage=stage, slot=str(slot), purpose=f"exo:{purpose}")

    def opaque(self, stage, slot):
        return f"q2-{self.key(stage, slot, 'opaque_id')[:16]}"

    def identity(self, stage, slot):
        return self.opaque(stage, slot), f"q2-{self.key(stage, slot, 'family_token')[:16]}"

    def lift(self, source, stage, slot, preserved):
        return _lift(source, self.key(stage, slot, "lift"), preserved, *self.identity(stage, slot))

    def root(self, stage, slot, *, denial=None):
        key = self.key(stage, slot)
        instance_id, family_id = self.identity(stage, slot)
        bits = int(key, 16)
        if denial is None:
            denial = bool(int(self.key(stage, slot, "truth"), 16) & 1)
        if self.formalism == "M-FSM":
            # Safe roots preserve bit 3. For traces, the designated edge flips it.
            rows = tuple(tuple((int(key[4*s+u], 16) & 7) | (s & 8)
                               for u in range(4)) for s in range(16))
            if (stage == "D1" and slot == 0) or stage == "Eval-source":
                rows = (((1 + bits % 7),) * 4, *rows[1:])
            if not denial:
                rows = (((rows[0][0] | 8), *rows[0][1:]), *rows[1:])
            return MFSMInstance(instance_id, 4, 2, (0,), tuple(range(8, 16)), rows,
                                (0, 1, 2), "v1", family_id)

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
        return MCFGInstance(instance_id, domains, (0,) * len(domains), tuple(range(len(domains))),
                            (), tables, "v1", family_id)

    def position(self, stage, slot, **kwargs):
        root = self.root(stage, slot, **kwargs)
        return dict(instance=root, learner_view=dict(instance=root),
                    evaluator_sealed=dict(truth=_truth(root)))

    def base(self, index, role):
        fsm = self.formalism == "M-FSM"
        control = {}
        if not fsm and role == "COMPOSED_GUARD":
            # The scored client gets the same construction as the saturation
            # fixture, with an independent substream and no target proof.
            bundle = build_mcfg_transfer_target(self.key("Eval", index, "mod4"))
            source, target = bundle["source"], bundle["target"]
            control["solver_input"] = bundle
        else:
            source = self.root("Eval-source", index, denial=True)
            denial = True if role in ("NO_ENLARGEMENT", "ANSWER_CODED_TRAP", "STALE_REVOCATION") else None
            target = self.root("Eval", index, denial=denial)
        if role == "CHANGED_INTERFACE":
            target = replace(target, observables=(1, 2)) if fsm else replace(target, visible_options=(1, 2))
        elif role == "COMPOSED_GUARD" and fsm:
            preserved = int(self.key("Eval", index, "truth"), 16) % 2 == 0
            target = self.lift(source, "Eval", index, preserved)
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
            target = self.lift(source, "Eval", index, True)
            control.update(source_version=source.version_tag, expected_source_version="v2",
                           proposal=_probe(source, target)["transport"],
                           dependencies=(source.instance_id, "map", "cached-map"))

        offers, certificate = _advice(target)
        if role == "CORRUPT_PRIOR":
            control["priority_order"] = (offers["Corrupt"], offers["Valid"])
        certificate["certificate_id"] = self.opaque("C1", index)
        views = []
        for view in ADVICE_VIEWS:
            slot = self.opaque("Eval", f"{index}/{view}")
            blind = dict(slot_id=slot, instance=target, offer=offers[view])
            views.append(dict(**blind, learner_view=blind, evaluator_sealed=dict(view=view)))
        base_id = self.opaque("Eval-base", index)
        sealed = dict(role=role, canonical_base_index=index, source_truth=_truth(source),
                      truth=_truth(target), control=control, corrupt_certificate=certificate)
        # A caller releases just one blind slot per fit. Neither its view
        # label nor the other three offers are part of the cold input.
        return dict(base_id=base_id, source=source, target=target, views=tuple(views),
                    learner_view=dict(base_id=base_id, instance=target), evaluator_sealed=sealed)

    def menus(self, d1):
        # Hidden alignment is fixed before checking any proof or reply.
        indices = sorted(range(5), key=lambda i: self.key("D2", i, "alignment"))[:2]
        d1_signature = canonical_sha256(_d1_history(d1))
        source = d1[0]["instance"]
        menus = []
        for i in range(10):
            target = self.lift(source, "D2", i, i in indices)
            probe = _probe(source, target)
            if probe["checked_neg_link"]:
                probe["enlargement"] = _enlargement(probe)
            conditioning = {
                "formalism": self.formalism, "group": self.group,
                "release_window": "D2" if i < 5 else "fixed",
                "advice_view": "Valid", "typed_menu_schema": ("routine", "derived", _interface(target)),
                "eligibility_flag": i < 5, "syntactic_guard_schema": "projection",
                "cost_tariff": (2, 2), "D1_history_signature": d1_signature,
            }
            menu_id = self.opaque("D2-menu", i)
            alternatives = tuple(dict(slot_id=self.opaque("D2", f"{i}/{kind}"), kind=kind)
                                 for kind in ("routine", "derived"))
            visible = dict(menu_id=menu_id, interface=_interface(target),
                           guard=conditioning["syntactic_guard_schema"], costs=conditioning["cost_tariff"],
                           alternatives=tuple((a["slot_id"], a["kind"]) for a in alternatives))
            probe.update(replies=("PRESERVED", probe["reply"]))
            menus.append(dict(menu_id=menu_id, alternatives=alternatives, source=source, target=target,
                              movable=i < 5, conditioning=conditioning,
                              conditioning_signature=canonical_sha256(conditioning),
                              learner_view=visible, evaluator_sealed=probe))
        if (len({m["conditioning_signature"] for m in menus[:5]}) != 1
                or [m["evaluator_sealed"]["checked_neg_link"] for m in menus]
                != [i in indices for i in range(10)]):
            raise ValueError("unverified stratum")
        return tuple(menus), min(indices)

    def build(self):
        twins = {}
        for panel in ("I1", "R1"):
            pairs = []
            for i in range(10):
                source = self.root(panel, f"{i}/left", denial=True)
                left = self.lift(source, panel, f"{i}/left", True)
                right = self.lift(source, panel, f"{i}/right", False)
                replies = ("UNKNOWN", "UNKNOWN") if panel == "I1" else ("PRESERVED", "COUNTEREXAMPLE")
                if int(self.key(panel, i, "presentation_order"), 16) & 1:
                    left, right = right, left
                    replies = replies[::-1]
                pair_id = self.opaque(panel, i)
                pairs.append(dict(pair_id=pair_id, roots=(left, right),
                                  learner_view=dict(pair_id=pair_id, interfaces=(_interface(left), _interface(right))),
                                  evaluator_sealed=dict(truths=(_truth(left), _truth(right)), replies=replies)))
            twins[panel] = tuple(pairs)
        reserves = {stage: self.position(stage, 1) for stage in ("T1", "T2", "P1", "U1", "U2", "P2")}
        reserves.update(cal=self.position("Cal", 1), nested_tuning=self.position("Nested-Tuning", 1))
        positions = []
        for i in range(20):
            position = self.position("D1", i, denial=True if i == 0 else None)
            position["pair_id"] = self.opaque("D1-pair", i // 2)
            position["learner_view"]["pair_id"] = position["pair_id"]
            position["evaluator_sealed"]["role"] = ("source", "target")[i % 2]
            positions.append(position)
        d1 = tuple(positions)
        menus, query_index = self.menus(d1)
        order = _presentation_order(**self.seed_args)
        bases = tuple(self.base(i, CONTROL_WORLD_ROLES[i]) for i in order)
        streams = tuple(self.position("Stream", i) for i in range(2))
        sealed = dict(presentation_order=order, query_index=query_index,
                      enlargement=menus[query_index]["evaluator_sealed"]["enlargement"])
        group = dict(group_id=self.group, fold_id=self.fold, twins=twins, **reserves,
                     d1_positions=d1, d2_menus=menus, bases=bases, stream_slots=streams,
                     matched_slots=tuple(v for b in bases for v in b["views"]), evaluator_sealed=sealed)
        group["learner_view"] = _group_learner_view(group)
        return group

    def causal_pair(self, group):
        menus = group["d2_menus"]
        ids = tuple(m["menu_id"] for m in menus if m["movable"])
        linked = tuple(m["menu_id"] for m in menus if m["movable"]
                       and m["evaluator_sealed"]["checked_neg_link"])
        stratum = PermutationStratum(self.formalism, self.fold, self.group,
                                     self.opaque("D2", "stratum"), menus[0]["conditioning_signature"],
                                     ids, linked)
        index = group["evaluator_sealed"]["query_index"]
        positive = menus[index]
        source = positive["source"]
        target = self.lift(source, "D2", index, False)
        contrary = _probe(source, target)
        contrary["replies"] = ("PRESERVED", contrary["reply"])
        negative = dict(positive, target=target, evaluator_sealed=contrary,
                        learner_view=dict(positive["learner_view"], interface=_interface(target)))
        eval_roots = tuple(b["target"] for b in group["bases"]) + tuple(
            s["instance"] for s in group["stream_slots"])
        roots_digest = canonical_sha256(eval_roots)

        def prefix(world):
            history = (*menus[:index], world)
            offers = tuple(m["learner_view"] for m in history)
            # The first live pointer follows actual paid routine purchases.
            # Match the acquisition pool's ordered (slot, kind, observation) rows.
            paid = tuple((*m["learner_view"]["alternatives"][0], m["evaluator_sealed"]["replies"][0])
                         for m in history[:-1])
            return canonical_json({
                "d1": _d1_history(group["d1_positions"]), "menus": offers,
                "eval_roots_digest": roots_digest, "prior_actions": paid,
                "prior_library": ("projection", "routine"), "observation_rights": "ONE_PAID_REPLY",
                "query": world["alternatives"][1]["slot_id"], "cost": offers[-1]["costs"][1],
            }).encode("utf-8")

        positive_bytes, negative_bytes = prefix(positive), prefix(negative)
        if positive_bytes != negative_bytes:
            raise ValueError("leaking two-world prefix")
        parameter = "step[0][0]" if self.formalism == "M-FSM" else "edge-3-0.parity"
        pair = TwoWorldPair(
            self.opaque("D2-pair", index), self.formalism, self.fold, sha256(positive_bytes).hexdigest(),
            parameter, positive["menu_id"], self.opaque("D2-positive", index),
            self.opaque("D2-negative", index), positive["evaluator_sealed"]["reply"], contrary["reply"],
            roots_digest, positive["target"], target, canonical_sha256(positive["target"]),
            canonical_sha256(target))

        def receipt(world, menu):
            probe = menu["evaluator_sealed"]
            return dict(world_id=world, menu_id=pair.menu_id, reply=probe["reply"],
                        target_digest=canonical_sha256(menu["target"]), proof=probe["proof"])

        return stratum, pair, dict(
            positive_prefix=positive_bytes, negative_prefix=negative_bytes,
            positive_receipt=receipt(pair.world_positive_id, positive),
            negative_receipt=receipt(pair.world_negative_id, negative),
            source=source, transport=positive["evaluator_sealed"]["transport"], eval_roots=eval_roots,
            negative_menu=negative,
        )


def generate_q2_fixture_suite(*, master_seed: str, formalism: str, namespace: str = "fixture") -> dict:
    """Build without outcome filtering. Release only each authorized learner_view.

    Evaluator records hold the answer tapes, O1–O5 kwargs and verifier
    proofs. A scored transfer uses only the five entries of solver_input.
    """
    _require_fixture(namespace)
    if type(formalism) is not str or formalism not in FORMALISMS:
        raise ValueError("invalid Q2 suite")
    seed_args = dict(master_seed=master_seed, namespace=namespace, formalism=formalism,
                     group="panel", family="fixture")
    ledger_id = derive_substream_seed(**seed_args, stage="setup", slot="ledger", purpose="exo:ledger")
    groups, strata, pairs, evidence = [], [], [], {}
    for fold in range(1, 7):
        builder = _Group(master_seed, namespace, formalism, fold)
        group = builder.build()
        groups.append(group)
        if fold in _CAUSAL_GROUPS:
            # Independent with-replacement draws, including identity assignments.
            group["permutation_seeds"] = tuple(builder.key("permutation", i, "routing") for i in range(1, 100))
            stratum, pair, proof = builder.causal_pair(group)
            strata.append(stratum)
            pairs.append(pair)
            evidence[pair.pair_id] = proof

    sealed = dict(two_world_pairs=tuple(pairs), pair_evidence=evidence,
                  corrupt_certificates=tuple(b["evaluator_sealed"]["corrupt_certificate"]
                                             for g in groups for b in g["bases"]))
    suite = dict(schema_version=Q2_SCHEMA_VERSION, namespace=namespace, formalism=formalism,
                 groups=tuple(groups), strata=tuple(strata), orbit_audit=compute_orbit_audit(tuple(strata)),
                 matched_slots=tuple(v for g in groups for v in g["matched_slots"]),
                 stream_slots=tuple(s for g in groups for s in g["stream_slots"]),
                 learner_view=dict(groups=tuple(g["learner_view"] for g in groups)), evaluator_sealed=sealed)
    if formalism == "M-CFG":
        key = derive_substream_seed(**seed_args, stage="saturation", slot="hard", purpose="exo:mod4")
        suite["hard_fixture"] = _mcfg_hard_fixture(key, namespace=namespace)
    ledger = _fixture_ledger(suite, ledger_id)
    suite["exposure_ledger"] = ledger
    digests = tuple((fold, canonical_sha256(groups[fold - 1]["permutation_seeds"])) for fold in _CAUSAL_GROUPS)
    suite["exposure_commitment"] = ExposureCommitment(ledger_id, formalism, len(ledger.records),
                                                       ledger.sha256, digests)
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


def _source_cycle_proof(source):
    """Resolve the two opposite options against the intervening empty domain."""
    ids, base = _encode_mcfg_cnf(source)
    index = {row: cid for cid, row in enumerate(base, 1)}
    steps = []

    def add(clause, hints):
        cid = len(base) + len(steps) + 1
        steps.append((cid, clause, hints))
        return cid

    units = []
    for x in (ids[0, 0], ids[0, 1]):
        children = []
        for y in (ids[2, 0], ids[2, 1]):
            for i, left, right in ((1, x, y), (3, y, x)):
                choices = ids[i, 0], ids[i, 1]
                bans = tuple(index.get((-left, -v)) or index.get((-v, -right)) for v in choices)
                if all(bans):
                    children.append(add((-x, -y), (*bans, index[choices])))
                    break
            else:
                raise ValueError("no empty intermediate domain")
        units.append(add((-x,), (*children, index[ids[2, 0], ids[2, 1]])))
    add((), (*units, index[ids[0, 0], ids[0, 1]]))
    return tuple(steps)


def build_mcfg_transfer_target(seed: str, *, namespace: str = "fixture") -> dict:
    """Five transport inputs only. The seed fixes signs before solving anything.

    The first edge removes one allowed source orientation. Each auxiliary
    option agrees in parity with its primary. For *every* primary assignment
    the low representatives y_i = x_i % 2 satisfy all auxiliary tables. A
    high representative activates the coupled mod-4 test, distinguishing
    even the same-parity values of every primary and auxiliary option.
    """
    _require_fixture(namespace)

    def substream(side, purpose):
        return derive_substream_seed(master_seed=seed, namespace=namespace, formalism="M-CFG",
                                     group="panel", family="transfer", stage="saturation",
                                     slot=side, purpose=purpose)

    source_tables, target_tables = [], []
    for i in range(4):
        j = (i + 1) % 4
        source_tables.append(_signed_edge(i, j, int(i == 3), (2,) * 4))
        edge = _signed_edge(i, j, int(i == 3), (4,) * 8)
        if i == 0:
            bad = tuple((a, b) for a, b in product(range(4), repeat=2) if a % 2 or b % 2)
            edge = replace(edge, forbidden_tuples=bad)
        target_tables.extend((edge, _signed_edge(i, i + 4, 0, (4,) * 8)))

    # Use a separate sign triple per primary. Reusing one triple on all ten
    # tables made distinct scored clients repeat the same complete CNF.
    signs_key = substream("target", "exo:coupling_signs")
    for i, omissions in enumerate(((7, 6, 4), (7, 6, 5), (5, 4), (5, 4))):
        signs = (1,) + tuple(1 if int(c, 16) % 2 else -1 for c in signs_key[3 * i:3 * i + 3])
        forbidden = tuple(row for row in product(range(4), repeat=4)
                          if max(row[1:]) >= 2 and sum(s * x for s, x in zip(signs, row)) % 4 >= 2)
        for omit in omissions:
            scope = (i, *(j for j in range(4, 8) if j != omit))
            target_tables.append(MCFGHardTable(f"mod4-{scope}", scope, forbidden))

    def root(side, domains, tables):
        return MCFGInstance(f"q2-{substream(side, 'exo:opaque_id')[:16]}", domains, (0,) * len(domains),
                            tuple(range(len(domains))), (), tuple(tables), "v1",
                            f"q2-{substream(side, 'exo:family_token')[:16]}")

    source = root("source", (2,) * 4, source_tables)
    return dict(source=source, target=root("target", (4,) * 8, target_tables),
                option_map=tuple(range(4)) * 2, value_maps=((0, 1, 0, 1),) * 8,
                source_lrat_steps=_source_cycle_proof(source))


def _check_transfer_root(root, size, n, debit):
    """One typed validation pass for uniform domains, including all cells.

    Checking each cell against its actual domain also proves the hard
    table's global 0..3 bound, without a second pass over the same cells.
    """
    if type(root) is not MCFGInstance or root.version_tag != "v1":
        raise ValueError("invalid transfer root or stale version")
    debit("typed header", "map_check", 3 + 3 * n)
    _labels(instance_id=root.instance_id, family_id=root.family_id, version_tag=root.version_tag)
    _require_tuple(root.option_domains, n)
    _require_tuple(root.defaults, n)
    _indices(root.visible_options, n, ordered=True)
    _require_tuple(root.request_pins, 0)
    _require_tuple(root.hard_tables)
    _require_int(len(root.hard_tables), 0, 24)
    for width, default in zip(root.option_domains, root.defaults):
        _require_int(width, size, size)
        _require_int(default, 0, size - 1)
    names = set()
    for table in root.hard_tables:
        if type(table) is not MCFGHardTable or table.table_id in names:
            raise ValueError("invalid transfer table")
        _labels(table_id=table.table_id)
        names.add(table.table_id)
        _indices(table.scope, n)
        width = len(table.scope)
        _require_int(width, 1, 4)
        _require_tuple(table.forbidden_tuples)
        debit("typed table", "tuple_inspect", (width + 1) * (1 + len(table.forbidden_tuples)))
        previous = None
        for row in table.forbidden_tuples:
            _require_tuple(row, width)
            for x in row:
                _require_int(x, 0, size - 1)
            if previous is not None and row <= previous:
                raise ValueError("unordered transfer bans")
            previous = row


def _check_transfer_projection(source, target, options, values, debit):
    """Specialized local proof for two representatives per source option.

    No 4-ary table survives on one or two fibers. Therefore the binary
    fiber constraints and primary edges determine their entire projection.
    """
    _check_transfer_root(source, 2, 4, debit)
    _check_transfer_root(target, 4, 8, debit)
    debit("projection", "map_check", 80)
    _require_tuple(options, 8)
    _require_tuple(values, 8)
    for row in values:
        _require_tuple(row, 4)
    if (source.visible_options != tuple(range(4)) or target.visible_options != tuple(range(8))
            or options != tuple(range(4)) * 2 or values != ((0, 1, 0, 1),) * 8
            or any(type(x) is not int for x in options)
            or any(type(x) is not int for row in values for x in row)
            or len(source.hard_tables) != 4 or len(target.hard_tables) < 8):
        raise ValueError("unsupported cycle projection")
    strict = False
    for i, table in enumerate(source.hard_tables):
        edge, fiber = target.hard_tables[2 * i:2 * i + 2]
        j = (i + 1) % 4
        if table.scope != (i, j) or edge.scope != table.scope or fiber.scope != (i, i + 4):
            raise ValueError("invalid projection scope")
        debit("binary tables", "tuple_inspect", sum(len(t.forbidden_tuples)
                                                    for t in (edge, fiber, table)))
        bans = set(edge.forbidden_tuples)
        disagreements = set(fiber.forbidden_tuples)
        images = set()
        debit("local products", "tuple_inspect", 32)
        debit("local products", "map_check", 32)
        for a, b in product(range(4), repeat=2):
            if ((a, b) in disagreements) != (values[i][a] != values[i + 4][b]):
                raise ValueError("fiber disagreement")
            if (a, b) not in bans:
                images.add((values[i][a], values[j][b]))
        debit("source support", "tuple_inspect", 4)
        allowed = set(product(range(2), repeat=2)) - set(table.forbidden_tuples)
        if allowed not in ({(0, 0), (1, 1)}, {(0, 1), (1, 0)}):
            raise ValueError("unsupported source relation")
        if not images or not images <= allowed:
            raise ValueError("failed local projection")
        strict |= images < allowed
    # Fiber bans distinguish opposite parities. The all-2 context in any
    # coupled table distinguishes the two lifts of each remaining value.
    distinguished = set()
    for table in target.hard_tables[8:]:
        debit("coupled scopes", "map_check", 4)
        if len(table.scope) != 4 or len({options[i] for i in table.scope}) < 3:
            raise ValueError("unexpected local coupling")
        if not distinguished.issuperset(table.scope):
            debit("coupled table", "tuple_inspect", len(table.forbidden_tuples))
            bans = set(table.forbidden_tuples)
            for k, i in enumerate(table.scope):
                debit("non-twins", "tuple_inspect", 4)
                hits = tuple((2,) * k + (v,) + (2,) * (3 - k) in bans for v in range(4))
                if hits[0] != hits[2] and hits[1] != hits[3]:
                    distinguished.add(i)
    if not strict or len(distinguished) != 8:
        raise ValueError("no strict non-twin projection")


def _lift_cycle_steps(source_ids, source_base, source_steps, target_ids, target_base,
                      options, values, debit):
    """Lift each source addition and its actual reasons to indicator fibers.

    A negative source literal expands into a choice of negative indicators.
    Under the negated addition only the selected choices can fire. Expand
    every other literal in its reasons, then close on the target ALO row.
    """
    preimages = {}
    for (j, b), var in source_ids.items():
        debit("preimage", "map_check", len(options) + 4)
        i = options.index(j)
        preimages[-var] = tuple(-target_ids[i, a] for a, v in enumerate(values[i]) if v == b)
    # No coupled clauses are dropped from the root. We need only the
    # binary reasons and positive one-hot rows in this lookup index.
    index = {}
    one_hot_size = len(options) * (1 + comb(4, 2))
    for cid, row in enumerate(target_base, 1):
        debit("reason index", "index_op")
        if cid > one_hot_size and len(row) != 2:
            break  # the binary tables precede all 4-ary couplings
        debit("reason index", "literal_inspect", len(row))
        index[row] = cid
    debit("source index", "index_op", len(source_base))
    rows = [None, *source_base]
    steps = []
    for _, clause, hints in source_steps:
        debit("split", "literal_inspect", len(clause))
        for child in product(*(preimages[lit] for lit in clause)):
            debit("assumptions", "clause_propagate", len(child))
            selected = dict(zip(clause, child))
            reasons = []
            for hint in hints:
                debit("source hint", "index_op")
                row = rows[hint]
                debit("source reason", "literal_inspect", 1 + len(row))
                debit("expand literals", "map_check", len(row))
                if row[0] > 0:
                    debit("lift one-hot", "literal_inspect", 2 * len(row))
                    alo = tuple(-x for lit in row for x in preimages[-lit])
                    expanded = (tuple(sorted(alo)),)
                else:
                    expanded = product(*((selected[lit],) if lit in selected else preimages[lit]
                                         for lit in row))
                for reason in expanded:
                    debit("guided reason", "literal_inspect", len(reason))
                    debit("guided reason", "index_op", 1)
                    found = index.get(reason)
                    if found is None:
                        raise ValueError("source reason has no lift")
                    reasons.append(found)
            cid = len(target_base) + len(steps) + 1
            debit("guided units", "clause_propagate", len(reasons) - 1)
            debit("guided conflict", "conflict_analyze", 1)
            debit("emission", "proof_symbol", 1 + len(child) + len(reasons))
            debit("learned index", "index_op")
            index[child] = cid
            steps.append((cid, child, tuple(reasons)))
        rows.append(clause)
    return tuple(steps)


def lift_mcfg_transfer_proof(*, source, target, source_lrat_steps, option_map, value_maps,
                             namespace="fixture", charge=None) -> dict:
    """Compile a source refutation and replay it on the *entire* original CNF.

    charge, when supplied, has the MeteredLedger.charge signature. Debits
    precede the corresponding work. The evaluator's exhaustive enumeration,
    inverse translation and independent case split are never inputs here.
    """
    _require_fixture(namespace)
    invoice = defaultdict(int)

    def debit(phase, op, count=1):
        if count:
            if charge is not None:
                charge(phase, op, count, proof_symbols=count if op == "proof_symbol" else 0)
            invoice[op] += count

    def encode(instance):
        # The checked input type has no duplicate scopes in this family.
        # Charge all emitted rows and literals even before deduplication.
        domains = instance.option_domains
        count = (sum(1 + d + 3 * comb(d, 2) for d in domains)
                 + sum((1 + len(t.scope)) * len(t.forbidden_tuples) for t in instance.hard_tables))
        debit("cnf", "translation_op", count)
        debit("variables", "index_op", sum(domains))
        return _encode_mcfg_cnf(instance)

    def replay(ids, base, steps, supplied=False):
        if type(steps) is not tuple:
            raise ValueError("malformed transfer steps")
        debit("clause widths", "index_op", len(base))
        widths = [0, *map(len, base)]
        # _valid_clause checks signed bounds, then distinct absolute IDs.
        debit("base validation", "literal_inspect", 2 * sum(widths))
        debit("base install", "index_op", len(base))
        for step in steps:
            _require_tuple(step, 3)
            cid, row, hints = step
            _require_tuple(row)
            _require_tuple(hints)
            if type(cid) is not int or cid != len(widths) or not hints:
                raise ValueError("malformed transfer step")
            if supplied:
                debit("source proof", "proof_symbol", 1 + len(row) + len(hints))
                debit("source syntax", "literal_inspect", len(row))
                if len(row) > 2 or any(type(lit) is not int or lit >= 0 for lit in row):
                    raise ValueError("expected negative cycle additions")
            debit("addition validation", "literal_inspect", 2 * len(row))
            debit("hints", "replay_step", 1 + len(hints))
            debit("hint lookup", "index_op", len(hints))
            debit("rup", "clause_propagate", len(row) + len(hints) - 1)
            debit("rup", "conflict_analyze")
            for hint in hints:
                if type(hint) is not int or not 0 < hint < cid:
                    raise ValueError("malformed transfer hint")
                debit("hint literals", "literal_inspect", widths[hint])
            widths.append(len(row))
        debit("rup", "verifier_call")
        valid, reason = verify_positive_rup_lrat(len(ids), base, steps)
        if not valid:
            raise ValueError(f"invalid transfer proof: {reason}")

    _check_transfer_projection(source, target, option_map, value_maps, debit)
    source_ids, source_base = encode(source)
    replay(source_ids, source_base, source_lrat_steps, supplied=True)
    target_ids, target_base = encode(target)
    steps = _lift_cycle_steps(source_ids, source_base, source_lrat_steps, target_ids, target_base,
                              option_map, value_maps, debit)
    replay(target_ids, target_base, steps)
    return dict(target_lrat_steps=steps, proof_symbols=invoice["proof_symbol"],
                units=sum(invoice.values()), invoice=dict(invoice))


def _mcfg_hard_fixture(seed: str, *, namespace: str) -> dict:
    _require_fixture(namespace)
    args = build_mcfg_transfer_target(seed, namespace=namespace)
    source, target = args["source"], args["target"]
    lifted = lift_mcfg_transfer_proof(**args, namespace=namespace)
    # Evaluator-only check. This deliberately uses a different proof search.
    cross_check = _rup_steps(target, (0, 2))
    source_cnf = reconstruct_mcfg_cnf(source)
    valid, reason = verify_mcfg_quotient_transport(
        **args, source_cnf_clauses=source_cnf["clauses"], source_version=source.version_tag,
        expected_source_version=source.version_tag, target_lrat_steps=lifted["target_lrat_steps"])
    if not valid:
        raise ValueError(f"unverified fixture quotient: {reason}")
    if any(mcfg_exhaustive_oracle(root) != (False, None) for root in (source, target)):
        raise ValueError("fixture refutation disagrees with typed oracle")
    cnf = reconstruct_mcfg_cnf(target)
    direct_invoice = {}
    inspections, conflicts = _direct_cdcl_probe(cnf["num_vars"], cnf["clauses"],
                                                invoice=direct_invoice)
    replay_units = lifted["proof_symbols"]
    for base, steps in ((source_cnf["clauses"], args["source_lrat_steps"]),
                        (cnf["clauses"], lifted["target_lrat_steps"])):
        lengths = [0, *map(len, base)]
        for _, row, hints in steps:
            replay_units += sum(lengths[hint] for hint in hints)
            lengths.append(len(row))
    return dict(**args, solver_input=args, learner_view={"instance": target},
                evaluator_sealed={"target_lrat_steps": cross_check},
                direct_literal_inspections=inspections, conflicts=conflicts,
                direct_units=sum(direct_invoice.values()), direct_invoice=direct_invoice,
                proof_symbols=lifted["proof_symbols"], transport_units=lifted["units"],
                indexed_proof_replay_units=replay_units,
                cold_cap=50_000, saturated=sum(direct_invoice.values()) <= 50_000)


def _direct_cdcl_probe(num_vars, base, *, invoice=None):
    """Cold two-watch, positive-phase, occurrence-activity CDCL with first UIP.

    Complete the search even after crossing the cold cap. This measures
    search alone, before translation, proof emission and replay.
    """
    watches = defaultdict(dict)
    clauses = []
    score = [0] * (num_vars + 1)
    reads = propagations = analyses = decisions = 0

    def install(row):
        nonlocal reads
        index = len(clauses)
        installed = []
        clauses.append(installed)
        for i, lit in enumerate(row):
            if i < 2:
                watches[lit][index] = None
            installed.append(lit)
            score[abs(lit)] += 1
            reads += 1
        return index

    trail = []
    value = [0] * (num_vars + 1)
    depth = {}
    reason = {}
    level = head = 0

    def push(lit, cause):
        nonlocal propagations
        if cause is not None:
            propagations += 1
        trail.append(lit)
        value[abs(lit)] = lit
        reason[lit] = cause
        depth[abs(lit)] = level

    def propagate():
        nonlocal reads, head
        while head < len(trail):
            reads += 1
            false = -trail[head]
            head += 1
            for index in tuple(watches[false]):
                row = clauses[index]
                reads += 2
                first, second = row[0], row[1]
                if first == false:
                    row[0], row[1] = second, first
                other = second if first == false else first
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
            decisions += num_vars + len(free)
            if not free:
                raise ValueError("unexpected satisfying assignment")
            level += 1
            push(max(free, key=score.__getitem__), None)
            continue
        analyses += 1
        reads += len(clauses[conflict])
        cut = set(clauses[conflict])
        for pivot in reversed(trail):
            reads += 1
            if -pivot not in cut:
                continue
            here = depth[abs(pivot)]
            if here and here >= level:
                reads += len(cut)
            if here and (here < level or sum(depth[abs(l)] == level for l in cut) == 1):
                continue
            analyses += 1
            reads += len(clauses[reason[pivot]])
            cut.remove(-pivot)
            cut.update(l for l in clauses[reason[pivot]] if l != pivot)
        if not cut:
            if invoice is not None:
                invoice.update(literal_inspect=reads, clause_propagate=propagations,
                               conflict_analyze=analyses, index_op=decisions + len(clauses))
            return reads, len(clauses) - len(base) + 1
        reads += len(cut) + min(2, len(cut))
        learned = sorted(cut, key=lambda l: (-depth[abs(l)], abs(l)))
        level = depth[abs(learned[1])] if len(learned) > 1 else 0
        while trail:
            reads += 1
            if depth[abs(trail[-1])] <= level:
                break
            reads += 1
            value[abs(trail.pop())] = 0
        head = len(trail)
        push(learned[0], install(learned))
