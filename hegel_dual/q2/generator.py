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
    _matched_slots, _presentation_order, _require_tuple, _suite_content_digest, canonical_json, canonical_sha256,
    derive_substream_seed, semantic_instance_digest,
)
from .verifiers import (
    _local_rows, verify_enlargement_o1_o5,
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


def _opaque_tables(tables, key, *, routine_id=None):
    """Shuffle the ID assignment independently of clause order and truth."""
    ids = [f"t{i}" for i in range(len(tables))]
    order = []
    if routine_id is not None:
        # D2 replays this exact public D1 rule under the same opaque ID.
        ids.remove(routine_id)
        order.append(routine_id)
    rank = int(key, 16)
    while ids:
        rank, index = divmod(rank, len(ids))
        order.append(ids.pop(index))
    return tuple(replace(table, table_id=name) for table, name in zip(tables, order, strict=True))


def _signed_edge(i, j, parity, domains):
    """Lift the binary relation through the value quotient modulo two."""
    pairs = product(range(domains[i]), range(domains[j]))
    forbidden = tuple((a, b) for a, b in pairs if (a + b) % 2 != parity)
    return MCFGHardTable("t0", (i, j), forbidden)


def _project_state(s):
    return (s & 7) | (((s >> 3).bit_count() % 2) << 3)


def _lift(source, key, preserved, instance_id, family_id, order_key):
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
    tables.append(MCFGHardTable("t0", (0, 1), (row,)))
    tables.extend(source.hard_tables[4:])
    tables.append(_attachment(domains, key))
    # Distinguish both pairs of equal-parity representatives on the core
    # itself. The low representatives still extend every feasible face.
    tables.append(_core_distinction())
    return replace(source, instance_id=instance_id, family_id=family_id, option_domains=domains,
                   hard_tables=_opaque_tables(tables, order_key, routine_id=source.hard_tables[0].table_id))


def _core_distinction():
    return MCFGHardTable("t0", (2, 0), ((2, 0), (3, 1)))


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


def _advice(root, key):
    """Sample one ordered pair without replacement for all three blind offers."""
    fsm = isinstance(root, MFSMInstance)
    if fsm:
        points = tuple(product(range(1, len(root.transitions)), range(4)))
    else:
        table = root.hard_tables[0]
        points = tuple(product(*(range(root.option_domains[i]) for i in table.scope)))
    rank, first = divmod(int(key, 16), len(points))
    rank, second = divmod(rank, len(points) - 1)
    pair = (points[first], points[second + (second >= first)])
    rank, protected = divmod(rank, 2)
    valid, corrupt, refutations = [], [], []
    for point in pair:
        if fsm:
            actual = root.transitions[point[0]][point[1]]
            rank, offset = divmod(rank, 7)
            false = actual ^ (1 + offset)
        else:
            actual = point in table.forbidden_tuples
            false = not actual
        valid.append((point, actual))
        corrupt.append((point, false))
        refutations.append((point, false, actual))
    scope = tuple(valid[i] if i == protected else corrupt[i] for i in range(2))
    offers = {"Valid": tuple(valid), "Scope": scope, "Corrupt": tuple(corrupt), "None": ()}
    return offers, dict(instance_id=root.instance_id, refutations=tuple(refutations),
                        protected_core=(pair[protected],))


def _attachment(domains, key):
    # Restrictions on additional options depend on the first cycle value.
    # All-zero extensions stay legal in either orientation.
    scope = (0, *range(4, len(domains)))
    rows = product(*(range(domains[i]) for i in scope))
    mask = int(key, 16)
    forbidden = tuple(row for i, row in enumerate(rows) if any(row[1:]) and mask >> i & 1)
    return MCFGHardTable("t0", scope, forbidden)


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
        key = self.key(stage, slot, "lift")
        if stage == "D2":
            # Assign opposite orientations to the first two *exogenously*
            # ranked menus. Neither construction nor ordering reads a reply.
            rank = self.menu_order().index(slot) if slot < 5 else slot
            bit = (int(self.key(stage, "orientation"), 16) + rank) & 1
            key = f"{int(key[0], 16) & 14 | bit:x}" + key[1:]
        return _lift(source, key, preserved, *self.identity(stage, slot),
                     self.key(stage, slot, "table_order"))

    def menu_order(self):
        return sorted(range(5), key=lambda i: self.key("D2", i, "alignment"))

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

        order = self.key(stage, slot, "table_order")
        if stage == "D1" and slot == 2:
            return _cycle_source(instance_id, family_id, order)
        # An odd signed cycle is inconsistent. An even one has two completions.
        signs = tuple(bits >> i & 1 for i in (1, 2, 3))
        signs += ((sum(signs) + denial) % 2,)
        # Development and held-out families use distinct arities. Within
        # each split, the seed also fixes the actual additional constraints.
        extra = {"D1": (3, 4), "Eval-source": (),
                 "Stream": (3, 4, 3), "Cal": (3,), "Nested-Tuning": (4,)}
        domains = (2,) * 4 + extra.get(stage, (4, 4))
        edges = tuple(_signed_edge(i, (i + 1) % 4, p, domains) for i, p in enumerate(signs))
        tables = edges if len(domains) == 4 else (*edges, _attachment(domains, key))
        return MCFGInstance(instance_id, domains, (0,) * len(domains), tuple(range(len(domains))),
                            (), _opaque_tables(tables, order), "v1", family_id)

    def position(self, stage, slot, **kwargs):
        root = self.root(stage, slot, **kwargs)
        return dict(instance=root, learner_view=dict(instance=root),
                    evaluator_sealed=dict(truth=_truth(root)))

    def base(self, index, role, d1_source):
        fsm = self.formalism == "M-FSM"
        control = {}
        denial = bool(int(self.key("Eval", index, "truth"), 16) & 1)
        if role in ("NO_ENLARGEMENT", "ANSWER_CODED_TRAP", "STALE_REVOCATION"):
            denial = True
        elif role == "NO_TRANSFER":
            # A real positive witness precludes any sound pullback of a denial.
            denial = False

        if not fsm and role == "COMPOSED_GUARD":
            source = d1_source
            target = build_mcfg_transfer_target(self.key("Eval", index, "mod4"), source=source)["target"]
        else:
            source = self.root("Eval-source", index, denial=True)
            if fsm:
                target = self.lift(source, "Eval", index, denial)
            else:
                signs = [int((0, 0) in t.forbidden_tuples) for t in source.hard_tables]
                signs[3] ^= int(not denial)
                target = _quaternary_target(*self.identity("Eval", index),
                                            self.key("Eval", index, "table_order"),
                                            signs, self.key("Eval", index, "coupling_signs"), role)

        if role == "CHANGED_INTERFACE":
            # The change is relative to the sealed source. All public targets
            # have exactly the same observable coordinates and carrier sizes.
            source = (replace(source, observables=(0, 1, 3)) if fsm
                      else replace(source, visible_options=(0, 1, 2)))
        elif role == "NO_TRANSFER":
            if fsm:
                # No map preserving initialization and low observables can
                # commute with this input at the initial state.
                first, *rest = target.transitions
                target = replace(target, transitions=((first[0], first[1] ^ 1, *first[2:]), *rest))
            elif any(row[0] % 2 == row[4] % 2 for row in _local_rows(target, (0, 4))):
                raise ValueError("expected a contrary fiber")
        elif role == "NO_ENLARGEMENT":
            if fsm:
                # Bit 3 alone now separates the initial closure from bad.
                rows = tuple(tuple(t & ~8 if not s & 8 else t for t in row)
                             for s, row in enumerate(target.transitions))
                target = replace(target, transitions=rows,
                                 bad_states=tuple(s for s in range(64) if s & 8 and s & 1))
                control["old_invariant"] = tuple(s for s in range(64) if not s & 8)
                if not verify_mfsm_invariant(target, frozenset(control["old_invariant"])):
                    raise ValueError("raw unary invariant failed")
            else:
                if next(_local_rows(target, (0, 1)), None) is not None:
                    raise ValueError("incomplete binary obstruction")
                control["old_tables"] = (MCFGHardTable("t0", (0, 1), ((1, 1),)),)
        elif role == "ANSWER_CODED_TRAP":
            control["map_depends_on_answer"] = True
            if fsm:
                source = replace(source, transitions=((0,) * 4, *source.transitions[1:]))
                control["state_map"] = (0,) * len(target.transitions)
            else:
                control["value_maps"] = tuple((0,) * d for d in target.option_domains)
        elif role == "STALE_REVOCATION":
            if fsm:
                proposal = _probe(source, target)["transport"]
            else:
                proposal = dict(_transfer_inputs(source, target), source_version="v1",
                                expected_source_version="v1", target_lrat_steps=_truth(target)[1],
                                source_cnf_clauses=reconstruct_mcfg_cnf(source)["clauses"])
                if not verify_mcfg_quotient_transport(**proposal)[0]:
                    raise ValueError("missing pre-revocation transport")
            control.update(source_version=source.version_tag, expected_source_version="v2",
                           proposal=proposal, dependencies=(source.instance_id, "map", "cached-map"))

        offers, certificate = _advice(target, self.key("Eval", index, "advice_order"))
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
        indices = self.menu_order()[:2]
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
        if (len({semantic_instance_digest(menus[i]["target"]) for i in indices}) != 2
                or len({m["conditioning_signature"] for m in menus[:5]}) != 1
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
        bases = tuple(self.base(i, CONTROL_WORLD_ROLES[i], d1[2]["instance"]) for i in order)
        streams = tuple(self.position("Stream", i) for i in range(2))
        sealed = dict(presentation_order=order, query_index=query_index,
                      enlargement=menus[query_index]["evaluator_sealed"]["enlargement"])
        group = dict(group_id=self.group, fold_id=self.fold, twins=twins, **reserves,
                     d1_positions=d1, d2_menus=menus, bases=bases, stream_slots=streams,
                     matched_slots=_matched_slots(bases), evaluator_sealed=sealed)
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
        parameter = ("step[0][0]" if self.formalism == "M-FSM" else
                     next(t.table_id for t in target.hard_tables if t.scope == (3, 0)))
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
    proofs. A cold client receives its root and one blind offer only.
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
        suite["hard_fixture"] = _mcfg_hard_fixture(key, groups[0]["d1_positions"][2]["instance"],
                                                    namespace=namespace)
    ledger = _fixture_ledger(suite, ledger_id)
    suite["exposure_ledger"] = ledger
    digests = tuple((fold, canonical_sha256(groups[fold - 1]["permutation_seeds"])) for fold in _CAUSAL_GROUPS)
    suite["exposure_commitment"] = ExposureCommitment(ledger_id, formalism, len(ledger.records),
                                                       ledger.sha256, digests, _suite_content_digest(suite))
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
    cnf = reconstruct_mcfg_cnf(source)
    ids, base = cnf["var_id"], cnf["clauses"]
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


def _cycle_source(instance_id, family_id, order):
    domains = (2,) * 4
    tables = tuple(_signed_edge(i, (i + 1) % 4, int(i == 3), domains) for i in range(4))
    return MCFGInstance(instance_id, domains, (0,) * 4, tuple(range(4)), (),
                        _opaque_tables(tables, order), "v1", family_id)


def _quaternary_target(instance_id, family_id, order, signs, key, role):
    """Identical public schema for all roles, including scopes and table sizes."""
    domains = (4,) * 8
    tables = []
    for i, parity in enumerate(signs):
        fiber = int(i == 0 and role == "NO_TRANSFER")
        tables.extend((_signed_edge(i, (i + 1) % 4, parity, domains),
                       _signed_edge(i, i + 4, fiber, domains)))

    # The second relation either fixes an orientation or, in the old-language
    # control, contradicts the first edge on their shared binary support.
    if role == "NO_ENLARGEMENT":
        guard = _signed_edge(0, 1, signs[0] ^ 1, domains)
    else:
        guard = MCFGHardTable("t0", (0, 1), tuple(product((1, 3), range(4))))
    tables.extend((guard, _core_distinction()))

    # A low representative of each auxiliary always extends the core.
    # Each of the six scopes has 96 bans, independently of the seed.
    for i, omissions in enumerate(((6, 7), (6, 7), (5,), (4,))):
        a, b = (1 if int(c, 16) % 2 else -1 for c in key[2 * i:2 * i + 2])
        if role == "COMPOSED_GUARD":
            forbidden = tuple((x, y, z, w) for x, y, z, w in product(range(4), repeat=4)
                              if max(y, z) >= 2 and (x + a * y + b * z + w) % 4 >= 2)
        else:
            forbidden = tuple((x, y, z, w) for x, y, z, w in product(range(4), repeat=4)
                              if max(y, z) >= 2 and a * x % 4 >= 2)
        for omit in omissions:
            scope = (i, *(j for j in range(4, 8) if j != omit))
            tables.append(MCFGHardTable("t0", scope, forbidden))
    return MCFGInstance(instance_id, domains, (0,) * 8, tuple(range(8)), (),
                        _opaque_tables(tables, order), "v1", family_id)


def _transfer_inputs(source, target):
    """Acquisition-only projection. No target proof is supplied."""
    return dict(source=source, target=target, option_map=tuple(range(4)) * 2,
                value_maps=((0, 1, 0, 1),) * 8, source_lrat_steps=_source_cycle_proof(source))


def build_mcfg_transfer_target(seed: str, *, namespace: str = "fixture", source=None) -> dict:
    """Generate a compact hard target and its D1 acquisition inputs before search."""
    _require_fixture(namespace)

    def substream(side, purpose):
        return derive_substream_seed(master_seed=seed, namespace=namespace, formalism="M-CFG",
                                     group="panel", family="transfer", stage="saturation",
                                     slot=side, purpose=purpose)

    def identity(side):
        return (f"q2-{substream(side, 'exo:opaque_id')[:16]}",
                f"q2-{substream(side, 'exo:family_token')[:16]}", substream(side, "exo:table_order"))

    if source is None:
        source = _cycle_source(*identity("source"))
    target = _quaternary_target(*identity("target"), (0, 0, 0, 1),
                                substream("target", "exo:coupling_signs"), "COMPOSED_GUARD")
    return _transfer_inputs(source, target)


def _check_transfer_projection(source, target, options, values, debit):
    """Specialized local proof for two representatives per source option.

    No 4-ary table survives on one or two fibers. Therefore the binary
    fiber constraints and primary edges determine their entire projection.
    """
    debit("projection", "verifier_call")
    debit("transfer binding", "dep_check", 2)
    if (source.version_tag != "v1" or target.version_tag != "v1"
            or source.request_pins or target.request_pins):
        raise ValueError("unexpected pins or version")
    _require_tuple(options, 8)
    _require_tuple(values, 8)
    for i, (j, row) in enumerate(zip(options, values)):
        debit("projection", "map_check")
        _require_tuple(row, 4)
        if type(j) is not int or j != i % 4:
            raise ValueError("invalid cycle option map")
        for k, value in enumerate(row):
            debit("projection", "map_check")
            if type(value) is not int or value != k % 2:
                raise ValueError("invalid cycle value map")
    for root, size, width in ((source, 2, 4), (target, 4, 8)):
        debit("interface", "map_check", 2 * width)
        if root.option_domains != (size,) * width or root.visible_options != tuple(range(width)):
            raise ValueError("wrong cycle interface")
    if len(source.hard_tables) != 4 or len(target.hard_tables) < 10:
        raise ValueError("unsupported cycle projection")
    guard, distinction = target.hard_tables[8:10]
    debit("restricted core", "tuple_inspect", 6)
    if (guard.scope != (0, 1) or distinction.scope != (2, 0)
            or distinction.forbidden_tuples != ((2, 0), (3, 1))):
        raise ValueError("missing restricted non-twin witness")
    strict = False
    for i, table in enumerate(source.hard_tables):
        debit("binary scopes", "map_check", 6)
        edge, fiber = target.hard_tables[2 * i:2 * i + 2]
        j = (i + 1) % 4
        if table.scope != (i, j) or edge.scope != table.scope or fiber.scope != (i, i + 4):
            raise ValueError("invalid projection scope")
        debit("binary tables", "tuple_inspect", len(edge.forbidden_tuples))
        bans = set(edge.forbidden_tuples)
        if i == 0:
            debit("binary tables", "tuple_inspect", len(guard.forbidden_tuples))
            bans.update(guard.forbidden_tuples)
        debit("binary tables", "tuple_inspect", len(fiber.forbidden_tuples))
        disagreements = set(fiber.forbidden_tuples)
        images = set()
        for a, b in product(range(4), repeat=2):
            debit("local products", "tuple_inspect", 2)
            debit("local products", "map_check", 2)
            if ((a, b) in disagreements) != (values[i][a] != values[i + 4][b]):
                raise ValueError("fiber disagreement")
            if (a, b) not in bans:
                debit("edge image", "map_check", 2)
                images.add((values[i][a], values[j][b]))
        debit("source support", "tuple_inspect", 4 + len(table.forbidden_tuples))
        allowed = set(product(range(2), repeat=2)) - set(table.forbidden_tuples)
        if allowed not in ({(0, 0), (1, 1)}, {(0, 1), (1, 0)}):
            raise ValueError("unsupported source relation")
        if not images or not images <= allowed:
            raise ValueError("failed local projection")
        strict |= images < allowed
    # Fiber bans distinguish opposite parities. The all-2 context in any
    # coupled table distinguishes the two lifts of each remaining value.
    distinguished = set()
    for table in target.hard_tables[10:]:
        debit("coupled scopes", "map_check", 4)
        if len(table.scope) != 4 or len({options[i] for i in table.scope}) < 3:
            raise ValueError("unexpected local coupling")
        debit("non-twin coverage", "map_check", len(table.scope))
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
    # The checked option map starts with exactly one primary per source.
    for (i, b), var in source_ids.items():
        debit("preimage", "map_check", 1 + len(values[i]))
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
        debit("source addition", "index_op")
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
                    debit("indicator ordering", "literal_inspect", len(alo))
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
    debit("proof index", "index_op", len(steps))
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

    def replay(cnf, proof):
        valid, reason = verify_positive_rup_lrat(cnf["num_vars"], cnf["clauses"], proof, charge=debit)
        if not valid:
            raise ValueError(f"invalid transfer proof: {reason}")

    src = reconstruct_mcfg_cnf(source, charge=debit)
    _require_tuple(source_lrat_steps)
    for step in source_lrat_steps:
        _require_tuple(step, 3)
        _, clause, hints = step
        _require_tuple(clause)
        _require_tuple(hints)
        debit("source proof", "proof_symbol", 1 + len(clause) + len(hints))
        debit("source syntax", "literal_inspect", len(clause))
        if len(clause) > 2 or any(type(lit) is not int or lit >= 0 for lit in clause):
            raise ValueError("expected negative cycle additions")
    replay(src, source_lrat_steps)
    tgt = reconstruct_mcfg_cnf(target, charge=debit)
    _check_transfer_projection(source, target, option_map, value_maps, debit)
    steps = _lift_cycle_steps(src["var_id"], src["clauses"], source_lrat_steps,
                              tgt["var_id"], tgt["clauses"], option_map, value_maps, debit)
    replay(tgt, steps)
    return dict(target_lrat_steps=steps, proof_symbols=invoice["proof_symbol"],
                units=sum(invoice.values()), invoice=dict(invoice))


def _mcfg_hard_fixture(seed: str, source, *, namespace: str) -> dict:
    _require_fixture(namespace)
    args = build_mcfg_transfer_target(seed, namespace=namespace, source=source)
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


def probe_mcfg_cdcl(target, *, use_derived_coordinate=False, charge=None, namespace="fixture"):
    """Measure a complete cold refutation on the public hard fixture.

    Both modes run the same search on the full CNF. Only the decision key
    changes. This probe has no D1, evaluator or source-proof argument.
    """
    _require_fixture(namespace)
    if type(use_derived_coordinate) is not bool:
        raise ValueError("expected a Boolean coordinate")
    invoice = defaultdict(int)

    def debit(phase, op, count=1):
        if charge is not None:
            charge(phase, op, count, proof_symbols=count if op == "proof_symbol" else 0)
        invoice[op] += count

    cnf = reconstruct_mcfg_cnf(target, charge=debit)
    priority = None
    debit("inference", "param_op")
    if use_derived_coordinate:
        # Binary incidence locates the cycle vertices (degree >= 3) and
        # its distinguishing chord. Count a repeated scope only once.
        degree = [set() for _ in target.option_domains]
        debit("binary graph", "index_op", len(degree))
        for table in target.hard_tables:
            debit("binary graph", "tuple_inspect")
            if len(table.scope) == 2:
                debit("binary graph", "index_op", 2)
                i, j = table.scope
                degree[i].add(j)
                degree[j].add(i)
        debit("coordinate", "map_check", cnf["num_vars"])
        priority = [0] + [len(degree[i]) for i, _ in cnf["var_id"]]

    steps = []
    reads, conflicts = _direct_cdcl_probe(cnf["num_vars"], cnf["clauses"], charge=debit,
                                          priority=priority, steps=steps)
    debit("proof index", "index_op", len(steps))
    proof = tuple(steps)
    valid, reason = verify_positive_rup_lrat(cnf["num_vars"], cnf["clauses"], proof, charge=debit)
    if not valid:
        raise ValueError(f"failed independent CDCL replay: {reason}")
    return dict(verdict="UNSAT", target_lrat_steps=proof, proof_symbols=invoice["proof_symbol"],
                units=sum(invoice.values()), invoice=dict(invoice), conflicts=conflicts,
                search_literal_inspections=reads)


def _direct_cdcl_probe(num_vars, base, *, invoice=None, charge=None, priority=None, steps=None):
    """Uncapped two-watch, positive-phase, occurrence-activity CDCL with first UIP.

    The search invoice includes proof emission. The caller handles translation
    and independent replay. All reason indices here are zero-based internally.
    """
    if steps is None:
        steps = []
    watches = defaultdict(dict)
    clauses = []
    score = [0] * (num_vars + 1)
    counts = defaultdict(int)

    def pay(phase, op, count=1):
        if charge is not None:
            charge(phase, op, count)
        counts[op] += count

    def install(row):
        pay("install", "index_op")
        pay("install", "literal_inspect", len(row))
        index = len(clauses)
        installed = []
        clauses.append(installed)
        for i, lit in enumerate(row):
            if i < 2:
                watches[lit][index] = None
            installed.append(lit)
            score[abs(lit)] += 1
        return index

    trail = []
    value = [0] * (num_vars + 1)
    depth = {}
    reason = {}
    level = head = 0

    def push(lit, cause):
        if cause is not None:
            pay("propagate", "clause_propagate")
        trail.append(lit)
        value[abs(lit)] = lit
        reason[lit] = cause
        depth[abs(lit)] = level

    def propagate():
        nonlocal head
        while head < len(trail):
            pay("propagate", "literal_inspect")
            false = -trail[head]
            head += 1
            if watches[false]:
                pay("watch index", "index_op", len(watches[false]))
            for index in tuple(watches[false]):
                row = clauses[index]
                pay("watch", "literal_inspect", 2)
                first, second = row[0], row[1]
                if first == false:
                    row[0], row[1] = second, first
                other = second if first == false else first
                if value[abs(other)] == other:
                    continue
                for pos in range(2, len(row)):
                    pay("watch", "literal_inspect")
                    lit = row[pos]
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

    def decision_key(var):
        return score[var] if priority is None else (priority[var], score[var])

    for row in base:
        if len(row) < 2:
            raise ValueError("this fixture has no initial units")
        install(row)
    while True:
        conflict = propagate()
        if conflict is None:
            pay("decision", "index_op", num_vars)
            free = [v for v in range(1, num_vars + 1) if not value[v]]
            if not free:
                raise ValueError("unexpected satisfying assignment")
            level += 1
            pay("decision", "index_op", len(free))
            push(max(free, key=decision_key), None)
            continue
        pay("analyze", "conflict_analyze")
        pay("analyze", "literal_inspect", len(clauses[conflict]))
        cut = set(clauses[conflict])
        hints = [conflict + 1]
        for pivot in reversed(trail):
            pay("reverse trail", "conflict_analyze")
            if -pivot not in cut:
                continue
            here = depth[abs(pivot)]
            if here and here >= level:
                pay("cut", "literal_inspect", len(cut))
            if here and (here < level or sum(depth[abs(l)] == level for l in cut) == 1):
                continue
            pay("resolve", "conflict_analyze")
            cause = reason[pivot]
            hints.append(cause + 1)
            pay("resolve", "literal_inspect", len(clauses[cause]))
            cut.remove(-pivot)
            cut.update(l for l in clauses[cause] if l != pivot)
        if cut:
            pay("learn", "literal_inspect", len(cut))
        learned = tuple(sorted(cut, key=lambda l: (-depth[abs(l)], abs(l))))
        pay("emission", "proof_symbol", 1 + len(learned) + len(hints))
        steps.append((len(clauses) + 1, learned, tuple(reversed(hints))))
        if not learned:
            if invoice is not None:
                invoice.update(counts)
            return counts["literal_inspect"], len(clauses) - len(base) + 1
        pay("backjump", "literal_inspect", min(2, len(learned)))
        level = depth[abs(learned[1])] if len(learned) > 1 else 0
        while trail:
            pay("backtrack", "literal_inspect")
            if depth[abs(trail[-1])] <= level:
                break
            pay("backtrack", "replay_step")
            value[abs(trail.pop())] = 0
        head = len(trail)
        push(learned[0], install(learned))
