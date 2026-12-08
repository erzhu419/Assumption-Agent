"""Reflection-driven proof proposals and exact reconstruction of verified proof scripts."""
from __future__ import annotations

import hashlib
import itertools
from functools import lru_cache
import re
from dataclasses import dataclass, field

from cai_v2.lean_backend import parse_binary_rel
from cai_v2.upstream_dag import LEAN_SRC, strip_lean_comments, tokenize_lean_expr

_IDENT = r"[^\W\d][\w'!?]*"
_NAME = rf"{_IDENT}(?:\.{_IDENT})*"
_SLOT = re.compile(r"\$([A-Z][A-Z0-9_]*)")


def _unique(items):
    return list(dict.fromkeys(items))


def _mentions(text, name):
    return bool(re.search(r"(?<![\w'])" + re.escape(name) + r"(?![\w'])", text))


def _state_text(state):
    return " ".join([state.get("goal", ""), *(t for _, t in state.get("hyps", []))])


def _definitions(state, definitions):
    goal = state.get("goal", "")
    ordered = list(state.get("raw_goal_constants", []))
    ordered.extend(re.findall(_NAME, goal))
    by_name = {d["name"]:d for d in definitions.values()}
    result = {}
    for name in ordered:
        d = definitions.get(name) or by_name.get(name)
        if d:
            result.setdefault(d["name"], d)
    return list(result.values())


def definition_unfold_tactics(state, type_info=None, definitions=None):
    """Shared ordinary definition tactics for all arms."""
    ds = _definitions(state, definitions or state.get("definitions", {}))
    return _unique(tactic for d in ds for name in [d["name"]]
                   for tactic in (f"simp [{name}]", f"simp_all [{name}]",
                                  f"rw [{name}] <;> simp_all", f"rw [{name}] <;> omega",
                                  f"unfold {name} <;> simp_all"))


def _strip_parens(s):
    s = s.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        for i, c in enumerate(s):
            depth += (c == "(") - (c == ")")
            if depth == 0:
                break
        if i != len(s) - 1:
            break
        s = s[1:-1].strip()
    return s


def _eq(expr):
    parts = _strip_parens(expr).split(" = ")
    return tuple(map(_strip_parens, parts)) if len(parts) == 2 else ()


def _declared_type(var, sig, types):
    for names, typ in re.findall(r"[(\{]([^(){}:]+)\s*:\s*(" + _NAME + r")", sig):
        if var in names.split():
            return typ
    return types[var].split()[0] if var in types else None


@lru_cache(maxsize=256)
def _module_entries(module):
    """Read signatures from modules already admitted by the acyclic DAG.

    Preserve section binders and qualified namespaces, including declarations
    with access modifiers omitted by the v2 lexical index.
    """
    path = LEAN_SRC / (module.replace(".", "/") + ".lean")
    if not path.is_file():
        return ()
    lines = strip_lean_comments(path.read_text(encoding="utf-8")).splitlines()
    scopes = [("", {})]
    decl = re.compile(r"^(?:@\[[^\]]*\]\s*)*(?:(?:protected|public|nonrec)\s+)*(?:theorem|lemma)\s+(" + _NAME + r")(?=\s|:|[({])")
    entries = []
    for line_no, line in enumerate(lines):
        t = line.strip()
        scope = re.fullmatch(r"(namespace|section)(?:\s+(" + _NAME + r"))?", t)
        if scope:
            namespc = scopes[-1][0]
            if scope[1] == "namespace" and scope[2]:
                namespc = ".".join(filter(None, [namespc, scope[2]]))
            scopes.append((namespc, dict(scopes[-1][1])))
            continue
        if re.fullmatch(r"end(?:\s+" + _NAME + r")?", t) and len(scopes) > 1:
            scopes.pop()
            continue
        if t.startswith("variable "):
            for vs, typ in re.findall(r"[(\{]([^(){}:]+)\s*:\s*(" + _NAME + r")", t):
                scopes[-1][1].update(dict.fromkeys(vs.split(), typ))
            continue
        m = decl.match(t)
        if not m:
            continue
        signature = t[m.end():]
        for more in lines[line_no+1:line_no+12]:
            if ":=" in signature or more.strip().startswith(("theorem ", "lemma ", "end ")):
                break
            signature += " " + more.strip()
        if ":=" not in signature:
            continue
        sig = signature.split(":=", 1)[0]
        depth = 0
        for pos, c in enumerate(sig):
            depth += int(c in "([{") - int(c in ")]}")
            if c == ":" and depth == 0:
                break
        else:
            continue
        body = sig[pos+1:].strip()
        ns, types = scopes[-1]
        name = ".".join(filter(None, [ns, m[1]]))
        if m[1].startswith("_root_."):
            name = m[1][7:]
        entries.append(dict(name=name, ns=name.rpartition(".")[0], sig=sig[:pos], body=body,
                            types=types.copy() if "↔" in body else {},
                            kind="iff" if "↔" in body else "eq" if " = " in body else "prop",
                            tokens=tokenize_lean_expr(name+" "+body)))
    return tuple(entries)


def _projection(expr, variable):
    dot = re.fullmatch(re.escape(variable) + r"\.(" + _IDENT + r"|[0-9]+)", expr)
    if dot:
        return dot[1]
    app = re.fullmatch(r"(" + _NAME + r")\s+" + re.escape(variable), expr)
    return app[1] if app else None


def _bridge_orientation(entry, info):
    body = entry.get("body") or entry.get("goal", "")
    sig = entry.get("sig", "")
    sides = _strip_parens(body).split("↔")
    if len(sides) != 2:
        return None
    for i in (0, 1):
        vs, ps = _eq(sides[i]), _eq(sides[1-i])
        if len(vs) != 2 or len(ps) != 2 or vs[0] == vs[1]:
            continue
        if not all(re.fullmatch(_IDENT, v) for v in vs):
            continue
        names = {info["name"], info.get("short_name", info["name"].split(".")[-1])}
        if not all(_declared_type(v, sig, entry.get("types", {})) in names for v in vs):
            continue
        left, right = (_projection(p, v) for p, v in zip(ps, vs))
        if left and left == right:
            return i
    return None


def _c(tactic, family, score):
    return dict(tactic=tactic, source_kind=family, macro_id=family, score=score)


def _transport_pairs(state):
    goals = state.get("goal", "") + " " + state.get("raw_goal", "")
    pairs = []
    for h, ty in state.get("hyps", ()):
        rel = parse_binary_rel(_strip_parens(ty))
        if not rel or rel[0] != "Eq":
            continue
        lhs, rhs = map(_strip_parens, rel[1:])
        if lhs == rhs or not re.fullmatch(rf"(?:-?[0-9]+|{_NAME})", rhs):
            continue
        # A proof used in the goal carries its indices even when pretty printing hides them.
        if _mentions(goals, rhs) or _mentions(goals, h):
            pairs.append((h, rhs))
    return pairs


class MorphismEngineV3:
    def __init__(self, type_info, upstream_idx=None, continual=None, definitions=None):
        self.type_info = type_info
        self.upstream_idx = upstream_idx
        self.continual = continual
        self.definitions = definitions or {}
        self._bridge_cache = {}
        self._entries = {}
        for e in getattr(upstream_idx, "entries", ()):
            self._entries[e["name"]] = e
        for module in getattr(upstream_idx, "indexed_modules", ()):
            self._entries.update((e["name"], e) for e in _module_entries(module))
        self._by_ns = {}
        for e in self._entries.values():
            self._by_ns.setdefault(e["name"].rpartition(".")[0], []).append(e)

    def _injectivity(self, head, continual):
        info = self.type_info.get(head) or {"name": head}
        info = dict(info, name=info.get("name") or head)
        key = info["name"]
        if key not in self._bridge_cache:
            matches = []
            for e in self._entries.values():
                if e.get("kind") == "iff" and (ori := _bridge_orientation(e, info)) is not None:
                    matches.append((e["name"], ori))
            self._bridge_cache[key] = matches
        return _unique([*self._bridge_cache[key],
                        *((e["name"], ori) for e in continual
                          if (ori := _bridge_orientation(e, info)) is not None)])

    def _definition_equations(self, definitions, retrieved, continual):
        """Identify equations for the reflected operation, including earlier verified equations."""
        equations = []
        for d in definitions:
            name = d["name"]
            ns, _, short = name.rpartition(".")
            # Include conventional equation names even if lexical retrieval omitted them.
            canonical = (name + "_eq", name + "_def", name + ".eq_def")
            candidates = [self._entries[n] for n in canonical if n in self._entries]
            candidates.extend(retrieved)
            candidates.extend(continual)
            for e in candidates:
                if e.get("kind") != "eq":
                    continue
                body = e.get("body") or e.get("goal", "")
                lhs = body.partition(" = ")[0]
                decl = e.get("fq_name") or e["name"]
                # Dot notation also exposes the operation on the left of a rewrite.
                if (decl in canonical or _mentions(lhs, name)
                    or (decl.rpartition(".")[0] == ns and _mentions(lhs, short))):
                    equations.append(e["name"])
        return _unique(equations)

    def retrieve_morphism_premises(self, state):
        idx = self.upstream_idx
        ctxt = _state_text(state)
        query = tokenize_lean_expr(ctxt)
        hvs = list(state.get("hyp_vars", []))
        dvs = list(state.get("data_vars", []))
        types = dict(state.get("hyps", []))
        continual = []
        accepted = {r["clean_name"]: r for r, _ in getattr(self.continual, "accepted_pairs", ())}
        for e in getattr(self.continual, "entries", ()):
            row = accepted.get(e["name"], {})
            continual.append(dict(e, sig=row.get("sig", e.get("sig", "")), fq_name=row.get("fq_name")))
        continual.sort(key=lambda e: -len(query & e.get("tokens", set())))
        up = idx.retrieve(ctxt, k=6) if idx else []
        active_defs = _definitions(state, self.definitions or state.get("definitions", {}))
        roles = {"D0": dvs[:1], "D1": dvs[1:2], "H0": hvs[:1],
                 "PROP": [], "DATA": [], "INJ": [], "CARRIER_THM": [],
                 "DEF_HEAD": _unique(d["name"] for d in active_defs),
                 "P_UP": [e["name"] for e in up],
                 "P_CONT": [e["name"] for e in continual[:6]]}
        delegated = []
        for d in active_defs:
            for ref in d.get("rhs_refs", ()):
                ns, _, op = ref.rpartition(".")
                if not ns:
                    continue
                candidates = self._by_ns.get(ns, [])
                ranked = []
                for e in candidates:
                    body = e.get("body", "")
                    stem = e["name"].rsplit(".", 1)[-1]
                    if not (_mentions(body, op) or op in stem.split("_")):
                        continue
                    overlap = len(query & e.get("tokens", set()))
                    # Prefer a theorem whose conclusion has the same logical shape.
                    shape = (("↔" in state.get("goal", "")) == (e.get("kind") == "iff"))
                    ranked.append((int(shape), overlap, -len(body), e["name"], e))
                ranked.sort(key=lambda it: it[:-1], reverse=True)
                delegated.extend(e for *_, e in ranked[:5])
        delegated = list({e["name"]:e for e in delegated}.values())
        roles["CARRIER_THM"].extend(e["name"] for e in delegated)
        structures = []
        observers = {}
        carrier_observers = {}
        for v in dvs:
            head = state.get("data_types", {}).get(v) or types.get(v, "").split(" ")[0]
            info = self.type_info.get(head) or self.type_info.get(head.split(".")[-1], {})
            info = dict(info, name=info.get("name") or head)
            if head:
                bridges = self._injectivity(info["name"], continual)
                observers.update(bridges)
                roles["INJ"].extend(n for n, _ in bridges)
            if info.get("kind") != "structure":
                continue
            fields = info.get("fields", [])
            props = [f["name"] for f in info.get("proof_fields", [f for f in fields if f.get("is_prop_field")])]
            data = info.get("data_fields", [f for f in fields if not f.get("is_prop_field")])
            ordered_fields = fields or [*data, *info.get("proof_fields", [])]
            numeric = {f["name"]:str(i) for i, f in enumerate(ordered_fields, 1)}
            roles["PROP"].extend(props)
            projections = []
            for f in data:
                proj, carrier = f["name"], f.get("carrier_head")
                roles["DATA"].append(proj)
                carrier_thms = list(delegated)
                cross = []
                if carrier:
                    carrier_observers.update(self._injectivity(carrier, continual))
                    carrier_query = " ".join([ctxt, carrier, proj, *(ref for d in active_defs for ref in d.get("rhs_refs", []))])
                    if idx and hasattr(idx, "retrieve_bridges"):
                        cross = idx.retrieve_bridges(info["name"], carrier, ctxt, k=4)
                    if idx:
                        carrier_thms.extend(idx.retrieve(carrier_query, k=5, strict_ns=carrier))
                    carrier_thms.extend(e for e in continual if _mentions(e.get("goal", "") + " " + e["sig"], carrier))
                carrier_thms = list({e["name"]:e for e in carrier_thms}.values())[:8]
                roles["P_UP"].extend(e["name"] for e in cross)
                roles["CARRIER_THM"].extend(e["name"] for e in carrier_thms)
                projections.append(dict(name=proj, carrier=carrier,
                                        theorems=carrier_thms, cross=cross))
            structures.append(dict(var=v, type=info["name"], props=props, data=projections, numeric=numeric))
        roles["INJ"].extend(carrier_observers)
        retrieved = [self._entries[n] for n in _unique(roles["P_UP"] + roles["CARRIER_THM"])
                     if n in self._entries]
        equations = self._definition_equations(active_defs, retrieved, continual)
        for n in equations:
            roles["P_CONT" if n in accepted else "P_UP"].append(n)
        roles = {k: _unique(v) for k, v in roles.items()}
        transport_pairs = _transport_pairs(state)
        groups = []
        if transport_pairs:
            companions = _unique(roles["CARRIER_THM"] + roles["INJ"] + roles["P_UP"] + roles["P_CONT"])
            transport_query = tokenize_lean_expr(state.get("goal", "") + " " +
                                                 " ".join(state.get("raw_goal_constants", ())))
            entries = {e["name"]: e for e in continual}
            def relevance(n):
                e = entries.get(n) or self._entries.get(n, {})
                shape = ("↔" in state.get("goal", "")) == (e.get("kind") == "iff")
                return shape, len(transport_query & e.get("tokens", set()))
            companions.sort(key=relevance, reverse=True)
            companions = companions[:10]
            # Bound the cross product within the five-second search budget. Use each
            # exact premise list in both arms, including the small combined lists.
            anchors = (equations or roles["P_UP"] or companions)[:3]
            groups.extend((a,) for a in anchors)
            groups.extend(itertools.combinations(anchors, 2))
            groups.extend(tuple(_unique([a, *companions[:5]])) for a in anchors)
            for n in companions:
                groups.extend((a, n) for a in anchors if a != n)
            groups.extend((n,) for n in companions)
        return dict(roles=roles, structures=structures, observers=list(observers.items()),
                    carrier_observers=list(carrier_observers.items()), equations=equations,
                    transport_pairs=transport_pairs, transport_groups=_unique(groups),
                    definitions=active_defs, delegated=delegated, hypotheses=hvs,
                    upstream=up, continual=continual[:6])

    def propose(self, state, bundle, flat=False):
        out = {}

        def closed_alternatives(terms):
            return "first | " + " | ".join(f"(solve | {t})" for t in _unique(terms))

        def add(t, family, priority):
            if t not in out:
                out[t] = _c(t, family, priority)

        roles = bundle["roles"]
        if flat:
            main = _unique(roles["CARRIER_THM"][:4] + roles["INJ"][:3])
            for names in [main, *bundle["transport_groups"]]:
                if not names:
                    continue
                group = ", ".join(names)
                for t in (f"simp_all [{group}]", f"grind [{group}]"):
                    add(t, "flat_premise", 5.5)
            for nm in _unique(n for role in ("CARRIER_THM","INJ","DEF_HEAD","P_UP","P_CONT","PROP","DATA") for n in roles[role]):
                for t in (f"simp_all [{nm}]", f"grind [{nm}]", f"simpa using {nm}"):
                    add(t, "flat_premise", 5.3)
            return list(out.values())

        hvs = bundle["hypotheses"]
        structures = bundle["structures"]
        goal = state.get("goal", "")
        fresh = "_cai_g"
        locals_ = dict(state.get("hyps", []))
        while fresh in locals_:
            fresh += "_"
        for hyp, rhs in bundle["transport_pairs"]:
            transport = f"generalize {rhs} = {fresh} at *; subst {hyp}; first | rfl | simp_all"
            add(transport, "dependent_transport", 6.99)
            for names in bundle["transport_groups"]:
                add(f"simp only [{', '.join(names)}]; {transport}", "dependent_transport", 6.99)

        if structures or _eq(goal):
            add("ext1; simp_all", "structure_ext", 6.75)
            for inj, ori in bundle["carrier_observers"]:
                direction = "← " if ori else ""
                add(f"ext1; rw [{direction}{inj}]; simp_all", "structure_ext", 6.8)
                add(f"ext1; simp_all [{direction}{inj}]", "structure_ext", 6.8)
                for outer, outer_ori in bundle["observers"][:3]:
                    outer_direction = "← " if outer_ori else ""
                    add(f"rw [{outer_direction}{outer}, {direction}{inj}] <;> simp_all",
                        "injectivity", 6.81)
            for name in _unique(bundle["equations"][:4] + roles["P_UP"] + roles["CARRIER_THM"][:6]
                                + roles["P_CONT"][:3]):
                add(f"ext1; simp [{name}]", "structure_ext", 6.7)

        for name in bundle["equations"][:8]:
            add(f"simp [{name}]", "definition_equation", 6.78)
            add(f"rw [{name}]; simp_all", "definition_equation", 6.78)
            for s in structures:
                for field_name in s["props"]:
                    proof = f"{s['var']}.{field_name.rsplit('.', 1)[-1]}"
                    add(f"simp [{name}, {proof}]", "definition_equation", 6.78)

        neg_var = "_cai_nh"
        while neg_var in locals_:
            neg_var += "_"
        for inj, ori in bundle["observers"]:
            forward = f"{inj}.symm" if ori else inj
            reverse = inj if ori else f"{inj}.symm"
            alternatives = [f"(simp [← {inj}])", f"(simp [{inj}])",
                            f"(rw [← {inj}]; simp_all)", f"(rw [{inj}]; simp_all)",
                            "(ext1; simp_all)", "(ext; simp_all)"]
            add("first | " + " | ".join(alternatives), "injectivity", 6.6)
            add(closed_alternatives([f"simp [← {inj}]", f"simp [{inj}]", "ext1; simp_all",
                                     "ext; simp_all"]), "injectivity", 6.85)
            for h in hvs:
                for op in ("mp", "mpr"):
                    add(f"exact {inj}.{op} {h}", "injectivity", 6.4)
                for direction in ("", "← "):
                    add(f"rw [{direction}{inj}] at {h} <;> assumption", "injectivity", 6.1)
            for n in _unique(roles["CARRIER_THM"] + roles["P_CONT"] + roles["P_UP"]):
                add(f"exact fun {neg_var} => ({n}) ({forward}.mp {neg_var})", "injectivity", 6.6)
                add(f"exact {n}.trans {reverse}", "injectivity", 6.6)
                add(f"ext1; first | (simp [{inj}]) | (simpa using {n})", "injectivity", 6.5)
        for s in structures:
            v = s["var"]
            for proj in s["props"]:
                for t in [f"exact {proj} {v}", f"exact {proj} {v} _",
                          *(f"exact {proj} {v} {h}" for h in hvs),
                          *(f"exact {proj} {v} _ {h}" for h in hvs)]:
                    add(t, "prop_projection", 6.7)
            for proj in s["data"]:
                p = proj["name"].rsplit(".", 1)[-1]
                cross = [e["name"] for e in proj["cross"]]
                if cross:
                    simp = f"simp_all [{', '.join(cross)}]"
                    crosses = [simp, *(f"simpa using {e['name']}" for e in proj["theorems"][:4])]
                    add(f"cases {v}\n" + closed_alternatives(crosses), "structure_cases", 6.64)
                    for other in structures:
                        if other["var"] != v and s["type"] == other["type"]:
                            add(f"cases {v}; cases {other['var']}; {simp}", "structure_cases", 6.64)
                for rank, ct in enumerate(proj["theorems"]):
                    n = ct["name"]
                    terms = [n]
                    proof_fields = [q for prop in s["props"]
                                    for q in (prop.rsplit(".", 1)[-1], s["numeric"].get(prop)) if q]
                    for prop in proof_fields:
                        hp = f"{v}.{prop}"
                        terms.extend([f"{n} {hp}", f"{n} _ {hp}"])
                        for h in hvs:
                            terms.extend([f"{n} {hp} {h}", f"{n} _ {hp} {h}"])
                    for other in structures:
                        w = other["var"]
                        if w != v and s["type"] == other["type"]:
                            terms.append(f"{n} {v}.{p} {w}.{p}")
                            digit = s["numeric"].get(proj["name"])
                            if digit:
                                terms.append(f"{n} {v}.{digit} {w}.{digit}")
                    if len(terms) > 1:
                        tactic = closed_alternatives([*(f"exact {t}" for t in terms[:12]),
                                                      *(f"simpa using {t}" for t in terms[:3])])
                        add(tactic, "carrier_projection", 6.88 - .012 * rank)
                    for term in terms:
                        add(f"exact {term}", "carrier_projection", 6.3)
                        add(f"simpa using {term}", "carrier_projection", 6.2)
                        if ct.get("kind") == "iff":
                            for h in hvs:
                                for op in ("mp","mpr"):
                                    fn = term if term == n else f"({term})"
                                    add(f"exact {fn}.{op} {h}", "carrier_projection", 6.35)
                    add(f"apply {n}", "carrier_projection", 6.0)
                    if _eq(goal):
                        add(f"ext1; exact {n}", "carrier_projection", 6.4)
                        add(f"ext1; simpa using {n}", "carrier_projection", 6.4)
            field_names = [f"_cai_field{i}" for i in range(len(s["data"]) + len(s["props"]))]
            if field_names:
                add(f"rcases {v} with ⟨{', '.join(field_names)}⟩ <;> simp_all", "structure_cases", 5.7)
            closers = ["(solve | simp_all)"]
            closers += [f"(solve | simpa using {n})" for n in roles["CARRIER_THM"][:5]]
            closers += [f"(solve | simp_all [{n}])" for n in roles["P_UP"][:3]]
            if len(closers) > 1:
                add(f"cases {v}\nfirst | " + " | ".join(closers), "structure_cases", 6.0)
            add(f"cases {v} <;> simp_all", "structure_cases", 5.7)
            for other in structures:
                if s["type"] == other["type"] and v != other["var"]:
                    add(f"cases {v}; cases {other['var']} <;> simp_all", "structure_cases", 5.8)
        for ct in bundle["delegated"]:
            n = ct["name"]
            for t in (f"exact {n}", f"apply {n}", f"simpa using {n}"):
                add(t, "definition_delegation", 6.2)
        for d in bundle["definitions"]:
            for t in (f"unfold {d['name']} <;> assumption", f"simp_all [{d['name']}]"):
                add(t, "definition_delegation", 6.1)
        return list(out.values())


def conditional_guards(goal):
    """Return the tests of printed Lean conditionals, including nested conditionals."""
    starts, guards = [], []
    for token in re.finditer(r'"(?:\\.|[^"\\])*"|«[^»]*»|\b(if|then)\b', goal):
        if token[1] == "if":
            starts.append(token.end())
        elif token[1] == "then" and starts:
            expr = goal[starts.pop():token.start()].strip()
            expr = re.sub(r"^" + _IDENT + r"\s*:(?![:=])\s*", "", expr)
            if expr:
                guards.append(expr)
    return _unique(guards)


@dataclass
class CompositionalMacro:
    macro_id: str
    template: str
    # Each slot has a typed role and a spelling (field notation or full name).
    slots: dict
    guard: tuple
    source_theorems: list = field(default_factory=list)
    reconstruction_witness: dict = field(default_factory=dict)
    raw_win: str = ""
    owners: dict = field(default_factory=dict)
    structured: dict = field(default_factory=dict)
    intro_positions: dict = field(default_factory=dict)
    # Each generalized expression follows the RHS of its own substitution hypothesis.
    transport_hyps: dict = field(default_factory=dict)
    condition_locals: dict = field(default_factory=dict)


def _guard(state, bundle):
    return (state.get("primary_head"), bool(bundle.get("structures")),
            len(state.get("intro_names", ())), bool(conditional_guards(state.get("goal", ""))))


def _render(template, witness):
    return _SLOT.sub(lambda m: witness[m[1]], template)


def _intro_tactic(state):
    return state.get("intro_tactic") or "intro " + " ".join(state["intro_names"])


def _structure_fields(structure):
    return ([("DATA", f["name"]) for f in structure["data"]]
            + [("PROP", n) for n in structure["props"]])


def _other_locals(state):
    classified = set(state.get("data_vars", ())) | set(state.get("hyp_vars", ()))
    names = (n for n, _ in state.get("hyps", ()))
    return _unique(n for n in itertools.chain(names, state.get("intro_names", ())) if n not in classified)


def _macro_bindings(macro, state, bundle, options):
    """Bind local variables before the fields or index expressions that depend on them."""
    structs = {s["var"]:s for s in bundle.get("structures", [])}
    intro_names = state.get("intro_names", ())
    transports = dict(bundle.get("transport_pairs", ()))
    slots = sorted(macro.slots, key=lambda slot: slot in macro.owners or
                   slot in macro.transport_hyps or slot in macro.condition_locals)
    def visit(i, witness):
        if i == len(slots):
            yield dict(witness)
            return
        slot = slots[i]
        role, style = macro.slots[slot]
        if re.fullmatch(r"[DHL]\d+", role):
            if role.startswith("D"):
                choices = [v for v in state.get("data_vars", ())
                           if (v in structs) == macro.structured.get(slot, False)]
            elif role.startswith("H"):
                choices = state.get("hyp_vars", ())
            else:
                choices = _other_locals(state)
            if slot in macro.transport_hyps.values():
                choices = [v for v in choices if v in transports]
            if slot in macro.intro_positions:
                name = intro_names[macro.intro_positions[slot]]
                choices = [name] if name in choices else []
            else:
                choices = [v for v in choices if v not in intro_names]
            choices = [v for v in choices if v not in witness.values()]
        elif slot in macro.transport_hyps:
            choices = [transports[witness[macro.transport_hyps[slot]]]]
        elif slot in macro.owners:
            choices = None
            for owner in sorted(macro.owners[slot]):
                s = structs.get(witness[owner])
                if not s:
                    return
                values = [(s.get("numeric", {}).get(f) if style == "numeric" else f.rsplit(".", 1)[-1])
                          for r, f in _structure_fields(s) if r == role]
                choices = values if choices is None else [n for n in choices if n in values]
        else:
            # Preserve distinct premises and try a still-retrieved source premise first.
            used = {value for other, value in witness.items() if macro.slots[other][0] == role}
            choices = [n for n in options.get(role, ()) if n not in used]
            for local, whole in macro.condition_locals.get(slot, {}).items():
                value = witness[local]
                choices = [n for n in choices if (n == value if whole else _mentions(n, value))]
            original = macro.reconstruction_witness[slot]
            if original in choices:
                choices = [original, *choices]
        for n in _unique(choices or ()):
            if n:
                witness[slot] = n
                yield from visit(i+1, witness)
                del witness[slot]
    yield from visit(0, {})


class CompositionalMacroLibrary:
    def __init__(self):
        self.macros = {}

    def learn_verified(self, theorem, tactic, state, bundle):
        lines = tactic.strip().splitlines()
        if not lines or "$" in tactic:
            return None
        # Longer verified programs are useful when they introduce locals, split into
        # multiple branches, or compose a rewrite and a dependent transport.
        if len(lines) > 3 and not (sum(line.lstrip().startswith(("·", "|")) for line in lines) > 1
                                  or re.search(r"\b(?:intro|rw|generalize|by_cases|split|if)\b", tactic)):
            return None
        # Exact/intro on a lone hypothesis and primitive closers have no transferable body.
        if re.fullmatch(r"(?:exact|apply|intro|cases)\s+" + _IDENT, tactic.strip()):
            if tactic.strip().split()[1] in dict(state.get("hyps", [])):
                return None
        intros = tuple(state.get("intro_names", ()))
        intro_end = 0
        spans = []
        if intros:
            intro = re.match(r"^\s*(" + re.escape(_intro_tactic(state)) + r")(?![\w'])", tactic)
            if not intro:
                return None
            intro_end = intro.end()
            spans.append((*intro.span(1), intro[1], "INTRO_TAC", None))
        structs = {s["var"]:s for s in bundle.get("structures", [])}
        names = {}
        for prefix, locals_ in (("D", state.get("data_vars", ())), ("H", state.get("hyp_vars", ())),
                                ("L", _other_locals(state))):
            used = (v for v in locals_ if _mentions(tactic, v))
            for i, v in enumerate(used):
                names[v] = (f"{prefix}{i}", "full")
        for role in ("PROP","DATA","INJ","CARRIER_THM","DEF_HEAD","P_CONT","P_UP"):
            for name in bundle.get("roles", {}).get(role, ()):
                names.setdefault(name, (role, "full"))

        # Longest source spans win. Abstract an index only at its generalize site
        # so an unrelated numeric projection or rewrite argument retains its spelling.
        transports = dict(bundle.get("transport_pairs", ()))
        transport_pattern = (rf"\bgeneralize\s+(?P<rhs>{_NAME}|-?[0-9]+)\s*=\s*{_IDENT}"
                             rf"\s+at\s+\*[;\s]+subst\s+(?P<h>{_IDENT})")
        for m in re.finditer(transport_pattern, tactic):
            h, rhs = m["h"], m["rhs"]
            if transports.get(h) == rhs and h in names:
                spans.append((*m.span("rhs"), rhs, "INDEX", h))
        for cond in conditional_guards(state.get("goal", "")):
            pattern = rf"\b(?:by_cases\s+{_IDENT}\s*:|if(?:\s+{_IDENT}\s*:)?)[ \t]+"
            for m in re.finditer(pattern + "(" + re.escape(cond) + r")(?![\w'])", tactic):
                spans.append((*m.span(1), cond, "CONDITION", None))
        if names:
            pattern = r"(?<![\w'])(" + "|".join(map(re.escape, sorted(names, key=len, reverse=True))) + r")(?![\w'])"
            for m in re.finditer(pattern, tactic):
                spans.append((*m.span(), m[0], names[m[0]][0], None))
        spans.sort(key=lambda x: (x[0], -x[1]))
        witness, spec, bindings, owners, structured = {}, {}, {}, {}, {}
        intro_positions, transport_hyps = {}, {}

        def bind(name, role, style, identity=None):
            key = (role, name, style, identity)
            if key in bindings:
                return bindings[key]
            slot = role
            i = 0
            while slot in witness:
                i += 1
                slot = f"{role}_{i}"
            bindings[key] = slot
            witness[slot] = name
            spec[slot] = (role, style)
            if name in intros and re.fullmatch(r"[DHL]\d+", role):
                intro_positions[slot] = intros.index(name)
            return slot

        parts = []
        used_locals = set()
        end = 0
        for start, stop, name, role, hyp in spans:
            if start < end:
                continue
            slot = bind(name, role, "full", identity=hyp)
            if hyp is not None:
                transport_hyps[slot] = bind(hyp, *names[hyp])
            if start >= intro_end and re.fullmatch(r"[DHL]\d+", role):
                used_locals.add(slot)
            parts.extend((tactic[end:start], "$" + slot))
            end = stop
            if not re.fullmatch(r"D\d+", role):
                continue
            s = structs.get(name)
            structured[slot] = bool(s)
            dot = re.match(r"\.(" + _IDENT + r"|[0-9]+)", tactic[end:])
            if not s or not dot:
                continue
            spelling = dot[1]
            for field_role, full in _structure_fields(s):
                numeric = s.get("numeric", {}).get(full)
                if spelling == full.rsplit(".", 1)[-1] or spelling == numeric:
                    style = "numeric" if spelling == numeric else "short"
                    field_slot = bind(spelling, field_role, style, identity=full)
                    owners.setdefault(field_slot, set()).add(slot)
                    parts.append(".$" + field_slot)
                    end += dot.end()
                    break
        if not witness and not (re.search(r"\b(?:split|ext1|constructor|by_cases)\b", tactic)
                                and (";" in tactic or len(lines) > 1)):
            return None
        template = "".join(parts) + tactic[end:]
        if _render(template, witness) != tactic:
            return None
        # A predicate can change as a whole. Locals also used by a branch must
        # still identify the same receiver or proposition in the destination test.
        condition_locals = {
            slot: {local: witness[local] == cond for local in sorted(used_locals)
                   if _mentions(cond, witness[local])}
            for slot, cond in witness.items() if spec[slot][0] == "CONDITION"
        }
        guard = _guard(state, bundle)
        key_parts = (template, guard, spec, sorted((k, sorted(v)) for k, v in owners.items()),
                     structured, intro_positions, transport_hyps, condition_locals)
        key = hashlib.sha256(repr(key_parts).encode()).hexdigest()[:16]
        macro = self.macros.get(key)
        if not macro:
            macro = CompositionalMacro(key, template, spec, guard, [], witness, tactic, owners,
                                       structured, intro_positions, transport_hyps, condition_locals)
            self.macros[key] = macro
        if theorem not in macro.source_theorems:
            macro.source_theorems.append(theorem)
        return macro

    def instantiate(self, theorem, state, bundle):
        options = dict(bundle.get("roles", {}), CONDITION=conditional_guards(state.get("goal", "")))
        if state.get("intro_names"):
            options["INTRO_TAC"] = [_intro_tactic(state)]
        out = {}
        guard = _guard(state, bundle)
        for m in reversed(list(self.macros.values())):
            if theorem in m.source_theorems or m.guard != guard:
                continue
            for witness in itertools.islice(_macro_bindings(m, state, bundle, options), 12):
                tactic = _render(m.template, witness)
                if tactic in out:
                    continue
                item = _c(tactic, "compositional_macro", 10.0)
                item.update(macro_id=m.macro_id, source_theorems=list(m.source_theorems),
                            reconstruction_witness=witness)
                out[tactic] = item
        return list(out.values())


TypedMacroLibraryV3 = CompositionalMacroLibrary
