"""Human proof strategies and empirical feedback from the Lean verifier."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import re
from textwrap import dedent
from typing import Iterable

from .lean_verifier import LeanVerifyResult, mask_proof_text


M1_ALGEBRA_STRUCTURE = "M1_ALGEBRA_STRUCTURE"
M2_ANALYSIS_METRIC = "M2_ANALYSIS_METRIC"
M3_TOPOLOGY_COMPACT = "M3_TOPOLOGY_COMPACT"
M4_NUMBER_THEORY_DISCRETE = "M4_NUMBER_THEORY_DISCRETE"
M5_INEQUALITY_EXTREMAL = "M5_INEQUALITY_EXTREMAL"
M6_DECOMPOSE_CONTRA = "M6_DECOMPOSE_CONTRA"

_STRATEGIES = {
    M1_ALGEBRA_STRUCTURE: (("algebra", "linear_algebra", "complex"),
                           "Expose operations or invariants. Use extensionality componentwise."),
    M2_ANALYSIS_METRIC: (("analysis", "complex"), "Unfold metric bounds and use triangle inequalities."),
    M3_TOPOLOGY_COMPACT: (("topology", "analysis"), "Use neighborhoods or extract a finite subcover."),
    M4_NUMBER_THEORY_DISCRETE: (("number_theory", "algebra"),
                                "Use divisibility witnesses, residues, or induction."),
    M5_INEQUALITY_EXTREMAL: (("analysis", "algebra", "number_theory"),
                             "Isolate sign hypotheses. Compare to an extremal bound."),
    M6_DECOMPOSE_CONTRA: (("algebra", "analysis", "topology", "number_theory",
                         "linear_algebra", "complex"),
                        "Split cases or negate the goal. Prove a bridging fact before closing."),
}


@dataclass
class DoctrineNode:
    domain_tags: tuple[str, ...]
    strategy: str
    carved_cliff_guards: dict[str, str] = field(default_factory=dict)
    verified_api_notes: set[str] = field(default_factory=set)
    forbidden_antipatterns: set[str] = field(default_factory=set)
    wormhole_transfers: dict[str, set[str]] = field(default_factory=dict)


@dataclass
class DoctrineTree:
    nodes: dict[str, DoctrineNode] = field(default_factory=lambda: {
        name: DoctrineNode(tags, strategy) for name, (tags, strategy) in _STRATEGIES.items()
    })
    api_cliff_counts: Counter[LeanCliff] = field(default_factory=Counter)
    current_cliffs: list[LeanCliff] = field(default_factory=list)


@dataclass(frozen=True)
class LeanCliff:
    kind: str
    node: str
    detail: str
    guard: str


@dataclass(frozen=True)
class VerifiedPrefix:
    body: str = ""
    have_count: int = 0


_CATEGORIES = {
    "unknown_ident": "CLIFF_UNKNOWN_IDENT",
    "type_mismatch": "CLIFF_TYPE_MISMATCH",
    "tactic_failed": "CLIFF_TACTIC_STUCK",
    "unsolved_goals": "CLIFF_UNSOLVED_GOALS",
    "timeout": "CLIFF_TIMEOUT",
}
_API_CLIFFS = {"CLIFF_UNKNOWN_IDENT", "CLIFF_TYPE_MISMATCH"}
_PRIMARY = {
    "complex": M2_ANALYSIS_METRIC, "linear_algebra": M1_ALGEBRA_STRUCTURE,
    "number_theory": M4_NUMBER_THEORY_DISCRETE, "topology": M3_TOPOLOGY_COMPACT,
    "analysis": M2_ANALYSIS_METRIC, "algebra": M1_ALGEBRA_STRUCTURE,
}
_QUOTED_IDENT = r"\s+(?:['`‘]([^\n]+?)['`’](?=\s|[,.)\]:]|$)|([^\s,]+))"
_UNKNOWN_NAME = re.compile(r"(?:unknown (?:identifier|constant|lemma|theorem)|invalid field)" + _QUOTED_IDENT, re.I)
_MISSING_FIELD = re.compile(r"environment does not contain" + _QUOTED_IDENT, re.I)
_TACTICS = re.compile(
    r"(?m)^(?:[·*][ \t]*)?"
    r"(intro|rintro|refine|apply|rw|simp|simpa|exact_mod_cast|exact\?|exact|constructor|"
    r"ext|rcases|obtain|have|calc|positivity|norm_num|norm_cast|linarith|omega|ring|"
    r"rfl|assumption|trivial|first)(?!\w)"
)
_QUALIFIED_API = re.compile(
    r"(?m)^(?:[·*][ \t]*)?(?:exact|apply|refine|exact_mod_cast)[ \t]+"
    r"([A-Z][\w']*(?:\.[A-Za-z_][\w']*)+)"
)


def diagnose_lean_cliffs(tree: DoctrineTree, result: LeanVerifyResult,
                         domain_tags: Iterable[str]) -> list[LeanCliff]:
    """Carve guards for the relevant branch and capture precise Lean diagnostics."""
    tags = set(domain_tags)
    active = next((node for tag, node in _PRIMARY.items() if tag in tags), M6_DECOMPOSE_CONTRA)
    errors = list(result.errors)
    if result.timed_out and not any(error["category"] == "timeout" for error in errors):
        errors.append({"category": "timeout", "message": "Lean verification timed out"})
    profiles = []
    for error in errors:
        category, message = error["category"], error["message"]
        kind = _CATEGORIES.get(category)
        if kind is None:
            continue
        node = active
        detail = " ".join(message.split())
        if category == "unknown_ident":
            match = _MISSING_FIELD.search(message) or _UNKNOWN_NAME.search(message)
            ident = next((name for name in match.groups() if name), "") if match else ""
            detail = ident or detail
            guard = (f"NEVER use `{ident}` (not in Mathlib v4.15). " if ident else "")
            guard += "Construct via elementary `have` + core tactics or standard Mathlib v4.15 names."
        elif category == "type_mismatch":
            types = re.search(r"\bhas type\s+(.*?)\s+but (?:is )?expected(?: to have type)?\s+(.*)",
                              message, re.S)
            if types:
                actual, expected = (" ".join(value.split()) for value in types.groups())
                detail = f"Actual `{actual}`, expected `{expected}`"
            guard = ("Insert an explicit coercion or cast before rewriting "
                     "(`push_cast`, `norm_cast`, `Subtype.ext`, or `Set.mem_*`).")
        elif category == "timeout":
            guard = "Avoid heavy global `aesop`, `simp [*]`, or `nlinarith`. Use targeted `have` + `rw` or `exact`."
        else:
            node = M6_DECOMPOSE_CONTRA
            goals = error.get("unsolved_goal_snippet") or message
            detail = next((line.split("⊢", 1)[1].strip() for line in goals.splitlines()
                           if "⊢" in line), detail)
            guard = "Break the remaining goal into an explicit intermediate `have` lemma."
        profile = LeanCliff(kind, node, detail, guard)
        if profile in profiles:
            continue
        profiles.append(profile)
        tree.current_cliffs.append(profile)
        tree.nodes[node].carved_cliff_guards[f"{kind} {detail}"] = guard
        if category == "unknown_ident" and ident:
            tree.nodes[node].forbidden_antipatterns.add(ident)
        if category == "timeout":
            tree.nodes[node].forbidden_antipatterns.update(("aesop", "simp [*]", "nlinarith"))
    return profiles


def preserve_milestones(best_prefix: VerifiedPrefix, proof_body: str,
                         result: LeanVerifyResult) -> VerifiedPrefix:
    """Keep the strongest sequence of complete tactics reported by Lean."""
    if result.verified_have_count > best_prefix.have_count:
        body = result.verified_prefix or (proof_body if result.proved else "")
        if body:
            return VerifiedPrefix(body, result.verified_have_count)
    return best_prefix


def record_theorem_outcome(tree: DoctrineTree, domain_tags: Iterable[str],
                           result: LeanVerifyResult, proof_body: str,
                           profiles: Iterable[LeanCliff] | None = None) -> None:
    """Promote verified patterns and recurring API guards for future theorems."""
    tags = set(domain_tags)
    for profile in tree.current_cliffs if profiles is None else profiles:
        if profile.kind not in _API_CLIFFS:
            continue
        tree.api_cliff_counts[profile] += 1
        if result.proved or tree.api_cliff_counts[profile] >= 2:
            node = tree.nodes[profile.node]
            node.wormhole_transfers.setdefault(profile.guard, set()).update(tags)
    tree.current_cliffs.clear()
    if result.proved:
        code = dedent(mask_proof_text(proof_body)).strip()
        tactics = _TACTICS.findall(code)[:8]
        names = list(dict.fromkeys(_QUALIFIED_API.findall(code)))[:3]
        notes = []
        if tactics:
            notes.append("Verified tactic sequence: " + " → ".join(tactics))
        notes.extend(f"Worked in Lean v4.15: `{name}`" for name in names)
        for node in tree.nodes.values():
            if tags.intersection(node.domain_tags):
                node.verified_api_notes.update(notes)
                for note in notes:
                    node.wormhole_transfers.setdefault(note, set()).update(tags)


def project_wormhole(tree: DoctrineTree, domain_tags: Iterable[str]) -> list[str]:
    """Project promoted guards and patterns from matching domains."""
    tags = set(domain_tags)
    priors = list(dict.fromkeys(
        hint for node in tree.nodes.values()
        for hint, sources in reversed(node.wormhole_transfers.items()) if tags.intersection(sources)
    ))
    return sorted(priors, key=lambda hint: hint.startswith(("Verified", "Worked")))[:8]


def render_static_human_doctrine() -> str:
    return "Human proof strategies\n" + "\n".join(
        f"{name} ({', '.join(tags)}) — {strategy}"
        for name, (tags, strategy) in _STRATEGIES.items()
    )


def _clip(text: str, limit: int) -> str:
    data = text.encode()
    return text if len(data) <= limit else data[:limit - 3].decode(errors="ignore").rstrip() + "..."


def render_aligned_hegel_state(tree: DoctrineTree, last_profile: Iterable[LeanCliff],
                               best_prefix: VerifiedPrefix, wormhole_priors: Iterable[str]) -> str:
    """Render a byte-bounded prompt view well under 1,500 model tokens."""
    profile = list(dict.fromkeys([*last_profile, *reversed(tree.current_cliffs)]))
    priors = list(wormhole_priors)
    branches = tuple(dict.fromkeys(item.node for item in profile)) or tuple(tree.nodes)
    sections = ["HA-Hegel proof state", _clip("\n".join(
        f"{name} — {tree.nodes[name].strategy}" for name in branches
    ), 455 if profile else 660)]
    if profile:
        cliffs = []
        for item in profile[:4]:
            guard = tree.nodes[item.node].carved_cliff_guards.get(f"{item.kind} {item.detail}", item.guard)
            cliffs.append(f"{item.kind} — {_clip(item.detail, 65)}\n{guard}")
        budget = 405 + (0 if best_prefix.have_count else 318) + (0 if priors else 270)
        sections.append(_clip("Lean cliffs\n" + "\n".join(cliffs), budget))
    if best_prefix.have_count:
        sections.append(_clip(f"Preserve verified prefix ({best_prefix.have_count} have steps)\n"
                              + best_prefix.body, 318))
    if priors:
        sections.append(_clip("Cross-theorem Wormhole priors\n" + "\n".join(priors),
                              270 if profile else 480))
    return "\n\n".join(sections)
