"""Prospective K0-3 design and write-once panel lock.

Freezing reads only K0-2 receipts and source provenance. No outcomes are
parsed, no Lean goals are tried and no statistical authority is opened here.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import count
from pathlib import Path

from ..core.betting import alpha_spend
from . import CostPlan
from .authority import CoherentFinitePopulationDesign
from .k0_admission import prospective_crossing_power
from .k0_catalog import ARENA_A_SOURCES, ARENA_B_CLASSES, BATTERIES_REPO, PERMANENT_EXCLUSIONS


MANIFEST_FILE = "k0_frozen_panel_manifest.json"
POWER_FILE = "k0_3_power_audit.json"
LOCK_FILE = "k0_3_census_oneshot.lock"
_REPO = Path(__file__).resolve().parents[2]
_A = "k0_2_arena_a_screening.json"
_B = "k0_2_arena_b_screening.json"
_LOG = "admission_log.jsonl"

# Independent anchors for the completed K0-2 admission. Recomputing a digest
# from a caller-supplied report alone cannot authenticate its verified flag.
_INPUTS = {
    _A: "f50e8f465f8e83c480abae44d16be90c1d739a63c4bc8fe38fd0783fda7bf2ae",
    _B: "7f6052d820b574fa09c2a76b6d5980eeb49ea0df7a5a58a70eae369f8b678f58",
    _LOG: "9c298e2003fbb31502b005533bdee21e37cfce68f1f4f8e4cf4ef996dad45bd9",
}
_PROTOCOL = {
    "V1.0": "275a2d74cc9d3882aab7058a6e7ce19d753e154c5074a2feddb4782d82b3f98b",
    "V1_1": "401830480538ea1890476d74288563b29f7ec0b8395cb8ec546ee8a7eabc5cc9",
    "V1_2": "1458ef8d8cfce42571f957e93b3976d9457a2d15ae46749a10b0482b6248c708",
    "V1_3": "a7cd7a899d429715523c03a55624809968148a007eee1ed3f9f7ed57d003ec14",
    "V1_4": "34922b87a08171941e6e73f1c3f8bbb1f6f27ef60703b907df90e03ccf349897",
}
_P = Fraction(1, 10)
_STAKE = Fraction(40, 9)
_CASES = range(1, 21)
_PREDICTOR = "frozen zero predictor, binary absolute loss"
_LAWS = {
    "deterministic": {Fraction(5, 14): Fraction(1)},
    "stochastic": {1: Fraction(11, 20), 0: Fraction(9, 20)},
}


def canonical_json(value) -> bytes:
    """Include every field, including original acquisition timestamps."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _digest(value):
    return sha256(canonical_json(value)).hexdigest()


def _population(j):
    # A prospective binary design alternative with the same mean as the
    # stochastic law. These are design blocks, never measured outcomes.
    ids = tuple(f"design:{j}:{i}" for i in range(22))
    return CoherentFinitePopulationDesign(
        raw_blocks=ids, unavailable_blocks=(ids[0], ids[-1]), null_p=_P,
        predictor_digest=_digest(_PREDICTOR),
        rng_tape=_digest(["k0-3", "without-replacement", j]),
        committed_losses={key: int(i < 11) for i, key in enumerate(ids[1:-1])},
    )


def _designs():
    rows = []
    for j in _CASES:
        design = _population(j)
        rows.append(dict(j=j, predictor_digest=design.predictor_digest, rng_tape=design.rng_tape,
                         raw_blocks=list(design.raw_blocks), N_eligible=design.N_eligible,
                         unavailable_blocks=list(design.unavailable_blocks),
                         eligible_blocks=list(design.eligible_blocks),
                         committed_losses={k: str(z) for k, z in design.committed_losses},
                         reveal_order=list(design.reveal_order)))
    return {**{name: {str(z): str(q) for z, q in law.items()} for name, law in _LAWS.items()},
            "finite_population": dict(scope="prospective design only", predictor=_PREDICTOR,
                                      sampling="exclude unavailable, then shuffle without replacement",
                                      cases=rows)}


@lru_cache(maxsize=256)
def _power(name, j, plan):
    # Only immutable exact recursion results are shared between audits.
    if name == "finite_population":
        design = _population(j)
        counts = Counter(z for _, z in design.committed_losses)
        kwargs = {"population": counts}
    else:
        kwargs = {"distribution": _LAWS[name]}
    return prospective_crossing_power(**kwargs, **asdict(plan), j=j, m_j=1, p=_P, stake=_STAKE)


def _check(row):
    return dict(n=row.n, threshold=int(row.threshold), status=row.status,
                power=str(row.power) if row.power is not None else None,
                lower_bound=str(row.lower_bound), percentage=float(100 * row.lower_bound),
                terminal_wealth=str(row.terminal_wealth) if row.terminal_wealth is not None else None)


def _audit(plan, designs):
    cases = []
    for j in _CASES:
        checks = {name: _check(_power(name, j, plan)) for name in designs}
        passed = all(c["status"] == "PASS" for c in checks.values())
        alpha = alpha_spend(j, 1)
        means = {name: str(sum(z * mass for z, mass in law.items())) for name, law in _LAWS.items()}
        design = _population(j)
        means["finite_population"] = str(sum(z for _, z in design.committed_losses) / design.N_eligible)
        cases.append(dict(j=j, m_j=1, p_j=str(_P), q_j=means, stake=str(_STAKE), alpha_j=str(alpha),
                          threshold=int(1 / alpha), cost_plan=asdict(plan), checks=checks,
                          status="PASS" if passed else "HOLD"))
    passed = all(c["status"] == "PASS" for c in cases)
    return dict(cost_plan=asdict(plan), n=plan.max_probes, cases=cases,
                verdict="PASS" if passed else "HOLD")


def compute_statistical_power_plan(cost_plan: CostPlan | None = None) -> dict:
    """Audit the baseline and one shared cap. Passing requires every check.

    Crossing is monotone in the probe horizon and antitone in the threshold.
    All other parameters and laws are common, so j=20 determines each minimum.
    We still replay all 20 allocations at both actual caps.
    """
    if cost_plan is not None and (type(cost_plan) is not CostPlan or cost_plan.fixed_cost != 1
                                  or cost_plan.probe_cost != 2):
        raise ValueError("expected the shared 1 + 2n cost schedule")
    designs = _designs()
    minima, previous = {}, {}
    for name in designs:
        horizons = (range(1, _population(20).N_eligible + 1)
                    if name == "finite_population" else count(1))
        n = next((i for i in horizons if _power(name, 20, CostPlan(1 + 2 * i)).status == "PASS"), None)
        minima[name] = n
        if n is not None:
            previous[name] = _check(_power(name, 20, CostPlan(1 + 2 * (n - 1))))
    minimum = None if None in minima.values() else CostPlan(1 + 2 * max(minima.values()))
    baseline = _audit(CostPlan(), designs)
    shared = _audit(cost_plan or minimum or CostPlan(), designs)
    return dict(designs=designs, minimum_probes=minima, previous_at_j20=previous,
                minimum_cost_plan=asdict(minimum) if minimum is not None else None,
                baseline=baseline, shared=shared, cost_plan=shared["cost_plan"],
                applies_to="all arms", verdict=shared["verdict"] if minimum else "HOLD")


def _pinned(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"unverified input digest for {path.name}")
    return raw


def _screenings(root):
    a = json.loads(_pinned(root / _A, _INPUTS[_A]))
    b = json.loads(_pinned(root / _B, _INPUTS[_B]))
    records = [json.loads(line) for line in _pinned(root / _LOG, _INPUTS[_LOG]).splitlines()]
    if any(r["verified"] is not True or r["status"] != "PASS" for r in (a, b)):
        raise ValueError("unverified roster")

    # The archived catalog hash in A predates the v1.4 B-only amendment.
    # Retain it and check A's exclusion lists against the current catalog.
    catalog = {s.rank: s for s in ARENA_A_SOURCES}
    a["sources"] = {rank: a["sources"][rank] for rank in a["selected"]}
    a["permanent_exclusions"] = list(PERMANENT_EXCLUSIONS)
    a["total_groups"] = sum(d["groups"] for d in a["sources"].values())
    a["total_rows"] = sum(d["rows"] for d in a["sources"].values())
    logged = {row["timestamp"]: row for row in records}
    for rank, source in a["sources"].items():
        if (source["code"] != "ELIG_PASS"
                or source["exclusions"] != list(catalog[rank].mandatory_exclusions)):
            raise ValueError("invalid Arena A admission")
        for asset in source["assets"]:
            receipt = asset["receipt"]
            eligible = logged[asset["screened_at"]]
            if (receipt != logged[receipt["timestamp"]] or receipt["code"] != "FETCH_OK"
                    or eligible["code"] != "ELIG_PASS" or any(
                        eligible[k] != receipt[k] for k in ("source", "tag", "url", "sha256", "bytes"))):
                raise ValueError("missing Arena A acquisition or screening receipt")

    if b["selected"] != [group.candidates[0].module for group in ARENA_B_CLASSES]:
        raise ValueError("inconsistent v1.4 Arena B roster")
    b.update(repository=BATTERIES_REPO, tag="v4.35.0", lean_version="4.35.0", bwrap_version="0.6.1",
             archive="raw_cache/arena_b/batteries-v4.35.0.zip")
    receipts = [r for r in records if r["source"] == b["repository"] and r["code"] == "FETCH_OK"
                and r["tag"] == b["tag"] and r["sha256"] == b["archive_sha256"]]
    if not receipts:
        raise ValueError("missing Arena B acquisition receipt")
    b["archive_receipt"] = receipts[0]
    for detail, row in zip(b["details"], records[-5:], strict=True):
        if (row["source"] != detail["module"] or row["tag"] != b["tag"]
                or row["code"] != "ELIG_PASS" or row["sha256"] != b["archive_sha256"]
                or json.loads(row["detail"])["challenge_receipts"] != detail["challenge_receipts"]):
            raise ValueError("missing Arena B challenge receipt")
    return a, b


def _assign(arena, panel):
    """Draw without replacement inside the already admitted splits.

    Capacity for the base bundles and a fresh Eval use is reserved before
    selecting the five natural pairs. No regression client enters the draw.
    """
    formal = arena == "B"
    splits = ({d["module"]: dict(d["bundles"]) for d in panel["details"]} if formal else
              {rank: d["bundles"] for rank, d in panel["sources"].items()})
    receipts = {d["module"]: dict(d["challenge_receipts"]) for d in panel.get("details", ())}
    slots = {"D1": 3, "D2": 3, "Eval": 2} if formal else {"D1": 2, "D2": 2, "Eval": 1}

    def order(values, *purpose):
        return sorted(values, key=lambda x: (_digest([arena, *purpose, x]), x))

    groups = order(panel["selected"], "group")
    pools = {
        g: {s: order([c for c, label in splits[g].items() if label == s], g, s)
            for s in ("Cal", *slots)} for g in groups
    }
    base, natural, reserved = [], [], []

    def draw(g, s, kind):
        client = pools[g][s].pop(0)
        item = dict(id=_digest([arena, g, s, client, kind]), group=g, client=client,
                    split=s, stream_kind=kind)
        if formal:
            item["challenge_receipt"] = receipts[g][client]
        return item

    for group in groups:
        available = [s for s in ("D1", "D2") if len(pools[group][s]) >= slots[s] + 2]
        if available and len(natural) < 10:
            split = order(available, group, "natural")[0]
            natural.extend(draw(group, split, "unmodified") for _ in range(2))
        reserved.append(draw(group, "Eval", "reserved"))
        for split, size in slots.items():
            for _ in range(size):
                item = draw(group, split, "intervened")
                key = item["id"]
                item.update(interventions={arm: _digest([key, arm])
                                           for arm in ("Valid", "Scope", "Corrupt", "None")},
                            generator_partition=_digest([arena, group, split]),
                            generator_seed=_digest([key, "corruption"]))
                # Odd project size alternates the extra case between strata.
                if formal:
                    item["stratum"] = "formal"
                elif len(base) % 2 == 0:
                    item["stratum"] = "C0"
                else:
                    item.update(stratum="S-", j=(len(base) + 1) // 2)
                base.append(item)
    if len(natural) != 10 or len(base) != 40:
        raise ValueError("insufficient disjoint client slots")
    panel.update(base_bundles=base, unmodified=natural, transition_clients=reserved)
    panel["outer_folds"] = [
        dict(held_out=g, training=[other for other in groups if other != g],
             held_out_generator_partitions=sorted({
                 b["generator_partition"] for b in base if b["group"] == g}))
        for g in panel["folds"]
    ]
    for kind in ("impossible_twins", "resolvable_twins"):
        twins = []
        balanced = order(groups, kind)
        for i in range(10):
            group = balanced[i % len(groups)]
            choices = [s for s, clients in pools[group].items() if clients]
            split = order(choices, group, kind, i)[0]
            pair = draw(group, split, "intervened")
            pair["worlds"] = [_digest([pair["id"], bit]) for bit in (0, 1)]
            pair["probe_allowed"] = kind == "resolvable_twins"
            twins.append(pair)
        panel[kind] = twins


def _build(root):
    from .k0_3_census import enumerator_spec

    a, b = _screenings(root)
    for version, expected in _PROTOCOL.items():
        suffix = "PROTOCOL_V1" if version == "V1.0" else f"K0_ADDENDUM_{version}"
        _pinned(_REPO / "docs/architecture" / f"HEGEL_DUAL_STAGE0_{suffix}.md", expected)
    code = {f.name: sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob("*.py")}
    for name, key in (("arena_a_parsers", "parser"), ("k0_admission", "admission"),
                      ("run_k0_2_arena_a", "runner")):
        if code[f"{name}.py"] != a[f"{key}_sha256"]:
            raise ValueError("K0-2 Arena A implementation changed")
    head = subprocess.check_output(["git", "rev-parse", "--verify", "HEAD"],
                                   cwd=_REPO, text=True).strip()
    _assign("A", a)
    _assign("B", b)
    audit = compute_statistical_power_plan()
    enumerator = enumerator_spec()
    if enumerator["version"] != "k0-neutral-enum-v1" or enumerator["lock_file"] != LOCK_FILE:
        raise ValueError("invalid neutral enumerator protocol")
    payload = dict(protocol_version="v1.4", git_head=head, code_sha256=code,
                   protocol_sha256=dict(_PROTOCOL), inputs_sha256=dict(_INPUTS),
                   arena_a=a, arena_b=b, cost_plan=audit["cost_plan"], power_audit=audit,
                   power_audit_sha256=_digest(audit), enumerator_version=enumerator["version"],
                   enumerator=enumerator, one_shot_lock=LOCK_FILE)
    payload["manifest_sha256"] = _digest(payload)
    return payload


def _publish(directory, name, value):
    # The custodian's label-to-arm table is private. Exclusive creation and a
    # pinned directory descriptor also prevent overwriting a prior freeze.
    flags = os.O_CREAT | os.O_WRONLY | os.O_EXCL | os.O_NOFOLLOW
    with os.fdopen(os.open(name, flags, 0o600, dir_fd=directory), "wb") as output:
        output.write(canonical_json(value))
        output.flush()
        os.fsync(output.fileno())


def freeze_panel_manifest(root: Path) -> dict:
    """Freeze once beside the three verified K0-2 files. Never run a census."""
    root = Path(root)
    if any(os.path.lexists(root / f) for f in (MANIFEST_FILE, POWER_FILE, LOCK_FILE)):
        raise FileExistsError("panel, power audit or one-shot lock already exists")
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        manifest = _build(root)
        if not os.path.samestat(os.fstat(fd), root.lstat()):
            raise ValueError("panel directory replaced")
        _publish(fd, POWER_FILE, manifest["power_audit"])
        _publish(fd, MANIFEST_FILE, manifest)
        os.fsync(fd)
    finally:
        os.close(fd)
    return json.loads(canonical_json(manifest))


def verify_panel_manifest(root: Path) -> dict:
    """Rebuild from pinned inputs, rejecting even a self-consistently rehashed edit."""
    root = Path(root)
    serialized = (root / MANIFEST_FILE).read_bytes()
    audit = (root / POWER_FILE).read_bytes()
    expected = _build(root)
    if audit != canonical_json(expected["power_audit"]) or serialized != canonical_json(expected):
        raise ValueError("manifest or prospective power audit mismatch")
    return json.loads(serialized)
