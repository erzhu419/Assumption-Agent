"""Pre-registered M1 source streams, external obligations and authorized cuts.

Names are local to a stream. Module imports describe Lake's build graph, while
each declaration's cut lists its own immediate workspace prerequisites. The
two graphs intentionally have different invalidation granularity.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256

from .m14_contracts import DeclKind, QueryObligation, canonical_topo_order
from .m14_demand_store import ClientUse
from .m14_lean_kernel import MATHLIB_REV
from .m14_m1_lean_runner import assert_zero_live_dispatch, extract_m1_metadata_batch
from .m14_oracle import OracleGoal, OracleRoute


MAIN_STREAM_IDS = (
    "H1_pr20242_archimedean", "H2_pr14265_ring_generators",
    "H3_pr19888_ordinal_cancel", "H4_pr20383_lp_norm",
    "I1_number_theory_primes", "I2_order_lattices", "I3_algebra_groups",
    "I4_combinatorics_finset", "C1_disjoint_sparse", "C2_dense_diamond_demand",
    "C3_noop_del_env_andrec", "C4_cache_friendly_revert",
)
ZERO_DEMAND_IDS = ("Z1_zero_demand_churn", "Z2_expired_deadline_churn")
SCALES = (16, 32, 64)


def _historical(parent, child, modules, migration):
    return {
        "population": "historical",
        "level_a": {
            "parent_sha": parent, "child_sha": child,
            "verification": "Raw multi-file parent and child builds PASS in the local read-only "
                            "overlay. See mathlib_v415_commit_window.census for build records.",
        },
        "level_b": {
            "mathlib_sha": MATHLIB_REV,
            "scope": "Monomorphic K-replay projection with local modules, generated clients "
                     "and a controlled E2 refinement. Every E0 declaration must serialize to "
                     "the same m14-expr-v1 bytes on the historical parent overlay and pinned "
                     "Mathlib, including implicit arguments. Child-only symbols are excluded.",
            "module_origins": modules, "migration": migration,
        },
    }


def _intervention(module, laws, probes, proof_edits):
    return {
        "population": "interventional", "mathlib_sha": MATHLIB_REV, "entry_module": module,
        "scope": "Specializations and consequences of laws from the pinned import closure. "
                 "The five local modules, clients and mutations are controlled fixtures.",
        "base_laws": laws, "def_data_probes": probes, "proof_body_edits": proof_edits,
    }


# A module origin identifies the part of a diff being modeled. Level B is
# executed against the pinned import closure, separately from the Level A builds.
# For interventions, distinguish the actual defining files from the entry imports.
PROVENANCE_REGISTRY = {
    "H1_pr20242_archimedean": _historical(
        "8d47a00443ecfd3ed7c1e5540730cd77d7a27956", "464a3677e8b6545ffc1d10f0ed1c92e9c0a35f84",
        {"ArchBasic": "Mathlib/Algebra/Order/Archimedean/Basic.lean",
         "RingAbs": "Mathlib/Algebra/Order/Ring/Abs.lean",
         "FieldBasic": "Mathlib/Algebra/Order/Field/Basic.lean",
         "CompleteField": "Mathlib/Algebra/Order/CompleteField.lean",
         "PowReal": "Mathlib/Analysis/SpecialFunctions/Pow/Real.lean"},
        "Reorder Archimedean ℚ and change exists_rat_gt to use archimedean_iff_rat_lt. "
        "An explicit Ring.Abs import models the import reorganization."),
    "H2_pr14265_ring_generators": _historical(
        "0061a577b405448e5bd709c059c2ac246fc0b1d3", "a36b4f2f1dc49c3c40c95b80d96fbba3f1ec98f1",
        {"GenCore": "Mathlib/RingTheory/Generators.lean",
         "PresMap": "Mathlib/RingTheory/Presentation.lean",
         "KaehlerSub": "Mathlib/RingTheory/Kaehler/JacobiZariski.lean",
         "SmoothSub": "Mathlib/RingTheory/Smooth/StandardSmooth.lean"},
        "Register the algebra projection as an instance and replace the rfl proof of "
        "algebraMap_apply with a use of the revised theorem."),
    "H3_pr19888_ordinal_cancel": _historical(
        "b43248be90578db4b4158698029b1200ab4df641", "80fa5c2eaa8a55241925d327439d0d8085c68cc8",
        {"OrdCancel": "Mathlib/SetTheory/Ordinal/Arithmetic.lean",
         "OrdNatCast": "Mathlib/SetTheory/Ordinal/Arithmetic.lean",
         "OrdFixed": "Mathlib/SetTheory/Ordinal/FixedPoint.lean"},
        "Introduce IsLeftCancelAdd Ordinal and switch natCast_sub and fixed-point "
        "cancellation to add_left_cancel_iff. OrdClients contains generated queries."),
    "H4_pr20383_lp_norm": _historical(
        "d2a3986af5cd87ce2465108c4ecc7f074f1e88c9", "a5ae6711d1a1d4b81f729eb701161c24db3a6d9d",
        {"PiLpL1": "Mathlib/Analysis/Normed/Lp/PiLp.lean",
         "PiLpL2": "Mathlib/Analysis/Normed/Lp/PiLp.lean",
         "ProdLp": "Mathlib/Analysis/Normed/Lp/ProdLp.lean",
         "MatrixOp": "Mathlib/Analysis/Matrix.lean"},
        "E0 uses PiLp.norm_eq_of_nat and Real.sqrt_eq_rpow for h4_norm_L2 to avoid the "
        "changed implicit binder order of PiLp.norm_eq_of_L2. E1 replaces the expanded L1 "
        "row sum in linfty_opNorm_def with PiLp.nnnorm_eq_of_L1 and revises the coordinate "
        "proof of WithLp.prod_dist_eq_of_L2."),
    "I1_number_theory_primes": _intervention(
        "Mathlib/Data/Nat/Prime/Basic.lean",
        {"prime_split_a": {"Nat.Prime.dvd_mul": "Mathlib/Data/Nat/Prime/Defs.lean:395"},
         "prime_split_b": {"Nat.Prime.dvd_mul": "Mathlib/Data/Nat/Prime/Defs.lean:395",
                           "mul_comm": "Mathlib/Algebra/Group/Defs.lean:177"},
         "prime_exclude": {"Nat.Prime.coprime_iff_not_dvd": "Mathlib/Data/Nat/Prime/Defs.lean:391"},
         "prime_multiple": {"dvd_mul_right": "Mathlib/Algebra/Divisibility/Basic.lean:74"}},
        ["prime_offset"], ["prime_split", "prime_factor"]),
    "I2_order_lattices": _intervention(
        "Mathlib/Order/Lattice.lean",
        {"lat_trans": {"le_trans": "Mathlib/Order/Defs/PartialOrder.lean:43"},
         "lat_bridge": {"inf_le_left": "Mathlib/Order/Lattice.lean:307",
                        "le_sup_left": "Mathlib/Order/Lattice.lean:103"},
         "lat_sup": {"le_sup_left": "Mathlib/Order/Lattice.lean:103"},
         "lat_inf": {"inf_le_left": "Mathlib/Order/Lattice.lean:307"}},
        ["lat_pick"], ["lat_sup", "lat_inf", "i2_query_00_alt"]),
    "I3_algebra_groups": _intervention(
        "Mathlib/Algebra/Group/Basic.lean",
        {"group_undo": {"inv_mul_cancel_left": "Mathlib/Algebra/Group/Defs.lean:1059"},
         "group_cancel": {"mul_left_cancel": "Mathlib/Algebra/Group/Defs.lean:99"},
         "group_conj": {"inv_mul_cancel_right": "Mathlib/Algebra/Group/Defs.lean:1071"},
         "group_power": {"mul_pow": "Mathlib/Algebra/Group/Basic.lean:219"}},
        [], ["group_cancel", "group_conj"]),
    "I4_combinatorics_finset": _intervention(
        "Mathlib/Data/Finset/Basic.lean",
        {"fs_hit": {"Finset.mem_insert_self": "Mathlib/Data/Finset/Insert.lean:375"},
         "fs_pos": {"Multiset.card_pos_iff_exists_mem": "Mathlib/Data/Multiset/Basic.lean:750"},
         "fs_erase": {"Finset.mem_erase": "Mathlib/Data/Finset/Erase.lean:57"},
         "fs_union": {"Finset.mem_union_left": "Mathlib/Data/Finset/Lattice/Basic.lean:107"}},
        ["fs_window"], ["fs_erase", "fs_union"]),
}


def _entry_import(stream: str) -> str:
    path = PROVENANCE_REGISTRY[stream]["entry_module"]
    return "import " + path.removesuffix(".lean").replace("/", ".")


@dataclass(frozen=True)
class M1DeclSpec:
    decl_name: str
    module: str
    header: str
    source: str
    target: str
    stored: str
    version: str
    cut: tuple[str, ...]
    world_id: str
    is_query_target: bool = False
    decl_kind_hint: DeclKind = DeclKind.THEOREM_PROP

    def oracle_goal(self) -> OracleGoal:
        return OracleGoal(self.source, self.target, self.stored, self.version,
                          self.cut, self.header, self.world_id)


@dataclass(frozen=True)
class M1EpochEdit:
    epoch_index: int
    epoch_time: float
    description: str
    changes: dict[str, M1DeclSpec | None]
    header_changed: bool = False
    unsupported_effect: bool = False
    quarantined_decls: tuple[str, ...] = ()
    expected_fallback: bool = False


@dataclass(frozen=True)
class M1StreamSpec:
    stream_id: str
    population: str
    scale_m: int
    modules: tuple[str, ...]
    module_imports: dict[str, tuple[str, ...]]
    base_decls: dict[str, M1DeclSpec]
    edits: tuple[M1EpochEdit, ...]
    queries: tuple[QueryObligation, ...]
    client_uses: tuple[ClientUse, ...]

    @property
    def supporting_decl_count(self) -> int:
        return len(self.base_decls) - self.scale_m

    def decls_for_epoch(self, epoch_idx: int) -> dict[str, M1DeclSpec]:
        """Admissible source pool. A quarantine lasts until a recovery edit."""
        if not 0 <= epoch_idx <= len(self.edits):
            raise ValueError("Invalid epoch index")
        pool = self.base_decls.copy()
        for edit in self.edits[:epoch_idx]:
            for name, decl in edit.changes.items():
                if decl is None:
                    del pool[name]
                else:
                    pool[name] = decl
            for name in edit.quarantined_decls:
                del pool[name]
        return pool

    def lake_modules_for_epoch(self, epoch_idx: int) -> dict[str, str]:
        """Return complete Lean files keyed by the unqualified Lake module name."""
        pool = self.decls_for_epoch(epoch_idx)
        order = canonical_topo_order(pool, {n: d.cut for n, d in pool.items()})
        files = {}
        for module, parents in self.module_imports.items():
            local = [pool[n] for n in order if pool[n].module == module]
            imports = dict.fromkeys(line for d in local for line in d.header.splitlines())
            lines = [*imports, *(f"import {p}" for p in parents), "", *(d.source for d in local)]
            files[module] = "\n".join(lines) + "\n"
        return files

    def oracle_inputs(self, epoch_idx: int) -> tuple[
        dict[str, OracleGoal], list[dict[str, OracleGoal | None]], dict[str, OracleRoute]
    ]:
        """Preserve the raw edit log, including failed clients, for cold replay.

        Quarantine is a scheduling decision. The independent oracle must find
        the stale terms invalid on its own, without being told to exclude them.
        """
        if not 0 <= epoch_idx <= len(self.edits):
            raise ValueError("Invalid epoch index")
        base = {n: d.oracle_goal() for n, d in self.base_decls.items()}
        log = [{n: d.oracle_goal() if d else None for n, d in edit.changes.items()}
               for edit in self.edits[:epoch_idx]]
        targets = {q.query_id: q.target_decl for q in self.queries}
        routes = {
            u.route_id: OracleRoute(u.query_id, u.answer_decl or targets[u.query_id],
                                    u.target_version, u.goal_digest, u.dependencies)
            for u in self.client_uses
        }
        return base, log, routes


@lru_cache(maxsize=64)
def _query_digests(decls: tuple[M1DeclSpec, ...]) -> dict[str, str]:
    """Measure only public goal identities, never cache verification evidence.

    Every external statement is closed over imports alone. In this case the
    kernel's target context is empty and its target digest is exactly the hash
    of the canonical type representation emitted by #bprrDeps.
    """
    names = tuple(d.decl_name for d in decls if d.is_query_target)
    if not names:
        return {}
    rows = extract_m1_metadata_batch(decls[0].header, "\n".join(d.source for d in decls), names)
    local_names = {d.decl_name for d in decls}
    if any(local_names.intersection(row.type_edges) for row in rows.values()):
        raise ValueError("An external goal depends on a mutable workspace constant")
    return {n: row.type_digest for n, row in rows.items()}


class _Theory:
    """Build a base theory in source order, with two sparse patches."""

    def __init__(self, stream_id: str, size: int, header: str,
                 imports: dict[str, tuple[str, ...]]):
        self.stream_id = stream_id
        self.size = size
        self.header = header
        self.imports = imports
        self.base: dict[str, M1DeclSpec] = {}
        self.queries: list[QueryObligation] = []
        self.alternates: dict[str, str] = {}

    def add(self, module: str, name: str, target: str, term: str, *cut: str,
            prefix: str = "theorem", kind: DeclKind = DeclKind.THEOREM_PROP,
            stored: str | None = None, query: bool = False, in_base: bool = True) -> M1DeclSpec:
        # Replay elaborates without an expected type. Give both elaborations
        # the same binder domains, implicit parameters and numeral types.
        if name in self.base or module not in self.imports:
            raise ValueError(f"Invalid declaration {module}.{name}")
        decl = M1DeclSpec(name, module, self.header, f"{prefix} {name} : {target} := {term}",
                          target, stored or f"({term} : {target})", "v1", cut,
                          self.stream_id, query, kind)
        if in_base:
            self.base[name] = decl
        return decl

    def revise(self, name: str, term: str, *cut: str, prefix: str = "theorem",
               version: str = "v2") -> M1DeclSpec:
        old = self.base[name]
        return replace(old, version=version, cut=cut, stored=f"({term} : {old.target})",
                       source=f"{prefix} {name} : {old.target} := {term}")

    def query(self, module: str, target: str, term: str, *cut: str) -> str:
        i = len(self.queries)
        name = f"{self.stream_id[:2].lower()}_query_{i:02}"
        self.add(module, name, target, term, *cut, query=True)
        key = f"{self.stream_id}/q{i:02}"
        seed = sha256(key.encode()).digest()
        # Interleave early urgent, early flexible and as-yet unreleased work.
        # A seven-slot cycle avoids synchronizing with any branch count.
        # In the competition fixtures late arrivals are high-value.
        windows = ((1., 1.), (2., 2.), (1., 2.), (1., 1.), (2., 2.), (1., 2.), (2., 2.))
        release, deadline = windows[i % len(windows)]
        value = 1 + seed[0] % 10
        if self.stream_id.startswith(("I3_", "C2_")):
            value = (8 if release == 2 else 1) + seed[1] % 3
        if self.stream_id.startswith("I1_") and release == 2:
            value = 7 + seed[1] % 4
        if self.stream_id == ZERO_DEMAND_IDS[1]:
            release, deadline = 0., 0.5
        self.queries.append(QueryObligation(key, name, release, deadline, float(value)))
        return name

    def alternate(self, name: str, module: str, term: str, *cut: str) -> str:
        alt = name + "_alt"
        self.add(module, alt, self.base[name].target, term, *cut)
        self.alternates[name] = alt
        return alt

    def finish(self, first: M1EpochEdit, second: M1EpochEdit) -> M1StreamSpec:
        digests = _query_digests(tuple(self.base.values()))
        uses = []
        for q in self.queries:
            for route, name in (("primary", q.target_decl),
                                ("alternate", self.alternates.get(q.target_decl))):
                if name:
                    d = self.base[name]
                    uses.append(ClientUse(f"{q.query_id}/{route}", q.query_id,
                                          digests[q.target_decl], d.version, d.cut,
                                          world_id=d.world_id,
                                          answer_decl=name if route == "alternate" else None))
        population = {"H": "historical", "I": "interventional",
                      "C": "constructed", "Z": "zero_demand"}[self.stream_id[0]]
        return M1StreamSpec(self.stream_id, population, self.size, tuple(self.imports),
                            self.imports, self.base, (first, second), tuple(self.queries), tuple(uses))


# The historical cones specialize declarations from the four included diffs
# to fixed universes. They coexist with the pinned child Mathlib imports.
def _archimedean(stream: str, m: int) -> M1StreamSpec:
    # 8d47a00443 -> 464a3677e8 (#20242)
    b = _Theory(stream, m, "import Mathlib.Algebra.Order.Archimedean.Basic", {
        "ArchBasic": (), "RingAbs": (), "FieldBasic": ("ArchBasic", "RingAbs"),
        "CompleteField": ("FieldBasic",), "PowReal": ("CompleteField",),
    })
    # Give the parent's natural upper bound explicitly. Specializing
    # exists_nat_gt to ℚ would silently synthesize instArchimedeanRat.
    b.add("ArchBasic", "h1_exists_rat_gt", "∀ x : ℚ, ∃ q : ℚ, x < (q : ℚ)",
          "fun x => ⟨⌊x⌋₊ + 1, Nat.lt_floor_add_one x⟩")
    b.add("RingAbs", "h1_abs", "∀ x : ℚ, x ≤ |x|", "le_abs_self")
    b.add("FieldBasic", "h1_control", "∀ x : ℚ, max x 0 ≤ |x|",
          "fun x => max_le (h1_abs x) (abs_nonneg x)", "h1_abs")
    b.add("FieldBasic", "h1_bound", "∀ x : ℚ, ∃ q : ℚ, x < q ∧ 0 < q",
          "fun x => (h1_exists_rat_gt |x|).elim (fun q h => "
          "⟨q, max_lt_iff.mp (lt_of_le_of_lt (h1_control x) h)⟩)",
          "h1_exists_rat_gt", "h1_control")
    b.add("CompleteField", "h1_upper", "∀ x y : ℚ, ∃ q : ℚ, x < q ∧ y < q",
          "fun x y => (h1_bound (max x y)).elim (fun q h => ⟨q, max_lt_iff.mp h.1⟩)",
          "h1_bound")
    for i in range(m):
        n = i + 1
        if i % 2:
            b.query("PowReal", f"∀ x : ℚ, ∃ q : ℚ, x ^ {n} < q ∧ 0 < q",
                    f"fun x => h1_bound (x ^ {n})", "h1_bound")
        else:
            b.query("CompleteField", f"∀ x : ℚ, ∃ q : ℚ, x < q ∧ {n} < q",
                    f"fun x => h1_upper x {n}", "h1_upper")
    # The new import is part of the effective header throughout this cone.
    header = b.header + "\nimport Mathlib.Algebra.Order.Ring.Abs"
    changes = {n: replace(d, header=header) for n, d in b.base.items()}
    changes["h1_exists_rat_gt"] = replace(b.revise(
        "h1_exists_rat_gt", "fun x => archimedean_iff_rat_lt.mp h1_arch_rat x",
        "h1_arch_rat"), header=header)
    inst = b.add("ArchBasic", "h1_arch_rat", "Archimedean ℚ",
                 "archimedean_iff_rat_le.mpr (fun q => ⟨q, le_of_eq (Rat.cast_id q).symm⟩)",
                 prefix="@[instance 950] theorem", in_base=False)
    changes[inst.decl_name] = replace(inst, header=header)
    refined = b.revise("h1_control", "fun x => max_le_iff.mpr ⟨h1_abs x, abs_nonneg x⟩",
                       "h1_abs")
    return b.finish(
        M1EpochEdit(1, 1., "Import Ring.Abs and derive exists_rat_gt via archimedean_iff_rat_lt",
                    changes, header_changed=True, expected_fallback=True),
        M1EpochEdit(2, 2., "Use max_le_iff for the field bound",
                    {"h1_control": replace(refined, header=header)}))


def _generators(stream: str, m: int) -> M1StreamSpec:
    # 0061a577b4 -> a36b4f2f1d (#14265)
    b = _Theory(stream, m, "import Mathlib.RingTheory.Generators", {
        "GenCore": (), "PresMap": ("GenCore",), "KaehlerSub": ("PresMap",),
        "SmoothSub": ("PresMap", "KaehlerSub"),
    })
    gen = "Algebra.Generators.{0} ℤ ℤ"
    amap = "@algebraMap P.Ring ℤ _ _ (h2_algebra P)"
    b.add("GenCore", "h2_algebra", f"∀ P : {gen}, Algebra P.Ring ℤ",
          "fun P => (MvPolynomial.aeval (R := ℤ) P.val).toAlgebra",
          prefix="noncomputable def", kind=DeclKind.DEF_DATA)
    b.add("GenCore", "h2_algebraMap_apply",
          f"∀ (P : {gen}) (x : P.Ring), {amap} x = MvPolynomial.aeval (R := ℤ) P.val x",
          "fun _ _ => rfl", "h2_algebra", prefix="@[simp] theorem")
    b.add("PresMap", "h2_eval", f"∀ (P : {gen}) (s : ℤ), "
          "MvPolynomial.aeval (R := ℤ) P.val (P.σ s) = s", "fun P s => P.aeval_val_σ s")
    b.add("PresMap", "h2_section", f"∀ (P : {gen}) (s : ℤ), {amap} (P.σ s) = s",
          "fun P s => (h2_algebraMap_apply P (P.σ s)).trans (h2_eval P s)",
          "h2_algebra", "h2_algebraMap_apply", "h2_eval")
    b.add("KaehlerSub", "h2_injective", f"∀ P : {gen}, Function.Injective P.σ",
          f"fun P => Function.LeftInverse.injective (g := {amap}) (h2_section P)",
          "h2_section", "h2_algebra")
    for i in range(m):
        n = i + 1
        if i % 2:
            b.query("SmoothSub", f"∀ (P : {gen}) (s : ℤ), P.σ s = P.σ {n} ↔ s = {n}",
                    "fun P _ => (h2_injective P).eq_iff", "h2_injective")
        else:
            b.query("KaehlerSub", f"∀ (P : {gen}) (s : ℤ), s ≠ {n} → P.σ s ≠ P.σ {n}",
                    "fun P _ h => (h2_injective P).ne h", "h2_injective")
    # Declaration form of 'attribute [instance]' keeps the registration in
    # the exact source accepted by M0's trusted predecessor-cut grammar.
    return b.finish(
        M1EpochEdit(1, 1., "Register the algebra projection and use the algebraMap equation", {
            "h2_algebra": b.revise("h2_algebra", "fun P => P.algebra",
                                   prefix="@[instance] noncomputable def"),
            "h2_algebraMap_apply": b.revise("h2_algebraMap_apply", "fun P x => P.algebraMap_apply x",
                                            "h2_algebra", prefix="@[simp] theorem"),
        }, unsupported_effect=True, expected_fallback=True),
        M1EpochEdit(2, 2., "Factor the section proof through the projection field", {
            "h2_eval": b.revise("h2_eval", "fun P s => P.aeval_val_σ' s"),
        }))


def _ordinal(stream: str, m: int) -> M1StreamSpec:
    # b43248be90 -> 80fa5c2eaa (#19888)
    b = _Theory(stream, m, "import Mathlib.SetTheory.Ordinal.Arithmetic", {
        "OrdCancel": (), "OrdNatCast": ("OrdCancel",), "OrdFixed": ("OrdCancel",),
        "OrdClients": ("OrdNatCast", "OrdFixed"),
    })
    ordinal = "Ordinal.{0}"
    cancel = f"∀ a b c : {ordinal}, a + b = a + c ↔ b = c"
    old, new = "ord_add_left_cancel_old", "ord_add_left_cancel_iff"
    b.add("OrdCancel", old, cancel,
          "fun a _ _ => ⟨fun h => le_antisymm ((add_le_add_iff_left a).mp h.le) "
          "((add_le_add_iff_left a).mp h.ge), congrArg (a + ·)⟩")

    def cast_proof(helper: str) -> str:
        return (f"fun m n h => ({helper} n _ _).mp (((Nat.cast_add n (m - n)).symm.trans "
                "(congrArg (fun k : ℕ => (k : Ordinal.{0})) (Nat.add_sub_of_le h))).trans "
                "(Ordinal.add_sub_cancel_of_le (Nat.cast_le.mpr h)).symm)")

    b.add("OrdNatCast", "ord_natCast_sub",
          f"∀ m n : ℕ, n ≤ m → ((m - n : ℕ) : {ordinal}) = m - n", cast_proof(old), old)
    b.add("OrdFixed", "ord_fixed_eq",
          f"∀ a b c : {ordinal}, a + b = a → a + c = a → a + b = a + c",
          "fun _ _ _ h k => h.trans k.symm")
    b.add("OrdFixed", "ord_fixed_cancel",
          f"∀ a b c : {ordinal}, a + b = a → a + c = a → b = c",
          f"fun a b c h k => ({old} a b c).mp (ord_fixed_eq a b c h k)", old, "ord_fixed_eq")
    for i in range(m):
        n = i + 1
        if i % 2:
            b.query("OrdClients", f"∀ k : ℕ, {n} ≤ k → ((k - {n} : ℕ) : {ordinal}) = k - ({n} : ℕ)",
                    f"fun k => ord_natCast_sub k {n}", "ord_natCast_sub")
        else:
            b.query("OrdClients", f"∀ b c : {ordinal}, ({n} : ℕ) + b = (({n} : ℕ) : {ordinal}) → "
                    f"({n} : ℕ) + c = (({n} : ℕ) : {ordinal}) → b = c",
                    f"ord_fixed_cancel ({n} : ℕ)", "ord_fixed_cancel")
    inst = b.add("OrdCancel", "ord_cancel_inst", f"IsLeftCancelAdd {ordinal}",
                 "IsLeftCancelAdd.mk (fun a _ _ h => le_antisymm "
                 "((add_le_add_iff_left a).mp h.le) ((add_le_add_iff_left a).mp h.ge))",
                 prefix="@[instance 1100] theorem", in_base=False)
    iff = b.add("OrdCancel", new, cancel,
                "fun _ _ _ => @add_left_cancel_iff _ _ ord_cancel_inst _ _ _",
                "ord_cancel_inst", in_base=False)
    return b.finish(
        M1EpochEdit(1, 1., "Introduce IsLeftCancelAdd and migrate both cancellation clients", {
            inst.decl_name: inst, new: iff, old: None,
            "ord_natCast_sub": b.revise("ord_natCast_sub", cast_proof(new), new),
            "ord_fixed_cancel": b.revise("ord_fixed_cancel",
                f"fun a b c h k => ({new} a b c).mp (ord_fixed_eq a b c h k)", new, "ord_fixed_eq"),
        }, unsupported_effect=True, expected_fallback=True),
        M1EpochEdit(2, 2., "Compose the fixed point equations in reverse", {
            "ord_fixed_eq": b.revise("ord_fixed_eq", "fun _ _ _ h k => (k.trans h.symm).symm"),
        }))


def _lp(stream: str, m: int) -> M1StreamSpec:
    # d2a3986af5 -> a5ae6711d1 (#20383)
    b = _Theory(stream, m, "import Mathlib.Analysis.Normed.Lp.PiLp\n"
                "import Mathlib.Analysis.Normed.Lp.ProdLp", {
        "PiLpL1": (), "PiLpL2": (), "ProdLp": (),
        "MatrixOp": ("PiLpL1", "PiLpL2", "ProdLp"),
    })
    x1 = "PiLp 1 (fun _ : Fin n => ℝ)"
    # Explicit casts avoid synthetic numeral proofs local to M14Goal.
    x2 = "PiLp ((2 : ℕ) : ENNReal) (fun _ : Fin n => ℝ)"
    prod = "WithLp ((2 : ℕ) : ENNReal) (ℝ × ℝ)"
    norm = f"∀ (n : ℕ) (x : {x1}), ‖x‖₊ = ∑ i, ‖x i‖₊"
    b.add("PiLpL1", "h4_sum", f"∀ (n : ℕ) (x : {x1}), "
          "‖x‖₊ = (∑ i, ‖x i‖₊ ^ (1 : ENNReal).toReal) ^ ((1 : ℝ) / (1 : ENNReal).toReal)",
          "fun _ x => PiLp.nnnorm_eq_sum ENNReal.one_ne_top x")
    # Both parent routes expand the unit exponent. Inline the sum equality
    # on the alternate path so that its workspace cut stays independent.
    def sum_one(equality: str) -> str:
        return (f"({equality}).trans ((congrArg "
                "(fun r : ℝ => (∑ i, ‖x i‖₊ ^ (1 : ℝ)) ^ r) (div_one 1)).trans "
                "((NNReal.rpow_one _).trans (Finset.sum_congr rfl "
                "(fun i _ => NNReal.rpow_one ‖x i‖₊))))")

    b.add("PiLpL1", "h4_sum_one", norm, "fun n x => " + sum_one("h4_sum n x"), "h4_sum")
    l2 = "‖x‖ = Real.sqrt (∑ i, ‖x i‖ ^ (2 : ℕ))"
    b.add("PiLpL2", "h4_norm_L2", f"∀ (n : ℕ) (x : {x2}), {l2}",
          "fun _ x => (PiLp.norm_eq_of_nat (p := 2) 2 rfl x).trans (Real.sqrt_eq_rpow _).symm")
    dist = "Real.sqrt (dist x.fst y.fst ^ (2 : ℕ) + dist x.snd y.snd ^ (2 : ℕ))"
    b.add("ProdLp", "h4_prod_dist", f"∀ x y : {prod}, dist x y = {dist}",
          "fun (x y : WithLp 2 (ℝ × ℝ)) => (dist_eq_norm (x : WithLp 2 (ℝ × ℝ)) y).trans (WithLp.prod_norm_eq_of_L2 (x - y))")
    row = f"((WithLp.equiv 1 (Fin n → ℝ)).symm (A i) : {x1})"
    matrix = (f"∀ A : Matrix (Fin n) (Fin n) ℝ, Finset.univ.sup (fun i => ‖{row}‖₊) = "
              "Finset.univ.sup (fun i => ∑ j, ‖A i j‖₊)")
    b.add("MatrixOp", "h4_linfty_opNorm_def", f"∀ n : ℕ, {matrix}",
          f"fun n A => Finset.sup_congr rfl (fun i _ => h4_sum_one n {row})", "h4_sum_one")
    for i in range(m):
        n = str(i + 1)
        if i % 4 == 3:
            b.query("PiLpL2", f"∀ x : {x2.replace('Fin n', 'Fin ' + n)}, {l2}",
                    f"h4_norm_L2 {n}", "h4_norm_L2")
        elif i % 4 == 2:
            b.query("ProdLp", f"∀ x y : {prod}, dist x y ^ ({n} : ℕ) = {dist} ^ ({n} : ℕ)",
                    f"fun x y => congrArg (fun r : ℝ => r ^ ({n} : ℕ)) (h4_prod_dist x y)",
                    "h4_prod_dist")
        else:
            q = b.query("MatrixOp", matrix.replace("Fin n", f"Fin {n}"),
                        f"h4_linfty_opNorm_def {n}", "h4_linfty_opNorm_def")
            if i % 8 == 0:
                expanded = sum_one("PiLp.nnnorm_eq_sum ENNReal.one_ne_top x")
                alt = (f"fun A => Finset.sup_congr rfl (fun i _ => "
                       f"(fun x : {x1} => {expanded}) {row})")
                b.alternate(q, "PiLpL1", alt.replace("Fin n", f"Fin {n}"))
    shortcut = b.add("PiLpL1", "h4_L1", norm, "fun _ x => PiLp.nnnorm_eq_of_L1 x", in_base=False)
    return b.finish(
        M1EpochEdit(1, 1., "Introduce L1 row sums and expand product distance via coordinates", {
            "h4_L1": shortcut,
            "h4_linfty_opNorm_def": b.revise("h4_linfty_opNorm_def",
                f"fun n A => Finset.sup_congr rfl (fun i _ => h4_L1 n {row})", "h4_L1"),
            "h4_prod_dist": b.revise("h4_prod_dist",
                "fun (x y : WithLp 2 (ℝ × ℝ)) => (dist_eq_norm (x : WithLp 2 (ℝ × ℝ)) y).trans "
                "((WithLp.prod_norm_eq_of_L2 (x - y)).trans (congrArg Real.sqrt "
                "(congrArg₂ (· + ·) (congrArg (fun z : ℝ => z ^ (2 : ℕ)) (dist_eq_norm x.fst y.fst).symm) "
                "(congrArg (fun z : ℝ => z ^ (2 : ℕ)) (dist_eq_norm x.snd y.snd).symm))))"),
        }),
        M1EpochEdit(2, 2., "Use the product L2 distance theorem directly", {
            "h4_prod_dist": b.revise("h4_prod_dist", "fun x y => WithLp.prod_dist_eq_of_L2 x y",
                                     version="v3"),
        }))


def _primes(stream: str, m: int) -> M1StreamSpec:
    b = _Theory(stream, m, _entry_import(stream), {
        "Base": (), "Div": ("Base",), "Coprime": ("Base",),
        "Factor": ("Div", "Coprime"), "Clients": ("Factor",),
    })
    b.add("Base", "prime_offset", "ℕ → ℕ", "fun n => n + 1",
          prefix="noncomputable def", kind=DeclKind.DEF_DATA)
    split = "∀ p a b : ℕ, Nat.Prime p → p ∣ a * b → p ∣ a ∨ p ∣ b"
    b.add("Base", "prime_split_a", split, "fun _ _ _ hp => hp.dvd_mul.mp")
    b.add("Base", "prime_split_b", split,
          "fun _ a b hp h => Or.symm (hp.dvd_mul.mp ((mul_comm a b) ▸ h))")
    b.add("Div", "prime_split", split, "prime_split_a", "prime_split_a")
    b.add("Coprime", "prime_exclude", "∀ p a : ℕ, Nat.Prime p → Nat.Coprime p a → ¬p ∣ a",
          "fun _ _ hp => hp.coprime_iff_not_dvd.mp")
    b.add("Factor", "prime_factor",
          "∀ p a b : ℕ, Nat.Prime p → Nat.Coprime p a → p ∣ a * b → p ∣ b",
          "fun p a b hp hc h => (prime_split p a b hp h).resolve_left (prime_exclude p a hp hc)",
          "prime_split", "prime_exclude")
    b.add("Div", "prime_multiple", "∀ p n : ℕ, ∃ k : ℕ, p + 1 ∣ k ∧ n < k",
          "fun p n => ⟨(p + 1) * (prime_offset n + n + 1), dvd_mul_right _ _, "
          "Nat.lt_of_lt_of_le (Nat.lt_succ_of_le (Nat.le_add_left _ _)) "
          "(Nat.le_mul_of_pos_left _ (Nat.succ_pos _))⟩",
          "prime_offset")
    for i in range(m):
        n = i + 2
        if i % 4 == 0:
            b.query("Clients", f"∀ p : ℕ, ∃ k : ℕ, p + 1 ∣ k ∧ {n} < k",
                    f"fun p => prime_multiple p {n}", "prime_multiple")
        elif i % 4 == 1:
            b.query("Div", f"∀ p a : ℕ, Nat.Prime p → p ∣ a * {n} → p ∣ a ∨ p ∣ {n}",
                    f"fun p a => prime_split p a {n}", "prime_split")
        elif i % 4 == 2:
            b.query("Coprime", f"∀ p : ℕ, Nat.Prime p → Nat.Coprime p {n} → ¬p ∣ {n}",
                    f"fun p => prime_exclude p {n}", "prime_exclude")
        else:
            b.query("Clients", f"∀ p b : ℕ, Nat.Prime p → Nat.Coprime p {n} → p ∣ {n} * b → p ∣ b",
                    f"fun p => prime_factor p {n}", "prime_factor")
    return b.finish(
        M1EpochEdit(1, 1., "Switch the divisor split and advance the multiple search by two", {
            "prime_split": b.revise("prime_split", "fun p a b hp => prime_split_b p a b hp",
                                    "prime_split_b"),
            "prime_offset": b.revise("prime_offset", "fun n => n + 2", prefix="noncomputable def"),
        }),
        M1EpochEdit(2, 2., "Eliminate the coprime branch explicitly in Factor", {
            "prime_factor": b.revise(
                "prime_factor", "fun p a b hp hc h => (prime_split p a b hp h).elim "
                "(fun ha => False.elim (prime_exclude p a hp hc ha)) id",
                "prime_split", "prime_exclude"),
        }))


def _lattices(stream: str, m: int) -> M1StreamSpec:
    b = _Theory(stream, m, _entry_import(stream), {
        "Partial": (), "Bounds": ("Partial",), "Sup": ("Bounds",),
        "Inf": ("Bounds",), "Clients": ("Sup", "Inf"),
    })
    quant = "∀ (α : Type) [Lattice α] "
    b.add("Partial", "lat_trans", quant + "(a b c : α), a ≤ b → b ≤ c → a ≤ c",
          "fun _ _ _ _ _ => le_trans")
    b.add("Bounds", "lat_bridge", quant + "(a b : α), a ⊓ b ≤ a ⊔ b",
          "fun α _ a _ => lat_trans α _ a _ inf_le_left le_sup_left", "lat_trans")
    b.add("Sup", "lat_sup", quant + "(a b : α), a ≤ a ⊔ b",
          "fun _ _ _ _ => le_sup_left")
    b.add("Inf", "lat_inf", quant + "(a b : α), a ⊓ b ≤ a",
          "fun _ _ _ _ => inf_le_left")
    # This shortcut is definitionally the first projection only before the
    # mutation. The general bound stays valid through an independent path.
    b.add("Bounds", "lat_pick", "∀ α : Type, α → α → α", "fun _ a _ => a",
          prefix="noncomputable def", kind=DeclKind.DEF_DATA)
    alt = ""
    for i in range(m):
        args = quant + "(x : ℕ → α), "
        x = f"(x {i + 1})"
        if i % 3 == 0:
            q = b.query("Sup", args + f"{x} ≤ {x} ⊔ x 0",
                        f"fun α _ x => lat_sup α {x} (x 0)", "lat_sup")
            if i == 0:
                alt = b.alternate(q, "Bounds",
                    f"fun α _ x => le_sup_left (a := lat_pick α {x} (x 0)) (b := x 0)", "lat_pick")
        elif i % 3 == 1:
            b.query("Inf", args + f"{x} ⊓ x 0 ≤ {x}",
                    f"fun α _ x => lat_inf α {x} (x 0)", "lat_inf")
        else:
            b.query("Clients", args + f"{x} ⊓ x 0 ≤ {x} ⊔ x 0 ∧ {x} ⊓ x 0 ≤ {x} ⊔ x 1",
                    f"fun α _ x => ⟨lat_bridge α {x} (x 0), "
                    f"le_trans (lat_inf α {x} (x 0)) (lat_sup α {x} (x 1))⟩",
                    "lat_bridge", "lat_inf", "lat_sup")
    return b.finish(
        M1EpochEdit(1, 1., "Commute sup and quarantine the now-invalid projection shortcut", {
            "lat_sup": b.revise("lat_sup",
                "fun _ _ a b => (sup_comm b a) ▸ (le_sup_right (a := b) (b := a))"),
            "lat_pick": b.revise("lat_pick", "fun _ _ b => b", prefix="noncomputable def"),
        }, quarantined_decls=(alt,)),
        M1EpochEdit(2, 2., "Commute inf and repair the projection shortcut", {
            "lat_inf": b.revise("lat_inf",
                "fun _ _ a b => (inf_comm b a) ▸ (inf_le_right (a := b) (b := a))"),
            alt: b.revise(alt, "fun α _ x => le_sup_left (a := lat_pick α (x 0) (x 1)) (b := x 0)",
                          "lat_pick", version="v1"),
        }))


def _groups(stream: str, m: int) -> M1StreamSpec:
    b = _Theory(stream, m, _entry_import(stream), {
        "Defs": (), "Cancel": ("Defs",), "Conj": ("Defs",), "Comm": ("Defs",),
        "Clients": ("Cancel", "Conj", "Comm"),
    })
    group = "∀ (G : Type) [Group G] "
    b.add("Defs", "group_undo", group + "(a b : G), a⁻¹ * (a * b) = b",
          "fun _ _ => inv_mul_cancel_left")
    b.add("Cancel", "group_cancel", group + "(a b c : G), a * b = a * c → b = c",
          "fun _ _ _ _ _ => mul_left_cancel")
    b.add("Conj", "group_conj", group + "(a b : G), a * b * a⁻¹ * a = a * b",
          "fun _ _ a b => inv_mul_cancel_right (a * b) a")
    b.add("Comm", "group_power", "∀ (G : Type) [CommGroup G] (a b : G) (n : ℕ), "
          "(a * b) ^ n = a ^ n * b ^ n", "fun _ _ => mul_pow")
    for i in range(m):
        n = i + 1
        if i % 4 in (0, 1):
            b.query("Clients", group + f"(a b c : G), a ^ {n} * b = a ^ {n} * c → b = c",
                    f"fun G _ a b c => group_cancel G (a ^ {n}) b c", "group_cancel")
        elif i % 4 == 2:
            b.query("Clients", group + f"(a b : G), a⁻¹ * (a * b ^ {n} * a⁻¹ * a) = b ^ {n}",
                    f"fun G _ a b => (congrArg (a⁻¹ * ·) (group_conj G a (b ^ {n}))).trans "
                    f"(group_undo G a (b ^ {n}))", "group_conj", "group_undo")
        else:
            b.query("Clients", f"∀ (G : Type) [CommGroup G] (a b : G), "
                    f"(a * b) ^ {n} = a ^ {n} * b ^ {n}",
                    f"fun G _ a b => group_power G a b {n}", "group_power")
    return b.finish(
        M1EpochEdit(1, 1., "Prove left cancellation by multiplication by the inverse", {
            "group_cancel": b.revise("group_cancel",
                "fun G _ a b c h => ((group_undo G a b).symm.trans "
                "(congrArg (a⁻¹ * ·) h)).trans (group_undo G a c)", "group_undo"),
        }),
        M1EpochEdit(2, 2., "Reassociate the conjugation product before cancellation", {
            "group_conj": b.revise("group_conj",
                "fun _ _ a b => (mul_assoc (a * b) a⁻¹ a).trans "
                "((congrArg (a * b * ·) (inv_mul_cancel a)).trans (mul_one _))"),
        }))


def _finset(stream: str, m: int) -> M1StreamSpec:
    b = _Theory(stream, m, _entry_import(stream), {
        "Mem": (), "Card": ("Mem",), "Union": ("Mem",), "Erase": ("Mem",),
        "Clients": ("Card", "Union", "Erase"),
    })
    b.add("Mem", "fs_window", "ℕ → Finset ℕ", "fun n => insert n (Finset.range n)",
          prefix="noncomputable def", kind=DeclKind.DEF_DATA)
    b.add("Mem", "fs_hit", "∀ n : ℕ, n ∈ fs_window n",
          "fun n => Finset.mem_insert_self n _", "fs_window")
    # Finset.Basic supplies Multiset.card on the underlying nodup multiset.
    b.add("Card", "fs_pos", "∀ (s : Finset ℕ) (n : ℕ), n ∈ s → 0 < Multiset.card s.val",
          "fun _ n h => Multiset.card_pos_iff_exists_mem.mpr ⟨n, h⟩")
    b.add("Erase", "fs_erase", "∀ (s : Finset ℕ) (a b : ℕ), a ∈ s.erase b → a ∈ s",
          "fun _ _ _ h => (Finset.mem_erase.mp h).2")
    b.add("Union", "fs_union", "∀ (s t : Finset ℕ) (a : ℕ), a ∈ s → a ∈ s ∪ t",
          "fun _ t _ => Finset.mem_union_left t")
    for i in range(m):
        n = i + 1
        if i % 3 == 0:
            b.query("Clients", "∃ s : Finset ℕ, "
                    f"{n} ∈ s ∧ 0 < Multiset.card s.val",
                    f"⟨fs_window {n}, fs_hit {n}, fs_pos _ _ (fs_hit {n})⟩",
                    "fs_window", "fs_hit", "fs_pos")
        elif i % 3 == 1:
            b.query("Clients", f"∀ (s t : Finset ℕ) (a : ℕ), a ∈ s.erase {n} → a ∈ s ∪ t",
                    f"fun s t a h => fs_union s t a (fs_erase s a {n} h)", "fs_erase", "fs_union")
        else:
            b.query("Union", f"∀ s t : Finset ℕ, {n} ∈ s → {n} ∈ s ∪ t",
                    f"fun s t => fs_union s t {n}", "fs_union")
    return b.finish(
        M1EpochEdit(1, 1., "Enlarge the finite window and use erase_subset", {
            "fs_window": b.revise("fs_window", "fun n => insert n (Finset.range (n + 2))",
                                  prefix="noncomputable def"),
            "fs_erase": b.revise("fs_erase", "fun s _ b h => Finset.erase_subset b s h"),
        }),
        M1EpochEdit(2, 2., "Prove union membership via the disjunction", {
            "fs_union": b.revise("fs_union", "fun _ _ _ h => Finset.mem_union.mpr (Or.inl h)"),
        }))


def _sparse(stream: str, m: int) -> M1StreamSpec:
    b = _Theory(stream, m, "", {f"Mod{j}": () for j in range(5)})
    laws = (
        ("x + y = y + x", "Nat.add_comm"),
        ("x * y = y * x", "Nat.mul_comm"),
        ("x + y - y = x", "Nat.add_sub_cancel"),
        ("x ≤ x + y", "Nat.le_add_right"),
        ("x + y.succ = (x + y).succ", "Nat.add_succ"),
    )
    for j, (law, term) in enumerate(laws):
        b.add(f"Mod{j}", f"sparse_{j}", f"∀ x y : Nat, {law}", term)
    for i in range(m):
        # Mod0 receives floor(M/5) queries at each pre-registered scale.
        j = (i + 1) % 5
        parent = f"sparse_{j}"
        law = laws[j][0].replace("y", f"({i + 1} : Nat)")
        b.query(f"Mod{j}", f"∀ x : Nat, {law}", f"fun x => {parent} x {i + 1}", parent)
    return b.finish(
        M1EpochEdit(1, 1., "Reverse the additive symmetry proof in Mod0", {
            "sparse_0": b.revise("sparse_0", "fun x y => (Nat.add_comm y x).symm"),
        }),
        M1EpochEdit(2, 2., "Reverse the multiplicative symmetry proof in Mod1", {
            "sparse_1": b.revise("sparse_1", "fun x y => (Nat.mul_comm y x).symm"),
        }))


def _diamond(stream: str, m: int) -> M1StreamSpec:
    b = _Theory(stream, m, "", {
        "Roots": (), "LeftArm": ("Roots",), "RightArm": ("Roots",),
        "Join": ("LeftArm", "RightArm"),
    })
    b.add("Roots", "dia_comm", "∀ a b : Nat, a + b = b + a", "Nat.add_comm")
    b.add("Roots", "dia_assoc", "∀ a b c : Nat, a + b + c = a + (b + c)", "Nat.add_assoc")
    b.add("Roots", "dia_start", "Nat → Nat", "fun n => n + 0",
          prefix="noncomputable def", kind=DeclKind.DEF_DATA)
    b.add("LeftArm", "dia_left", "∀ a b c : Nat, a + (b + c) = b + (a + c)",
          "fun a b c => ((dia_assoc a b c).symm.trans "
          "(congrArg (· + c) (dia_comm a b))).trans (dia_assoc b a c)", "dia_assoc", "dia_comm")
    b.add("RightArm", "dia_right", "∀ a b c : Nat, a + b + c = a + c + b",
          "fun a b c => ((dia_assoc a b c).trans "
          "(congrArg (a + ·) (dia_comm b c))).trans (dia_assoc a c b).symm", "dia_assoc", "dia_comm")
    alt = ""
    for i in range(m):
        n = i + 1
        q = b.query("Join", f"∀ a b : Nat, a + (b + {n}) = b + (a + {n}) ∧ "
                    f"a + b + {n} = a + {n} + b",
                    f"fun a b => ⟨dia_left a b {n}, dia_right a b {n}⟩", "dia_left", "dia_right")
        if i == 0:
            alt = b.alternate(q, "RightArm",
                "fun a b => ⟨Nat.add_left_comm a b (dia_start 1), Nat.add_right_comm a b 1⟩",
                "dia_start")
        elif i % 8 == 1:
            b.alternate(q, "LeftArm",
                        f"fun a b => ⟨Nat.add_left_comm a b {n}, Nat.add_right_comm a b {n}⟩")
    return b.finish(
        M1EpochEdit(1, 1., "Edit the shared root and invalidate one independent shortcut", {
            "dia_comm": b.revise("dia_comm", "fun a b => (Nat.add_comm b a).symm"),
            "dia_start": b.revise("dia_start", "fun n => n + 1", prefix="noncomputable def"),
        }, quarantined_decls=(alt,)),
        M1EpochEdit(2, 2., "Reindex the shortcut and specialize the right branch", {
            alt: b.revise(alt, "fun a b => ⟨Nat.add_left_comm a b (dia_start 0), "
                          "Nat.add_right_comm a b 1⟩", "dia_start", version="v1"),
            "dia_right": b.revise("dia_right", "Nat.add_right_comm"),
        }))


def _boundaries(stream: str, m: int) -> M1StreamSpec:
    b = _Theory(stream, m, "", {
        "Arithmetic": (), "Observe": (), "Priorities": (),
        "BoundaryClients": ("Arithmetic", "Observe", "Priorities"),
    })
    fixed = b.add("Arithmetic", "c3_zero_add", "∀ n : Nat, 0 + n = n", "Nat.zero_add")
    b.add("Arithmetic", "c3_obsolete", "∀ n : Nat, n * 1 = n", "Nat.mul_one")
    b.add("Arithmetic", "c3_add_zero", "∀ n : Nat, n + 0 = n",
          "fun _ => rfl", prefix="@[simp] theorem")
    t = b.add("Observe", "t", "True ∧ True → True ∧ True", "fun _ => ⟨True.intro, True.intro⟩")
    b.add("Observe", "obs", "True ∧ True → Nat",
          "fun p => @And.rec True True (fun _ => Nat) (fun _ _ => 0) p",
          prefix="noncomputable def", kind=DeclKind.DEF_DATA)
    # Only the source elaborator needs full transparency to unfold theorem t.
    # The kernel receives the same bare lambda in both worlds.
    proof = "fun _h : True ∧ True => @Eq.refl Nat 0"
    client = b.add("Observe", "obs_zero", "∀ h : True ∧ True, obs (t h) = 0",
                   f"by with_unfolding_all exact {proof}", "obs", "t", stored=proof)
    swap = {}
    for j, priority in enumerate((1100, 1200)):
        name = f"c3_inst_{j}"
        b.add("Priorities", name, "Inhabited Nat", f"⟨{j}⟩",
              prefix=f"noncomputable instance (priority := {priority})", kind=DeclKind.DEF_DATA)
        swap[name] = b.revise(name, f"⟨{j}⟩",
                              prefix=f"noncomputable instance (priority := {2300 - priority})")
    b.add("Priorities", "c3_default", "Nat", "(default : Nat)", "c3_inst_0", "c3_inst_1",
          prefix="noncomputable def", kind=DeclKind.DEF_DATA)
    for i in range(m):
        n = i + 1
        if i % 3 == 0:
            b.query("BoundaryClients", f"∀ x : Nat, 0 + (x + {n}) + 0 = x + {n}",
                    f"fun x => (c3_add_zero _).trans (c3_zero_add (x + {n}))",
                    "c3_add_zero", "c3_zero_add")
        elif i % 3 == 1:
            b.query("BoundaryClients", f"∃ k : Nat, {n} ≤ k",
                    f"⟨{n} + c3_default, Nat.le_add_right {n} c3_default⟩", "c3_default")
        else:
            b.query("BoundaryClients", f"∀ _h : True ∧ True, ∃ k : Nat, {n} ≤ k",
                    f"fun h => ⟨{n} + obs (t h), Nat.le_add_right {n} (obs (t h))⟩", "obs", "t")
    return b.finish(
        M1EpochEdit(1, 1., "No-op, deletion, simp proof change and And.rec version B", {
            fixed.decl_name: fixed, "c3_obsolete": None,
            "c3_add_zero": b.revise("c3_add_zero", "fun _ => Eq.trans rfl rfl",
                                    prefix="@[simp] theorem"),
            "t": b.revise("t", "fun h => h"),
        }, unsupported_effect=True, quarantined_decls=("obs_zero",), expected_fallback=True),
        M1EpochEdit(2, 2., "Swap instance priorities and restore the observable proof", {
            **swap, "t": t, "obs_zero": client,
        }, unsupported_effect=True, expected_fallback=True))


def _revert(stream: str, m: int) -> M1StreamSpec:
    b = _Theory(stream, m, "", {
        "Product": (), "Distribute": ("Product",), "Symmetry": ("Product",),
        "ProductClients": ("Distribute", "Symmetry"),
    })
    base = b.add("Product", "rev_mul", "∀ x y : Nat, x * y = y * x", "Nat.mul_comm")
    b.add("Distribute", "rev_distribute", "∀ a b c : Nat, (a + b) * c = c * a + c * b",
          "fun a b c => (rev_mul (a + b) c).trans (Nat.mul_add c a b)", "rev_mul")
    b.add("Symmetry", "rev_permute", "∀ a b c : Nat, a * b * c = b * a * c",
          "fun a b c => congrArg (· * c) (rev_mul a b)", "rev_mul")
    for i in range(m):
        n = i + 1
        if i % 2:
            b.query("ProductClients", f"∀ a b : Nat, (a + b) * {n} = {n} * a + {n} * b",
                    f"fun a b => rev_distribute a b {n}", "rev_distribute")
        else:
            b.query("ProductClients", f"∀ a b : Nat, a * {n} * b = {n} * a * b",
                    f"fun a b => rev_permute a {n} b", "rev_permute")
    return b.finish(
        M1EpochEdit(1, 1., "Reverse the common product lemma", {
            "rev_mul": b.revise("rev_mul", "fun x y => (Nat.mul_comm y x).symm"),
        }),
        M1EpochEdit(2, 2., "Restore the exact v1 declaration", {"rev_mul": base}))


def _churn(stream: str, m: int) -> M1StreamSpec:
    b = _Theory(stream, m, "", {
        "Zero": (), "Succ": ("Zero",), "Shift": ("Zero",), "Churn": ("Succ", "Shift"),
    })
    b.add("Zero", "z_zero", "∀ a : Nat, 0 + a = a", "Nat.zero_add")
    b.add("Succ", "z_succ", "∀ a : Nat, (0 + a).succ = a.succ",
          "fun a => congrArg Nat.succ (z_zero a)", "z_zero")
    b.add("Shift", "z_shift", "∀ a b : Nat, 0 + a + b = a + b",
          "fun a b => congrArg (· + b) (z_zero a)", "z_zero")
    b.add("Churn", "z_pair", "∀ a b : Nat, (0 + a).succ = a.succ ∧ 0 + a + b = a + b",
          "fun a b => ⟨z_succ a, z_shift a b⟩", "z_succ", "z_shift")
    for i in range(m):
        n = i + 1
        b.query("Churn", f"∀ a : Nat, (0 + a).succ = a.succ ∧ 0 + a + {n} = a + {n}",
                f"fun a => z_pair a {n}", "z_pair")
    return b.finish(
        M1EpochEdit(1, 1., "Churn the root after demand closes", {
            "z_zero": b.revise("z_zero", "fun a => (Nat.add_comm 0 a).trans (Nat.add_zero a)"),
        }),
        M1EpochEdit(2, 2., "Reassociate the shifted sum", {
            "z_shift": b.revise("z_shift", "fun a b => (Nat.add_assoc 0 a b).trans (z_zero _)",
                                "z_zero"),
        }))


_BUILDERS = dict(zip((*MAIN_STREAM_IDS, *ZERO_DEMAND_IDS), (
    _archimedean, _generators, _ordinal, _lp, _primes, _lattices, _groups, _finset,
    _sparse, _diamond, _boundaries, _revert, _churn, _churn,
), strict=True))


def build_stream(stream_id: str, scale_m: int = 16) -> M1StreamSpec:
    """Materialize a registered prefix. The two controls have fixed sizes."""
    assert_zero_live_dispatch()
    if stream_id not in _BUILDERS:
        raise ValueError(f"Unknown M1 stream {stream_id!r}")
    if stream_id == ZERO_DEMAND_IDS[0] and scale_m in (0, 16):
        scale_m = 0
    elif scale_m not in (SCALES if stream_id in MAIN_STREAM_IDS else (16,)):
        raise ValueError(f"Invalid query scale {scale_m} for {stream_id}")
    return _BUILDERS[stream_id](stream_id, scale_m)

