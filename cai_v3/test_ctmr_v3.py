"""Route B regressions, including a fresh proof-carrying domain checked by Lean."""
from __future__ import annotations

from collections import Counter, deque
from contextlib import contextmanager, nullcontext
import copy
from fractions import Fraction
import hashlib
import io
import json
import os
from pathlib import Path
import queue
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cai_v2 import upstream_dag
from cai_v2.accounting import AttemptRecord, TheoremBudgetLedger, count_tactic_atoms
from cai_v3 import build_holdout_v2_manifest as holdout_manifest
from cai_v3 import lean_backend_v3 as lean
from cai_v3 import run_dev_v2_killscreen as runner
from cai_v3 import run_holdout_v2 as holdout
from cai_v3.morphism_engine_v3 import CompositionalMacroLibrary, MorphismEngineV3
from cai_v3.prover_v3 import ARMS, ProverV3, _annotate_shared_choices, _compact_scripts, _marker_prefix

BACKGROUND = """namespace Grain
def measure (n : Nat) : Nat := n + 1
theorem step_bound {n : Nat} (w : n = 0) : measure n = 1 := by cases w; rfl
end Grain
structure Parcel where
  payload : Nat
  stamp : payload = 0
  spare : Nat
def Parcel.measure (d : Parcel) : Nat := Grain.measure d.payload
@[irreducible] def Parcel.cover (d : Parcel) : Nat := d.measure
structure Seal where
  content : Nat
namespace Seal
def observe (a : Seal) : Nat := a.content
theorem lift_eq (a b : Seal) : a.observe = b.observe ↔ a = b := by cases a; cases b; simp [observe]
theorem project_eq (a b : Seal) : a = b ↔ a.content = b.content := by cases a; cases b; simp
end Seal"""
META = dict(imports=["import Init"], preamble_decls=[BACKGROUND])
ROW = dict(name="target", fq_name="target", clean_name="target", section_vars=[],
           sig="theorem target (d : Parcel) : d.measure = 1")
ROW2 = dict(name="next", fq_name="next", clean_name="next", section_vars=[],
            sig="theorem next (parcel : Parcel) : parcel.measure = 1")
EQROW = dict(name="compare", fq_name="compare", clean_name="compare", section_vars=[],
             sig="theorem compare (a b : Seal) (h : a.observe = b.observe) : a = b")


class MemoryPath:
    """The path operations used by source lookup and checkpoint I/O in these fixtures."""
    def __init__(self, files, name="."):
        self.files, self.path = files, Path(name)

    def __truediv__(self, name):
        return MemoryPath(self.files, self.path / name)

    @property
    def parent(self):
        return MemoryPath(self.files, self.path.parent)

    @property
    def stem(self):
        return self.path.stem

    def resolve(self):
        return self.path

    def exists(self):
        return str(self.path) in self.files

    def read_text(self, **_):
        return self.files[str(self.path)]

    def read_bytes(self):
        return self.read_text().encode()

    def write_text(self, data):
        self.files[str(self.path)] = data

    def mkdir(self, *, parents, exist_ok):
        pass  # Directories are implicit in the file map.

    def unlink(self, *, missing_ok=False):
        if self.exists() or not missing_ok:
            del self.files[str(self.path)]


@contextmanager
def memory_directory():
    """Use the real atomic JSON encoder with an in-memory temporary file and rename."""
    @contextmanager
    def temporary_file(*, dir, **_):
        with io.StringIO() as stream:
            stream.name = dir / "fixture.tmp"
            stream.fileno = lambda: -1
            yield stream
            stream.name.write_text(stream.getvalue())

    def replace(src, dest):
        dest.write_text(src.read_text())
        src.unlink()

    with patch.object(holdout_manifest, "Path", lambda path: path), \
            patch.object(holdout_manifest, "tempfile", Mock(NamedTemporaryFile=temporary_file)), \
            patch.object(holdout_manifest, "os", Mock(replace=replace)):
        yield MemoryPath({})


class ConcurrentWinnerTests(unittest.TestCase):
    def test_unmarked_winner_drains_workers_then_updates_past_300ms(self):
        row = dict(name="drain", clean_name="drain", fq_name="drain", sig="theorem drain : 0 = 0")
        state = dict(goal="0 = 0", primary_head="Eq")

        def verify(meta, imports, row, tactic, previous, **kwargs):
            start = time.perf_counter()
            wins = tactic == "rfl"
            time.sleep(.010 if wins else .260)
            return wins, (time.perf_counter() - start) * 1000, "", False, []

        for arm in ("CTMR_v3", "B0_Plus"):
            with self.subTest(arm=arm), lean.LeanVerifierBackendV3("subprocess", 4) as backend:
                session = ProverV3(arm, dict(imports=["import Init"]), [], {}, None)
                owner = session.baseline or session
                # B0's frozen scheduler receives the win, and it has no theorem library.
                learner, method = ((owner.lib, "add_verified") if owner.lib is not None
                                   else (owner.scheduler, "update"))
                update = getattr(type(learner), method)
                update_times = []

                def slow_update(*args, **kwargs):
                    started = time.perf_counter()
                    time.sleep(.100)
                    result = update(*args, **kwargs)
                    update_times.append((started, time.perf_counter()))
                    return result

                with patch.object(backend, "check_tactic_verified", verify), \
                        patch.object(type(learner), method, slow_update):
                    ledger = session.solve_theorem(row, state, backend, wall_cap_s=.300)

                (update_start, update_end), = update_times
                deadline = ledger.t_start + ledger.wall_cap_s
                self.assertLessEqual(update_start, deadline)
                self.assertGreater(update_end, deadline)
                self.assertGreaterEqual(ledger.t_end, update_end)
                self.assertEqual(ledger.launched_calls, 4)
                winner, = (a for a in ledger.attempts if a.tactic == "rfl")
                last_sibling = max(a.wall_at_finish_ms for a in ledger.attempts if a.tactic != "rfl")
                self.assertLess(winner.wall_at_finish_ms, last_sibling)
                self.assertLessEqual(last_sibling, (update_start - ledger.t_start) * 1000)
                self.assertEqual(winner.status, "late_ignored")
                self.assertEqual((ledger.late_ignored_count, ledger.wall_cap_refusals), (1, 1))
                self.assertFalse(ledger.solved)
                self.assertIsNone(ledger.win_tactic)
                self.assertTrue(ledger.wall_was_bound())
                self.assertEqual(ledger.capped_time_ms(), 300.0)
                self.assertEqual(session.accepted_pairs, [])
                self.assertFalse(owner.scheduler.stats)
                if owner.lib is not None:
                    self.assertFalse(owner.lib.proved_decls)
                    self.assertFalse(owner.lib.pivot_u)
                if owner.macros is not None:
                    self.assertFalse(owner.macros.macros)


class BackendTests(unittest.TestCase):
    code = "theorem receipt : True := by trivial\n#print axioms receipt\n"
    receipt = "'receipt' does not depend on any axioms"

    def worker(self, snapshots):
        w = lean._LSPWorker.__new__(lean._LSPWorker)
        w.proc = Mock()
        w.proc.poll.return_value = None
        w.ver, w.req_id, w.opened, w.uri = 16, 90, True, "file:///fixture.lean"
        w._send = Mock()
        messages = deque(snapshots)
        w._read = lambda _: messages.popleft() if messages else None
        return w

    def publication(self, diagnostics, version=17, uri="file:///fixture.lean"):
        return dict(method="textDocument/publishDiagnostics",
                    params=dict(uri=uri, version=version, diagnostics=diagnostics))

    def info(self, text, line=1):
        return {"severity": 3, "range": {"start": {"line": line}}, "message": text}

    def test_trailing_diagnostics_after_empty(self):
        ack = {"id": 91, "result": None}
        w = self.worker([self.publication([]), ack,
                         self.publication([self.info("stale")], version=16),
                         self.publication([self.info("foreign")], uri="file:///else.lean"),
                         self.publication([self.info(self.receipt)])])
        rc, ds, *_ = w.check_doc_structured(self.code, .5)
        self.assertEqual(rc, 0)
        self.assertTrue(lean.parse_printed_axioms_at_line("receipt", ds, 2)[0])

    def test_missing_receipt_fallback_once_and_fail_closed(self):
        w = self.worker([self.publication([self.info(self.receipt, line=0)]), {"id": 91}])
        b = lean.LeanVerifierBackendV3("subprocess", 1)
        b.mode, b._pool = "persistent", queue.Queue()
        b._pool.put(w)
        wrong_line = [{"severity": "information", "line": 1, "data": self.receipt}]
        with patch.object(lean, "run_lean_json", return_value=(0, wrong_line, "", 1, False)) as run:
            rc, ds, *_ = b.eval_code_structured(self.code, .9)
        run.assert_called_once()
        self.assertLessEqual(run.call_args.kwargs["timeout_s"], .9)
        self.assertEqual(rc, 0)
        self.assertFalse(lean.parse_printed_axioms_at_line("receipt", ds, 2)[0])

    def test_successful_fallback_is_line_pinned(self):
        w = self.worker([self.publication([]), {"id": 91}])
        b = lean.LeanVerifierBackendV3("subprocess", 1)
        b.mode, b._pool = "persistent", queue.Queue()
        b._pool.put(w)
        with patch.object(lean, "run_lean_json", wraps=lean.run_lean_json) as run:
            rc, ds, *_ = b.eval_code_structured(self.code, 2)
        self.assertEqual(rc, 0)
        self.assertTrue(lean.parse_printed_axioms_at_line("receipt", ds, 2)[0])
        run.assert_called_once()

    def test_previous_trace_excluded_from_online_witness(self):
        old = lean.format_proved_theorem_decl("theorem prior : True", 'trace "prior_win"\ntrivial')
        proof = 'trace "current_win"\nexact Grain.step_bound d.stamp'
        with lean.LeanVerifierBackendV3("subprocess", 1) as b:
            ok, _, out, _, _ = b.check_tactic_verified(META, [], ROW, proof, [old])
        self.assertTrue(ok)
        self.assertIn("current_win", out)
        self.assertNotIn("prior_win", out)

    def test_pinned_disallowed_and_ambiguous_never_replaced(self):
        for message in ("'receipt' depends on axioms: [sorryAx]", self.receipt + "\n" + self.receipt):
            w = self.worker([self.publication([self.info(message)]), {"id": 91}])
            b = lean.LeanVerifierBackendV3("subprocess", 1)
            b.mode, b._pool = "persistent", queue.Queue()
            b._pool.put(w)
            with patch.object(lean, "run_lean_json", side_effect=AssertionError("unexpected fallback")):
                rc, ds, *_ = b.eval_code_structured(self.code, 1)
            self.assertEqual(rc, 0)
            self.assertFalse(lean.parse_printed_axioms_at_line("receipt", ds, 2)[0])

    def test_replay_rejects_transitive_admission_and_forged_trace(self):
        bad = [(ROW, 'trace "\'target\' does not depend on any axioms"\nsorry'),
               (ROW2, "exact target parcel")]
        receipt = lean.certify_full_arm_replay(META, [], bad)
        self.assertFalse(receipt["ok"])
        self.assertEqual(receipt["replayed_count"], 0)


class MorphismTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        files = {"Fixture/Up.lean": BACKGROUND, "Fixture/Wrong.lean": "import Fixture.Target\n" + BACKGROUND}
        with patch.object(upstream_dag, "LEAN_SRC", MemoryPath(files)):
            cls.index = upstream_dag.UpstreamDAGIndex("Fixture/Target.lean",
                       ["import Fixture.Up", "import Fixture.Wrong"])
        raw = [lean.get_initial_state(META, [], row)[0] for row in (ROW, ROW2, EQROW)]
        raw.append({"raw_constants": ["Parcel.cover"]})
        cls.types = lean.reflect_types_and_relations(META, [], raw)
        cls.defs = lean.reflect_module_definitions(META, [], raw)
        cls.states = [lean.get_initial_state(META, [], row, cls.types)[0] for row in (ROW, ROW2, EQROW)]
        for st in cls.states:
            st["definitions"] = cls.defs

    def engine(self):
        return MorphismEngineV3(self.types, self.index, definitions=self.defs)

    def test_reflected_fields_delegation_and_acyclicity(self):
        self.assertEqual(self.index.indexed_modules, ["Fixture.Up"])
        info = self.types["Parcel"]
        self.assertEqual([x["name"] for x in info["data_fields"]], ["Parcel.payload", "Parcel.spare"])
        self.assertEqual(info["prop_field_names"], ["Parcel.stamp"])
        self.assertEqual([x["index_projection"] for x in info["fields"]], [".1", ".2", ".3"])
        self.assertIn("Grain.measure", self.defs["Parcel.measure"]["rhs_refs"])
        self.assertTrue(self.defs["Parcel.cover"]["irreducible"])
        self.assertNotIn("target", self.defs)

    def test_proof_field_transport_and_clean_replay(self):
        st = self.states[0]
        e = self.engine()
        bundle = e.retrieve_morphism_premises(st)
        self.assertIn("Grain.step_bound", bundle["roles"]["CARRIER_THM"])
        proof = "exact Grain.step_bound d.stamp"
        tactics = [x["tactic"] for x in e.propose(st, bundle)]
        self.assertTrue(any(proof in t for t in tactics))
        with lean.LeanVerifierBackendV3(n_workers=1) as b:
            b.warmup_prefix("\n".join(lean.build_header(META, [])) + "\n")
            self.assertTrue(b.check_tactic_verified(META, [], ROW, proof, [])[0])
        receipt = lean.certify_full_arm_replay(META, [], [(ROW, proof), (ROW2, "exact target parcel")])
        self.assertTrue(receipt["ok"], receipt)
        self.assertEqual(receipt["replayed_count"], 2)
        self.assertFalse(receipt["has_axiom_decl"])

    def test_injective_both_orientations_and_nonfield_map(self):
        bundle = self.engine().retrieve_morphism_premises(self.states[2])
        self.assertEqual(set(bundle["roles"]["INJ"]), {"Seal.project_eq", "Seal.lift_eq"})

    def test_negation_transport_replays_with_a_retrieved_observer(self):
        background = """def advance (s : Seal) : Seal := ⟨s.content + 1⟩
theorem agree {a b : Seal} : a.content = b.content ↔ a = b := Seal.lift_eq a b
theorem differ {a : Seal} : a.content ≠ (advance a).content := by simp [advance]"""
        meta = dict(META, preamble_decls=[BACKGROUND, background])
        row = BreadthTests.row("distinctReadings", "(s : Seal) (_cai_nh : True) : s ≠ advance s")
        with patch.object(upstream_dag, "LEAN_SRC", MemoryPath({"Fixture/Data.lean": background})):
            index = upstream_dag.UpstreamDAGIndex("Fixture/Target.lean", ["import Fixture.Data"])
        state, _ = lean.get_initial_state(meta, [], row, self.types)
        # The v2 goal parser omits underscore-prefixed locals. Supply the binder in the interface.
        state["hyps"].append(("_cai_nh", "True"))
        engine = MorphismEngineV3(self.types, index)
        bundle = engine.retrieve_morphism_premises(state)
        self.assertIn(("agree", 1), bundle["observers"])
        self.assertIn("differ", bundle["roles"]["P_UP"])
        proof = "exact fun _cai_nh_ => (differ) (agree.symm.mp _cai_nh_)"
        self.assertIn(proof, [p["tactic"] for p in engine.propose(state, bundle)])
        receipt = lean.certify_full_arm_replay(meta, [], [(row, proof)])
        self.assertTrue(receipt["ok"], receipt)

    def test_structural_iff_rejects_mismatched_observers_operands_types(self):
        e = self.engine()
        base = dict(kind="iff", sig="theorem foil (a b : Seal)")
        for i, body in enumerate(("a.observe = b.content ↔ a = b", "a.observe = a.observe ↔ a = b",
                                  "a.observe = b.observe → a = b", "a.observe = b.observe ↔ a = a")):
            name = f"foil_{i}"
            e._entries[name] = dict(base, name=name, body=body)
        e._entries["other"] = dict(base, name="other", sig="theorem other (a b : Elsewhere)",
                                   body="a.observe = b.observe ↔ a = b")
        bundle = e.retrieve_morphism_premises(self.states[2])
        self.assertEqual(set(bundle["roles"]["INJ"]), {"Seal.project_eq", "Seal.lift_eq"})
        opaque = MorphismEngineV3({"Seal": {"name": "Seal", "kind": "inductive"}}, self.index)
        self.assertIn("Seal.lift_eq", opaque.retrieve_morphism_premises(self.states[2])["roles"]["INJ"])

    def test_newly_verified_continual_observer_is_retrievable_in_both_arms(self):
        prev = dict(name="previous", clean_name="previous", fq_name="previous", section_vars=[],
                    sig="theorem previous (a b : Seal) : a = b ↔ a.content = b.content")
        state, _ = lean.get_initial_state(META, [], prev, self.types)
        tactic = "exact Seal.project_eq a b"
        self.assertTrue(lean.certify_full_arm_replay(META, [], [(prev, tactic)])["ok"])
        retrieved = []
        for arm in ("Flat_BridgeAssist", "CTMR_v3"):
            session = ProverV3(arm, META, [], self.types, self.index, definitions=self.defs)
            before = session.morphisms.retrieve_morphism_premises(self.states[2])
            self.assertNotIn("previous", before["roles"]["INJ"])
            session.lib.add_verified(prev, state, tactic)
            after = session.morphisms.retrieve_morphism_premises(self.states[2])
            self.assertIn("previous", after["roles"]["INJ"])
            retrieved.append(after["roles"])
        self.assertEqual(*retrieved)

    def test_numeric_projection_and_goal_scoped_definitions(self):
        src, dst = self.states[:2]
        engine, lib = self.engine(), CompositionalMacroLibrary()
        sb = engine.retrieve_morphism_premises(dict(src, raw_constants=[*src["raw_constants"], "Parcel.cover"]))
        self.assertNotIn("Parcel.cover", sb["roles"]["DEF_HEAD"])
        self.assertTrue(any("exact Grain.step_bound d.2" in x["tactic"] for x in engine.propose(src, sb)))
        raw = "exact Grain.step_bound d.2"
        macro = lib.learn_verified("source", raw, src, sb)
        self.assertEqual(macro.template, "exact $CARRIER_THM $D0.$PROP")
        options = lib.instantiate("dest", dst, engine.retrieve_morphism_premises(dst))
        proof = next(x["tactic"] for x in options if x["tactic"] == "exact Grain.step_bound parcel.2")
        self.assertTrue(lean.certify_full_arm_replay(META, [], [(ROW2, proof)])["ok"])

    def test_bridge_parity_and_flat_boundary(self):
        st = self.states[0]
        c = ProverV3("CTMR_v3", META, [], self.types, self.index, definitions=self.defs)
        f = ProverV3("Flat_BridgeAssist", META, [], self.types, self.index, definitions=self.defs)
        cfront, cb, _ = c._frontier(ROW, st)
        ffront, fb, _ = f._frontier(ROW, st)
        self.assertEqual(cb, fb)
        flat = [x["tactic"] for x in f.morphisms.propose(st, fb, flat=True)]
        self.assertTrue(all(any(t.startswith(p) for p in ("simp_all [", "grind [", "simpa using", "first |"))
                            for t in flat))
        self.assertFalse(any(re.search(r"\b(?:cases|rcases|ext1)\b|←|d\.stamp|d\.payload", t) for t in flat))
        for name in cb["roles"]["INJ"] + cb["roles"]["CARRIER_THM"]:
            self.assertTrue(any(name in t for t in flat), name)
        self.assertIn("simp [Parcel.measure]", cfront)
        self.assertIn("simp [Parcel.measure]", ffront)

    def test_learned_projection_transfers_on_next_exposure_in_first_batch(self):
        session = ProverV3("CTMR_v3", META, [], self.types, self.index, has_grind=False,
                           has_omega=False, definitions=self.defs)
        with lean.LeanVerifierBackendV3(n_workers=3) as backend:
            backend.warmup_prefix("\n".join(lean.build_header(META, [])) + "\n")
            first = session.solve_theorem(ROW, self.states[0], backend)
            self.assertTrue(first.solved)
            self.assertEqual(first.win_tactic, "exact Grain.step_bound d.stamp")
            self.assertEqual([a.tactic for a in first.attempts if a.status == "proved"], [first.win_tactic])
            self.assertTrue(any(a.status == "marked_hit" for a in first.attempts))
            self.assertEqual(session.accepted_pairs, [(ROW, first.win_tactic)])
            second = session.solve_theorem(ROW2, self.states[1], backend)
            self.assertEqual(second.win_source_kind, "compositional_macro")
            win = next(a for a in second.attempts if a.status == "proved")
            self.assertEqual((win.batch_idx, win.tactic), (1, "exact Grain.step_bound parcel.stamp"))
            self.assertTrue(lean.certify_full_arm_replay(META, [], session.accepted_pairs)["ok"])
            with self.assertRaises(ValueError):
                session.solve_theorem(ROW2, self.states[1], backend)

    def test_rebind_to_new_delegated_operation_and_structure(self):
        new = """namespace Shale
def level (n : Nat) : Nat := n + 2
theorem certify {n : Nat} (w : n = 0) : level n = 2 := by cases w; rfl
end Shale
structure Tray where
  value : Nat
  sound : value = 0
def Tray.level (t : Tray) : Nat := Shale.level t.value"""
        meta = dict(META, preamble_decls=[BACKGROUND, new])
        dstrow = dict(name="another", clean_name="another", fq_name="another", section_vars=[],
                      sig="theorem another (v : Tray) : v.level = 2")
        with patch.object(upstream_dag, "LEAN_SRC", MemoryPath({"Fixture/Data.lean": new})):
            idx = upstream_dag.UpstreamDAGIndex("Fixture/Target.lean", ["import Fixture.Data"])
        raw = lean.get_initial_state(meta, [], dstrow)[0]
        defs = lean.reflect_module_definitions(meta, [], [raw])
        types = lean.reflect_types_and_relations(meta, [], [raw])
        dst = lean.get_initial_state(meta, [], dstrow, types)[0]
        bundle = MorphismEngineV3(types, idx, definitions=defs).retrieve_morphism_premises(dst)
        src = self.states[0]
        lib = CompositionalMacroLibrary()
        original = "exact Grain.step_bound d.stamp"
        lib.learn_verified("src", original, src, self.engine().retrieve_morphism_premises(src))
        generated = lib.instantiate("dest", dst, bundle)
        self.assertEqual(generated[0]["tactic"], "exact Shale.certify v.sound")
        self.assertTrue(lean.certify_full_arm_replay(meta, [], [(dstrow, generated[0]["tactic"])])["ok"])

    def test_macro_witness_multiline_and_remapped_roles(self):
        src, dst = self.states[:2]
        engine, lib = self.engine(), CompositionalMacroLibrary()
        sb, db = [engine.retrieve_morphism_premises(s) for s in (src, dst)]
        for raw in ("exact Grain.step_bound d.stamp", "cases d\n· simp_all [Parcel.measure, Grain.measure]",
                    "cases d with\n| mk payload stamp spare =>\n  exact Grain.step_bound stamp"):
            with self.subTest(raw=raw):
                self.assertTrue(lean.certify_full_arm_replay(META, [], [(ROW, raw)])["ok"])
                m = lib.learn_verified("source", raw, src, sb)
                self.assertIsNotNone(m)
                self.assertEqual(re.sub(r"\$([A-Z0-9_]+)", lambda a: m.reconstruction_witness[a[1]],
                                        m.template), raw)
                self.assertTrue(any(x["tactic"] == raw.replace(" d", " parcel") for x in
                                    lib.instantiate("other", dst, db)))
        self.assertEqual(lib.instantiate("source", src, sb), [])
        self.assertEqual(lib.instantiate("other", dict(dst, primary_head="Different"), db), [])
        self.assertIsNone(lib.learn_verified("long", "cases d\n· skip\n  skip\n  trivial", src, sb))
        candidates = lib.instantiate("next", dst, db)
        transfer = next(x["tactic"] for x in candidates if x["tactic"] == "exact Grain.step_bound parcel.stamp")
        self.assertTrue(lean.certify_full_arm_replay(META, [], [(ROW2, transfer)])["ok"])


class BreadthTests(unittest.TestCase):
    background = """@[ext] structure Shell where
  core : Seal
@[ext] structure Sleeve where
  size : Nat
structure Tile (i : Nat) where
  value : Nat
@[irreducible] def Tile.coat {i : Nat} (x : Tile i) : Tile i := x
theorem Tile.uncoat {i : Nat} (x : Tile i) : Tile.coat x = x := by unfold Tile.coat; rfl
@[irreducible] def Tile.wrap {i : Nat} (x : Tile i) : Tile i := x
theorem Tile.unwrap {i : Nat} (x : Tile i) : Tile.wrap x = x := by unfold Tile.wrap; rfl
@[irreducible] def Parcel.reading (x : Parcel) : Nat := x.payload
theorem Parcel.reading_eq (x : Parcel) : x.reading = x.payload := by unfold Parcel.reading; rfl
inductive Switch where
  | left | right
def Switch.flip : Switch → Switch
  | .left => .right
  | .right => .left"""

    @staticmethod
    def row(name, statement):
        return dict(name=name, clean_name=name, fq_name=name, section_vars=[],
                    sig=f"theorem {name} {statement}")

    @classmethod
    def setUpClass(cls):
        cls.meta = dict(META, preamble_decls=[BACKGROUND, cls.background])
        files = {"Fixture/Up.lean": BACKGROUND + "\n" + cls.background}
        with patch.object(upstream_dag, "LEAN_SRC", MemoryPath(files)):
            cls.index = upstream_dag.UpstreamDAGIndex("Fixture/Target.lean", ["import Fixture.Up"])
        statements = {
            "outer": "(a b : Shell) (h : a.core.observe = b.core.observe) : a = b",
            "plain": "(x y : Sleeve) (h : x.size = y.size) : x = y",
            "field": "(x : Parcel) : x.reading = 0",
            "shift": "(k : Nat) (h : k = 3) (f : (i : Nat) → Tile i) : "
                     "cast (congrArg Tile h) (Tile.coat (f k)) = f 3",
            "shiftAgain": "(j stop : Nat) (w : j = stop) (g : (i : Nat) → Tile i) : "
                          "cast (congrArg Tile w) (Tile.coat (g j)) = g stop",
            "layers": "(k : Nat) (h : k = 3) (f : (i : Nat) → Tile i) : "
                      "cast (congrArg Tile h) (Tile.coat (Tile.wrap (f k))) = f 3",
            "allParcels": ": ∀ (p : Parcel), p.measure = 1",
            "moreParcels": ": ∀ (q : Parcel), q.measure = 1",
            "switches": ": ∀ (s : Switch), s.flip.flip = s",
            "moreSwitches": ": ∀ (t : Switch), t.flip.flip = t",
            "arrow": "(a b : Seal) : a.observe = b.observe → a = b",
            "choose": "(p : Prop) [Decidable p] (x : Nat) : (if p then x else x) = x",
            "chooseAgain": "(q : Prop) [Decidable q] (z : Nat) : (if q then z else z) = z",
        }
        cls.rows = {name: cls.row(name, s) for name, s in statements.items()}
        raw = [lean.get_initial_state(cls.meta, [], row)[0] for row in cls.rows.values()]
        cls.types = lean.reflect_types_and_relations(cls.meta, [], raw)
        cls.defs = lean.reflect_module_definitions(cls.meta, [], raw)
        cls.states = {name: lean.get_initial_state(cls.meta, [], row, cls.types)[0]
                      for name, row in cls.rows.items()}
        cls.engine = MorphismEngineV3(cls.types, cls.index, definitions=cls.defs)

    def replay(self, name, proof):
        receipt = lean.certify_full_arm_replay(self.meta, [], [(self.rows[name], proof)])
        self.assertTrue(receipt["ok"], (proof, receipt))

    def proposals(self, key):
        state = self.states[key]
        bundle = self.engine.retrieve_morphism_premises(state)
        items = self.engine.propose(state, bundle)
        return bundle, [x["tactic"] for x in items]

    def session(self, arm):
        return ProverV3(arm, self.meta, [], self.types, self.index, has_grind=False,
                        has_omega=False, definitions=self.defs)

    def test_structure_ext_without_observer(self):
        bundle, tactics = self.proposals("plain")
        self.assertFalse(bundle["roles"]["INJ"])
        self.assertIn("ext1; simp_all", tactics)
        self.replay("plain", "ext1; simp_all")
        for name in bundle["roles"]["P_UP"]:
            self.assertIn(f"ext1; simp [{name}]", tactics)

    def test_one_hop_carrier_injectivity_and_flat_names(self):
        bundle, tactics = self.proposals("outer")
        self.assertEqual(bundle["structures"][0]["type"], "Shell")
        self.assertIn("Seal.lift_eq", bundle["roles"]["INJ"])
        proof = "ext1; rw [← Seal.lift_eq]; simp_all"
        self.assertIn(proof, tactics)
        self.replay("outer", proof)
        flat = self.session("Flat_BridgeAssist")
        flat_bundle = flat.morphisms.retrieve_morphism_premises(self.states["outer"])
        self.assertEqual(flat_bundle, bundle)
        flat_tactics = {x["tactic"] for x in flat.morphisms.propose(self.states["outer"], flat_bundle, flat=True)}
        for role in ("INJ", "P_UP", "CARRIER_THM"):
            for name in bundle["roles"][role]:
                self.assertIn(f"simp_all [{name}]", flat_tactics)
                self.assertIn(f"grind [{name}]", flat_tactics)
        self.assertFalse(any("ext1" in t or "subst " in t or "generalize " in t for t in flat_tactics))

    def test_definition_equation_with_proof_field(self):
        bundle, tactics = self.proposals("field")
        name = "Parcel.reading_eq"
        self.assertIn(name, bundle["roles"]["P_UP"] + bundle["roles"]["CARRIER_THM"])
        self.assertIn(f"simp [{name}]", tactics)
        self.assertIn(f"rw [{name}]; simp_all", tactics)
        proof = f"simp [{name}, x.stamp]"
        self.assertIn(proof, tactics)
        self.replay("field", proof)

    def test_transport_and_macro_rebind_index_with_its_hypothesis(self):
        bundle, tactics = self.proposals("shift")
        proof = next(t for t in tactics if t.startswith("simp only [Tile.uncoat]; generalize 3 ")
                     and "; subst h; " in t)
        self.replay("shift", proof)
        lib = CompositionalMacroLibrary()
        macro = lib.learn_verified("shift", proof, self.states["shift"], bundle)
        self.assertIsNotNone(macro)
        self.assertNotIn("generalize 3", macro.template)
        dest, _ = self.proposals("shiftAgain")
        transfer = next(x["tactic"] for x in lib.instantiate("shiftAgain", self.states["shiftAgain"], dest)
                        if "generalize stop " in x["tactic"] and "; subst w; " in x["tactic"])
        self.replay("shiftAgain", transfer)
        bad = dict(self.states["shift"], goal="f 30 = f 30", raw_goal="Eq (f 30) (f 30)")
        self.assertFalse(self.engine.retrieve_morphism_premises(bad)["transport_pairs"])
        layer_bundle, layered = self.proposals("layers")
        paired = next(t for t in layered if t.startswith("simp only [") and "; generalize 3 " in t and
                      {"Tile.uncoat", "Tile.unwrap"}.issubset(t[11:t.index("]")].split(", ")))
        self.replay("layers", paired)
        flat = {x["tactic"] for x in self.engine.propose(self.states["layers"], layer_bundle, flat=True)}
        for names in layer_bundle["transport_groups"]:
            self.assertIn(f"simp_all [{', '.join(names)}]", flat)
            self.assertIn(f"grind [{', '.join(names)}]", flat)

    def test_quantified_morphism_and_next_exposure_macro(self):
        session = self.session("CTMR_v3")
        with lean.LeanVerifierBackendV3(n_workers=3) as backend:
            backend.warmup_prefix("\n".join(lean.build_header(self.meta, [])) + "\n")
            first = session.solve_theorem(self.rows["allParcels"], self.states["allParcels"], backend)
            self.assertTrue(first.solved)
            self.assertEqual([a.tactic for a in first.attempts if a.status == "proved"], [first.win_tactic])
            self.assertTrue(any(a.status == "marked_hit" for a in first.attempts))
            self.assertTrue(first.win_tactic.startswith("intro "))
            self.assertIn("Grain.step_bound", first.win_tactic)
            self.assertNotRegex(first.win_tactic, r'\btrace\s+"|cai_v3_')
            self.assertEqual(session.accepted_pairs, [(self.rows["allParcels"], first.win_tactic)])
            second = session.solve_theorem(self.rows["moreParcels"], self.states["moreParcels"], backend)
            self.assertEqual(second.win_source_kind, "compositional_macro")
            self.assertEqual(next(a.batch_idx for a in second.attempts if a.status == "proved"), 1)
        self.assertTrue(lean.certify_full_arm_replay(self.meta, [], session.accepted_pairs)["ok"])

    def test_shared_peeled_adt_and_arrow_substrate(self):
        for key in ("switches", "arrow"):
            state = self.states[key]
            self.assertTrue(state["peeled"]["intro_names"])
            shared, bundles = [], []
            for arm in ("Flat_Strong", "Flat_BridgeAssist", "CTMR_v3"):
                frontier, bundle, _ = self.session(arm)._frontier(self.rows[key], state)
                shared.append({t: v["score"] for t, v in frontier.items()
                               if t.startswith("intro ") and v["source_kind"] in ("primitive", "definition_unfold")})
                if arm != "Flat_Strong":
                    bundles.append(bundle["peeled"])
            self.assertEqual(shared[0], shared[1])
            self.assertEqual(shared[1], shared[2])
            self.assertTrue(shared[0])
            self.assertEqual(*bundles)
            if key == "arrow":
                self.assertTrue(bundles[0]["hypotheses"], state["peeled"])
            else:
                self.assertTrue(any("cases " in t for t in shared[0]))

    def test_conditional_branch_macros_replay_on_renamed_context(self):
        src, dst = self.states["choose"], self.states["chooseAgain"]
        sb, db = (self.engine.retrieve_morphism_premises(s) for s in (src, dst))
        for proof in ("by_cases hz : p\n· simp [hz]\n· simp [hz]", "split <;> rfl",
                      "exact if hz : p then (by simp [hz]) else (by simp [hz])"):
            with self.subTest(proof=proof):
                self.replay("choose", proof)
                lib = CompositionalMacroLibrary()
                macro = lib.learn_verified("choose", proof, src, sb)
                self.assertIsNotNone(macro)
                candidates = [x["tactic"] for x in lib.instantiate("chooseAgain", dst, db)]
                expected = proof.replace(" : p", " : q")
                self.assertIn(expected, candidates)
                self.replay("chooseAgain", expected)

    def test_full_intro_cases_program_transfers_with_both_branches(self):
        lib = CompositionalMacroLibrary()
        for name in ("switches", "moreSwitches"):
            state = self.states[name]["peeled"]
            bundle = self.engine.retrieve_morphism_premises(state)
            v, = state["intro_names"]
            proof = f"intro {v}\ncases {v}\n· rfl\n· rfl"
            if name == "switches":
                self.replay(name, proof)
                macro = lib.learn_verified(name, proof, state, bundle)
                self.assertIsNotNone(macro)
                self.assertEqual(macro.raw_win, proof)
            else:
                candidates = [x["tactic"] for x in lib.instantiate(name, state, bundle)]
                self.assertIn(proof, candidates)
                self.replay(name, proof)


class HarnessTests(unittest.TestCase):
    split_row = BreadthTests.row("split", "(p q : Prop) (hp : p) (hq : q) : p ∧ q")
    meta = dict(imports=["import Init"])

    def marked_candidate(self, probe_child=False):
        marker = _marker_prefix(self.split_row)
        if probe_child:
            tactic, choices = _annotate_shared_choices(
                "constructor\n· first | exact hq | exact hp\n· first | exact hq | exact hp", marker)
            item = dict(tactic=tactic, line_idioms=choices, source_kind="probe_child")
            bare = "constructor\n· exact hp\n· exact hq"
        else:
            bare = "exact ⟨hp, hq⟩"
            scripts = ["rfl", bare]
            item = dict(tactic=_compact_scripts(scripts, marker + "branch_"), idioms=scripts,
                        source_kind="flat_premise")
        item.update(action_key=item["source_kind"], macro_id=None, is_probe=False, score=10)
        return item, bare

    def test_last_call_marked_win_is_revoked(self):
        item, _ = self.marked_candidate()
        session = ProverV3("CTMR_v3", self.meta, [], {}, None)
        state, _ = lean.get_initial_state(self.meta, [], self.split_row)
        with patch.object(session, "_frontier", return_value=({item["tactic"]: item}, {}, {})), \
                lean.LeanVerifierBackendV3("subprocess", 1) as backend:
            ledger = session.solve_theorem(self.split_row, state, backend, max_launched_calls=1)
        self.assertFalse(ledger.solved)
        self.assertIsNone(ledger.win_tactic)
        self.assertEqual(session.accepted_pairs, [])
        self.assertFalse(session.macros.macros)
        self.assertTrue(ledger.call_was_bound())
        self.assertEqual(ledger.call_cap_truncations, 1)
        self.assertEqual([a.status for a in ledger.attempts], ["marked_hit"])
        self.assertEqual(ledger.atoms_on_winning_path, 0)

    def test_call_cap_revokes_marked_win_but_keeps_failed_sibling_feedback(self):
        item, _ = self.marked_candidate()
        sibling = dict(tactic="rw [_cv2_prior]", action_key="A_RW_PIVOT", source_kind="continual_lib",
                       is_probe=False, score=item["score"] + 1)
        frontier = {candidate["tactic"]: candidate for candidate in (sibling, item)}
        session = ProverV3("CTMR_v3", self.meta, [], {}, None)
        state, _ = lean.get_initial_state(self.meta, [], self.split_row)
        with patch.object(session, "_frontier", return_value=(frontier, {}, {})), \
                lean.LeanVerifierBackendV3("subprocess", 2) as backend:
            ledger = session.solve_theorem(self.split_row, state, backend, max_launched_calls=2)
        self.assertEqual([(a.batch_idx, a.status) for a in ledger.attempts], [(1, "failed"), (1, "marked_hit")])
        self.assertLess(ledger.elapsed_s(), ledger.wall_cap_s)
        self.assertEqual((ledger.launched_calls, ledger.call_cap_truncations), (2, 1))
        self.assertFalse(ledger.solved)
        self.assertIsNone(ledger.win_tactic)
        self.assertEqual(session.accepted_pairs, [])
        self.assertEqual(session.scheduler.stats[sibling["action_key"]].n, 1)
        self.assertLess(session.lib.pivot_score("rw", "_cv2_prior"), 0)

    def test_bare_check_deadlines_and_revocation_ledger(self):
        item, bare = self.marked_candidate()
        win = dict(item, verified_output=_marker_prefix(self.split_row) + "branch_1")
        marked_cost = count_tactic_atoms(item["tactic"])
        # The bare check starts at 100 ms except in the wall-refusal case. Its
        # finish time and the library update time are independently controlled.
        cases = (
            ("wall refusal", 4.96, 5.0, True, False, [], None, 0, ["late_ignored"]),
            ("atom refusal", .1, .2, True, False, [], marked_cost, 0, ["marked_hit"]),
            ("failed", .1, .2, False, False, [], None, 0, ["marked_hit", "failed"]),
            ("timeout", .1, .2, False, True, [], None, 0, ["marked_hit", "timeout"]),
            ("disallowed axiom", .1, .2, True, False, ["sorryAx"], None, 0, ["marked_hit", "failed"]),
            ("late bare proof", .1, 5.01, True, False, [], None, 0, ["marked_hit", "late_ignored"]),
            ("late learning", .1, 3.0, True, False, [], None, 2.1, ["marked_hit", "late_ignored"]),
            ("timely learning", .1, 3.0, True, False, ["propext"], None, .25, ["marked_hit", "proved"]),
        )
        for case, start, finish, ok, timeout, axioms, cap, overhead, statuses in cases:
            now = 0.0
            with self.subTest(case=case), patch("time.perf_counter", side_effect=lambda: now):
                session = ProverV3("CTMR_v3", self.meta, [], {}, None)
                scheduler, macros = session.scheduler, session.macros
                ledger = TheoremBudgetLedger("split", wall_cap_s=5.0, max_atoms=cap)
                ledger.charge_submission(1, [item["tactic"]])
                ledger.mark_solved(item["tactic"], item["source_kind"], None, [], 50)
                ledger.record_attempt(AttemptRecord(1, 0, item["tactic"], marked_cost, item["source_kind"],
                                                    None, "proved", 50, 50))
                now = start

                def check(*args, **kwargs):
                    nonlocal now
                    self.assertEqual(args[3], bare)
                    self.assertAlmostEqual(kwargs["timeout_s"], 5.0 - start)
                    now = finish
                    return ok, (finish - start) * 1000, "", timeout, axioms

                add_verified = session.lib.add_verified
                def add(*args):
                    nonlocal now
                    now += overhead
                    return add_verified(*args)

                backend = Mock(check_tactic_verified=Mock(side_effect=check))
                with patch.object(session.lib, "add_verified", side_effect=add):
                    accepted = session._commit(self.split_row, {}, win, {}, {}, ledger, backend, 1, 5.0)
                self.assertEqual([a.status for a in ledger.attempts], statuses)
                self.assertEqual(ledger.launched_calls, len(statuses))
                self.assertEqual(backend.check_tactic_verified.call_count, len(statuses) - 1)
                self.assertEqual(ledger.atoms_submitted, sum(a.atoms_submitted for a in ledger.attempts))
                self.assertEqual(ledger.late_ignored_count, statuses.count("late_ignored"))
                self.assertEqual(ledger.wall_cap_refusals, statuses.count("late_ignored"))
                self.assertEqual(ledger.atom_cap_truncations, int(case == "atom refusal"))
                self.assertEqual(accepted, statuses[-1] == "proved")
                self.assertEqual(ledger.solved, accepted)
                if accepted:
                    self.assertEqual(session.accepted_pairs, [(self.split_row, bare)])
                    self.assertEqual(ledger.win_axioms, axioms)
                    self.assertEqual(ledger.attempts[-1].wall_at_finish_ms, 1000 * finish)
                    self.assertAlmostEqual(ledger.t_end, finish + overhead)
                    self.assertAlmostEqual(ledger.py_overhead_ms, 1000 * overhead)
                else:
                    self.assertEqual((ledger.win_tactic, ledger.win_source_kind, ledger.win_macro_id,
                                      ledger.win_axioms, ledger.atoms_on_winning_path, ledger.t_end),
                                     (None, None, None, [], 0, None))
                    self.assertEqual(session.accepted_pairs, [])
                    self.assertEqual(session.lib.proved_decls, [])
                    self.assertFalse(session.lib.pivot_u)
                    self.assertIs(session.scheduler, scheduler)
                    self.assertIs(session.macros, macros)

    def test_baseline_batch_winner_also_requires_bare_recertification(self):
        item, bare = self.marked_candidate()
        state, _ = lean.get_initial_state(self.meta, [], self.split_row)
        with lean.LeanVerifierBackendV3("subprocess", 1) as backend:
            run_batch = backend.run_batch_with_ledger

            def marked_batch(meta, extra, row, candidates, prior, ledger, **kwargs):
                return run_batch(meta, extra, row, [dict(candidates[0], **item)], prior, ledger, **kwargs)

            for cap, statuses in ((1, ["marked_hit"]), (2, ["marked_hit", "proved"])):
                with self.subTest(cap=cap), patch.object(backend, "run_batch_with_ledger", side_effect=marked_batch):
                    session = ProverV3("B0_Plus", self.meta, [], {}, None)
                    ledger = session.solve_theorem(self.split_row, state, backend, max_launched_calls=cap)
                    self.assertEqual([a.status for a in ledger.attempts], statuses)
                    self.assertEqual(ledger.win_tactic, bare if cap == 2 else None)
                    self.assertEqual(session.accepted_pairs, [(self.split_row, bare)] if cap == 2 else [])

    def test_verified_multibranch_idiom_uses_each_subgoal_winner(self):
        row = self.split_row
        state, _ = lean.get_initial_state(self.meta, [], row)
        spec = dict(module="Fixture/Split.lean", label="Split", family="Synthetic", extra_imports=[],
                    targets=[row], orderings={"source": [0]})
        prepared = (self.meta, [row], "\n".join(lean.build_header(self.meta, [])) + "\n",
                    [state], {}, {}, None)
        config = holdout.configuration("a" * 64, workers=1, module_jobs=1)
        for arm in ("CTMR_v3", "Flat_BridgeAssist", "Flat_Strong", "CTMR_v3_NoMorphism", "CTMR_v3_NoMacro"):
            with self.subTest(arm=arm):
                item, bare = self.marked_candidate(probe_child=arm in ("Flat_Strong", "CTMR_v3", "CTMR_v3_NoMorphism"))
                session = ProverV3(arm, self.meta, [], {}, None)
                with patch.object(session, "_frontier", return_value=({item["tactic"]: item}, {}, {})), \
                        patch.object(runner, "ProverV3", return_value=session):
                    cell = runner.run_stream(spec, arm, config, prepared)
                record, = cell["per_theorem"]
                self.assertTrue(record["solved"])
                self.assertEqual(record["win_tactic"], bare)
                self.assertEqual(session.accepted_pairs, [(row, bare)])
                self.assertEqual(session.lib.proved_decls, [lean.format_proved_theorem_decl(row["sig"], bare)])
                marked, winner = record["attempts"]
                self.assertEqual((marked["tactic"], marked["status"]), (item["tactic"], "marked_hit"))
                self.assertEqual((winner["tactic"], winner["status"]), (bare, "proved"))
                self.assertEqual(winner["source_kind"], item["source_kind"])
                self.assertEqual(winner["axioms"], record["win_axioms"])
                self.assertEqual(record["atoms_on_winning_path"], count_tactic_atoms(bare))
                self.assertEqual(cell["replay_certified"]["pairs_sha256"], runner.digest([[row["fq_name"], bare]]))
                if session.macros is not None:
                    self.assertEqual([m.raw_win for m in session.macros.macros.values()], [bare])
                cell["ordering"] = "source"
                del cell["sha256"]
                cell["sha256"] = holdout.digest(cell)
                holdout.validate_checkpoint(cell, spec, "source", arm, config)

    def test_search_continues_after_a_marked_win_cannot_be_extracted(self):
        item, bare = self.marked_candidate()
        del item["idioms"]
        fallback = dict(item, tactic=bare, score=1)
        session = ProverV3("CTMR_v3", self.meta, [], {}, None)
        state, _ = lean.get_initial_state(self.meta, [], self.split_row)
        frontier = {candidate["tactic"]: candidate for candidate in (item, fallback)}
        with patch.object(session, "_frontier", return_value=(frontier, {}, {})), \
                lean.LeanVerifierBackendV3("subprocess", 1) as backend:
            ledger = session.solve_theorem(self.split_row, state, backend)
        self.assertEqual([a.status for a in ledger.attempts], ["marked_hit", "proved"])
        self.assertEqual(session.accepted_pairs, [(self.split_row, bare)])

    def test_constructor_probe_uses_reflected_goal_head(self):
        background = "structure CustomConj (a b : Prop) : Prop where\n  left : a\n  right : b"
        meta = dict(self.meta, preamble_decls=[background])
        rows = [BreadthTests.row("both", "(a b : Prop) : CustomConj a b"),
                BreadthTests.row("reflGoal", "(a b : Prop) : CustomConj a b = CustomConj a b"),
                BreadthTests.row("trivialGoal", ": True")]
        states = [lean.get_initial_state(meta, [], row)[0] for row in rows]
        types = lean.reflect_types_and_relations(meta, [], states)
        session = ProverV3("Flat_Strong", meta, [], types, None)
        for row, state, expected in zip(rows, states, (True, False, False)):
            with self.subTest(goal=state["raw_goal"]):
                frontier, _, _ = session._frontier(row, state)
                self.assertEqual("constructor" in frontier, expected)

    def test_all_arms_live_and_frontier_order(self):
        row = dict(name="clocked", clean_name="clocked", fq_name="clocked",
                   sig="theorem clocked (d : Parcel) : d.measure = d.measure", section_vars=[])
        types = lean.reflect_types_and_relations(META, [], [{"raw_constants": ["Parcel"]}])
        st, _ = lean.get_initial_state(META, [], row, types)
        defs = lean.reflect_module_definitions(META, [], [st])
        st["definitions"] = defs
        for arm in ARMS:
            with self.subTest(arm=arm):
                s = ProverV3(arm, META, [], types, None, definitions=defs)
                if arm != "B0_Plus":
                    s.lib.add_verified(ROW, st, "exact Grain.step_bound d.stamp")
                    fr, _, _ = s._frontier(row, st)
                    early = sorted(fr, key=lambda tac: -fr[tac]["score"])[:8]
                    for expected in ("rfl", "omega", "simp_all", "grind", "cases d <;> simp_all",
                                     "simp [Parcel.measure]"):
                        self.assertIn(expected, early, (arm, early))
                with lean.LeanVerifierBackendV3(mode="subprocess", n_workers=2) as b:
                    lg = s.solve_theorem(row, st, b)
                self.assertTrue(lg.solved)
                self.assertFalse(lg.call_was_bound())
                self.assertEqual(lg.launched_calls, len(lg.attempts))
                self.assertEqual(lg.atoms_submitted, sum(count_tactic_atoms(a.tactic) for a in lg.attempts))
                self.assertTrue(lean.certify_full_arm_replay(META, [], [(row, lg.win_tactic)])["ok"])

    def test_checkpoint_rejects_corrupt_receipt_and_ledger(self):
        spec = dict(module="Fixture.lean", label="Toy", family="F", targets=[ROW], orderings={"source": [0]})
        tactic = "exact Grain.step_bound d.stamp"
        record = dict(fq_name="target", solved=True, attempts=[dict(status="proved", tactic=tactic,
                      axioms=[], atoms_submitted=1)], launched_calls=1, atoms_submitted=1,
                      call_bound=False, atom_bound=False, call_cap_truncations=0,
                      elapsed_ms=50.0, capped_time_ms=50.0, win_tactic=tactic, win_axioms=[])
        rep = lean.certify_full_arm_replay(META, [], [(ROW, tactic)])
        rep["pairs_sha256"] = runner.digest([["target", tactic]])
        cell = dict(label="Toy", family="F", module="Fixture.lean", arm="CTMR_v3", config={},
                    per_theorem=[record], solved=1, n=1, call_bound_count=0, replay_certified=rep)
        signed = dict(cell, sha256=runner.digest(cell))
        runner.check_cell(signed, spec, "CTMR_v3", {})
        for key, value in (("ok", False), ("replayed_count", 0), ("has_axiom_decl", True), ("pairs_sha256", "")):
            bad = copy.deepcopy(cell)
            bad["replay_certified"][key] = value
            with self.assertRaises(ValueError):
                runner.check_cell(dict(bad, sha256=runner.digest(bad)), spec, "CTMR_v3", {})
        for key, value in (("elapsed_ms", 5001.0), ("launched_calls", 201), ("call_bound", True),
                           ("win_tactic", "sorry"), ("fq_name", "other")):
            bad = copy.deepcopy(cell)
            bad["per_theorem"][0][key] = value
            with self.assertRaises(ValueError):
                runner.check_cell(dict(bad, sha256=runner.digest(bad)), spec, "CTMR_v3", {})

    def test_gate_boundary_breadth_and_partial(self):
        specs = runner.load_manifest()["modules"]
        # 32 additional solves over 400 is exactly +8 pp.
        streams = [{a: {"solved": 12 if a == "CTMR_v3" and i < 16 else 10}
                    for a in runner.PRIMARY} for i in range(20)]
        with patch.object(runner, "check_cell"), patch.object(runner, "REPLICATES", 100):
            passing = runner.analyze(specs, streams, {})
            self.assertEqual(passing["dev_v2_gate"], "PASS")
            self.assertEqual(passing["contrasts"]["Flat_Strong"]["point_pp"], "8")
            self.assertEqual(len(passing["families_positive_vs_both"]), 4)
            streams[2]["Flat_BridgeAssist"]["solved"] += 1
            self.assertEqual(runner.analyze(specs, streams, {})["dev_v2_gate"], "FAIL")
            self.assertEqual(runner.analyze(specs[:2], streams[:2], {})["dev_v2_gate"], "PARTIAL")
            for i, cells in enumerate(streams):
                cells["CTMR_v3"]["solved"] = 15 if i < 8 else 10
            self.assertEqual(runner.analyze(specs, streams, {})["dev_v2_gate"], "FAIL")

    def test_engine_vocabulary(self):
        forbidden = ("BitVec", "HashMap", "DHashMap", "DTreeMap", "ExtHashMap", "ExtHashSet", "Raw₀",
                     "Impl", "ByteArray", "String", "Char", "Rat", "Fin", "USize", "ISize", "Option",
                     "toList_inj", "ext_iff", "UInt32")
        pat = re.compile(r"(?<![\w'])(" + "|".join(forbidden) + r")(?![\w'])")
        for path in Path(__file__).resolve().parent.glob("*.py"):
            # The manifest builder enumerates the preregistered module paths.
            if path.name not in (Path(__file__).name, "build_holdout_v2_manifest.py"):
                self.assertIsNone(pat.search(path.read_text()), path.name)
            if path.name in ("prover_v3.py", "morphism_engine_v3.py"):
                for literal in ("not_" + "congr", "Equivalence ", "And "):
                    self.assertNotIn(literal, path.read_text(), path.name)

    def test_hidden_probe_requires_correct_line_and_name(self):
        runner.assert_hidden("prelude\nimport Init\n", [ROW, ROW2, dict(ROW, fq_name="Escaped.«forall»")])
        with self.assertRaises(RuntimeError):
            runner.assert_hidden("prelude\nimport Init\n", [dict(ROW, fq_name="Nat.zero")])

    def test_exact_paired_bootstrap(self):
        x = runner.paired_bootstrap({"a": [Fraction(1, 7)] * 4, "b": [Fraction(-1, 11)] * 4})
        self.assertEqual(Fraction(x["point_pp"]), 50 * (Fraction(1, 7) - Fraction(1, 11)))
        self.assertEqual(x["ci95_pp"], [x["point_pp"]] * 2)
        self.assertEqual(x["replicates"], 20000)


HOLDOUT_ARMS = ("B0_Plus", "Flat_Strong", "Flat_BridgeAssist", "CTMR_v3",
                "CTMR_v3_NoMorphism", "CTMR_v3_NoMacro")
HOLDOUT_ORDERS = ("source", "reversed", "perm1", "perm2", "perm3")
HOLDOUT_FAMILIES = ("H1_Arith_DivMod_Order", "H2_Bitwise_MachineInt", "H3_Range_String_Specs",
                    "H4_Std_Maps_Sets", "H5_Std_Ext_Quotient_Maps")
HOLDOUT_CONTRASTS = tuple(f"CTMR_v3_vs_{arm}" for arm in HOLDOUT_ARMS if arm != "CTMR_v3")


class HoldoutManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = holdout_manifest.load_verified_manifest()
        cls.dev = json.loads((ROOT / "cai_v2/holdout_manifest_v1.json").read_text())

    def test_protocol_and_disjointness(self):
        specs = self.manifest["modules"]
        self.assertEqual(Counter(s["family"] for s in specs), dict.fromkeys(HOLDOUT_FAMILIES, 4))
        self.assertEqual(tuple(self.manifest["preregistered_arms"]), HOLDOUT_ARMS)
        self.assertEqual(tuple(self.manifest["preregistered_orderings"]), HOLDOUT_ORDERS)
        self.assertEqual(self.manifest["fixed_contrast_family"],
                         [[f"CTMR_v3_vs_{a}", "CTMR_v3", a] for a in HOLDOUT_ARMS if a != "CTMR_v3"])
        dev2_paths = {s["module"] for s in self.dev["modules"]}
        dev1_paths = set(self.dev["excluded_dev_and_sanity_modules"])
        paths = {s["module"] for s in specs}
        self.assertEqual(len(paths), 20)
        self.assertTrue(paths.isdisjoint(dev1_paths | dev2_paths))
        names = {t["fq_name"] for s in specs for t in s["targets"]}
        self.assertEqual(len(names), 400)
        self.assertTrue(names.isdisjoint(t["fq_name"] for s in self.dev["modules"] for t in s["targets"]))
        for spec in specs:
            with self.subTest(module=spec["module"]):
                self.assertEqual(len(spec["targets"]), 20)
                self.assertEqual(spec["leak_hits"], 0)
                self.assertEqual(set(spec["orderings"]), set(HOLDOUT_ORDERS))
                source = list(range(20))
                self.assertEqual(spec["orderings"]["source"], source)
                self.assertEqual(spec["orderings"]["reversed"], source[::-1])
                for i, seed in enumerate((101, 202, 303), start=1):
                    key = f'{spec["module_name"]}:{seed}'.encode()
                    expected = source.copy()
                    random.Random(int.from_bytes(hashlib.sha256(key).digest(), "big")).shuffle(expected)
                    self.assertEqual(spec["orderings"][f"perm{i}"], expected)

    def test_visibility_audit_matches_selected_targets(self):
        audit = json.loads((ROOT / "cai_v3/holdout_v2_visibility_audit.json").read_text())
        specs = self.manifest["modules"]
        labels = {s["label"] for s in specs}
        self.assertEqual(self.manifest["visibility_audit_sha256"],
                         hashlib.sha256(json.dumps(audit, indent=2).encode()).hexdigest())
        dev_probed = set(audit["dev_exposure_summary"]["dev_header_resolved_by_dev_module"])
        self.assertEqual(dev_probed, set(self.dev["excluded_dev_and_sanity_modules"]) |
                         {s["module"] for s in self.dev["modules"]})
        self.assertEqual(audit["chunk_size"], 25)
        self.assertEqual((audit["total_own_stream_leak_hits"], audit["total_own_stream_exact_name_leaks"]), (0, 0))
        for field in ("source_import_visibility_by_module", "effective_header_visibility_by_module",
                      "exact_name_peer_visibility_by_module"):
            self.assertEqual(set(audit[field]), labels)
        flags = Counter()
        for spec in specs:
            self.assertNotIn(spec["label"], audit["exact_name_peer_visibility_by_module"][spec["label"]])
            for t in spec["targets"]:
                for field in ("in_dev_effective_header", "in_dev_upstream_dag", "never_exposed_in_dev",
                              "touches_dev_carrier_type"):
                    self.assertIs(type(t[field]), bool)
                    flags[field] += t[field]
                self.assertEqual(t["never_exposed_in_dev"],
                                 not (t["in_dev_effective_header"] or t["in_dev_upstream_dag"]))
        for field in ("in_dev_upstream_dag", "in_dev_effective_header", "never_exposed_in_dev"):
            self.assertEqual(audit["dev_exposure_summary"][field + "_targets"], flags[field])
        self.assertEqual(audit["carrier_overlap_summary"]["shared_dev_carrier_targets"],
                         flags["touches_dev_carrier_type"])

    def test_selected_aliases_match_reconstructed_interfaces(self):
        for spec in self.manifest["modules"]:
            _, rows = holdout_manifest.parse_candidate(spec["module"], max_cands=200)
            by_name = {r["fq_name"]: r for r in rows}
            aliases = [t["clean_name"] for t in spec["targets"]]
            self.assertEqual(len(set(aliases)), 20, spec["module"])
            for target in spec["targets"]:
                with self.subTest(name=target["fq_name"]):
                    row = by_name[target["fq_name"]]
                    self.assertNotIn("gold", row)
                    self.assertEqual(row["clean_name"], target["clean_name"])
                    self.assertRegex(row["sig"], rf"^theorem {re.escape(row['clean_name'])}(?=[\s:({{\[])")

    def test_alias_collision_is_stable_across_parser_windows(self):
        path = "Fixture/Aliases.lean"
        source = MemoryPath({path: "theorem A.b : True := by trivial\n"
                               "theorem A_b : True := by trivial\n"
                               "namespace Other\ntheorem A_b : True := by trivial\nend Other\n"})
        with patch.object(lean.v2, "LEAN_SRC", source), patch.object(holdout_manifest, "LEAN_SRC", source):
            _, rows = holdout_manifest.parse_candidate(path)
            _, first = holdout_manifest.parse_candidate(path, max_cands=1)
        self.assertEqual([r["fq_name"] for r in rows], ["A.b", "A_b", "Other.A_b"])
        self.assertEqual(len({r["clean_name"] for r in rows}), 3)
        self.assertEqual(first, rows[:1])
        for r in rows:
            self.assertEqual(r["sig"], f"theorem {r['clean_name']} : True")

    def test_hash_and_resealed_dev_overlap_fail_closed(self):
        doc = copy.deepcopy(self.manifest)
        claimed = doc.pop("manifest_sha256")
        self.assertEqual(hashlib.sha256(json.dumps(doc, indent=2).encode()).hexdigest(), claimed)
        replacements = [self.dev["excluded_dev_and_sanity_modules"][0], self.dev["modules"][0]["module"]]
        with memory_directory() as directory:
            path = directory / "manifest.json"
            doc["manifest_sha256"] = "0" * 64
            path.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                holdout_manifest.load_verified_manifest(path)
            for dev_module in replacements:
                with self.subTest(module=dev_module):
                    doc.pop("manifest_sha256")
                    doc["modules"][0]["module"] = dev_module
                    doc["modules"][0]["module_name"] = dev_module[:-5].replace("/", ".")
                    doc["manifest_sha256"] = hashlib.sha256(json.dumps(doc, indent=2).encode()).hexdigest()
                    path.write_text(json.dumps(doc))
                    with self.assertRaises(ValueError):
                        holdout_manifest.load_verified_manifest(path)

    def test_runner_pins_the_preregistered_manifest(self):
        self.assertEqual(holdout.load_verified_manifest(), self.manifest)
        rewritten = dict(self.manifest)
        rewritten.pop("manifest_sha256")
        rewritten["protocol_note"] = "After the freeze"
        rewritten["manifest_sha256"] = hashlib.sha256(json.dumps(rewritten, indent=2).encode()).hexdigest()
        with memory_directory() as directory:
            path = directory / "resealed.json"
            path.write_text(json.dumps(rewritten))
            self.assertEqual(holdout_manifest.load_verified_manifest(path), rewritten)
            with self.assertRaises(ValueError):
                holdout.load_verified_manifest(path)


class HoldoutCheckpointTests(unittest.TestCase):
    def setUp(self):
        def target(name):
            return dict(name=name, fq_name=name, clean_name="_cv2_" + name.replace(".", "_"),
                        section_vars_count=0, never_exposed_in_dev=True, touches_dev_carrier_type=False)
        self.spec = dict(label="Toy", family=HOLDOUT_FAMILIES[0], module="Fixture/Toy.lean",
                         targets=[target("Toy.first"), target("Toy.second")], extra_imports=[],
                         orderings={"source": [0, 1], "reversed": [1, 0]})
        self.source_text = "import Init\ntheorem Toy.first : True := by trivial\ntheorem Toy.second : 1 = 1 := by rfl\n"
        self.source = MemoryPath({self.spec["module"]: self.source_text})
        self.config = holdout.configuration("a" * 64, workers=4, module_jobs=4)
        rows = []
        for name, solved in (("Toy.second", True), ("Toy.first", False)):
            attempt = dict(tactic="rfl", status="proved" if solved else "failed", atoms_submitted=1,
                           wall_at_finish_ms=10.12, axioms=[])
            rows.append(dict(fq_name=name, solved=solved, attempts=[attempt], launched_calls=1,
                             atoms_submitted=1, elapsed_ms=10.125, wall_clock_ms=10.12,
                             capped_time_ms=10.125 if solved else 5000,
                             win_tactic="rfl" if solved else None, win_axioms=[], late_ignored=0,
                             wall_bound=False, wall_cap_refusals=0, wall_cap_shortened_reqs=0,
                             call_bound=False, call_cap_truncations=0, atom_bound=False))
        replay = dict(ok=True, rc=0, has_axiom_decl=False, replayed_count=1, expected_count=1,
                      bad_axioms=[], timed_out=False, replay_ms=1.0, error_tail="",
                      pairs_sha256=holdout.digest([["Toy.second", "rfl"]]))
        self.cell = dict(label=self.spec["label"], family=self.spec["family"], module=self.spec["module"],
                         arm="CTMR_v3", ordering="reversed", config=copy.deepcopy(self.config), n=2,
                         solved=1, call_bound_count=0, per_theorem=rows, replay_certified=replay)

    def validate(self, body, *, signature=None):
        cell = dict(body, sha256=holdout.digest(body) if signature is None else signature)
        holdout.validate_checkpoint(cell, self.spec, "reversed", "CTMR_v3", self.config)

    def test_valid_and_corrupt_checkpoint_identity(self):
        self.validate(self.cell)
        with self.assertRaises(ValueError):
            self.validate(self.cell, signature="0" * 64)
        for field, value in (("manifest_sha256", "b" * 64), ("implementation_sha256", "b" * 64),
                             ("workers", 2), ("backend", "subprocess"),
                             ("budget", dict(self.config["budget"], per_req_cap_s=2.5))):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.validate(dict(self.cell, config=dict(self.config, **{field: value})))
        for field, value in (("arm", "Flat_Strong"), ("ordering", "source"), ("module", "Other.lean"),
                             ("family", "Other"), ("label", "Other"), ("per_theorem", self.cell["per_theorem"][::-1])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.validate(dict(self.cell, **{field: value}))

    def test_configuration_binds_lean_path_and_compiled_environment(self):
        configs = []
        for path in ("/fixture/lean-path-a", "/fixture/lean-path-b"):
            with patch.dict(os.environ, LEAN_PATH=path):
                config = holdout.configuration(self.config["manifest_sha256"])
            self.assertEqual(config["lean_path_env"], path)
            self.assertEqual(config["lean_bin"], str(Path(lean.v2.LEAN_BIN).resolve()))
            self.assertRegex(config["lean_bin_sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(config["lean_env_sha256"], r"^[0-9a-f]{64}$")
            configs.append(config)
        self.assertNotEqual(configs[0], configs[1])
        self.assertNotEqual(configs[0]["lean_env_sha256"], configs[1]["lean_env_sha256"])
        self.assertNotEqual(holdout.digest(configs[0]), holdout.digest(configs[1]))
        mismatched = dict(configs[0], lean_env_sha256=configs[1]["lean_env_sha256"])
        body = dict(self.cell, config=mismatched)
        with self.assertRaises(ValueError):
            holdout.validate_checkpoint(dict(body, sha256=holdout.digest(body)), self.spec,
                                        "reversed", "CTMR_v3", configs[0])
        for field in ("lean_bin_sha256", "lean_env_sha256"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                malformed = dict(configs[0], **{field: "invalid-sha"})
                body = dict(self.cell, config=malformed)
                holdout.validate_checkpoint(dict(body, sha256=holdout.digest(body)), self.spec,
                                            "reversed", "CTMR_v3", malformed)

    def test_resealed_ledger_and_canonical_times(self):
        for index, field, value in ((0, "capped_time_ms", 10.12500001), (1, "capped_time_ms", 4999.99999999),
                                    (0, "call_bound", True), (1, "call_cap_truncations", 1),
                                    (0, "launched_calls", 201), (1, "atoms_submitted", 7),
                                    (0, "win_axioms", ["sorryAx"]), (0, "win_tactic", "sorry"),
                                    (0, "solved", 1)):
            with self.subTest(index=index, field=field), self.assertRaises(ValueError):
                cell = copy.deepcopy(self.cell)
                cell["per_theorem"][index][field] = value
                self.validate(cell)
        with self.assertRaises(ValueError):
            self.validate(dict(self.cell, call_bound_count=1))
        cell = copy.deepcopy(self.cell)
        win = cell["per_theorem"][0]
        win.update(capped_time_ms=1, elapsed_ms=1)
        with self.assertRaises(ValueError):
            self.validate(cell)
        win["wall_clock_ms"] = 1
        with self.assertRaises(ValueError):
            self.validate(cell)

    def test_raw_checkpoint_time_cannot_round_into_validity(self):
        signed = dict(self.cell, sha256=holdout.digest(self.cell))
        raw = json.dumps(signed)
        bad = raw.replace('"capped_time_ms": 10.125,', '"capped_time_ms": 10.1250000000000000001,', 1)
        self.assertNotEqual(raw, bad)
        self.assertEqual(json.loads(raw), json.loads(bad))
        with memory_directory() as directory:
            path = directory / "rounded.json"
            path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "Noncanonical checkpoint number"):
                holdout.read_checkpoint(path, self.spec, "reversed", "CTMR_v3", self.config)

    def test_resealed_standalone_replay(self):
        receipt = self.cell["replay_certified"]
        for field, value in (("ok", False), ("rc", 1), ("rc", False), ("has_axiom_decl", True),
                             ("replayed_count", True), ("expected_count", 0), ("replayed_count", 0),
                             ("bad_axioms", ["sorryAx"]), ("timed_out", True),
                             ("pairs_sha256", holdout.digest([["Toy.first", "rfl"]]))):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.validate(dict(self.cell, replay_certified=dict(receipt, **{field: value})))

    def test_both_checkpoint_validators_reject_resealed_marked_winners(self):
        spec = holdout._ordered_spec(self.spec, "reversed")
        arm = self.cell["arm"]
        for tactic in ('trace "cai_v3_fixture"\nrfl', 'trace  "other"\nrfl', "let cai_v3_fixture := 1\nrfl"):
            with self.subTest(tactic=tactic):
                body = copy.deepcopy(self.cell)
                record = body["per_theorem"][0]
                winner, = record["attempts"]
                record["win_tactic"] = winner["tactic"] = tactic
                record["atoms_submitted"] = winner["atoms_submitted"] = count_tactic_atoms(tactic)
                body["replay_certified"]["pairs_sha256"] = runner.digest([[record["fq_name"], tactic]])
                cell = dict(body, sha256=runner.digest(body))
                with self.assertRaises(ValueError):
                    runner.check_cell(cell, spec, arm, self.config)
                with self.assertRaises(ValueError):
                    holdout.validate_checkpoint(cell, self.spec, "reversed", arm, self.config)

    def test_commit_resume_and_analyze_reject_the_same_invalid_cell(self):
        arms, orders = ("CTMR_v3",), ("reversed",)
        manifest = dict(manifest_sha256=self.config["manifest_sha256"], modules=[self.spec])
        invalid = copy.deepcopy(self.cell)
        invalid["per_theorem"][1]["capped_time_ms"] = 4999.99
        invalid["sha256"] = holdout.digest(invalid)
        with memory_directory() as directory, patch.object(lean.v2, "LEAN_SRC", self.source):
            path = holdout.checkpoint_path(directory, self.spec, "reversed", "CTMR_v3")
            # Only the synthetic body comes back from the mocked executor.
            with patch.object(holdout, "prepare_module", return_value=()), \
                    patch.object(runner, "run_stream", return_value=copy.deepcopy(invalid)):
                with self.assertRaises(ValueError):
                    holdout.run_module(self.spec, arms, orders, self.config, directory)
            self.assertFalse(path.exists())
            holdout.atomic_json(path, invalid)
            with patch.object(holdout, "prepare_module", side_effect=AssertionError("should resume from disk")):
                with self.assertRaises(ValueError):
                    holdout.run_module(self.spec, arms, orders, self.config, directory)
                with self.assertRaises(ValueError):
                    holdout.analyze(manifest, arms, orders, self.config, directory)
                valid = dict(self.cell, sha256=holdout.digest(self.cell))
                holdout.atomic_json(path, valid)
                holdout.run_module(self.spec, arms, orders, self.config, directory)
                report = holdout.analyze(manifest, arms, orders, self.config, directory)
                self.assertIs(report["independent_replay_verified"], True)
                self.assertEqual(report["independent_replay_proofs"], valid["solved"])
            self.assertEqual(json.loads(path.read_text()), valid)

    def test_resealed_false_proof_fails_live_read_resume_and_analysis(self):
        arm, order = "CTMR_v3", "reversed"
        self.spec["targets"][1].update(name="absurd_goal", fq_name="absurd_goal", clean_name="_cv2_absurd_goal")
        source = self.source_text.replace("Toy.second : 1 = 1", "absurd_goal : False")
        manifest = dict(manifest_sha256=self.config["manifest_sha256"], modules=[self.spec])
        self.cell["per_theorem"][0]["fq_name"] = "absurd_goal"
        self.cell["replay_certified"]["pairs_sha256"] = holdout.digest([["absurd_goal", "rfl"]])
        self.validate(self.cell)  # The sealed ledger and its claimed success receipt are internally consistent.
        sealed = dict(self.cell, sha256=holdout.digest(self.cell))
        with memory_directory() as directory, \
                patch.object(lean.v2, "LEAN_SRC", MemoryPath({self.spec["module"]: source})), \
                patch.object(lean, "certify_full_arm_replay", wraps=lean.certify_full_arm_replay) as replay:
            path = holdout.checkpoint_path(directory, self.spec, order, arm)
            holdout.atomic_json(path, sealed)
            with self.assertRaisesRegex(ValueError, "Independent Lean replay"):
                holdout.read_checkpoint(path, self.spec, order, arm, self.config)
            with self.assertRaisesRegex(ValueError, "Independent Lean replay"):
                holdout.run_module(self.spec, (arm,), (order,), self.config, directory)
            with self.assertRaisesRegex(ValueError, "Independent Lean replay"):
                holdout.analyze(manifest, (arm,), (order,), self.config, directory)
            self.assertEqual(replay.call_count, 3)
            for call in replay.call_args_list:
                (row, tactic), = call.args[2]
                self.assertEqual((row["sig"], tactic), ("theorem _cv2_absurd_goal : False", "rfl"))

    def test_empty_checkpoint_replays_its_header_in_lean(self):
        cell = dict(per_theorem=[{"solved": False}], solved=0)
        meta = dict(imports=["import Init"])
        with patch.object(lean.v2, "run_lean_json", wraps=lean.v2.run_lean_json) as run:
            holdout.verify_checkpoint_replay(cell, self.spec, replay_context=(meta, {}))
            run.assert_called_once()
            self.assertIn("import Init\n", run.call_args.args[0])
            for declaration in ("#check missing_fixture_name", "axiom fixture_axiom : False"):
                with self.subTest(declaration=declaration), self.assertRaisesRegex(ValueError, "Independent Lean replay"):
                    context = dict(meta, preamble_decls=[declaration]), {}
                    holdout.verify_checkpoint_replay(cell, self.spec, replay_context=context)

    def test_orderings_start_fresh_learners_and_verifiers(self):
        prepared = ({}, self.spec["targets"], "", [{}, {}], {}, {}, None)
        sessions, backends = [], []

        def learner(*args, **kwargs):
            def unsolved(row, state, backend, **budget):
                ledger = TheoremBudgetLedger(row["fq_name"], budget["wall_cap_s"], budget["max_launched_calls"])
                ledger.finalize()
                return ledger
            session = Mock()
            session.solve_theorem.side_effect = unsolved
            sessions.append(session)
            return session

        def verifier(**kwargs):
            backend = Mock()
            backends.append(backend)
            return nullcontext(backend)

        receipt = dict(self.cell["replay_certified"], expected_count=0, replayed_count=0)
        with memory_directory() as directory, \
                patch.object(holdout, "prepare_module", return_value=prepared) as prepare, \
                patch.object(runner, "ProverV3", side_effect=learner), \
                patch.object(lean, "LeanVerifierBackendV3", side_effect=verifier), \
                patch.object(lean, "certify_full_arm_replay", side_effect=lambda *a, **kw: dict(receipt)):
            holdout.run_module(self.spec, ("CTMR_v3", "Flat_Strong"), ("source", "reversed"),
                               self.config, directory)
            prepare.assert_called_once()
        self.assertEqual(len(sessions), 4)
        self.assertEqual(len(backends), 4)
        for i, (session, backend) in enumerate(zip(sessions, backends)):
            backend.warmup_prefix.assert_called_once_with("")
            calls = session.solve_theorem.call_args_list
            targets = self.spec["targets"] if i < 2 else self.spec["targets"][::-1]
            self.assertEqual([call.args[0] for call in calls], targets)
            for call in calls:
                self.assertIs(call.args[2], backend)

    def test_lock_recovers_after_owner_exit(self):
        script = ("import sys\nfrom pathlib import Path\n"
                  "from cai_v3.run_holdout_v2 import experiment_lock\n"
                  "with experiment_lock(Path(sys.argv[1])):\n"
                  "    print('locked', flush=True)\n    sys.stdin.readline()\n")
        try:
            lock_directory = tempfile.TemporaryDirectory()
        except OSError:
            lock_directory = nullcontext(Path(__file__).resolve().parent)
            json_directory = memory_directory()
        else:
            json_directory = nullcontext(Path(lock_directory.name))
        with lock_directory as folder:
            with subprocess.Popen([sys.executable, "-B", "-c", script, folder], cwd=ROOT, text=True,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE) as owner:
                try:
                    self.assertEqual(owner.stdout.readline().strip(), "locked")
                    with self.assertRaises(RuntimeError), holdout.experiment_lock(Path(folder)):
                        self.fail("Two owners acquired the experiment lock")
                finally:
                    owner.kill()
                    owner.wait(timeout=5)
            with holdout.experiment_lock(Path(folder)), json_directory as directory:
                path = directory / "fixture.json"
                holdout.atomic_json(path, self.cell)
                self.assertEqual(json.loads(path.read_text()), self.cell)


class HoldoutInferenceTests(unittest.TestCase):
    def test_exact_empirical_tails_and_five_hypothesis_adjustment(self):
        # With 20,000 ordered draws, ordinary tails are at 500/19500, simultaneous at 100/19900.
        draws = [Fraction(i - 1000, 7) for i in range(20_000)]
        interval = holdout.bootstrap_interval(draws)
        self.assertEqual(list(interval["ci95"]), [draws[500], draws[19500]])
        self.assertEqual(list(interval["simultaneous_ci95"]), [draws[100], draws[19900]])
        self.assertEqual(interval["p_raw"], Fraction(2 * 1001, 20_000))
        p = [Fraction(1, 100), Fraction(3, 250), Fraction(1, 50), Fraction(3, 4), Fraction(4, 5)]
        adjusted = holdout.holm_adjust(dict(zip(HOLDOUT_CONTRASTS, p)))
        self.assertEqual([adjusted[c] for c in HOLDOUT_CONTRASTS],
                         [Fraction(1, 20), Fraction(1, 20), Fraction(3, 50), Fraction(1), Fraction(1)])
        self.assertEqual(holdout.holm_adjust({HOLDOUT_CONTRASTS[0]: p[0]})[HOLDOUT_CONTRASTS[0]],
                         Fraction(1, 20))

    @staticmethod
    def synthetic_panel():
        specs, cells = [], {}
        for fi, family in enumerate(HOLDOUT_FAMILIES):
            for mi in range(4):
                label = f"Fixture_{fi}_{mi}"
                targets = [dict(fq_name=f"{label}.target{i}", never_exposed_in_dev=(i >= 10),
                                touches_dev_carrier_type=(i < 10)) for i in range(20)]
                orders = {o: list(range(20)) for o in HOLDOUT_ORDERS}
                orders["reversed"].reverse()
                specs.append(dict(label=label, family=family, targets=targets, orderings=orders,
                                  module=f"Fixture/{label}.lean"))
                for order in HOLDOUT_ORDERS:
                    for arm in HOLDOUT_ARMS:
                        # Flat solves targets 0..8; CTMR picks up targets 9..(9 + fi).
                        solved = 10 + fi if arm == "CTMR_v3" else 9
                        rows = [dict(fq_name=targets[i]["fq_name"], solved=(i < solved),
                                     capped_time_ms=10.125 if i < solved else 5000)
                                for i in orders[order]]
                        cells[label, order, arm] = {"per_theorem": rows}
        return specs, cells

    def test_paired_modules_and_strata_for_both_endpoints(self):
        specs, cells = self.synthetic_panel()
        self.assertEqual(holdout.BOOTSTRAP_REPLICATES, 20_000)
        report = holdout.analyze_validated_cells(specs, cells, HOLDOUT_ARMS, HOLDOUT_ORDERS,
                                                 confirmatory_eligible=True)
        self.assertTrue(report["confirmatory_eligible"])
        self.assertEqual((report["valid_checkpoints"], report["evaluated_theorems"]), (600, 12_000))
        self.assertTrue(all(report["gates"].values()))
        self.assertEqual(set(report["contrasts"]), set(HOLDOUT_CONTRASTS))
        for contrast in report["contrasts"].values():
            panel = contrast["overall"]
            self.assertEqual((panel["n_modules"], panel["n_evals"]), (20, 2000))
            # Each family is homogeneous. Preserving family sizes makes the stratified CI degenerate.
            delta_time = Fraction(3, 20) * (Fraction("10.125") - 5000)
            for mode in ("stratified", "unstratified"):
                for metric, expected in (("solve_pp", 15), ("capped_time_ms", delta_time)):
                    result = panel[mode][metric]
                    self.assertEqual(Fraction(result["point"]), expected)
                    base_lo, base_hi = map(Fraction, result["ci95"])
                    adj_lo, adj_hi = map(Fraction, result["simultaneous_ci95"])
                    self.assertLessEqual(adj_lo, base_lo)
                    self.assertGreaterEqual(adj_hi, base_hi)
                    self.assertGreaterEqual(Fraction(result["p_holm"]), Fraction(result["p_raw"]))
                    if mode == "stratified":
                        self.assertEqual((adj_lo, adj_hi), (expected, expected))
                    else:
                        self.assertLess(base_lo, base_hi)
            for key, expected in (("per_family", HOLDOUT_FAMILIES), ("lofo", HOLDOUT_FAMILIES),
                                  ("per_ordering", HOLDOUT_ORDERS)):
                self.assertEqual(set(contrast[key]), set(expected))
            self.assertEqual(Fraction(contrast["lofo"][HOLDOUT_FAMILIES[-1]]["stratified"]["solve_pp"]["point"]),
                             Fraction(25, 2))
            for key in ("strict_unseen_carrier", "never_exposed_in_dev"):
                stratum = contrast["strata"][key]
                self.assertEqual(stratum["n_evals"], 1000)
                self.assertEqual(Fraction(stratum["stratified"]["solve_pp"]["point"]), 20)
        partial = {k: v for k, v in cells.items() if k[2] == "B0_Plus"}
        rep = holdout.analyze_validated_cells(specs, partial, ("B0_Plus",), HOLDOUT_ORDERS, confirmatory_eligible=True)
        self.assertFalse(rep["confirmatory_eligible"])
        self.assertIsNone(rep["gates"]["G1_system_value"])
        cells.popitem()
        with self.assertRaises(ValueError):
            holdout.analyze_validated_cells(specs, cells, HOLDOUT_ARMS, HOLDOUT_ORDERS, confirmatory_eligible=True)

    def test_exact_confirmatory_gate_boundaries(self):
        def panel():
            return {"stratified": {"solve_pp": {"point": "5", "ci95": ["1", "9"],
                                                "simultaneous_ci95": ["1/10000000", "10"]}}}

        contrasts = {
            c: dict(overall=panel(), per_family={f: panel() for f in HOLDOUT_FAMILIES},
                    per_ordering={o: panel() for o in HOLDOUT_ORDERS}, lofo={f: panel() for f in HOLDOUT_FAMILIES})
            for c in HOLDOUT_CONTRASTS
        }
        integrity, system, breadth, attribution = ("G0_integrity", "G1_system_value",
                                                   "G2_breadth_and_ordering", "G3_operator_attribution")
        keys = (integrity, system, breadth, attribution)
        self.assertEqual(holdout.confirmatory_gates(contrasts, True), dict.fromkeys(keys, True))
        self.assertEqual(holdout.confirmatory_gates({}, False),
                         {integrity: False, system: None, breadth: None, attribution: None})

        def read_stats(contrast, *path):
            for key in path:
                contrast = contrast[key]
            return contrast["stratified"]["solve_pp"]

        for comparator in ("Flat_Strong", "Flat_BridgeAssist"):
            c = contrasts["CTMR_v3_vs_" + comparator]
            point = read_stats(c, "overall")
            with patch.dict(point, point="499999999999999999999/100000000000000000000"):
                self.assertFalse(holdout.confirmatory_gates(contrasts, True)[system])
            with patch.dict(point, simultaneous_ci95=["0", "10"]):
                self.assertFalse(holdout.confirmatory_gates(contrasts, True)[system])
            h1 = read_stats(c, "per_family", HOLDOUT_FAMILIES[0])
            with patch.dict(h1, point="-1/2"):
                self.assertTrue(holdout.confirmatory_gates(contrasts, True)[breadth])
                with patch.dict(read_stats(c, "per_family", HOLDOUT_FAMILIES[1]), point="0"):
                    self.assertFalse(holdout.confirmatory_gates(contrasts, True)[breadth])
            with patch.dict(h1, point="-50000000000000000001/100000000000000000000"):
                self.assertFalse(holdout.confirmatory_gates(contrasts, True)[breadth])
            for group, member in (("lofo", HOLDOUT_FAMILIES[-1]), ("per_ordering", "perm3")):
                with patch.dict(read_stats(c, group, member), point="0"):
                    self.assertFalse(holdout.confirmatory_gates(contrasts, True)[breadth])
        for comparator in ("CTMR_v3_NoMorphism", "CTMR_v3_NoMacro"):
            with patch.dict(read_stats(contrasts["CTMR_v3_vs_" + comparator], "overall"), ci95=["0", "9"]):
                self.assertFalse(holdout.confirmatory_gates(contrasts, True)[attribution])


class UnmarkedWinnerTimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = holdout.configuration("a" * 64, workers=3, module_jobs=1)

    def check_timing(self, arm, drain, accepted, *, handoff=0.0):
        row = BreadthTests.row("clocked", "(h : 0 = Nat.zero) : 0 = Nat.zero")
        state = lean.v2.parse_lean_goals("h : 0 = Nat.zero\n⊢ 0 = Nat.zero")
        meta, extra = dict(imports=["import Init"]), ["import Init.Grind", "import Init.Omega"]
        spec = dict(module="Fixture/Clocked.lean", label="Clocked", family="Synthetic",
                    extra_imports=extra, targets=[row], orderings={"source": [0]})
        prepared = (meta, [row], "\n".join(lean.build_header(meta, extra)), [state], {}, {}, None)

        class RecordingSession(ProverV3):
            def solve_theorem(self, *args, **kwargs):
                self.ledger = super().solve_theorem(*args, **kwargs)
                return self.ledger

        session = RecordingSession(arm, meta, extra, {}, None)
        owner = session.baseline or session

        def learned_state():
            return [vars(obj) if obj is not None else None
                    for obj in (owner.scheduler, owner.lib, owner.macros)]

        before = copy.deepcopy(learned_state())
        worker = threading.local()
        now = 0.0
        completion = drain + handoff + .2
        early_failure = "exact h" if session.baseline else "simp_all"

        def verify(meta, extra, row, tactic, prior, **kwargs):
            nonlocal now
            # Each worker reports its own finish even if its thread runs last.
            # The coordinator sees the latest finish after the executor joins.
            worker.finish = {early_failure: .5, "rfl": 1.0}.get(tactic, drain)
            if worker.finish == drain:
                now = drain
            return tactic == "rfl", worker.finish * 1000, "", False, []

        def baseline_counter():
            nonlocal now, handoff
            # The first baseline clock read after the batch is its t_post.
            if now == drain and handoff:
                now += handoff
                handoff = 0.0
            return now

        updates = []
        update = type(owner.scheduler).update

        def timed_update(scheduler, action, preds, solved, **kwargs):
            nonlocal now
            update(scheduler, action, preds, solved=solved, **kwargs)
            updates.append(solved)
            if solved:
                now += .2

        replay = dict(ok=True, rc=0, has_axiom_decl=False, bad_axioms=[], timed_out=False,
                      error_tail="", replay_ms=1.0, replayed_count=int(accepted), expected_count=int(accepted))
        backend = lean.LeanVerifierBackendV3("subprocess", n_workers=self.config["workers"])
        certify = Mock(return_value=replay)
        verifier = Mock(LeanVerifierBackendV3=Mock(return_value=backend), certify_full_arm_replay=certify)
        with patch("time.perf_counter", lambda: getattr(worker, "finish", now)), \
                patch("cai_v2.prover_engine.time", Mock(perf_counter=baseline_counter)), \
                patch.object(backend, "check_tactic_verified", new=verify), \
                patch.object(type(owner.scheduler), "update", new=timed_update), \
                patch.object(runner, "ProverV3", return_value=session), \
                patch.object(runner, "lean", verifier):
            cell = runner.run_stream(spec, arm, self.config, prepared)

        ledger = session.ledger
        self.assertEqual([a.wall_at_finish_ms for a in ledger.attempts], [500, 1000, drain * 1000])
        self.assertEqual([a.tactic for a in ledger.attempts[:2]], [early_failure, "rfl"])
        self.assertEqual([a.status for a in ledger.attempts],
                         ["failed", "proved" if accepted else "late_ignored", "completed_tail"])
        self.assertIs(ledger.solved, accepted)
        self.assertIs(ledger.wall_was_bound(), not accepted)
        self.assertEqual(ledger.wall_cap_refusals, int(not accepted))
        self.assertEqual(ledger.late_ignored_count, int(not accepted))
        self.assertEqual(sum(a.status == "late_ignored" for a in ledger.attempts), int(not accepted))
        self.assertEqual(ledger.win_tactic, "rfl" if accepted else None)
        self.assertEqual(session.accepted_pairs, [(row, "rfl")] if accepted else [])
        self.assertEqual(certify.call_args.args[2], session.accepted_pairs)
        self.assertEqual(updates, [] if drain > 5 else [True])
        self.assertEqual(handoff, 0.0)
        if accepted:
            self.assertAlmostEqual(ledger.elapsed_s() * 1000, completion * 1000)
            self.assertEqual(ledger.capped_time_ms(), ledger.elapsed_s() * 1000)
        else:
            self.assertEqual(ledger.capped_time_ms(), 5000.0)
            self.assertEqual(learned_state(), before)

        cell["ordering"] = "source"
        del cell["sha256"]
        cell["sha256"] = holdout.digest(cell)
        holdout.validate_checkpoint(cell, spec, "source", arm, self.config)

    def test_unmarked_winner_drain_and_update_across_arms(self):
        for arm in ARMS:
            for drain, accepted in ((4.9, False), (5.1, False), (4.6, True)):
                with self.subTest(arm=arm, drain=drain):
                    self.check_timing(arm, drain, accepted)

    def test_baseline_charges_time_between_batch_return_and_update_timer(self):
        for handoff, accepted in ((.1, True), (.3, False)):
            with self.subTest(handoff=handoff):
                self.check_timing("B0_Plus", 4.6, accepted, handoff=handoff)


if __name__ == "__main__":
    unittest.main(verbosity=2)
