"""Exercise the release gate and independently reprice disposable v1 receipts."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE.parent))

from exit2_audit_toolkit import mcfg_archive_audit as audit
from exit2_audit_toolkit.mcfg_diagnostics import independent_verifier as verifier

BUNDLE = PACKAGE / "data" / "mcfg_diagnostics_v1"
TAR = BUNDLE / "archive_v1.tar.gz"


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


class ReleaseChecks(unittest.TestCase):
    def test_missing_or_conflicting_bundle_and_missing_verifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp) / PACKAGE.name
            shutil.copytree(PACKAGE, package, ignore=shutil.ignore_patterns(
                TAR.name, "independent_verifier.py", "__pycache__", "*.pyc"))
            directory = package / "data" / BUNDLE.name
            output = Path(tmp) / "results"
            command = [sys.executable, "-I", "-B", "-W", "error", str(package), "run", "--out", str(output)]

            def failure(code):
                result = subprocess.run(command, capture_output=True, text=True, timeout=15)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(code, result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertFalse(output.exists())

            failure("MISSING_ARCHIVE")
            shutil.copyfile(TAR, directory / TAR.name)
            failure("MISSING_VERIFIER")
            source = PACKAGE / "mcfg_diagnostics" / "independent_verifier.py"
            shutil.copyfile(source, package / "mcfg_diagnostics" / source.name)
            (directory / "archive_v1").mkdir()
            failure("CONFLICTING_RAW_ARCHIVE")
            command.append("--dev-allow-unbundled")
            failure("CONFLICTING_RAW_ARCHIVE")

    def test_development_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp) / PACKAGE.name
            shutil.copytree(PACKAGE, package, ignore=shutil.ignore_patterns(TAR.name))
            output = Path(tmp) / "dev"
            subprocess.run([sys.executable, "-I", "-B", "-W", "error", str(package), "run",
                            "--dev-allow-unbundled", "--out", str(output)],
                           check=True, capture_output=True, timeout=15)
            report = json.loads((output / "audit_report.json").read_bytes())
            self.assertEqual(report["mcfg_diagnostics_replay"],
                             dict(status="DEV_UNBUNDLED", verified=False, reason="MISSING_ARCHIVE"))

    def test_tar_digest_precedes_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / TAR.name
            archive.write_bytes(b"invalid")
            with self.assertRaisesRegex(audit.ArchiveAuditError, "ARCHIVE_SHA256_MISMATCH"):
                audit._safe_extract_archive_tar(archive, Path(tmp))
            self.assertFalse((Path(tmp) / "archive_v1").exists())

    def test_unsafe_tar_members(self):
        for name, kind in (
            ("archive_v1/link", tarfile.SYMTYPE), ("archive_v1/link", tarfile.LNKTYPE),
            ("archive_v1/fifo", tarfile.FIFOTYPE), ("/archive_v1/file", tarfile.REGTYPE),
            ("archive_v1/../file", tarfile.REGTYPE), ("other/file", tarfile.REGTYPE),
        ):
            with self.subTest(name=name, kind=kind), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / TAR.name
                with tarfile.open(path, "w:gz") as archive:
                    member = tarfile.TarInfo(name)
                    member.type = kind
                    archive.addfile(member)
                with patch.object(audit, "ARCHIVE_V1_TAR_SHA256", sha256(path.read_bytes()).hexdigest()):
                    with self.assertRaisesRegex(audit.ArchiveAuditError, "UNSAFE_TAR"):
                        audit._safe_extract_archive_tar(path, Path(tmp))


class ExtractedChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = audit._safe_extract_archive_tar(TAR, Path(tmp.name))
        cls.samples = {}
        with (cls.root / "outcome_ledger.json").open("rb") as stream:
            for i, line in enumerate(stream):
                if i in (2, 104, 105, 146, 147):
                    record = json.loads(line[:-2])
                    cls.samples[record["case_id"]] = i, record

    @contextmanager
    def modified_ledger(self, record):
        # Stream a fresh copy, including the editable index, leaving all
        # unrelated receipts and the stored verification report intact.
        ledger, index = self.root / "outcome_ledger.json", self.root / "archive_manifest_sha256.json"
        original = ledger.rename(self.root.parent / ledger.name)
        old_index = index.read_bytes()
        row, _ = self.samples[record["case_id"]]
        try:
            digest = sha256()
            with original.open("rb") as source, ledger.open("wb") as out:
                for i, line in enumerate(source):
                    if i == row:
                        line = encode(record) + b",\n"
                    digest.update(line)
                    out.write(line)
            hashes = json.loads(old_index)
            hashes[ledger.name] = digest.hexdigest()
            index.write_bytes(encode(hashes))
            yield
        finally:
            original.replace(ledger)
            index.write_bytes(old_index)

    def test_repriced_omissions(self):
        for case, pos, phase, count in (
            ("hard_c40-G1", 1, "inspection", 10), ("mod2-A", 1, "inspection", 10),
            ("mod2-A", 149, "search", 15), ("mod2-A", 1461, "construction", 3),
        ):
            with self.subTest(case=case, phase=phase):
                _, original = self.samples[case]
                tape = original["op_tape"].copy()
                self.assertEqual((tape[pos][0], tape[pos][3]), (phase, count))
                tape[pos] = tape[pos][:3] + [count-1]
                totals = original["invoice_1_by_phase"].copy()
                totals[phase] -= 1
                changed = dict(original, op_tape=tape, op_tape_sha256=sha256(encode(tape)).hexdigest(),
                               invoice_1_by_phase=totals, invoice_1_total_units=sum(totals.values()))
                self.assertEqual(changed["invoice_1_total_units"], 24820 if case == "hard_c40-G1" else 49917)
                replay, code = (([], "STRUCTURAL_PREFIX_MISMATCH") if phase == "inspection"
                                else ([case], "DETERMINISTIC_TAPE_MISMATCH"))
                with self.modified_ledger(changed):
                    with self.assertRaisesRegex(audit.ArchiveAuditError, code):
                        audit.audit_extracted_archive(self.root, require_pinned_receipts=False,
                                                      verify_dispatcher_replay_ids=replay)
                    with self.assertRaisesRegex(audit.ArchiveAuditError, "PINNED_SHA256_MISMATCH outcome_ledger"):
                        audit.audit_extracted_archive(self.root)

    def test_forged_invalid_certificate(self):
        _, original = self.samples["mod2-B"]
        self.assertEqual(original["verdict"], "BUDGET_EXHAUSTED")
        forged = dict(original, verdict="INVALID_CERTIFICATE", cap_binding_reason=None)
        with self.modified_ledger(forged):
            with self.assertRaisesRegex(audit.ArchiveAuditError, "INVALID_CERTIFICATE_WITHOUT_EVIDENCE"):
                audit.audit_extracted_archive(self.root, require_pinned_receipts=False,
                                              verify_dispatcher_replay_ids=[])

    def test_genuinely_rejected_proof_required(self):
        _, record = self.samples["hard_c40-G1"]
        x = json.loads((self.root / "inputs/hard_c40-G1.json").read_bytes())
        proof = encode(record["proof_payload"])
        evidence = dict(verdict="UNSAT", proof_bytes=proof.decode(), proof_bytes_sha256=sha256(proof).hexdigest())
        candidate = dict(record, rejected_proof=evidence)
        with self.assertRaisesRegex(audit.ArchiveAuditError, "REJECTED_PROOF_IS_VALID"):
            audit._rejected_proof(x, candidate, verifier)
        invalid = json.loads(proof)
        invalid[-1][2][-1] = 0
        evidence.update(proof_bytes=encode(invalid).decode(), proof_bytes_sha256=sha256(encode(invalid)).hexdigest())
        self.assertEqual(audit._rejected_proof(x, candidate, verifier), ("UNSAT", invalid))

    def test_tampered_report(self):
        path = self.root / "verification_report.json"
        original = path.read_bytes()
        self.addCleanup(path.write_bytes, original)
        report = json.loads(original)
        report["records"][-1]["invoice_2_total_units"] -= 1
        path.write_bytes(encode(report))
        with self.assertRaisesRegex(audit.ArchiveAuditError, "PINNED_SHA256_MISMATCH verification_report"):
            audit.audit_extracted_archive(self.root)
        with self.assertRaisesRegex(audit.ArchiveAuditError, "VERIFICATION_REPORT_MISMATCH"):
            audit.audit_extracted_archive(self.root, require_pinned_receipts=False,
                                          verify_dispatcher_replay_ids=[])

    def test_selection_ownership_and_proof_index(self):
        _, record = self.samples["hard_c40-G1"]
        data = (self.root / "inputs/hard_c40-G1.json").read_bytes()
        for phase, offset, code in (("search", 0, "ROUTE_SELECTION_MISMATCH"),
                                   ("cnf", 1, "DUPLICATE_CNF"),
                                   ("emission", -1, "PROOF_INDEX_BUILD")):
            with self.subTest(phase=phase):
                tape = record["op_tape"].copy()
                pos = next(i for i, e in enumerate(tape) if e[0] == phase) + offset
                tape[pos] = tape[pos][:2] + ["verifier_call", 1]
                with self.assertRaisesRegex(audit.ArchiveAuditError, code):
                    audit._audit_record(data, dict(record, op_tape=tape), verifier, False)

    def test_shared_scope_prefix(self):
        # The second split table repeats one ban, then contributes a new one.
        x = dict(option_domains=[2] * 4, hard_tables=[
            dict(scope=[1, 0], forbidden_tuples=[[0, 0]]),
            dict(scope=[1, 0], forbidden_tuples=[[0, 0], [1, 1]])])
        debits = list(audit._structural_debits(x))
        binary = [("tuple_inspect", 4), ("index_op", 4), ("param_op", 7), ("index_op", 2)]
        position = [("index_op", 3), ("param_op", 9)]
        lookup = [("tuple_inspect", 1), ("index_op", 1)]
        insert = lookup + [("index_op", 1)]
        self.assertEqual(debits, [("tuple_inspect", 6), ("index_op", 20), ("param_op", 26)]
                         + binary + [("index_op", 4)] + binary + [("index_op", 4)]
                         + position + insert + position + lookup + insert + [("param_op", 4)])

    def test_deterministic_receipt_fields(self):
        case = "mod4_13x192_exclusion"
        _, record = self.samples[case]
        data = (self.root / "inputs" / f"{case}.json").read_bytes()
        self.assertTrue(audit.verify_deterministic_tape_equivalence(data, record))
        for field, wrong in (("verdict", "SAT"), ("cap_binding_reason", None), ("route_trace", []),
                             ("proof_bytes_sha256", "0" * 64), ("invoice_1_total_units", 644)):
            with self.subTest(field=field):
                with self.assertRaisesRegex(audit.ArchiveAuditError, f"DETERMINISTIC_RECEIPT_MISMATCH .*{field}"):
                    audit.verify_deterministic_tape_equivalence(data, dict(record, **{field: wrong}))

    def test_refusal_arithmetic(self):
        for case in ("mod4_13x192_exclusion", "mod4_14x192_exclusion"):
            _, record = self.samples[case]
            data = (self.root / "inputs" / f"{case}.json").read_bytes()
            reason = dict(record["cap_binding_reason"], entry_units=50000)
            with self.assertRaisesRegex(audit.ArchiveAuditError, "FLOOR_REFUSAL_MISMATCH"):
                audit._check_refusal(data, dict(record, cap_binding_reason=reason), verifier)
        _, record = self.samples["mod2-B"]
        data = (self.root / "inputs/mod2-B.json").read_bytes()
        with self.assertRaisesRegex(audit.ArchiveAuditError, "UNIT_REFUSAL_MISMATCH"):
            audit._check_refusal(data, dict(record, invoice_1_total_units=49999), verifier)
        reason = dict(record["cap_binding_reason"], reason="symbol_cap", refused_op="proof_symbol")
        candidate = dict(record, cap_binding_reason=reason, symbols_spent=16384)
        audit._check_refusal(data, candidate, verifier)
        with self.assertRaisesRegex(audit.ArchiveAuditError, "UNIT_REFUSAL_MISMATCH"):
            audit._check_refusal(data, dict(candidate, symbols_spent=16383), verifier)


if __name__ == "__main__":
    unittest.main()
