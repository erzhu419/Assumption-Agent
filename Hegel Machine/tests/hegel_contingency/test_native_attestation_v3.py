"""Offline native identity checks with an isolated disposable build cache."""
from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from hegel_contingency import _native_kernel, overlay_screen
from hegel_contingency.canonical import canonical_digest
from hegel_contingency.native_attestation_v3 import (
    compute_runtime_dependency_digest_v3, get_native_backend_seal,
)

PROJECT = overlay_screen.PROJECT


class NativeAttestationV3Tests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        environment = patch.dict(os.environ, HC_NATIVE_CACHE_DIR=folder.name,
                                 HC_LATTICE_BACKEND="c99_lattice_v1", HC_REQUIRE_NATIVE_BACKEND="1")
        environment.start()
        self.addCleanup(environment.stop)

    def test_compiled_digest_matches_perf01_and_binds_fallback_policy(self):
        pin = _native_kernel.get_native_backend_seal()
        self.assertEqual(get_native_backend_seal(), pin)
        digest = compute_runtime_dependency_digest_v3(PROJECT, expected_native_backend=pin)
        self.assertEqual(digest, overlay_screen.compute_runtime_dependency_digest_v3(PROJECT))
        for backend, required in (("auto", "0"), ("auto", "1"), ("c99", "1"), ("c99_lattice_v1", "0")):
            with (self.subTest(backend=backend, required=required),
                  patch.dict(os.environ, HC_LATTICE_BACKEND=backend, HC_REQUIRE_NATIVE_BACKEND=required),
                  self.assertRaisesRegex(ValueError, "mandatory strict dispatch")):
                compute_runtime_dependency_digest_v3(PROJECT, expected_native_backend=pin)
        for field in (dict(fallback_policy="auto_c99_primary"), dict(fallback_allowed=True)):
            with (patch.object(_native_kernel, "get_native_backend_seal", return_value=dict(pin, **field)),
                  self.assertRaisesRegex(ValueError, "active C99")):
                get_native_backend_seal()

    def test_online_loop_bytes_affect_v3_only(self):
        pin = _native_kernel.get_native_backend_seal()
        digest = compute_runtime_dependency_digest_v3(PROJECT, expected_native_backend=pin)
        relative = "scripts/hegel_contingency/run_v4_online_hegel_loop.py"
        sources = overlay_screen.source_hashes_at(PROJECT, None)
        self.assertNotIn(Path(relative).name, sources)
        self.assertNotIn(relative, sources)
        with TemporaryDirectory() as folder, patch.object(overlay_screen, "source_hashes_at", return_value=sources):
            loop = Path(folder) / relative
            loop.parent.mkdir(parents=True)
            raw = (PROJECT / relative).read_bytes()
            loop.write_bytes(raw)
            self.assertEqual(compute_runtime_dependency_digest_v3(folder), digest)
            loop.write_bytes(raw + b"\n")
            changed = compute_runtime_dependency_digest_v3(folder)
            self.assertNotEqual(changed, digest)
            self.assertEqual(overlay_screen.compute_runtime_dependency_digest_v3(folder), changed)

    @patch.dict(os.environ, HC_LATTICE_BACKEND="auto", HC_REQUIRE_NATIVE_BACKEND="0")
    def test_python_dispatch_is_inadmissible_even_when_accurately_attested(self):
        with _native_kernel.use_lattice_backend("python_reference"):
            pin = _native_kernel.get_native_backend_seal()
            with self.assertRaisesRegex(ValueError, "active C99"):
                compute_runtime_dependency_digest_v3(PROJECT, expected_native_backend=pin)
        with patch.dict(os.environ, PATH=""):
            with self.assertWarns(RuntimeWarning):
                fallback = _native_kernel.get_native_backend_seal()
            self.assertEqual(fallback["fallback_policy"], "auto_fallback_python")
            with self.assertRaisesRegex(ValueError, "active C99"):
                compute_runtime_dependency_digest_v3(PROJECT, expected_native_backend=fallback)

    def test_validation_never_builds_or_repairs_the_registered_artifact(self):
        with patch.object(_native_kernel, "_build", side_effect=AssertionError("unexpected build")):
            with self.assertRaisesRegex(ValueError, "native backend unavailable"):
                compute_runtime_dependency_digest_v3(PROJECT)
        pin = _native_kernel.get_native_backend_seal()
        binary = Path(_native_kernel._library()._name)
        binary.rename(binary.with_suffix(".missing"))
        with self.assertRaisesRegex(ValueError, "native backend unavailable"):
            compute_runtime_dependency_digest_v3(PROJECT, expected_native_backend=pin)
        self.assertFalse(binary.exists())

    def test_rehashed_substitutions_and_missing_pins_fail(self):
        pin = _native_kernel.get_native_backend_seal()
        for field in ("native_source_sha256", "compiled_binary_sha256", "compiler_version",
                      "compiler_flags", "python_abi", "numpy_abi", "cpu_target", "backend_id"):
            altered = deepcopy(pin)
            altered[field] = "0" * 64
            del altered["backend_seal_digest"]
            altered["backend_seal_digest"] = canonical_digest(altered)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "native backend seal mismatch"):
                compute_runtime_dependency_digest_v3(PROJECT, expected_native_backend=altered)
        with self.assertRaisesRegex(ValueError, "native backend seal mismatch"):
            compute_runtime_dependency_digest_v3(PROJECT, expected_native_backend=None)

    def test_registered_package_and_loaded_binary_must_have_the_same_sources(self):
        pin = _native_kernel.get_native_backend_seal()
        sources = overlay_screen.source_hashes_at(PROJECT, None)
        sources["native/lattice_kernel.c"] = "f" * 64
        with patch.object(overlay_screen, "source_hashes_at", return_value=sources):
            with self.assertRaisesRegex(ValueError, "native backend source mismatch"):
                compute_runtime_dependency_digest_v3(PROJECT, expected_native_backend=pin)
            del sources["native/lattice_kernel.c"]
            with self.assertRaisesRegex(ValueError, "missing v3 native backend sources"):
                compute_runtime_dependency_digest_v3(PROJECT, expected_native_backend=pin)
