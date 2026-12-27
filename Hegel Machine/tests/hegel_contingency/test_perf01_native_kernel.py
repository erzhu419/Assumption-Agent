"""PERF-01 differential checks against the original NumPy lattice."""
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import fields, is_dataclass, replace
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import unittest
from unittest.mock import patch

import numpy as np

from hegel_contingency import _native_kernel as native, contingency_arms as arms, ipc_protocol as ipc
from hegel_contingency import lattice, overlay_screen, tree_schema
from hegel_contingency._native_kernel import get_native_backend_seal, use_lattice_backend, verify_native_backend_seal
from hegel_contingency.canonical import canonical_digest
from hegel_contingency.track_s import TrackSObservation

PROJECT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", sys.path.copy()):
    sys.path.insert(0, str(PROJECT / "scripts/hegel_contingency"))
    import run_carla_dev12_matrix as matrix


def _rear_scene():
    ego = lattice.KinematicEnvelope(
        length=4.8, width=2.1, y_min=-1.9, y_max=1.9, lane_verifier_version="actual_v1",
        psi0=.01, box_offset_x=.1, box_offset_y=-.025, box_yaw_rad=.01)
    rear = lattice.RearFollowerState(
        24., 14., 5., 1.3, ensemble=((5., 1.6), (7., .8)), evidence_delay_fn="candidate_evidence")
    return lattice.SceneGeometry(ego, lattice.CorridorObstacle(40., 43., -1., 1., 1.5, 2.), rear)


def _multi_rear_scene(buffer_m=2.):
    scene = _rear_scene()
    closer = replace(scene.rear, gap0=14., v_f=12., buffer_m=buffer_m)
    return replace(scene, additional_rears=(closer,))


class NativeParityTests(unittest.TestCase):
    def assertExact(self, actual, expected):
        """Check every policy field and pool entry, including the sign of zero."""
        self.assertIs(type(actual), type(expected))
        if isinstance(expected, np.ndarray):
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertTrue(np.array_equal(actual, expected), (actual, expected))
            if expected.dtype == np.float64:
                for a, b in zip(actual.flat, expected.flat, strict=True):
                    self.assertExact(a, b)
        elif isinstance(expected, (float, np.floating)):
            self.assertEqual(struct.pack("!d", actual), struct.pack("!d", expected))
        elif is_dataclass(expected):
            for field in fields(expected):
                self.assertExact(getattr(actual, field.name), getattr(expected, field.name))
        elif isinstance(expected, Mapping):
            self.assertExact(tuple(actual.items()), tuple(expected.items()))
        elif isinstance(expected, tuple):
            for a, b in zip(actual, expected, strict=True):
                self.assertExact(a, b)
        else:
            self.assertEqual(actual, expected)

    def compare(self, function, *args, **kwargs):
        with use_lattice_backend("python_reference"):
            expected = function(*args, **kwargs)
        with use_lattice_backend("c99_lattice_v1"):
            actual = function(*args, **kwargs)
        self.assertExact(actual, expected)
        return actual

    def test_follower_rows_history_and_delay_rounding(self):
        t = np.arange(51) * .05
        # Strided rows cross the ABI, including stopped, braking and accelerating ego.
        v = np.asfortranarray([np.zeros_like(t), np.maximum(0., 13.-7.*t), 3.+7.*t, 20.-3.*t])
        x = np.zeros_like(v)
        x[:, 1:] = np.cumsum(.05 * v[:, :-1], axis=1)
        follower = lattice.continuous_gap_follower_min_gap
        for rho, rear_v, brake, count in (
            (0., 1., 5., None), (.025, 0., 4., 0), (.125, 11., 5., 1),
            (.375, 13., 7., 9), (.115, 10., 4., 10), (4.1, 15., 7., 40),
        ):
            with self.subTest(rho=rho, history=count):
                history = None if count is None else tuple((2.*i, 17.-.15*i) for i in range(count))
                args = (4., rear_v, rho, brake, .05, history)
                batch = self.compare(follower, x, v, *args)
                for row, value in enumerate(batch):
                    isolated = self.compare(follower, x[row], v[row], *args)
                    self.assertExact(isolated, float(value))

        # The faster row must never raise the stationary row's cruise ceiling.
        batch = self.compare(follower, [[0.], [0.]], [[0.], [25.]], 130., 14., 0., .5)
        isolated = self.compare(follower, [0.], [0.], 130., 14., 0., .5)
        self.assertExact(isolated, float(batch[0]))

    def test_follower_convergence_and_tail_exhaustion(self):
        follower = lattice.continuous_gap_follower_min_gap
        self.compare(follower, [0.], [0.], -0., 0., .1, 2.)
        # Adjacent doubles straddle 1e-12. Probe gap and target independently.
        outside = 3. - 1.e-12
        inside = np.nextafter(outside, 3.)
        for edge in (inside, outside):
            for gap, rear_v in ((edge, 1.-2.e-12), (3., 1.-2.*(3.-edge))):
                with self.subTest(gap=gap, rear_v=rear_v):
                    minimum = self.compare(follower, [0.], [1.], gap, rear_v, 0., 5.)
                    if edge == inside:
                        self.assertEqual(minimum, gap)
                    else:
                        self.assertLess(minimum, gap)
        self.assertEqual(self.compare(follower, [0.], [0.], 1., 20., .05, .001), -np.inf)

    def test_float32_brake_preserves_frozen_feasibility(self):
        rear = lattice.RearFollowerState(40., 14., np.float32(7.), 1.3, buffer_m=.9467069,
                                         evidence_delay_fn="candidate_evidence")
        scene = lattice.SceneGeometry(lattice.KinematicEnvelope(),
                                      lattice.CorridorObstacle(100., 101., -1., 1.), rear)
        row = self.compare(lattice.evaluate_backward_library, scene, budget=1)[0]
        # The original NumPy 2.x brake increment is float32. NumPy 1.x
        # promotes it to float64, placing the margin on the other side of zero.
        if isinstance(rear.b_f * .05, np.float32):
            self.assertEqual(row.status, lattice.Feasibility.PHYSICALLY_INFEASIBLE)
            self.assertExact(float(row.rear_margin), -1.7835455334846984e-08)
        else:
            self.assertEqual(row.status, lattice.Feasibility.FEASIBLE)
            self.assertExact(float(row.rear_margin), 2.5248956481149776e-08)

    def test_follower_promotions_include_history_and_zero_dimensional_arrays(self):
        follower = lattice.continuous_gap_follower_min_gap
        reference = lattice._continuous_gap_follower_min_gap_python
        with use_lattice_backend("c99"), patch.object(
                lattice, "_continuous_gap_follower_min_gap_python", wraps=reference) as replay:
            args = [3., 0., .1, 2., .05]
            for index, narrow in product(range(5), (np.float32, lambda x: np.array(x, np.float32))):
                current = args.copy()
                current[index] = narrow(current[index])
                with self.subTest(index=index, scalar=type(current[index])):
                    replay.reset_mock()
                    self.assertExact(follower([0.], [0.], *current), reference([0.], [0.], *current))
                    replay.assert_called_once()
            for pair in ((np.float16(0.), 3.), (0., np.array(3., np.float32))):
                replay.reset_mock()
                history = [pair, (0., 3.)]
                self.assertExact(follower([0.], [0.], *args, iter(history)),
                                 reference([0.], [0.], *args, history))
                replay.assert_called_once()
            replay.reset_mock()
            follower([0.], [0.], 3, 0., np.float64(.1), 2., prior_history=((0, np.float64(3.)),))
            replay.assert_not_called()

    def test_signed_zero_singleton_and_duplicate_longitudinal_rows(self):
        follower = lattice.continuous_gap_follower_min_gap
        single = self.compare(follower, [0.], [0.], -0., 0., .1, 2.)
        batch = self.compare(follower, [[0.], [0.]], [[0.], [0.]], -0., 0., .1, 2.)
        # Probe the actual masked, aliased ufunc used by the frozen replay.
        for count, actual in ((1, [single]), (2, batch)):
            minimum = np.full(count, -0.)
            np.minimum(minimum, np.zeros(count), out=minimum, where=np.ones(count, bool))
            self.assertExact(np.asarray(actual), minimum)

        rear = lattice.RearFollowerState(-0., 0., 2., .1, buffer_m=0., evidence_delay_fn="candidate_evidence")
        scene = lattice.SceneGeometry(lattice.KinematicEnvelope(v0=0., pos_margin_s=0.),
                                      lattice.CorridorObstacle(100., 101., -1., 1.), rear)
        full = next(c for c in lattice.GRID_V3 if c.contract_id == "dv0/y0.4/full")
        for rolling, count in product((False, True), (1, 2)):
            with self.subTest(rolling=rolling, rows=count):
                contracts = (lattice.GRID_V3[0], full)[:count]
                rows = self.compare(lattice._evaluate_branch, scene, contracts, (0.,), None, None, 10000,
                                    rolling=rolling, conditional=True)
                gaps = np.array([r.continuous_rear_gap for r in rows])
                self.assertExact(gaps, np.array([single]) if count == 1 else batch)

    def test_invalid_follower_inputs_rejected_before_replay(self):
        for backend in ("python_reference", "c99_lattice_v1"):
            with use_lattice_backend(backend):
                for x, v, history in (
                    ([], [], None), ([[[0.]]], [[[1.]]], None), ([0., 1.], [1.], None),
                    ([0.], [-1.], None), ([np.nan], [1.], None), ([0.], [np.inf], None),
                    # Even samples too old for the queue must be validated.
                    ([0.], [1.], ((-1., 0.), (2., 1.))), ([0.], [1.], ((2., np.nan),)),
                ):
                    with self.subTest(backend=backend, x=x, v=v, history=history), self.assertRaises(ValueError):
                        lattice.continuous_gap_follower_min_gap(x, v, 1., 1., 0., 5., prior_history=history)

    def test_lane_broadcasting_heading_and_stop_masks(self):
        t = np.linspace(0., 2.5, 126)
        start = np.array([0., .25, .5, 0., 0., 0.])
        duration = np.array([2.5, 1.5, 2., 2.5, 1.5, 1.5])
        shift = np.array([0., .25, -.25, .4, -.4, .15])
        speed = np.array([13., 9., 10., 13., 8., 6.])
        dv = np.array([0., 3., 1., .5, 2., 1.])
        rows = (start, duration, 0., shift, speed, -.3, dv)
        columns = tuple(p[:, None] if isinstance(p, np.ndarray) else p for p in rows)
        intervals = t[1:] >= start[:, None] + .1
        masks = (None, True, False, shift[:, None] < 0., intervals, intervals[::-1, ::-1])
        for psi, yaw, blocked in product((0., -.05, .05), (0., .025), (False, True)):
            ego = lattice.KinematicEnvelope(
                y_min=-1.625, y_max=1.625, length=4.8, width=2.1, lane_verifier_version="actual_v1",
                psi0=psi, box_yaw_rad=yaw, box_offset_x=.12, box_offset_y=-.03, side_blocked=blocked)
            for index, mask in enumerate(masks):
                with self.subTest(psi=psi, yaw=yaw, blocked=blocked, mask=index):
                    kwargs = dict(elapsed_s=.05, stop_mask=mask)
                    expected = self.compare(lattice._lane_segment_ok, ego, t, *columns, **kwargs)
                    with use_lattice_backend("c99_lattice_v1"):
                        self.assertExact(lattice._lane_segment_ok(ego, t, *rows, **kwargs), expected)

    def test_lane_roundoff_at_adjacent_doubles(self):
        edge = 1.05 - 1.e-10  # half width plus tracking margin, less roundoff
        for radius, fits in ((np.nextafter(edge, 0.), False), (edge, True), (np.nextafter(edge, 2.), True)):
            ego = lattice.KinematicEnvelope(y_min=-radius, y_max=radius, lane_verifier_version="actual_v1")
            for mask in (None, True):
                result = self.compare(lattice._lane_segment_ok, ego, np.array([0., .5]),
                                      0., 1., 0., 0., 13., stop_mask=mask)
                self.assertEqual(result, fits)

    def test_committed_stop_angle_at_pi(self):
        contract = next(c for c in lattice.GRID_V3 if c.contract_id == "dv0/y0.4/early")
        for blocked in (True, False):
            with self.subTest(side_blocked=blocked):
                ego = lattice.KinematicEnvelope(v0=11., y_min=-10., y_max=42., psi0=3.139912239865279,
                                                lane_verifier_version="actual_v1", side_blocked=blocked)
                scene = lattice.SceneGeometry(ego, lattice.CorridorObstacle(50., 53., -1., 1.))
                self.assertIs(self.compare(lattice.committed_lane_ok, scene, contract, .2, 0.,
                                           override_s=1.), False)

    def test_lane_intermediate_boundaries_with_ample_clearance(self):
        ego = lattice.KinematicEnvelope(y_min=-30., y_max=30., lane_verifier_version="actual_v1")
        a = .5 * (1. - 1. / np.sqrt(3.))
        for critical in (a, .5, 1. - a):
            for u in (np.nextafter(critical, 0.), critical, np.nextafter(critical, 1.)):
                with self.subTest(critical=critical, endpoint=u):
                    self.compare(lattice._lane_segment_ok, ego, np.array([0., u, 1.]),
                                 0., 1., 0., .25, 12., stop_mask=True)
        # These intermediate ties require a reference replay even when
        # the lane is wide enough that the final clearance is far from zero.
        for psi, speed in ((0., np.nextafter(1., 0.)), (1.e-16, 12.)):
            with self.subTest(psi=psi, speed=speed), use_lattice_backend("c99"), patch.object(
                    lattice, "_lane_segment_ok_python", wraps=lattice._lane_segment_ok_python) as replay:
                self.assertTrue(lattice._lane_segment_ok(replace(ego, psi0=psi), np.array([0., .1]),
                                                         0., 1., 0., -.25, speed, stop_mask=True))
                replay.assert_called_once()

    def test_full_libraries_and_committed_suffixes(self):
        scene = _rear_scene()
        single = replace(scene.rear, ensemble=(), prior_history=((13., 24.),) * 30)
        cases = {
            "no rear": replace(scene, rear=None),
            "single": replace(scene, rear=single, ego=replace(scene.ego, a0=.3)),
            "ensemble": scene,
            "multiple": replace(scene, rear=single, additional_rears=(
                replace(single, gap0=27., v_f=16.), replace(single, gap0=30., v_f=19., buffer_m=3.))),
            "occluded": replace(scene, occluder=lattice.OccluderBox(27., 32.5, 2.5, 4.5),
                                obstacle=lattice.CorridorObstacle(33.5, 34.3, 4.1, 4.9, v_y=-1.5)),
            "invalid geometry": replace(scene, ego=replace(scene.ego, lane_geometry_valid=False)),
        }
        contract = next(c for c in lattice.GRID_V3 if c.contract_id == "dv3/y-0.25/early")
        options = dict(contracts=lattice.GRID_V3, conditional_recovery=True)
        for name, current in cases.items():
            with self.subTest(scene=name):
                library = self.compare(lattice.build_nested_delay_library, current, **options)
                self.assertEqual(len(library.evaluations), 1 + (len(lattice.GRID_V3)-1)*len(lattice.DELAYS))
                self.compare(lattice.recovery_lane_ok, current.ego)
                for mode in ("STOP", "YIELD_RELEASE"):
                    kwargs = dict(override_s=1.25, continuation_mode=mode, conditional_recovery=True)
                    self.compare(lattice.committed_lane_ok, current, contract, .05, 0., **kwargs)
                    self.compare(lattice.committed_rear_gap, current, contract, .05, 0., initial_y=0., **kwargs)
                    self.compare(lattice.committed_front_contact, current, contract, .05, 0., 0., **kwargs)
        self.compare(lattice.evaluate_forward_library, scene, **options)
        self.compare(lattice.compare_backward_vs_forward, scene, **options)

    def test_multi_rear_v3_matches_independent_tracks(self):
        for buffer_m, rolling in product((2., 3.), (False, True)):
            with self.subTest(buffer_m=buffer_m, rolling=rolling):
                scene = _multi_rear_scene(buffer_m)
                other, = scene.additional_rears

                # Leave one unresolved row to check that its model stays unset.
                def branch(current):
                    return lattice._evaluate_branch(
                        current, lattice.GRID_V3, lattice.DELAYS, 272, None, 10000,
                        rolling=rolling, conditional=True)

                with use_lattice_backend("python_reference"):
                    primary = branch(replace(scene, additional_rears=()))
                    secondary = branch(replace(scene, rear=other, additional_rears=()))
                actual = self.compare(branch, scene)
                for row, a, b in zip(actual, primary, secondary, strict=True):
                    expected = b if b.rear_margin < a.rear_margin else a
                    if (buffer_m == scene.rear.buffer_m and
                            expected.status != lattice.Feasibility.SEARCH_UNRESOLVED):
                        # Different followers can bind the two diagnostics.
                        analytic = min(a.analytic_rear_gap, b.analytic_rear_gap)
                        continuous = min(a.continuous_rear_gap, b.continuous_rear_gap)
                        expected = expected._replace(
                            analytic_rear_gap=analytic, continuous_rear_gap=continuous,
                            binding_rear_model="analytic" if analytic <= continuous else "continuous")
                    self.assertExact(row, expected)

    def test_multi_rear_tied_margins_keep_first_track(self):
        # Both margins are exactly zero, but only one gap is positive.
        scene = _rear_scene()
        ego = replace(scene.ego, v0=0., pos_margin_s=0.)
        contact = lattice.RearFollowerState(0., 0., 5., 0., buffer_m=0.)
        clear = replace(contact, gap0=.5, buffer_m=.5)
        options = dict(contracts=lattice.GRID_V3, budget=1, conditional_recovery=True)
        for first, second in ((clear, contact), (contact, clear)):
            with self.subTest(first=first.gap0):
                single = replace(scene, ego=ego, rear=first)
                with use_lattice_backend("python_reference"):
                    expected = lattice.evaluate_backward_library(single, **options)[0]
                multi = replace(single, additional_rears=(second,))
                actual = self.compare(lattice.evaluate_backward_library, multi, **options)[0]
                self.assertExact(actual, expected)
                self.assertEqual(actual.rear_margin, 0.)
                self.assertEqual(actual.recovery_ok, first == clear)

    def test_multi_rear_v3_libraries(self):
        for buffer_m in (2., 3.):
            with self.subTest(buffer_m=buffer_m):
                self.compare(lattice.build_nested_delay_library, _multi_rear_scene(buffer_m),
                             contracts=lattice.GRID_V3, conditional_recovery=True)

    def test_multi_rear_v3_latency(self):
        scene = _multi_rear_scene()
        samples = []
        with use_lattice_backend("c99_lattice_v1"):
            for _ in range(50):
                start = perf_counter_ns()
                lattice.build_nested_delay_library(scene, contracts=lattice.GRID_V3, conditional_recovery=True)
                samples.append((perf_counter_ns() - start) / 1e6)
        p50, p95, p99 = np.percentile(samples, (50, 95, 99))
        print(f"Multi-rear V3 (50 calls, ms) p50={p50:.3f} p95={p95:.3f} p99={p99:.3f} max={max(samples):.3f}")
        self.assertLessEqual(p95, 25.)

    def test_rear_v3_latency(self):
        scene = _rear_scene()
        self.assertEqual(len(scene.rear.realizations), 3)
        samples = []
        with use_lattice_backend("c99_lattice_v1"):
            for _ in range(50):
                start = perf_counter_ns()
                lattice.build_nested_delay_library(scene, contracts=lattice.GRID_V3, conditional_recovery=True)
                samples.append((perf_counter_ns() - start) / 1e6)
        p50, p95, p99 = np.percentile(samples, (50, 95, 99))
        print(f"Rear V3 (50 calls, ms) p50={p50:.3f} p95={p95:.3f} p99={p99:.3f} max={max(samples):.3f}")
        self.assertLessEqual(p95, 25.)


class BackendSealTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, HC_LATTICE_BACKEND="auto", HC_REQUIRE_NATIVE_BACKEND="0")
        environment.start()
        self.addCleanup(environment.stop)

    def test_loaded_artifact_and_context_identity(self):
        seal = get_native_backend_seal()
        self.assertEqual(seal["schema"], "native-backend-seal/1")
        self.assertEqual(seal["backend_id"], "c99_lattice_v1")
        self.assertEqual(seal["fallback_policy"], "auto_c99_primary")
        binary = Path(native._library()._name)
        source = PROJECT / "src/hegel_contingency/native/lattice_kernel.c"
        self.assertFalse(binary.is_relative_to(PROJECT))
        self.assertEqual(seal["native_source_sha256"], sha256(source.read_bytes()).hexdigest())
        self.assertEqual(seal["compiled_binary_sha256"], sha256(binary.read_bytes()).hexdigest())
        flags = "-O2 -fno-fast-math -ffp-contract=off -fPIC -shared -std=c99 -Wall -Wextra -Werror -lm"
        self.assertEqual(seal["compiler_flags"], flags.split())
        self.assertEqual(seal["compiler_version"], subprocess.check_output(
            ["gcc", "--version"], text=True).splitlines()[0])
        self.assertEqual(seal["numpy_abi"], np.__version__)
        self.assertEqual(seal["cpu_target"], platform.machine())
        self.assertEqual(set(seal["python_abi"]),
                         {"version", "implementation", "cache_tag", "machine", "system", "libc"})
        self.assertEqual(seal["python_abi"]["cache_tag"], sys.implementation.cache_tag)
        self.assertRegex(seal["build_config_sha256"], r"^[0-9a-f]{64}$")
        fields = seal.copy()
        self.assertEqual(fields.pop("backend_seal_digest"), canonical_digest(fields))
        verify_native_backend_seal(json.loads(json.dumps(seal)))
        with use_lattice_backend("python_reference"):
            reference = get_native_backend_seal()
            self.assertEqual(reference["backend_id"], "python_reference")
            self.assertEqual(reference["fallback_policy"], "explicit_python_reference")
            self.assertIsNone(reference["compiled_binary_sha256"])
            self.assertIsNone(reference["compiler_version"])
            self.assertEqual(reference["compiler_flags"], [])
            verify_native_backend_seal(reference)
            with self.assertRaises(ValueError):
                verify_native_backend_seal(seal)
            with self.assertRaises(ValueError):
                verify_native_backend_seal(seal, seal)
            with use_lattice_backend("c99_lattice_v1"):
                self.assertEqual(get_native_backend_seal()["fallback_policy"], "strict_fail_closed")
            self.assertEqual(get_native_backend_seal(), reference)
        self.assertEqual(get_native_backend_seal(), seal)

    def test_every_field_and_missing_artifact_fail_closed(self):
        seal = get_native_backend_seal()
        for key in seal:
            substituted = deepcopy(seal)
            if key == "compiler_flags":
                substituted[key].append("-ffast-math")
            elif key == "python_abi":
                substituted[key]["machine"] = "other"
            else:
                substituted[key] = "f"*64
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_native_backend_seal(seal, substituted)
        with self.assertRaises(ValueError):
            verify_native_backend_seal(seal, dict(seal, compiled_binary_sha256=None))
        with TemporaryDirectory() as folder, patch.dict(os.environ, HC_NATIVE_CACHE_DIR=folder):
            saved = get_native_backend_seal()
            path = Path(native._library()._name)
            path.rename(path.with_suffix(".missing"))
            with self.assertRaises(ValueError):
                verify_native_backend_seal(saved)
            with self.assertRaises(ValueError):
                verify_native_backend_seal(saved, saved)

    def test_cold_verification_never_builds_or_repairs_artifacts(self):
        probe = """
import json, sys
from unittest.mock import patch
sys.path.insert(0, sys.argv[1])
from hegel_contingency import _native_kernel as native
with patch.object(native.subprocess, 'Popen', side_effect=AssertionError('unexpected compiler')):
    try:
        native.verify_native_backend_seal(json.load(sys.stdin))
    except ValueError as exc:
        print(exc)
    else:
        print('verified')
"""
        command = [sys.executable, *(["-I"] if sys.flags.isolated else []), "-B", "-c", probe, str(PROJECT / "src")]
        with TemporaryDirectory() as folder, patch.dict(os.environ, HC_NATIVE_CACHE_DIR=folder):
            seal = get_native_backend_seal()
            binary = Path(native._library()._name)
            stamp = binary.with_name("build.json")
            original = stamp.read_bytes()

            def check(expected):
                before = {p: p.read_bytes() if p.is_file() else None for p in Path(folder).rglob("*")}
                result = subprocess.check_output(command, input=json.dumps(seal), text=True)
                self.assertEqual(result.strip(), expected)
                self.assertEqual({p: p.read_bytes() if p.is_file() else None for p in Path(folder).rglob("*")},
                                 before)

            missing = "native backend artifact missing or unbuilt"
            check("verified")
            with patch.dict(os.environ, HC_NATIVE_CACHE_DIR=str(Path(folder) / "unbuilt")):
                check(missing)
            stamp.unlink()
            check(missing)
            damaged = json.loads(original)
            damaged["config"]["compiler_flags"].append("-ffast-math")
            stamp.write_text(json.dumps(damaged))
            check(missing)
            with self.assertRaisesRegex(ValueError, missing):
                verify_native_backend_seal(seal)
            stamp.write_bytes(original)
            binary.unlink()
            check(missing)
            self.assertFalse(binary.exists())

    def test_auto_fallback_has_distinct_provenance(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, PATH=folder, HC_NATIVE_CACHE_DIR=folder):
            with self.assertWarnsRegex(RuntimeWarning, "native lattice unavailable"):
                automatic = get_native_backend_seal()
            explicit = get_native_backend_seal(backend="python_reference")
            self.assertEqual(automatic["backend_id"], "python_reference")
            self.assertEqual(automatic["fallback_policy"], "auto_fallback_python")
            self.assertEqual(explicit["fallback_policy"], "explicit_python_reference")
            self.assertNotEqual(automatic["backend_seal_digest"], explicit["backend_seal_digest"])
            with self.assertRaises(ValueError):
                verify_native_backend_seal(explicit, explicit)

    def test_prior_read_only_probe_cannot_hide_a_later_auto_fallback(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, HC_NATIVE_CACHE_DIR=folder):
            seal = get_native_backend_seal()
            with patch.dict(os.environ, PATH=folder):
                # With a verified pre-built binary in cache, cold verify and live load agree even without gcc.
                verify_native_backend_seal(seal)
                self.assertEqual(get_native_backend_seal(), seal)
            # Once the binary disappears and gcc is unavailable, a later live dispatch falls back and fails verification.
            with patch.dict(os.environ, PATH=folder):
                for path in Path(folder).glob("*/*.so"):
                    path.unlink()
                native._load.cache_clear()
                native._resolve.cache_clear()
                native._bind.cache_clear()
                native._active.clear()
                with self.assertWarns(RuntimeWarning):
                    fallback = get_native_backend_seal()
                self.assertEqual(fallback["fallback_policy"], "auto_fallback_python")
                with self.assertRaisesRegex(ValueError, "native backend seal mismatch"):
                    verify_native_backend_seal(seal, seal)

    def test_explicit_native_never_degrades_to_python(self):
        for name, required in (("c99", "0"), ("auto", "1"), ("python_reference", "1")):
            with self.subTest(name=name), TemporaryDirectory() as folder, patch.dict(
                    os.environ, PATH=folder, HC_NATIVE_CACHE_DIR=folder,
                    HC_LATTICE_BACKEND=name, HC_REQUIRE_NATIVE_BACKEND=required):
                with self.assertRaises(RuntimeError):
                    get_native_backend_seal()
                with self.assertRaises(RuntimeError):
                    lattice.continuous_gap_follower_min_gap([0.], [0.], 10., 0., .1, 5.)
        with TemporaryDirectory() as folder, patch.dict(
                os.environ, HC_NATIVE_CACHE_DIR=folder, HC_LATTICE_BACKEND="c99"):
            with patch.object(native.ct, "CDLL", side_effect=OSError("unloadable binary")):
                with self.assertRaises(RuntimeError):
                    get_native_backend_seal()

    def test_concurrent_build_and_cli_seal(self):
        with TemporaryDirectory() as folder:
            env = dict(os.environ, HC_NATIVE_CACHE_DIR=folder, PYTHONPATH=str(PROJECT / "src"),
                       HC_LATTICE_BACKEND="c99")
            command = [sys.executable, "-m", "hegel_contingency._native_kernel"]
            workers = [subprocess.Popen([*command, "build"], env=env, stdout=subprocess.PIPE)
                       for _ in range(4)]
            outputs = [worker.communicate(timeout=60)[0] for worker in workers]
            self.assertEqual([w.returncode for w in workers], [0]*4)
            seal = json.loads(subprocess.check_output([*command, "seal"], env=env))
            self.assertEqual([json.loads(value) for value in outputs], [seal]*4)
            binary, = Path(folder).rglob("*.so")
            self.assertEqual(binary.name, "libhegel_lattice_kernel.so")
            self.assertEqual(sha256(binary.read_bytes()).hexdigest(), seal["compiled_binary_sha256"])

    def test_policy_preflight_and_v3_dependency_digest(self):
        manifest = matrix.policy_seal("B0", {})
        seal = get_native_backend_seal()
        self.assertEqual(manifest["native_backend"], seal)
        self.assertEqual(manifest["sources"]["native/lattice_kernel.c"], seal["native_source_sha256"])
        self.assertEqual(manifest["sources"], overlay_screen.source_hashes_at(PROJECT, None))
        digest = overlay_screen.compute_runtime_dependency_digest_v3(PROJECT)
        with use_lattice_backend("python_reference"):
            self.assertNotEqual(overlay_screen.compute_runtime_dependency_digest_v3(PROJECT), digest)
        for key in ("expected_native_backend", "native_backend_seal"):
            registration = {key: dict(seal, compiled_binary_sha256="0"*64)}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "native backend"):
                matrix._preflight_seals([], "discover", None, registration)

    def test_isolated_worker_reset_attests_the_backend_used_for_each_manifest(self):
        config = dict(arm="B5")
        with TemporaryDirectory() as folder, patch.dict(os.environ, HOME=folder, HC_NATIVE_CACHE_DIR=folder):
            for name, required, policy in (("auto", "1", "strict_fail_closed"),
                                           ("python_reference", "0", "explicit_python_reference")):
                with self.subTest(backend=name), patch.dict(
                        os.environ, HC_LATTICE_BACKEND=name, HC_REQUIRE_NATIVE_BACKEND=required):
                    run = dict(config=config)
                    with ipc.WorkerProcessClient(sys.executable, matrix.WORKER_SCRIPT) as worker:
                        matrix._reset_policy(worker, run, "contingency", config)
                    attested = run["native_backend"]
                    self.assertNotIn("HOME", ipc.worker_environment())
                    self.assertEqual(ipc.worker_environment()["HC_NATIVE_CACHE_DIR"], folder)
                    self.assertEqual(attested["fallback_policy"], policy)
                    if required == "1":
                        binary, = Path(folder).glob("*/*.so")
                        self.assertEqual(sha256(binary.read_bytes()).hexdigest(), attested["compiled_binary_sha256"])
                    manifest = matrix.policy_seal("B5", config, worker_python=sys.executable)
                    self.assertEqual(manifest["native_backend"], attested)
                    self.assertTrue(matrix._recorded_seal("B5", run, manifest).digest())
                    with ipc.WorkerProcessClient(sys.executable) as worker:
                        ack = worker.request(dict(cmd="reset", episode_id="track", mode="contingency", config={}))
                    self.assertEqual(ack["native_backend"], attested)
                    missing = run.copy()
                    del missing["native_backend"]
                    mismatch = dict(run, native_backend=dict(attested, numpy_abi="other"))
                    for invalid in (missing, mismatch):
                        with self.assertRaisesRegex(ValueError, "worker native_backend disagrees with policy manifest"):
                            matrix._recorded_seal("B5", invalid, manifest)
                    archived = manifest.copy()
                    del archived["native_backend"]
                    archived["sources"] = {
                        k: v for k, v in archived["sources"].items()
                        if k not in ("_native_kernel.py", "native/lattice_kernel.c")
                    }
                    self.assertTrue(matrix._recorded_seal("B5", missing, archived).digest())

    def test_unpinned_preflight_checks_every_plan_and_seal_digest(self):
        config = dict(arm="B5")
        manifest = matrix.policy_seal("B5", config)
        plan = ("B5", config, manifest)
        matrix._preflight_seals([plan], "discover", None)
        missing = manifest.copy()
        del missing["native_backend"]
        with self.assertRaisesRegex(ValueError, "missing native_backend in plan seal"):
            matrix._preflight_seals([plan, ("B5", config, missing)], "discover", None)
        for key in ("compiled_binary_sha256", "native_source_sha256", "compiler_flags",
                    "python_abi", "numpy_abi", "backend_seal_digest"):
            forged = deepcopy(manifest)
            seal = forged["native_backend"]
            if key == "compiler_flags":
                seal[key].append("-ffast-math")
            elif key == "python_abi":
                seal[key]["machine"] = "other"
            else:
                seal[key] = "0" * 64
            # Also challenge the live comparison with a coherent outer digest.
            if key != "backend_seal_digest":
                del seal["backend_seal_digest"]
                seal["backend_seal_digest"] = canonical_digest(seal)
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "native backend"):
                matrix._preflight_seals([plan, ("B5", config, forged)], "discover", None)

    def test_isolated_preflight_rejects_inactive_backend_without_registration(self):
        config = dict(arm="B5")
        manifest = matrix.policy_seal("B5", config, worker_python=sys.executable)
        self.assertEqual(manifest["native_backend"]["backend_id"], "c99_lattice_v1")
        request = dict(plans=[("B5", config, manifest)], partition="discover", manifest_digest=None)
        command = [sys.executable, "-I", "-B", matrix.__file__, "--verify-overlay-preflight"]
        for name in ("auto", "python_reference"):
            with self.subTest(backend=name):
                result = subprocess.run(command, input=ipc.encode_msg(request), text=True, capture_output=True,
                                        env=dict(ipc.worker_environment(), HC_LATTICE_BACKEND=name))
                if name == "auto":
                    self.assertEqual(result.returncode, 0, result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("native backend seal mismatch", result.stderr)

    def test_round2_audit_reproducers_numpy_promotion_signed_zero_and_stripped_manifest(self):
        # 1. box_yaw_rad=np.float32(.1) lane promotion parity
        c = next(q for q in lattice.GRID_V3 if q.contract_id == "dv0/y0.4/early")
        s_yaw = lattice.SceneGeometry(
            lattice.KinematicEnvelope(v0=11., y_min=-1.9, y_max=1.72870017,
                                      box_yaw_rad=np.float32(.1), lane_verifier_version="actual_v1"),
            lattice.CorridorObstacle(50., 53., -1., 1.),
        )
        with use_lattice_backend("python_reference"):
            py_yaw = lattice.evaluate_backward_library(s_yaw, (lattice.GRID[0], c), (0.,))[1]
        with use_lattice_backend("c99_lattice_v1"):
            c_yaw = lattice.evaluate_backward_library(s_yaw, (lattice.GRID[0], c), (0.,))[1]
        self.assertEqual(c_yaw, py_yaw)
        self.assertEqual(c_yaw.status, lattice.Feasibility.PHYSICALLY_INFEASIBLE)

        # 2. recovery_duration_s=np.float32(1.3) recovery parity
        e_rec = lattice.KinematicEnvelope(v0=11., y0=.3, y_min=-1.9, y_max=1.37377956,
                                          recovery_duration_s=np.float32(1.3),
                                          lane_verifier_version="actual_v1")
        with use_lattice_backend("python_reference"):
            py_rec = lattice.recovery_lane_ok(e_rec)
        with use_lattice_backend("c99_lattice_v1"):
            c_rec = lattice.recovery_lane_ok(e_rec)
        self.assertEqual(c_rec, py_rec)

        # 3. np.uint8(7) follower brake promotion parity
        s_u8 = lattice.SceneGeometry(
            lattice.KinematicEnvelope(),
            lattice.CorridorObstacle(100., 101., -1., 1.),
            lattice.RearFollowerState(40., 14., np.uint8(7), 1.3, buffer_m=.9467069,
                                      evidence_delay_fn="candidate_evidence"),
        )
        with use_lattice_backend("python_reference"):
            py_u8 = lattice.evaluate_backward_library(s_u8, budget=1)[0]
        with use_lattice_backend("c99_lattice_v1"):
            c_u8 = lattice.evaluate_backward_library(s_u8, budget=1)[0]
        self.assertEqual(c_u8, py_u8)
        self.assertEqual(c_u8.status, lattice.Feasibility.PHYSICALLY_INFEASIBLE)

        # 4. Signed-zero analytic minimum parity (NumPy 1.21.5 + 2.x, single + ensemble + rolling)
        for ens in ((), ((4., 2.),)):
            s_sz = lattice.SceneGeometry(
                lattice.KinematicEnvelope(v0=2., a0=.5, rho=1., max_decel=5., pos_margin_s=0.),
                lattice.CorridorObstacle(100., 101., -1., 1.),
                lattice.RearFollowerState(-0., 1., 4., 2.75, buffer_m=0., ensemble=ens),
            )
            for cond in (False, True):
                with use_lattice_backend("python_reference"):
                    py_sz = lattice.evaluate_backward_library(s_sz, budget=1, conditional_recovery=cond)[0]
                with use_lattice_backend("c99_lattice_v1"):
                    c_sz = lattice.evaluate_backward_library(s_sz, budget=1, conditional_recovery=cond)[0]
                bits = lambda row: tuple(struct.pack("!d", v) if isinstance(v, float) else v for v in row)
                self.assertEqual(bits(c_sz), bits(py_sz))

        # 5. Stripped, null, or non-dict sources rejected in _recorded_seal and _preflight_seals
        config = dict(arm="B5")
        manifest = matrix.policy_seal("B5", config)
        run = dict(config=config, prior_sha256=None, settings_digest=arms.UnifiedContingencyExecutor("B5").settings_digest)
        for bad_manifest, bad_run, msg in (
            ({k: v for k, v in manifest.items() if k != "native_backend"}, run, "worker native_backend disagrees"),
            ({**manifest, "native_backend": None}, {**run, "native_backend": None}, "worker native_backend disagrees"),
            ({k: v for k, v in manifest.items() if k != "native_backend"} | {"sources": ["_native_kernel.py", "native/lattice_kernel.c"]}, run, "invalid policy manifest sources"),
        ):
            with self.assertRaisesRegex(ValueError, msg):
                matrix._recorded_seal("B5", bad_run, bad_manifest)
        # 6. Pre-built cached binary AND missing-binary auto-fallback agree between live dispatch and cold preflight without gcc
        with TemporaryDirectory() as folder, patch.dict(os.environ, HC_NATIVE_CACHE_DIR=folder):
            built = native.get_native_backend_seal(backend="c99_lattice_v1")
            self.assertEqual(built["backend_id"], "c99_lattice_v1")
            no_gcc_env = dict(ipc.worker_environment(), PATH="", HC_NATIVE_CACHE_DIR=folder)
            worker_built = matrix.policy_seal("B5", config, worker_python=sys.executable)
            req_ok = dict(plans=[("B5", config, worker_built)], partition="discover", manifest_digest=None)
            res_ok = subprocess.run([sys.executable, "-I", "-B", matrix.__file__, "--verify-overlay-preflight"],
                                    input=ipc.encode_msg(req_ok), text=True, capture_output=True, env=no_gcc_env)
            self.assertEqual(res_ok.returncode, 0, res_ok.stderr)
            # Remove binary with gcc absent: live auto dispatch and cold preflight both agree on auto_fallback_python
            for path in Path(folder).glob("*/*.so"):
                path.unlink()
            with patch.dict(os.environ, PATH="", HC_NATIVE_CACHE_DIR=folder,
                            HEGEL_CODE_COMMIT=manifest["code_commit"]):
                fb_manifest = matrix.policy_seal("B5", config, worker_python=sys.executable)
            self.assertEqual(fb_manifest["native_backend"]["fallback_policy"], "auto_fallback_python")
            req_fb = dict(plans=[("B5", config, fb_manifest)], partition="discover", manifest_digest=None)
            res_fb = subprocess.run([sys.executable, "-I", "-B", matrix.__file__, "--verify-overlay-preflight"],
                                    input=ipc.encode_msg(req_fb), text=True, capture_output=True, env=no_gcc_env)
            self.assertEqual(res_fb.returncode, 0, res_fb.stderr)
            res_stale = subprocess.run([sys.executable, "-I", "-B", matrix.__file__, "--verify-overlay-preflight"],
                                       input=ipc.encode_msg(req_ok), text=True, capture_output=True, env=no_gcc_env)
            self.assertNotEqual(res_stale.returncode, 0)
        stripped = {k: v for k, v in manifest.items() if k != "native_backend"}
        with self.assertRaisesRegex(ValueError, "missing native_backend"):
            matrix._preflight_seals([("B5", config, stripped)], "discover", None)
        # Even a historical v2 commit without native_backend must fail preflight if HC_REQUIRE_NATIVE_BACKEND=1
        hist = dict(stripped, code_commit="693b47ce7c0f3561c8d59f8a45c72bae1812921e",
                    sources={k: v for k, v in stripped["sources"].items()
                             if k not in ("_native_kernel.py", "native/lattice_kernel.c")})
        with patch.dict(os.environ, HC_REQUIRE_NATIVE_BACKEND="1"):
            with self.assertRaisesRegex(ValueError, "missing native_backend"):
                matrix._preflight_seals([("B5", config, hist)], "discover", None)


def _rear_observation():
    ego = dict(speed_mps=13., accel_mps2=0., yaw_rad=0., lateral_offset_m=0., speed_limit_mps=13.,
               curvature_inv_m=0., red_light_stop_dist_m=None, lane_width_m=3.25,
               left_boundary_m=-1.625, right_boundary_m=1.625, relative_heading_rad=.02,
               ego_half_length_m=2.4, ego_half_width_m=1.05, ego_box_offset_x_m=.12,
               ego_box_offset_y_m=-.03, ego_box_yaw_rad=.01, geometry_source="map", geometry_valid=True)
    front = [dict(kind="occluder", gap_m=25., lateral_m=3.5, speed_mps=0.)]
    rear = [dict(kind="vehicle", gap_m=18., speed_mps=14., lateral_m=0.)]
    return TrackSObservation.from_step(ipc.make_step(0, ego, front, rear, [], [[10., 0.]], []))


class JoinedTimingTests(unittest.TestCase):
    def test_joined_step_has_identical_settings_and_receipt(self):
        with TemporaryDirectory() as folder:
            tree = Path(folder) / "tree.json"
            tree.write_text(json.dumps(tree_schema.EMPTY_TREE))
            config = dict(library_version="v3", lane_verifier_version="actual_v1", tree_json_path=tree,
                          monitor_version="predictive_v1", follower_tail=True)
            plain, timed = (arms.UnifiedContingencyExecutor("HEGEL_TREE", **config) for _ in range(2))
        args = _rear_observation(), arms.Command(0., 0., 0.)
        with patch.object(arms, "perf_counter_ns", side_effect=AssertionError("unexpected timer")):
            receipt = plain.evaluate(*args)
        self.assertIsNone(plain.last_step_timing)
        timed.enable_step_timing(True)
        self.assertEqual(timed.settings_digest, plain.settings_digest)
        self.assertEqual(timed.settings, plain.settings)
        self.assertEqual(timed.evaluate(*args), receipt)
        self.assertEqual(timed.telemetry(), plain.telemetry())
        timing = timed.last_step_timing
        phases = ("tree_route_ms", "library_ms", "monitor_ms")
        self.assertEqual(set(timing), {*phases, "total_step_ms"})
        self.assertTrue(all(timing[key] > 0. for key in phases))
        self.assertLessEqual(sum(timing[key] for key in phases), timing["total_step_ms"])
        timed.enable_step_timing(False)
        self.assertIsNone(timed.last_step_timing)
        self.assertEqual(timed.settings_digest, plain.settings_digest)
