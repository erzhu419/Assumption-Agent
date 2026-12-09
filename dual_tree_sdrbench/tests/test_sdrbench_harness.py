"""Offline unit tests for Round 8 SDRBench lossless predictor codec, mutants, and T- certificates."""

import ctypes
import numpy as np
import pytest

from dual_tree_sdrbench.codec_wrapper import (
    BACKEND_RES_ZSTD,
    BACKEND_XOR_PACK,
    PREDICTOR_NAMES,
    decode_tiled_archive,
    encode_tiled_archive,
    iter_tile_coords,
    roundtrip_verify_archive,
)
from dual_tree_sdrbench.datasets import (
    audit_sdrbench_source_only_inventory,
    sha256_u32_array,
)
from dual_tree_sdrbench.run_r8_clock0_5 import run_decoder_mutants
from dual_tree_sdrbench.run_r8_native_challengers import (
    GRAMMAR_NAMES,
    fit_history_cond_linear,
    load_challenger_lib,
    eval_cond_linear_tiled,
)
from dual_tree_sdrbench.tminus_certificates import (
    certify_support_reachability_cliff,
    certify_xor_observation_cliff,
    verify_oracle_table_respects_lower_bound,
)


def _make_synthetic_f32_u32(shape=(5, 19, 23), seed=42) -> np.ndarray:
    """Smooth 3D scientific field + noise + non-power-of-two tail dimensions + negative & subnormal values."""
    rng = np.random.default_rng(seed)
    Z, Y, X = shape
    zz, yy, xx = np.meshgrid(np.linspace(-2.0, 2.0, Z), np.linspace(0.0, 6.0, Y), np.linspace(1.0, 10.0, X), indexing="ij")
    f = (250.0 + 40.0 * np.sin(yy) * np.cos(xx) + 5.0 * zz + rng.normal(0.0, 0.25, size=shape)).astype(np.float32)
    f[0, 0, 0] = -0.0  # negative zero bit pattern
    f[0, 0, 1] = np.float32(-1e-39)  # subnormal negative
    f[0, 0, 2] = np.float32(0.0)
    return np.ascontiguousarray(f.view(np.uint32))


def test_source_only_inventory_clean():
    inv = audit_sdrbench_source_only_inventory(verify_sha256=False)
    assert inv["exact_source_inventory_match"] is True
    assert inv["dev_miranda_unopened"] is True
    assert inv["sealed_scale_letkf_unopened"] is True
    assert inv["actual_files"] == ["T_1_26_1800_3600.f32", "baryon_density.f32"]


@pytest.mark.parametrize("backend", [BACKEND_XOR_PACK, BACKEND_RES_ZSTD])
def test_all_20_builtin_predictors_bit_exact(backend):
    arr = _make_synthetic_f32_u32(shape=(5, 19, 23))
    sha = sha256_u32_array(arr)
    tshape = (3, 10, 11)
    n_tiles = len(iter_tile_coords(arr.shape, tshape))
    for pid in PREDICTOR_NAMES:
        rt = roundtrip_verify_archive(arr, sha, tshape, [pid] * n_tiles, backend)
        assert rt["exact_bit_match"] is True, f"Predictor {pid} failed bit-exact match on backend {backend}"


def test_mixed_per_tile_selectors_and_mutants():
    arr = _make_synthetic_f32_u32(shape=(4, 24, 24))
    sha = sha256_u32_array(arr)
    tshape = (2, 12, 12)
    n_tiles = len(iter_tile_coords(arr.shape, tshape))
    mixed = [i % 16 for i in range(n_tiles)]
    for backend in (BACKEND_XOR_PACK, BACKEND_RES_ZSTD):
        rt = roundtrip_verify_archive(arr, sha, tshape, mixed, backend)
        assert rt["exact_bit_match"] is True
    mutants = run_decoder_mutants(arr, sha, tshape)
    assert len(mutants) == 6
    assert all(m["rejected"] for m in mutants.values())


def test_grammar_and_history_ols_challengers_bit_exact():
    from dual_tree_sdrbench.codec_wrapper import load_codec_lib
    codec_lib = load_codec_lib()
    chal_lib = load_challenger_lib()
    arr = _make_synthetic_f32_u32(shape=(6, 18, 20), seed=7)
    sha = sha256_u32_array(arr)
    nz, ny, nx = arr.shape
    for gid in GRAMMAR_NAMES:
        for fx in (0, 1):
            res = np.empty(arr.size, dtype="<u4")
            dst = np.empty_like(arr)
            chal_lib.encode_tile_grammar(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                nz, ny, nx, gid, fx,
            )
            chal_lib.decode_tile_grammar(
                res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                dst.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                nz, ny, nx, gid, fx,
            )
            assert np.array_equal(arr, dst), f"Grammar {gid} (force_xor={fx}) roundtrip mismatch"
    hist = _make_synthetic_f32_u32(shape=(8, 18, 20), seed=99)
    w4, th4 = fit_history_cond_linear(hist, n_ctx=4, max_samples=2000)
    for backend in (BACKEND_XOR_PACK, BACKEND_RES_ZSTD):
        r = eval_cond_linear_tiled(codec_lib, chal_lib, arr, sha, (3, 9, 10), w4, th4, backend)
        assert r["exact_bit_match"] is True


def test_tminus_support_reachability_min_cut_soundness_and_widening():
    tile_costs = [100, 110, 120, 130, 500, 600, 700, 800]  # sum = 3060
    header = 40
    budget = 2500  # need to drop total below 2500 -> fixed outside A must be <= 2460!
    # Editing only tile 0 (cost 100) leaves fixed = 2960 -> LB = 3000 > 2500 -> REFUTED!
    sc = certify_support_reachability_cliff(tile_costs, header, budget, {0})
    assert sc["refuted"] is True
    assert sc["initial_lower_bound_bytes"] == 3000
    assert sc["widened_refuted_support_size"] > 1
    assert sc["widened_lower_bound_bytes"] > budget
    # Adding the minimal rescue tiles to {0} MUST unlock feasibility (<= budget)!
    rescued = {0} | set(sc["minimal_rescue_from_initial"]["tiles"])
    fixed_after_rescue = sum(tile_costs[t] for t in range(len(tile_costs)) if t not in rescued)
    assert header + fixed_after_rescue <= budget
    # P0-1 regression: impossible header > budget MUST report rescue_feasible=False & tile_count=None!
    sc_imp = certify_support_reachability_cliff([2, 3, 4], header_bytes=10, budget_bytes=5, editable_tiles=set())
    assert sc_imp["refuted"] is True
    assert sc_imp["rescue_feasible"] is False
    assert sc_imp["minimal_rescue_tile_count"] is None
    # P0-1 regression: widened support rescue cut on [2, 3, 4], header=0, budget=3, init=empty
    # Widened A_max adds tile 0 (cost 2, fixed=7>3) and tile 1 (cost 3, fixed=4>3) -> 2 tiles; rescue from widened needs ONLY 1 tile (tile 2, cost 4)!
    sc_w = certify_support_reachability_cliff([2, 3, 4], header_bytes=0, budget_bytes=3, editable_tiles=set())
    assert sc_w["widened_refuted_support_size"] == 2
    assert sc_w["minimal_rescue_from_widened"]["tile_count"] == 1
    assert sc_w["minimal_rescue_from_initial"]["tile_count"] == 2


def test_tminus_xor_obs_lower_bound_soundness_and_lattice_monotonicity():
    arr = _make_synthetic_f32_u32(shape=(4, 32, 32), seed=123)
    # 1. Adversarial in-sample oracle table MUST NEVER beat the universal lower bound!
    for obs_mode in (1, 0, 2, 3, 4):
        res = verify_oracle_table_respects_lower_bound(arr, base_pred_id=1, obs_mode=obs_mode)
        assert res["sound"] is True, f"Oracle beat LB on obs_mode={obs_mode}: {res}"
    # 2. Strict coarsening chain: obs_mode 1 (W>>23) is coarser than 0 (W>>16) which is coarser than 4 (W)!
    # Therefore LB(1) >= LB(0) >= LB(4) MUST hold mathematically!
    c1 = certify_xor_observation_cliff(arr, base_pred_id=1, obs_mode=1)
    c0 = certify_xor_observation_cliff(arr, base_pred_id=1, obs_mode=0)
    c4 = certify_xor_observation_cliff(arr, base_pred_id=1, obs_mode=4)
    assert c1["universal_lower_bound_bytes"] >= c0["universal_lower_bound_bytes"] >= c4["universal_lower_bound_bytes"]
    assert c1["witness_pair"]["verified"] is True
    assert c0["witness_pair"]["verified"] is True
    # P1-1 regression: constant array with 0-bit collisions must NOT mark dummy (0,0) as verified witness!
    const_arr = np.zeros((2, 8, 8), dtype="<u4")
    c_zero = certify_xor_observation_cliff(const_arr, base_pred_id=1, obs_mode=0)
    assert c_zero["witness_pair"]["has_nonzero_witness"] is False
    assert c_zero["witness_pair"]["verified"] is False


def test_codex_p0_p1_regressions():
    from dual_tree_sdrbench.codec_wrapper import (
        decode_single_tile_payload,
        encode_single_tile_payload,
        load_codec_lib,
    )
    from dual_tree_sdrbench.run_r8_native_challengers import (
        decode_cond_linear_wire,
        eval_grammar_challenger,
        serialize_augmented_grammar_wire,
        validate_cond_linear_model,
    )
    import struct

    lib = load_codec_lib()
    chal_lib = load_challenger_lib()
    arr = _make_synthetic_f32_u32(shape=(4, 16, 16), seed=5)
    sha = sha256_u32_array(arr)

    # P0-2: negative, zero, and >255 group_size rejected cleanly in Python AND C
    with pytest.raises(ValueError):
        encode_single_tile_payload(arr, 1, BACKEND_XOR_PACK, group_size=0)
    with pytest.raises(ValueError):
        encode_single_tile_payload(arr, 1, BACKEND_XOR_PACK, group_size=-4)
    with pytest.raises(ValueError):
        encode_single_tile_payload(arr, 1, BACKEND_XOR_PACK, group_size=256)
    with pytest.raises(ValueError):
        certify_xor_observation_cliff(arr, 1, 0, group_size=0)
    with pytest.raises(ValueError):
        serialize_augmented_grammar_wire((4, 16, 16), (2, 8, 8), BACKEND_XOR_PACK, [100] * 8, [b""] * 8, group_size=0)
    res_small = np.array([1, 2, 3], dtype="<u4")
    out_small = np.empty(32, dtype=np.uint8)
    dec_small = np.empty(3, dtype="<u4")
    obs_small = np.array([1, 1, 1], dtype=np.uint64)
    assert lib.xor_pack_encode(res_small.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), 3, out_small.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), 256) == ctypes.c_size_t(-1).value
    assert lib.xor_pack_decode(out_small.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), 3, dec_small.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), 3, 256) == ctypes.c_size_t(-1).value
    assert lib.xor_obs_cancellation_lower_bound(res_small.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), obs_small.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), 3, 256, None, None, None, None) == 0

    # P1-2: unknown pred_id and Zstd trailing bytes rejected cleanly
    with pytest.raises(ValueError):
        encode_single_tile_payload(arr, 99, BACKEND_XOR_PACK)
    pl_z = encode_single_tile_payload(arr, 4, BACKEND_RES_ZSTD)
    with pytest.raises(ValueError):
        decode_single_tile_payload(pl_z + b"\x00", arr.shape, 4, BACKEND_RES_ZSTD)

    # P0-3 & P1-3: invalid OLS weights (incl. INT32_MIN & 2**32) rejected in Python & wire decoder; constant History fits cleanly!
    with pytest.raises(ValueError):
        validate_cond_linear_model(np.zeros((4, 10), dtype=np.int32), np.zeros(1, dtype=np.int64))
    with pytest.raises(ValueError):
        validate_cond_linear_model(np.full((1, 10), 100000, dtype=np.int32), np.zeros(1, dtype=np.int64))
    with pytest.raises(ValueError):
        validate_cond_linear_model(np.full((1, 10), -2147483648, dtype=np.int32), np.zeros(1, dtype=np.int64))
    with pytest.raises(ValueError):
        validate_cond_linear_model(np.full((1, 10), 2**32, dtype=np.int64), np.zeros(1, dtype=np.int64))
    # Wire blob carrying INT32_MIN MUST be rejected by decode_cond_linear_wire!
    from dual_tree_sdrbench.codec_wrapper import WIRE_MAGIC
    bad_w = np.full((1, 10), -2147483648, dtype="<i4")
    bad_th = np.zeros(1, dtype="<i8")
    bad_blob = struct.pack("<II", 1, 1) + bad_w.tobytes() + bad_th.tobytes()
    bad_wire = WIRE_MAGIC + struct.pack("<BBIIIIIII", BACKEND_XOR_PACK, 16, 2, 2, 2, 2, 2, 2, 1) + struct.pack("<I", len(bad_blob)) + bad_blob + struct.pack("<I", 0)
    with pytest.raises(ValueError):
        decode_cond_linear_wire(lib, chal_lib, bad_wire)
    const_hist = np.full((6, 12, 12), 0x43800000, dtype="<u4")
    w4_c, th4_c = fit_history_cond_linear(const_hist, n_ctx=4, max_samples=500)
    assert w4_c.shape == (4, 10) and th4_c.shape == (3,)

    # P0-5 & P0-6: grammar challenger serializes & decodes augmented (16+14) union independently!
    gr = eval_grammar_challenger(lib, chal_lib, arr, sha, (2, 8, 8), BACKEND_XOR_PACK)
    assert gr["exact_bit_match"] is True
    assert gr["augmented_16plus14_union_bytes"] <= gr["per_tile_grammar_union_bytes"]


def test_xor_pack_decode_rejects_bad_group_size_and_nonzero_padding():
    from dual_tree_sdrbench.codec_wrapper import load_codec_lib
    lib = load_codec_lib()
    # 3 words with width 3 bits -> 9 bits packed into 2 bytes -> top 7 bits of byte 2 are unused padding!
    res = np.array([1, 5, 7], dtype="<u4")
    out = np.empty(32, dtype=np.uint8)
    w = lib.xor_pack_encode(res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), 3, out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), 16)
    assert w == 3  # 1B header (d=3) + 2B packed payload
    dec = np.empty(3, dtype="<u4")
    c_ok = lib.xor_pack_decode(out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, dec.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), 3, 16)
    assert c_ok == w and np.array_equal(res, dec)
    # Reject group_size <= 0
    bad_gs = lib.xor_pack_decode(out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, dec.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), 3, 0)
    assert bad_gs == ctypes.c_size_t(-1).value
    # Flip unused high padding bit in final byte -> MUST reject!
    out_tampered = out.copy()
    out_tampered[2] ^= 0x80
    bad_pad = lib.xor_pack_decode(out_tampered.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, dec.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), 3, 16)
    assert bad_pad == ctypes.c_size_t(-1).value

