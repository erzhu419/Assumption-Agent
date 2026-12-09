"""
Round 8 Exact Machine-Checkable T- Anti-Tree Certificates (`dual_tree_sdrbench/tminus_certificates.py`).

Implements BOTH mathematically sound universal lower-bound anti-tree certificates:
1. `SupportReachabilityMinCut` (Support-Limited Cliff):
   - Any candidate edit modifying ONLY tiles in `A` retains exact encoded costs outside `A`.
   - If `header_bytes + sum_{t not in A} cost[t] > budget_bytes`, NO predictor inside `A`
     (even a 0-byte oracle!) can meet `budget_bytes`.
   - `grow_support_antitree` monotonically widens `A = A_0 c A_1 c ... c A_k` by adding
     cheapest tiles while the impossibility inequality still holds, certifying the MAXIMAL
     refuted support family `A_k` AND computing the minimal rescue cut outside `A_k`!
2. `XorObservationCancellationBound` (Observation-Limited Cliff):
   - For the `XOR_PACK` backend (`G=16` words/group) with fixed baseline predictor `b` and
     observable state `O`: for ANY function `f(O)` (and ANY coarser observation `O' = h(O)`),
     `(x_i ^ b_i ^ f(O)) ^ (x_j ^ b_j ^ f(O)) == (x_i ^ b_i) ^ (x_j ^ b_j)` whenever `O_i == O_j`!
   - Computes the exact sound payload byte lower bound `LB_obs(b, O)` via C core plus concrete
     witness pair `(i*, j*)` proving impossibility of beating `LB_obs(b, O)`!
   - Also provides `in_sample_oracle_table_actual_bytes` mutant verifier confirming ZERO false vetoes!
"""

import ctypes
import time
import numpy as np

from dual_tree_sdrbench.codec_wrapper import (
    BACKEND_XOR_PACK,
    DEFAULT_GROUP_SIZE,
    OBS_MODE_NAMES,
    PREDICTOR_NAMES,
    load_codec_lib,
)


def certify_support_reachability_cliff(
    tile_costs: list[int],
    header_bytes: int,
    budget_bytes: int,
    editable_tiles: set[int],
) -> dict:
    """
    T- Certificate 1 (Support-Limited Cliff + Outward Anti-Tree Growth):
    Checks whether editing ONLY `editable_tiles` can possibly reach `budget_bytes`.
    If refuted, grows the refuted support family outward (`A_0 -> A_max`) by absorbing
    the cheapest tiles outside `A` while `header_bytes + sum_{t not in A_max} cost[t] > budget_bytes`
    still holds, certifying every subset of `A_max` is impossible!
    """
    n_tiles = len(tile_costs)
    base_A = {int(t) for t in editable_tiles if 0 <= int(t) < n_tiles}
    fixed_outside_A = sum(tile_costs[t] for t in range(n_tiles) if t not in base_A)
    lb_A = header_bytes + fixed_outside_A
    refuted = lb_A > budget_bytes

    widened_A = set(base_A)
    widening_steps = 0
    if refuted:
        # Sort tiles outside A by ASCENDING cost so we maximize the number of refuted tiles!
        outside_sorted = sorted((t for t in range(n_tiles) if t not in base_A), key=lambda t: tile_costs[t])
        cur_fixed = fixed_outside_A
        for t in outside_sorted:
            if header_bytes + (cur_fixed - tile_costs[t]) > budget_bytes:
                widened_A.add(t)
                cur_fixed -= tile_costs[t]
                widening_steps += 1
            else:
                break
        lb_widened = header_bytes + cur_fixed
    else:
        lb_widened = lb_A

    # Minimal rescue cut: minimum number of highest-cost tiles outside base_A needed to unlock feasibility!
    needed_reduction = max(0, lb_A - budget_bytes)
    outside_desc = sorted((t for t in range(n_tiles) if t not in base_A), key=lambda t: tile_costs[t], reverse=True)
    rescue_tiles = []
    acc_saved = 0
    for t in outside_desc:
        if acc_saved >= needed_reduction:
            break
        rescue_tiles.append(t)
        acc_saved += tile_costs[t]

    return {
        "certificate_type": "support_reachability_min_cut",
        "refuted": refuted,
        "budget_bytes": budget_bytes,
        "header_bytes": header_bytes,
        "initial_support_size": len(base_A),
        "initial_lower_bound_bytes": lb_A,
        "shortfall_bytes": max(0, lb_A - budget_bytes),
        "widened_refuted_support_size": len(widened_A),
        "widening_steps": widening_steps,
        "widened_lower_bound_bytes": lb_widened,
        "minimal_rescue_tile_count": len(rescue_tiles),
        "minimal_rescue_tiles": rescue_tiles[:16],
        "minimal_rescue_max_bytes": acc_saved,
    }


def certify_xor_observation_cliff(
    arr_u32: np.ndarray,
    base_pred_id: int,
    obs_mode: int,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> dict:
    """
    T- Certificate 2 (Observation-Limited Cliff via XOR Cancellation):
    Computes exact information-theoretic payload byte lower bound over ALL functions f(O)
    AND ALL coarser observations O' = h(O) on 3D array `arr_u32` under `XOR_PACK` (G=16)!
    """
    lib = load_codec_lib()
    t0 = time.perf_counter()
    a = np.ascontiguousarray(arr_u32, dtype="<u4")
    nz, ny, nx = a.shape
    n = a.size

    # 1. Compute base XOR residuals r_i = x_i ^ b_i
    base_res = np.empty(n, dtype="<u4")
    lib.encode_tile_residuals(
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        base_res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        nz, ny, nx, int(base_pred_id), 1,
    )
    # 2. Compute zero-correction actual packed bytes (baseline f(O) == 0)
    max_len = ((n + group_size - 1) // group_size) + 4 * n + 16
    tmp_out = np.empty(max_len, dtype=np.uint8)
    zero_corr_bytes = int(lib.xor_pack_encode(
        base_res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        n,
        tmp_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(group_size),
    ))
    # 3. Extract discrete observable key O_i for every position
    obs = np.empty(n, dtype=np.uint64)
    lib.extract_tile_obs(
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        obs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        nz, ny, nx, int(obs_mode),
    )
    # 4. Run exact C XOR-cancellation lower bound!
    coll_groups = ctypes.c_uint64(0)
    wit_i = ctypes.c_uint64(0)
    wit_j = ctypes.c_uint64(0)
    wit_bits = ctypes.c_uint32(0)
    lb_bytes = int(lib.xor_obs_cancellation_lower_bound(
        base_res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        obs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        n,
        int(group_size),
        ctypes.byref(coll_groups),
        ctypes.byref(wit_i),
        ctypes.byref(wit_j),
        ctypes.byref(wit_bits),
    ))
    dt = time.perf_counter() - t0
    wi, wj = int(wit_i.value), int(wit_j.value)
    # Double-check witness pair directly in Python (distinct indices in the SAME packing group!)
    if int(wit_bits.value) > 0:
        witness_verified = (
            (wi != wj)
            and (wi // group_size == wj // group_size)
            and (int(obs[wi]) == int(obs[wj]))
            and (int(base_res[wi] ^ base_res[wj]).bit_length() == int(wit_bits.value))
        )
    else:
        witness_verified = (int(wit_bits.value) == 0)
    max_possible_saving_pct = round(100.0 * max(0, zero_corr_bytes - lb_bytes) / max(1, zero_corr_bytes), 4)
    return {
        "certificate_type": "xor_observation_cancellation_lower_bound",
        "base_pred_id": base_pred_id,
        "base_pred_name": PREDICTOR_NAMES.get(base_pred_id, str(base_pred_id)),
        "obs_mode": obs_mode,
        "obs_name": OBS_MODE_NAMES.get(obs_mode, str(obs_mode)),
        "num_words": n,
        "group_size": group_size,
        "zero_correction_bytes": zero_corr_bytes,
        "universal_lower_bound_bytes": lb_bytes,
        "max_possible_saving_bytes": zero_corr_bytes - lb_bytes,
        "max_possible_saving_pct": max_possible_saving_pct,
        "collision_groups": int(coll_groups.value),
        "total_groups": (n + group_size - 1) // group_size,
        "witness_pair": {
            "idx_i": wi,
            "idx_j": wj,
            "obs_key": int(obs[wi]),
            "base_res_i": int(base_res[wi]),
            "base_res_j": int(base_res[wj]),
            "xor_diff_bits": int(wit_bits.value),
            "verified": witness_verified,
        },
        "elapsed_sec": round(dt, 4),
    }


def verify_oracle_table_respects_lower_bound(
    arr_u32: np.ndarray,
    base_pred_id: int,
    obs_mode: int,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> dict:
    """
    Adversarial Soundness Mutant Test:
    Builds an omniscient IN-SAMPLE oracle lookup table `f*(O)` trained directly on the target
    slice (assigning each observation key `O` its first/representative residual to minimize XOR
    width, with ZERO table header cost!) and verifies `actual_oracle_bytes >= universal_lower_bound_bytes`!
    """
    lib = load_codec_lib()
    cert = certify_xor_observation_cliff(arr_u32, base_pred_id, obs_mode, group_size=group_size)
    a = np.ascontiguousarray(arr_u32, dtype="<u4")
    nz, ny, nx = a.shape
    n = a.size
    base_res = np.empty(n, dtype="<u4")
    obs = np.empty(n, dtype=np.uint64)
    lib.encode_tile_residuals(a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), base_res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), nz, ny, nx, int(base_pred_id), 1)
    lib.extract_tile_obs(a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), obs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), nz, ny, nx, int(obs_mode))

    # Build in-sample oracle f*(O) = bitwise majority (or first occurrence) of base_res for each key O
    # Fast vectorized mapping via first occurrence per unique key!
    uniq_keys, first_idx, inv_idx = np.unique(obs, return_index=True, return_inverse=True)
    oracle_corr = base_res[first_idx][inv_idx]
    corrected = np.bitwise_xor(base_res, oracle_corr)

    max_len = ((n + group_size - 1) // group_size) + 4 * n + 16
    out = np.empty(max_len, dtype=np.uint8)
    oracle_bytes = int(lib.xor_pack_encode(
        corrected.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        n,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(group_size),
    ))
    sound = oracle_bytes >= cert["universal_lower_bound_bytes"]
    return {
        "sound": sound,
        "zero_correction_bytes": cert["zero_correction_bytes"],
        "oracle_in_sample_bytes": oracle_bytes,
        "universal_lower_bound_bytes": cert["universal_lower_bound_bytes"],
        "margin_above_lb_bytes": oracle_bytes - cert["universal_lower_bound_bytes"],
        "unique_obs_keys": int(uniq_keys.size),
    }
