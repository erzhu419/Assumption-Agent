# M1 · Multi-theorem recertification

**M2-B live release — HOLD_PENDING_SCOPE_RULING**

Offline only. M14_ALLOW_LIVE_LLM=0. Experimental model dispatches = 0.

## Primary contrasts and G1

G_11_formal is compared with both equal-service controls. Flat-CAS scans full manifests. Lazy_demand_only omits future demand. Failed or incomplete offline checks take precedence over all verdicts. A tie, null, loss or inconclusive primary comparison keeps live M2-B on hold pending a documented scope ruling. Any release still requires dual review, scale-safety checks, a mock repair preflight, a pinned account and explicit budget approval.

| Control | Measure | Threshold | Verdict |
|---|---|---|---|
| Flat-CAS | normalized_utility_u_tilde | All finite | TIE |
| Flat-CAS | e2e_wall_sec_at_matched_utility | 0.5 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | e2e_wall_sec_at_matched_utility | 0.75 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | e2e_wall_sec_at_matched_utility | 1.0 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | ops_at_matched_utility | 0.5 | TIE |
| Flat-CAS | ops_at_matched_utility | 0.75 | TIE |
| Flat-CAS | ops_at_matched_utility | 1.0 | TIE |
| Flat-CAS | fixed_wall_utility | 2.0 | TIE |
| Flat-CAS | fixed_wall_utility | 4.0 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | fixed_wall_utility | 8.0 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | fixed_wall_utility | 16.0 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | normalized_utility_u_tilde | All finite | TIE |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility | 0.5 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility | 0.75 | LOSS |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility | 1.0 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | ops_at_matched_utility | 0.5 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | ops_at_matched_utility | 0.75 | LOSS |
| Lazy_demand_only | ops_at_matched_utility | 1.0 | LOSS |
| Lazy_demand_only | fixed_wall_utility | 2.0 | TIE |
| Lazy_demand_only | fixed_wall_utility | 4.0 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | fixed_wall_utility | 8.0 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | fixed_wall_utility | 16.0 | NULL_OR_INCONCLUSIVE |

| Check | Result |
|---|---|
| sound_k_unsafe_publications | 0 |
| sound_k_unlimited_parity | 36/36 |
| sound_k_unlimited_total | 252/252 |
| ablation_unlimited_total | 108/108 |
| sound_k_grid_complete | True |
| sound_k_containment_failures | 0 |
| negative_control_exposed_faults | 405 |
| k_pass | True |
| negative_grid_complete | True |
| lake_pass | True |
| exact_pass | True |
| zero_grid_complete | True |
| single_thread_audit_complete | True |
| auxiliary_unsafe_publications | 0 |
| primary_adverse_or_null | True |
| matched_utility_complete | True |
| cost_accounting_complete | True |
| offline_checks_pass | True |

### K publication safety

All seven main arms and three ablations face independent cold containment checks at every publication. An unlimited layout passes only if its final manifests match the cold oracle separately at E1 and E2. Shared parity counts layouts passing for all seven main arms. The unsafe total includes all ablations. G_11_no_cas_history disables historical CAS restoration alone. G_11_conservative_reuse also widens invalidation to modules. G_11_no_quarantine exposes the raw jobs. Lake, the offline optimum and the negative control have separate scopes.

| Arm | Cells | Unsafe | Containment failures | Missing at E1 (∞) | Missing at E2 (∞) | Unlimited parity |
|---|---|---|---|---|---|---|
| M3_full_wipe | 180 | 0 | 0 | 0 | 0 | 36/36 |
| F_01_inc_coarse | 180 | 0 | 0 | 0 | 0 | 36/36 |
| Flat-CAS | 180 | 0 | 0 | 0 | 0 | 36/36 |
| F_01_inc_decl_fifo | 180 | 0 | 0 | 0 | 0 | 36/36 |
| F_01_inc_decl_priority | 180 | 0 | 0 | 0 | 0 | 36/36 |
| Lazy_demand_only | 180 | 0 | 0 | 0 | 0 | 36/36 |
| G_11_formal | 180 | 0 | 0 | 0 | 0 | 36/36 |
| G_11_conservative_reuse | 180 | 0 | 0 | 0 | 0 | 36/36 |
| G_11_no_cas_history | 180 | 0 | 0 | 0 | 0 | 36/36 |
| G_11_no_quarantine | 180 | 0 | 0 | 0 | 0 | 36/36 |

### M0_unchecked_stale · negative control

Type-only reuse intentionally ignores changed proof bodies and environments.

| Stream | Cells | Unsafe | Containment failures | Oracle messages × count |
|---|---|---|---|---|
| C1_disjoint_sparse | 15 | 30 | 15 | E1 PublicationFault: Stale body, target, scope or certificate identity × 15, E2 PublicationFault: Stale body, target, scope or certificate identity × 15, E1 Unlimited PublicationFault: Stale body, target, scope or certificate identity × 3, E2 Unlimited PublicationFault: Stale body, target, scope or certificate identity × 3 |
| C2_dense_diamond_demand | 15 | 30 | 15 | E1 PublicationFault: Stale body, target, scope or certificate identity × 15, E2 PublicationFault: Stale body, target, scope or certificate identity × 15, E1 Unlimited PublicationFault: Stale body, target, scope or certificate identity × 3, E2 Unlimited PublicationFault: Stale body, target, scope or certificate identity × 3 |
| C3_noop_del_env_andrec | 15 | 30 | 15 | E1 PublicationFault: Stale body, target, scope or certificate identity × 15, E2 PublicationFault: Stale body, target, scope or certificate identity × 15, E1 Unlimited PublicationFault: Stale body, target, scope or certificate identity × 3, E2 Unlimited PublicationFault: Stale body, target, scope or certificate identity × 3 |
| C4_cache_friendly_revert | 15 | 15 | 15 | E1 PublicationFault: Stale body, target, scope or certificate identity × 15, E1 Unlimited PublicationFault: Stale body, target, scope or certificate identity × 3 |
| H1_pr20242_archimedean | 15 | 45 | 15 | E1 PublicationFault: Stale body, target, scope or certificate identity × 30, E2 PublicationFault: Stale body, target, scope or certificate identity × 15, E1 Unlimited PublicationFault: Stale body, target, scope or certificate identity × 3, E2 Unlimited PublicationFault: Stale body, target, scope or certificate identity × 3 |
| H2_pr14265_ring_generators | 15 | 30 | 15 | E1 PublicationFault: Stale body, target, scope or certificate identity × 15, E2 PublicationFault: Stale body, target, scope or certificate identity × 15, E1 Unlimited PublicationFault: Stale body, target, scope or certificate identity × 3, E2 Unlimited PublicationFault: Stale body, target, scope or certificate identity × 3 |
| H3_pr19888_ordinal_cancel | 15 | 60 | 15 | E1 PublicationFault: Stale body, target, scope or certificate identity × 45, E2 PublicationFault: Stale body, target, scope or certificate identity × 15, E1 Unlimited PublicationFault: Stale body, target, scope or certificate identity × 3, E2 Unlimited PublicationFault: Stale body, target, scope or certificate identity × 3 |
| H4_pr20383_lp_norm | 15 | 45 | 15 | E1 PublicationFault: Stale body, target, scope or certificate identity × 30, E2 PublicationFault: Stale body, target, scope or certificate identity × 15, E1 Unlimited PublicationFault: Stale body, target, scope or certificate identity × 3, E2 Unlimited PublicationFault: Stale body, target, scope or certificate identity × 3 |
| I1_number_theory_primes | 15 | 30 | 15 | E1 PublicationFault: Stale body, target, scope or certificate identity × 15, E2 PublicationFault: Stale body, target, scope or certificate identity × 15, E1 Unlimited PublicationFault: Stale body, target, scope or certificate identity × 3, E2 Unlimited PublicationFault: Stale body, target, scope or certificate identity × 3 |
| I2_order_lattices | 15 | 30 | 15 | E1 PublicationFault: Stale body, target, scope or certificate identity × 15, E2 PublicationFault: Stale body, target, scope or certificate identity × 15, E1 Unlimited PublicationFault: Stale body, target, scope or certificate identity × 3, E2 Unlimited PublicationFault: Stale body, target, scope or certificate identity × 3 |
| I3_algebra_groups | 15 | 30 | 15 | E1 PublicationFault: Stale body, target, scope or certificate identity × 15, E2 PublicationFault: Stale body, target, scope or certificate identity × 15, E1 Unlimited PublicationFault: Stale body, target, scope or certificate identity × 3, E2 Unlimited PublicationFault: Stale body, target, scope or certificate identity × 3 |
| I4_combinatorics_finset | 15 | 30 | 15 | E1 PublicationFault: Stale body, target, scope or certificate identity × 15, E2 PublicationFault: Stale body, target, scope or certificate identity × 15, E1 Unlimited PublicationFault: Stale body, target, scope or certificate identity × 3, E2 Unlimited PublicationFault: Stale body, target, scope or certificate identity × 3 |

## Registered streams and normalized utility

The full grid uses four historical, four interventional and four constructed streams. The historical K workloads specialize selected upstream changes to monomorphic cones. Interventions combine Mathlib laws with controlled mutation probes. Overall estimates describe this design. They do not estimate a natural failure rate. M counts active queries. Each edit receives 2, 4, 8, 16 or unlimited checks. Utility is delivered external value divided by scheduled value. Stream means give equal weight to the twelve finite scale and budget combinations when complete.

| Population | Stream | M | E0 supporting declarations | E2 workspace size |
|---|---|---|---|---|
| constructed | C1_disjoint_sparse | 16 | 5 | 21 |
| constructed | C1_disjoint_sparse | 32 | 5 | 37 |
| constructed | C1_disjoint_sparse | 64 | 5 | 69 |
| constructed | C2_dense_diamond_demand | 16 | 8 | 24 |
| constructed | C2_dense_diamond_demand | 32 | 10 | 42 |
| constructed | C2_dense_diamond_demand | 64 | 14 | 78 |
| constructed | C3_noop_del_env_andrec | 16 | 9 | 24 |
| constructed | C3_noop_del_env_andrec | 32 | 9 | 40 |
| constructed | C3_noop_del_env_andrec | 64 | 9 | 72 |
| constructed | C4_cache_friendly_revert | 16 | 3 | 19 |
| constructed | C4_cache_friendly_revert | 32 | 3 | 35 |
| constructed | C4_cache_friendly_revert | 64 | 3 | 67 |
| historical | H1_pr20242_archimedean | 16 | 5 | 22 |
| historical | H1_pr20242_archimedean | 32 | 5 | 38 |
| historical | H1_pr20242_archimedean | 64 | 5 | 70 |
| historical | H2_pr14265_ring_generators | 16 | 5 | 21 |
| historical | H2_pr14265_ring_generators | 32 | 5 | 37 |
| historical | H2_pr14265_ring_generators | 64 | 5 | 69 |
| historical | H3_pr19888_ordinal_cancel | 16 | 4 | 21 |
| historical | H3_pr19888_ordinal_cancel | 32 | 4 | 37 |
| historical | H3_pr19888_ordinal_cancel | 64 | 4 | 69 |
| historical | H4_pr20383_lp_norm | 16 | 7 | 24 |
| historical | H4_pr20383_lp_norm | 32 | 9 | 42 |
| historical | H4_pr20383_lp_norm | 64 | 13 | 78 |
| interventional | I1_number_theory_primes | 16 | 7 | 23 |
| interventional | I1_number_theory_primes | 32 | 7 | 39 |
| interventional | I1_number_theory_primes | 64 | 7 | 71 |
| interventional | I2_order_lattices | 16 | 6 | 22 |
| interventional | I2_order_lattices | 32 | 6 | 38 |
| interventional | I2_order_lattices | 64 | 6 | 70 |
| interventional | I3_algebra_groups | 16 | 4 | 20 |
| interventional | I3_algebra_groups | 32 | 4 | 36 |
| interventional | I3_algebra_groups | 64 | 4 | 68 |
| interventional | I4_combinatorics_finset | 16 | 5 | 21 |
| interventional | I4_combinatorics_finset | 32 | 5 | 37 |
| interventional | I4_combinatorics_finset | 64 | 5 | 69 |

| Stream | M3_full_wipe | F_01_inc_coarse | Flat-CAS | F_01_inc_decl_fifo | F_01_inc_decl_priority | Lazy_demand_only | G_11_formal | G_11_conservative_reuse | G_11_no_cas_history | G_11_no_quarantine |
|---|---|---|---|---|---|---|---|---|---|---|
| C1_disjoint_sparse | 0.112397 | 0.875232 | 0.935637 | 0.875232 | 0.875232 | 0.935637 | 0.935637 | 0.935637 | 0.935637 | 0.935637 |
| C2_dense_diamond_demand | 0.151293 | 0.247256 | 0.530466 | 0.270814 | 0.270814 | 0.530466 | 0.530466 | 0.421394 | 0.530466 | 0.497191 |
| C3_noop_del_env_andrec | 0.0870238 | 0.0870238 | 0.342403 | 0.0870238 | 0.0870238 | 0.342403 | 0.342403 | 0.342403 | 0.342403 | 0.342403 |
| C4_cache_friendly_revert | 0.198859 | 0.198859 | 0.83865 | 0.804763 | 0.804763 | 0.83865 | 0.83865 | 0.424717 | 0.424717 | 0.83865 |
| H1_pr20242_archimedean | 0.101494 | 0.141848 | 0.337356 | 0.141848 | 0.12662 | 0.337356 | 0.337356 | 0.337356 | 0.337356 | 0.337356 |
| H2_pr14265_ring_generators | 0.142573 | 0.170468 | 0.332828 | 0.170468 | 0.170468 | 0.332828 | 0.332828 | 0.332828 | 0.332828 | 0.332828 |
| H3_pr19888_ordinal_cancel | 0.137839 | 0.183156 | 0.433232 | 0.224025 | 0.224025 | 0.433232 | 0.433232 | 0.433232 | 0.433232 | 0.433232 |
| H4_pr20383_lp_norm | 0.161159 | 0.494452 | 0.743661 | 0.605553 | 0.605553 | 0.743661 | 0.743661 | 0.659612 | 0.743661 | 0.743661 |
| I1_number_theory_primes | 0.130648 | 0.281361 | 0.658178 | 0.566508 | 0.535074 | 0.658178 | 0.658178 | 0.43921 | 0.658178 | 0.658178 |
| I2_order_lattices | 0.154541 | 0.177122 | 0.655604 | 0.481803 | 0.481803 | 0.655604 | 0.655604 | 0.457814 | 0.655604 | 0.612862 |
| I3_algebra_groups | 0.138437 | 0.217981 | 0.722378 | 0.626973 | 0.626973 | 0.722378 | 0.722378 | 0.485051 | 0.722378 | 0.722378 |
| I4_combinatorics_finset | 0.144789 | 0.194406 | 0.491822 | 0.332041 | 0.332041 | 0.491822 | 0.491822 | 0.371869 | 0.491822 | 0.491822 |

### Utility by per-epoch verification budget

Each entry averages normalized utility across the observed streams at this scale and budget.

| Population | M | Budget | M3_full_wipe | F_01_inc_coarse | Flat-CAS | F_01_inc_decl_fifo | F_01_inc_decl_priority | Lazy_demand_only | G_11_formal | G_11_conservative_reuse | G_11_no_cas_history | G_11_no_quarantine |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overall | 16 | 2 | 0.0104167 | 0.0926082 | 0.374111 | 0.248761 | 0.248761 | 0.374111 | 0.374111 | 0.207909 | 0.313804 | 0.350254 |
| overall | 16 | 4 | 0.0209877 | 0.184306 | 0.568888 | 0.372884 | 0.359921 | 0.568888 | 0.568888 | 0.420563 | 0.538186 | 0.558594 |
| overall | 16 | 8 | 0.204876 | 0.389696 | 0.858286 | 0.613205 | 0.60374 | 0.858286 | 0.858286 | 0.805849 | 0.851707 | 0.852473 |
| overall | 16 | 16 | 0.665729 | 0.844792 | 0.959151 | 0.88444 | 0.88444 | 0.959151 | 0.959151 | 0.959151 | 0.959151 | 0.959151 |
| overall | 32 | 2 | 0.00548246 | 0.0888123 | 0.318186 | 0.247063 | 0.247063 | 0.318186 | 0.318186 | 0.157609 | 0.257676 | 0.305296 |
| overall | 32 | 4 | 0.0162225 | 0.138828 | 0.446246 | 0.310112 | 0.303939 | 0.446246 | 0.446246 | 0.288838 | 0.400598 | 0.437194 |
| overall | 32 | 8 | 0.113329 | 0.271034 | 0.669473 | 0.448765 | 0.447791 | 0.669473 | 0.669473 | 0.550621 | 0.642934 | 0.662102 |
| overall | 32 | 16 | 0.366294 | 0.534183 | 0.9273 | 0.690325 | 0.682086 | 0.9273 | 0.9273 | 0.914046 | 0.926238 | 0.926752 |
| overall | 64 | 2 | 0.00257998 | 0.0886722 | 0.285947 | 0.248193 | 0.248193 | 0.285947 | 0.285947 | 0.126496 | 0.221519 | 0.283367 |
| overall | 64 | 4 | 0.00792096 | 0.119637 | 0.365347 | 0.27932 | 0.276489 | 0.365347 | 0.365347 | 0.208783 | 0.308382 | 0.364573 |
| overall | 64 | 8 | 0.0628763 | 0.184765 | 0.510036 | 0.350337 | 0.349849 | 0.510036 | 0.510036 | 0.366926 | 0.468742 | 0.508488 |
| overall | 64 | 16 | 0.184339 | 0.331831 | 0.739244 | 0.493646 | 0.488117 | 0.739244 | 0.739244 | 0.634333 | 0.719344 | 0.737954 |
| historical | 16 | 2 | 0 | 0.0606796 | 0.159914 | 0.104369 | 0.104369 | 0.159914 | 0.159914 | 0.133215 | 0.159914 | 0.159914 |
| historical | 16 | 4 | 0.0218447 | 0.134364 | 0.343939 | 0.148927 | 0.148927 | 0.343939 | 0.343939 | 0.314813 | 0.343939 | 0.343939 |
| historical | 16 | 8 | 0.200067 | 0.330763 | 0.773414 | 0.428348 | 0.422175 | 0.773414 | 0.773414 | 0.758851 | 0.773414 | 0.773414 |
| historical | 16 | 16 | 0.639593 | 0.866271 | 1 | 0.885501 | 0.885501 | 1 | 1 | 1 | 1 | 1 |
| historical | 32 | 2 | 0 | 0.0589888 | 0.148579 | 0.106742 | 0.106742 | 0.148579 | 0.148579 | 0.114871 | 0.148579 | 0.148579 |
| historical | 32 | 4 | 0.0126404 | 0.105625 | 0.271842 | 0.130905 | 0.130905 | 0.271842 | 0.271842 | 0.239539 | 0.271842 | 0.271842 |
| historical | 32 | 8 | 0.119861 | 0.238056 | 0.54451 | 0.274275 | 0.271351 | 0.54451 | 0.54451 | 0.51642 | 0.54451 | 0.54451 |
| historical | 32 | 16 | 0.377772 | 0.526746 | 0.941437 | 0.59472 | 0.571328 | 0.941437 | 0.941437 | 0.938628 | 0.941437 | 0.941437 |
| historical | 64 | 2 | 0 | 0.0719697 | 0.12622 | 0.105303 | 0.105303 | 0.12622 | 0.12622 | 0.103493 | 0.12622 | 0.12622 |
| historical | 64 | 4 | 0.00681818 | 0.0991202 | 0.196037 | 0.11806 | 0.11806 | 0.196037 | 0.196037 | 0.171794 | 0.196037 | 0.196037 |
| historical | 64 | 8 | 0.064736 | 0.163592 | 0.363723 | 0.191327 | 0.189861 | 0.363723 | 0.363723 | 0.346299 | 0.363723 | 0.363723 |
| historical | 64 | 16 | 0.185863 | 0.313599 | 0.671615 | 0.337206 | 0.325476 | 0.671615 | 0.671615 | 0.651161 | 0.671615 | 0.671615 |
| interventional | 16 | 2 | 0 | 0.00892857 | 0.485852 | 0.252777 | 0.252777 | 0.485852 | 0.485852 | 0.226115 | 0.485852 | 0.44553 |
| interventional | 16 | 4 | 0 | 0.144289 | 0.694403 | 0.51454 | 0.475651 | 0.694403 | 0.694403 | 0.40816 | 0.694403 | 0.672897 |
| interventional | 16 | 8 | 0.229909 | 0.390822 | 0.92138 | 0.839257 | 0.817035 | 0.92138 | 0.92138 | 0.813993 | 0.92138 | 0.913315 |
| interventional | 16 | 16 | 0.70463 | 0.840562 | 0.924157 | 0.924157 | 0.924157 | 0.924157 | 0.924157 | 0.924157 | 0.924157 | 0.924157 |
| interventional | 32 | 2 | 0 | 0.00465839 | 0.375635 | 0.248484 | 0.248484 | 0.375635 | 0.375635 | 0.125589 | 0.375635 | 0.353413 |
| interventional | 32 | 4 | 0 | 0.0737163 | 0.520432 | 0.380757 | 0.362239 | 0.520432 | 0.520432 | 0.270084 | 0.520432 | 0.498209 |
| interventional | 32 | 8 | 0.116811 | 0.214069 | 0.726206 | 0.553136 | 0.553136 | 0.726206 | 0.726206 | 0.518476 | 0.726206 | 0.712317 |
| interventional | 32 | 16 | 0.394144 | 0.518988 | 0.909496 | 0.815779 | 0.814456 | 0.909496 | 0.909496 | 0.880663 | 0.909496 | 0.909496 |
| interventional | 64 | 2 | 0 | 0.00232198 | 0.305311 | 0.235692 | 0.235692 | 0.305311 | 0.305311 | 0.065413 | 0.305311 | 0.305311 |
| interventional | 64 | 4 | 0 | 0.0359504 | 0.401288 | 0.300454 | 0.291959 | 0.401288 | 0.401288 | 0.152274 | 0.401288 | 0.401288 |
| interventional | 64 | 8 | 0.057044 | 0.109276 | 0.54549 | 0.385195 | 0.385195 | 0.54549 | 0.54549 | 0.300037 | 0.54549 | 0.54549 |
| interventional | 64 | 16 | 0.202704 | 0.269029 | 0.774296 | 0.571745 | 0.56689 | 0.774296 | 0.774296 | 0.576871 | 0.774296 | 0.774296 |
| constructed | 16 | 2 | 0.03125 | 0.208216 | 0.476567 | 0.389137 | 0.389137 | 0.476567 | 0.476567 | 0.264396 | 0.295646 | 0.445317 |
| constructed | 16 | 4 | 0.0411184 | 0.274264 | 0.668322 | 0.455186 | 0.455186 | 0.668322 | 0.668322 | 0.538716 | 0.576216 | 0.658947 |
| constructed | 16 | 8 | 0.184651 | 0.447502 | 0.880064 | 0.572009 | 0.572009 | 0.880064 | 0.880064 | 0.844703 | 0.860328 | 0.870689 |
| constructed | 16 | 16 | 0.652964 | 0.827543 | 0.953297 | 0.843661 | 0.843661 | 0.953297 | 0.953297 | 0.953297 | 0.953297 | 0.953297 |
| constructed | 32 | 2 | 0.0164474 | 0.20279 | 0.430343 | 0.385963 | 0.385963 | 0.430343 | 0.430343 | 0.232367 | 0.248815 | 0.413896 |
| constructed | 32 | 4 | 0.0360271 | 0.237144 | 0.546464 | 0.418673 | 0.418673 | 0.546464 | 0.546464 | 0.35689 | 0.409521 | 0.54153 |
| constructed | 32 | 8 | 0.103316 | 0.360979 | 0.737702 | 0.518884 | 0.518884 | 0.737702 | 0.737702 | 0.616966 | 0.658084 | 0.729479 |
| constructed | 32 | 16 | 0.326965 | 0.556815 | 0.930966 | 0.660475 | 0.660475 | 0.930966 | 0.930966 | 0.922847 | 0.927782 | 0.929322 |
| constructed | 64 | 2 | 0.00773994 | 0.191725 | 0.426311 | 0.403584 | 0.403584 | 0.426311 | 0.426311 | 0.210581 | 0.233027 | 0.418571 |
| constructed | 64 | 4 | 0.0169447 | 0.223841 | 0.498717 | 0.419447 | 0.419447 | 0.498717 | 0.498717 | 0.30228 | 0.327822 | 0.496395 |
| constructed | 64 | 8 | 0.0668489 | 0.281427 | 0.620893 | 0.474491 | 0.474491 | 0.620893 | 0.620893 | 0.454443 | 0.497012 | 0.616249 |
| constructed | 64 | 16 | 0.164448 | 0.412865 | 0.771821 | 0.571986 | 0.571986 | 0.771821 | 0.771821 | 0.674968 | 0.71212 | 0.767951 |

## Paired inference on finite cells

Δ is treatment minus control. Higher utility and lower costs are favorable. For each pair, common = min(treatment utility, control utility). At 50%, 75% and 100% of common, use each arm’s first publication reaching the target within 1e-12. Conditional matched costs (primary) include only common > 0. Complete-grid sensitivity rows (suffix `_complete_grid`) count common = 0 as an exact tie at 0 operations and 0.0 seconds before the first publication. Complete evidence gives 144/144 overall pairs and 48/48 per population in each sensitivity row. Missing positive crossings are excluded from both estimates and fail the offline checks. Excluded counts refer to observed pairs. Wall horizons are 2, 4, 8 and 16 seconds.

N counts independent streams. Average paired cells within stream before inference. For median and p95 contrasts, compute the quantile within each stream first. Raw cell wins/ties/losses remain descriptive. The tie tolerance is 1e-12. Intervals use paired Student t with N−1 degrees of freedom and 10,000 percentile bootstrap samples of streams with seed 20261217. The two-sided p-value enumerates all 2^N sign flips. Missing estimates are marked —.

A TIE means all stream differences are within tolerance. WIN or LOSS requires both 95% intervals strictly on the same side of zero and p ≤ 0.05. Other outcomes are NULL_OR_INCONCLUSIVE. With four streams the smallest possible two-sided p is 0.125.

### Overall

| Control | Metric | N | Pairs | Excluded | Zero common | Missing crossings | Treatment | Control mean | Δ | SD | t 95% | Bootstrap 95% | p | Stream W/T/L | Cell W/T/L | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Flat-CAS | normalized_utility_u_tilde | 12 | 144 | 0 | — | — | 0.585185 | 0.585185 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| Flat-CAS | fixed_wall_u_tilde_2s | 12 | 144 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| Flat-CAS | fixed_wall_u_tilde_4s | 12 | 144 | 0 | — | — | 0.0425416 | 0.0468496 | -0.00430793 | 0.010858 | [-0.0112067, 0.00259089] | [-0.011328, 0] | 0.5 | 0/10/2 | 2/137/5 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | fixed_wall_u_tilde_8s | 12 | 144 | 0 | — | — | 0.185763 | 0.182847 | 0.00291657 | 0.0166439 | [-0.00765846, 0.0134916] | [-0.00420598, 0.01323] | 0.78125 | 3/5/4 | 9/124/11 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | fixed_wall_u_tilde_16s | 12 | 144 | 0 | — | — | 0.335652 | 0.335202 | 0.000450568 | 0.00892898 | [-0.00522264, 0.00612377] | [-0.00433171, 0.00529145] | 0.882812 | 4/3/5 | 9/127/8 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | ops_at_matched_utility_0.50 | 12 | 135 | 9 | 9 | 0 | 7.44676 | 7.44676 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/135/0 | TIE |
| Flat-CAS | ops_at_matched_utility_0.50_complete_grid | 12 | 144 | 0 | 9 | 0 | 6.72222 | 6.72222 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_0.50 | 12 | 135 | 9 | 9 | 0 | 22.7254 | 22.8813 | -0.1559 | 0.355146 | [-0.381549, 0.0697494] | [-0.34225, 0.0480857] | 0.157715 | 8/0/4 | 73/0/62 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 12 | 144 | 0 | 9 | 0 | 20.6353 | 20.786 | -0.150667 | 0.315678 | [-0.351239, 0.0499052] | [-0.319784, 0.027096] | 0.126953 | 8/0/4 | 73/9/62 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | ops_at_matched_utility_0.75 | 12 | 135 | 9 | 9 | 0 | 10.4005 | 10.4005 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/135/0 | TIE |
| Flat-CAS | ops_at_matched_utility_0.75_complete_grid | 12 | 144 | 0 | 9 | 0 | 9.48611 | 9.48611 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_0.75 | 12 | 135 | 9 | 9 | 0 | 31.3771 | 31.6276 | -0.25049 | 0.643775 | [-0.659525, 0.158545] | [-0.588875, 0.114028] | 0.214355 | 9/0/3 | 67/0/68 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 12 | 144 | 0 | 9 | 0 | 28.8678 | 29.1192 | -0.251409 | 0.576336 | [-0.617596, 0.114777] | [-0.56968, 0.0603442] | 0.164551 | 9/0/3 | 67/9/68 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | ops_at_matched_utility_1.00 | 12 | 135 | 9 | 9 | 0 | 13.6065 | 13.6065 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/135/0 | TIE |
| Flat-CAS | ops_at_matched_utility_1.00_complete_grid | 12 | 144 | 0 | 9 | 0 | 12.4792 | 12.4792 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_1.00 | 12 | 135 | 9 | 9 | 0 | 36.9324 | 37.3164 | -0.383941 | 0.934386 | [-0.977622, 0.209739] | [-0.928171, 0.0943634] | 0.185059 | 9/0/3 | 67/0/68 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 12 | 144 | 0 | 9 | 0 | 34.084 | 34.4674 | -0.383466 | 0.879065 | [-0.941997, 0.175065] | [-0.915146, 0.0422851] | 0.132324 | 9/0/3 | 67/9/68 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | extract_sec | 12 | 144 | 0 | — | — | 15.9226 | 15.9226 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| Flat-CAS | index_build_sec | 12 | 144 | 0 | — | — | 0.0130292 | 0.000117728 | 0.0129115 | 0.00386675 | [0.0104547, 0.0153683] | [0.0109486, 0.0151746] | 0.000488281 | 0/0/12 | 0/0/144 | LOSS |
| Flat-CAS | invalidate_or_scan_sec | 12 | 144 | 0 | — | — | 6.3528e-05 | 0.0162125 | -0.0161489 | 0.00839242 | [-0.0214812, -0.0108167] | [-0.0212407, -0.0125091] | 0.000488281 | 12/0/0 | 144/0/0 | WIN |
| Flat-CAS | schedule_sec | 12 | 144 | 0 | — | — | 0.015693 | 0.0154119 | 0.000281163 | 0.00211906 | [-0.00106522, 0.00162755] | [-0.000817135, 0.00149013] | 0.670898 | 6/0/6 | 80/0/64 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | lean_verify_sec | 12 | 144 | 0 | — | — | 19.2031 | 19.5615 | -0.358481 | 0.883061 | [-0.919551, 0.20259] | [-0.891717, 0.0750483] | 0.182129 | 9/0/3 | 71/0/73 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | journal_sec | 12 | 144 | 0 | — | — | 0.0813271 | 0.0825404 | -0.00121334 | 0.00947293 | [-0.00723216, 0.00480547] | [-0.00674871, 0.00358314] | 0.687012 | 6/0/6 | 82/0/62 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | in_memory_publish_sec | 12 | 144 | 0 | — | — | 0.0813271 | 0.0825404 | -0.00121334 | 0.00947293 | [-0.00723216, 0.00480547] | [-0.00674871, 0.00358314] | 0.687012 | 6/0/6 | 82/0/62 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | total_e2e_sec | 12 | 144 | 0 | — | — | 35.236 | 35.5986 | -0.362643 | 0.896535 | [-0.932274, 0.206988] | [-0.903202, 0.0781375] | 0.182617 | 9/0/3 | 69/0/75 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | total_e2e_sec_median | 12 | 144 | 0 | — | — | 32.5581 | 33.1782 | -0.620067 | 1.38512 | [-1.50013, 0.259993] | [-1.38209, 0.109565] | 0.149902 | 6/0/6 | 69/0/75 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | total_e2e_sec_p95 | 12 | 144 | 0 | — | — | 57.8483 | 58.2796 | -0.431304 | 1.52037 | [-1.3973, 0.534692] | [-1.34853, 0.284349] | 0.445312 | 6/0/6 | 69/0/75 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | cpu_sec | 12 | 144 | 0 | — | — | 32.7501 | 33.0872 | -0.337188 | 0.834652 | [-0.867501, 0.193125] | [-0.842019, 0.0698396] | 0.180176 | 9/0/3 | 70/0/74 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | lean_cpu_sec | 12 | 144 | 0 | — | — | 17.4265 | 17.7581 | -0.331561 | 0.813857 | [-0.848661, 0.18554] | [-0.824593, 0.0637275] | 0.17334 | 9/0/3 | 71/0/73 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | peak_rss_kb | 12 | 144 | 0 | — | — | 162105 | 161970 | 134.833 | 192.033 | [12.8216, 256.845] | [40.9889, 250.557] | 0.0078125 | 1/2/9 | 8/114/22 | LOSS |
| Flat-CAS | lean_peak_rss_kb | 12 | 144 | 0 | — | — | 966793 | 966796 | -2.97222 | 70.2293 | [-47.5938, 41.6493] | [-38.6965, 37.2507] | 0.87793 | 7/0/5 | 70/11/63 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | preprocess_sec | 12 | 144 | 0 | — | — | 86.0215 | 86.0226 | -0.00107539 | 0.00674118 | [-0.00535853, 0.00320776] | [-0.00498888, 0.00236859] | 0.619141 | 5/0/7 | 80/0/64 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | cold_e2e_sec | 12 | 144 | 0 | — | — | 121.258 | 121.621 | -0.363718 | 0.900943 | [-0.93615, 0.208714] | [-0.906538, 0.0785773] | 0.182129 | 9/0/3 | 69/0/75 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | cold_e2e_sec_median | 12 | 144 | 0 | — | — | 109.448 | 110.295 | -0.846399 | 2.18177 | [-2.23263, 0.53983] | [-2.17843, -0.0198405] | 0.0844727 | 8/0/4 | 69/0/75 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | cold_e2e_sec_p95 | 12 | 144 | 0 | — | — | 188.042 | 188.423 | -0.381146 | 2.01456 | [-1.66113, 0.898842] | [-1.5864, 0.607345] | 0.588867 | 7/0/5 | 69/0/75 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | amortized_e2e_sec | 12 | 144 | 0 | — | — | 52.4403 | 52.8031 | -0.362858 | 0.897414 | [-0.933047, 0.207332] | [-0.90388, 0.0783219] | 0.182617 | 9/0/3 | 69/0/75 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | total_ops | 12 | 144 | 0 | — | — | 12.6181 | 12.6181 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| Lazy_demand_only | normalized_utility_u_tilde | 12 | 144 | 0 | — | — | 0.585185 | 0.585185 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| Lazy_demand_only | fixed_wall_u_tilde_2s | 12 | 144 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| Lazy_demand_only | fixed_wall_u_tilde_4s | 12 | 144 | 0 | — | — | 0.0425416 | 0.0511277 | -0.00858601 | 0.0307756 | [-0.0281399, 0.0109679] | [-0.0265668, 0.000808713] | 1 | 1/10/1 | 3/137/4 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | fixed_wall_u_tilde_8s | 12 | 144 | 0 | — | — | 0.185763 | 0.182598 | 0.00316525 | 0.0123842 | [-0.0047033, 0.0110338] | [-0.00106221, 0.0105651] | 0.75 | 2/7/3 | 8/128/8 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | fixed_wall_u_tilde_16s | 12 | 144 | 0 | — | — | 0.335652 | 0.3411 | -0.00544819 | 0.0159539 | [-0.0155848, 0.00468845] | [-0.0155524, 0.00170859] | 0.296875 | 4/4/4 | 8/126/10 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | ops_at_matched_utility_0.50 | 12 | 135 | 9 | 9 | 0 | 7.44676 | 7.25926 | 0.1875 | 0.273227 | [0.0139001, 0.3611] | [0.0486111, 0.347222] | 0.0625 | 0/7/5 | 0/128/7 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | ops_at_matched_utility_0.50_complete_grid | 12 | 144 | 0 | 9 | 0 | 6.72222 | 6.53472 | 0.1875 | 0.273227 | [0.0139001, 0.3611] | [0.0486111, 0.347222] | 0.0625 | 0/7/5 | 0/137/7 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_0.50 | 12 | 135 | 9 | 9 | 0 | 22.7254 | 22.5784 | 0.146999 | 0.368893 | [-0.0873843, 0.381383] | [-0.0461369, 0.359774] | 0.20459 | 5/0/7 | 64/0/71 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 12 | 144 | 0 | 9 | 0 | 20.6353 | 20.5036 | 0.131692 | 0.324469 | [-0.074466, 0.337849] | [-0.0439598, 0.310538] | 0.186035 | 5/0/7 | 64/9/71 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | ops_at_matched_utility_0.75 | 12 | 135 | 9 | 9 | 0 | 10.4005 | 10.0602 | 0.340278 | 0.313627 | [0.141008, 0.539547] | [0.189815, 0.520833] | 0.000976562 | 0/1/11 | 0/114/21 | LOSS |
| Lazy_demand_only | ops_at_matched_utility_0.75_complete_grid | 12 | 144 | 0 | 9 | 0 | 9.48611 | 9.15278 | 0.333333 | 0.317821 | [0.1314, 0.535267] | [0.180556, 0.513889] | 0.000976562 | 0/1/11 | 0/123/21 | LOSS |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_0.75 | 12 | 135 | 9 | 9 | 0 | 31.3771 | 30.9354 | 0.441768 | 0.650492 | [0.0284657, 0.855071] | [0.119232, 0.816288] | 0.0268555 | 2/0/10 | 60/0/75 | LOSS |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 12 | 144 | 0 | 9 | 0 | 28.8678 | 28.4709 | 0.396907 | 0.562272 | [0.0396565, 0.754158] | [0.112284, 0.716707] | 0.0258789 | 2/0/10 | 60/9/75 | LOSS |
| Lazy_demand_only | ops_at_matched_utility_1.00 | 12 | 135 | 9 | 9 | 0 | 13.6065 | 13.3704 | 0.236111 | 0.278156 | [0.059379, 0.412843] | [0.106481, 0.400521] | 0.00390625 | 0/3/9 | 0/122/13 | LOSS |
| Lazy_demand_only | ops_at_matched_utility_1.00_complete_grid | 12 | 144 | 0 | 9 | 0 | 12.4792 | 12.25 | 0.229167 | 0.280073 | [0.051217, 0.407116] | [0.103993, 0.395833] | 0.00390625 | 0/3/9 | 0/131/13 | LOSS |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_1.00 | 12 | 135 | 9 | 9 | 0 | 36.9324 | 36.6832 | 0.249264 | 0.663588 | [-0.172359, 0.670888] | [-0.0499434, 0.655374] | 0.220215 | 3/0/9 | 69/0/66 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 12 | 144 | 0 | 9 | 0 | 34.084 | 33.8843 | 0.199706 | 0.528205 | [-0.135899, 0.535311] | [-0.0519507, 0.514963] | 0.22168 | 3/0/9 | 69/9/66 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | extract_sec | 12 | 144 | 0 | — | — | 15.9226 | 15.9226 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| Lazy_demand_only | index_build_sec | 12 | 144 | 0 | — | — | 0.0130292 | 0.0136198 | -0.000590563 | 0.000995298 | [-0.00122295, 4.18197e-05] | [-0.00111466, -3.72875e-05] | 0.0678711 | 8/0/4 | 71/0/73 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | invalidate_or_scan_sec | 12 | 144 | 0 | — | — | 6.3528e-05 | 6.2159e-05 | 1.36898e-06 | 1.25163e-05 | [-6.58348e-06, 9.32144e-06] | [-4.87172e-06, 8.56442e-06] | 0.743652 | 7/0/5 | 72/0/72 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | schedule_sec | 12 | 144 | 0 | — | — | 0.015693 | 0.0147037 | 0.000989293 | 0.0025063 | [-0.000603133, 0.00258172] | [-0.000224916, 0.00247093] | 0.248535 | 6/0/6 | 67/0/77 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | lean_verify_sec | 12 | 144 | 0 | — | — | 19.2031 | 18.9896 | 0.213418 | 0.564078 | [-0.14498, 0.571816] | [-0.0493935, 0.554707] | 0.217773 | 4/0/8 | 72/0/72 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | journal_sec | 12 | 144 | 0 | — | — | 0.0813271 | 0.0797517 | 0.00157536 | 0.00672797 | [-0.00269938, 0.00585011] | [-0.00154945, 0.00567756] | 0.532227 | 5/0/7 | 67/0/77 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | in_memory_publish_sec | 12 | 144 | 0 | — | — | 0.0813271 | 0.0797517 | 0.00157536 | 0.00672797 | [-0.00269938, 0.00585011] | [-0.00154945, 0.00567756] | 0.532227 | 5/0/7 | 67/0/77 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | total_e2e_sec | 12 | 144 | 0 | — | — | 35.236 | 35.0206 | 0.215407 | 0.567497 | [-0.145164, 0.575977] | [-0.0487568, 0.558593] | 0.21582 | 3/0/9 | 72/0/72 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | total_e2e_sec_median | 12 | 144 | 0 | — | — | 32.5581 | 32.3745 | 0.183626 | 0.820534 | [-0.337716, 0.704969] | [-0.18814, 0.681785] | 0.552246 | 7/0/5 | 72/0/72 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | total_e2e_sec_p95 | 12 | 144 | 0 | — | — | 57.8483 | 58.0966 | -0.248231 | 1.99897 | [-1.51832, 1.02186] | [-1.45178, 0.704433] | 0.700195 | 5/0/7 | 72/0/72 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | cpu_sec | 12 | 144 | 0 | — | — | 32.7501 | 32.552 | 0.198091 | 0.514076 | [-0.128537, 0.524719] | [-0.0427436, 0.506828] | 0.208496 | 3/0/9 | 71/0/73 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | lean_cpu_sec | 12 | 144 | 0 | — | — | 17.4265 | 17.2374 | 0.189107 | 0.498836 | [-0.127838, 0.506052] | [-0.0445984, 0.489788] | 0.220703 | 3/0/9 | 72/0/72 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | peak_rss_kb | 12 | 144 | 0 | — | — | 162105 | 162044 | 61.3611 | 109.285 | [-8.07547, 130.798] | [5.77778, 126.806] | 0.09375 | 1/6/5 | 3/131/10 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | lean_peak_rss_kb | 12 | 144 | 0 | — | — | 966793 | 966786 | 7.55556 | 38.7635 | [-17.0736, 32.1847] | [-12.891, 29.3062] | 0.507324 | 7/0/5 | 62/17/65 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | preprocess_sec | 12 | 144 | 0 | — | — | 86.0215 | 86.022 | -0.000463841 | 0.00527388 | [-0.0038147, 0.00288702] | [-0.0033978, 0.00228856] | 0.824219 | 5/0/7 | 77/0/67 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | cold_e2e_sec | 12 | 144 | 0 | — | — | 121.258 | 121.043 | 0.214943 | 0.564551 | [-0.143755, 0.573641] | [-0.0486066, 0.556246] | 0.214355 | 3/0/9 | 71/0/73 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | cold_e2e_sec_median | 12 | 144 | 0 | — | — | 109.448 | 109.85 | -0.401387 | 0.601277 | [-0.78342, -0.0193541] | [-0.724839, -0.0773736] | 0.0439453 | 9/0/3 | 71/0/73 | WIN |
| Lazy_demand_only | cold_e2e_sec_p95 | 12 | 144 | 0 | — | — | 188.042 | 188.295 | -0.252869 | 1.09529 | [-0.948785, 0.443048] | [-0.852263, 0.33654] | 0.438477 | 7/0/5 | 71/0/73 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | amortized_e2e_sec | 12 | 144 | 0 | — | — | 52.4403 | 52.225 | 0.215314 | 0.566905 | [-0.14488, 0.575508] | [-0.0487313, 0.558452] | 0.215332 | 3/0/9 | 72/0/72 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | total_ops | 12 | 144 | 0 | — | — | 12.6181 | 12.3889 | 0.229167 | 0.280073 | [0.051217, 0.407116] | [0.103993, 0.395833] | 0.00390625 | 0/3/9 | 0/131/13 | LOSS |
| M3_full_wipe | normalized_utility_u_tilde | 12 | 144 | 0 | — | — | 0.585185 | 0.138421 | 0.446764 | 0.193071 | [0.324092, 0.569435] | [0.344728, 0.553244] | 0.000488281 | 12/0/0 | 134/10/0 | WIN |
| M3_full_wipe | fixed_wall_u_tilde_2s | 12 | 144 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| M3_full_wipe | fixed_wall_u_tilde_4s | 12 | 144 | 0 | — | — | 0.0425416 | 0.000493625 | 0.042048 | 0.0838443 | [-0.0112241, 0.0953201] | [0.00459417, 0.0926802] | 0.0625 | 5/7/0 | 33/111/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | fixed_wall_u_tilde_8s | 12 | 144 | 0 | — | — | 0.185763 | 0.015381 | 0.170382 | 0.196909 | [0.0452725, 0.295492] | [0.0713064, 0.282672] | 0.0078125 | 8/4/0 | 88/56/0 | WIN |
| M3_full_wipe | fixed_wall_u_tilde_16s | 12 | 144 | 0 | — | — | 0.335652 | 0.053833 | 0.281819 | 0.279209 | [0.104418, 0.45922] | [0.137409, 0.436355] | 0.00195312 | 10/2/0 | 101/43/0 | WIN |
| M3_full_wipe | ops_at_matched_utility_0.50 | 12 | 84 | 60 | 60 | 0 | 3.61111 | 11.2639 | -7.65278 | 4.16906 | [-10.3017, -5.00388] | [-9.97222, -5.47188] | 0.000488281 | 12/0/0 | 84/0/0 | WIN |
| M3_full_wipe | ops_at_matched_utility_0.50_complete_grid | 12 | 144 | 0 | 60 | 0 | 2.15278 | 6.33333 | -4.18056 | 1.94392 | [-5.41566, -2.94545] | [-5.24306, -3.14583] | 0.000488281 | 12/0/0 | 84/60/0 | WIN |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_0.50 | 12 | 84 | 60 | 60 | 0 | 12.767 | 23.3185 | -10.5515 | 9.47244 | [-16.57, -4.53296] | [-16.3301, -6.31629] | 0.000488281 | 12/0/0 | 83/0/1 | WIN |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 12 | 144 | 0 | 60 | 0 | 7.60566 | 13.8898 | -6.28411 | 7.14519 | [-10.8239, -1.74428] | [-10.7159, -3.44542] | 0.000488281 | 12/0/0 | 83/60/1 | WIN |
| M3_full_wipe | ops_at_matched_utility_0.75 | 12 | 84 | 60 | 60 | 0 | 5.23148 | 17.3935 | -12.162 | 5.07721 | [-15.3879, -8.93613] | [-14.8333, -9.35648] | 0.000488281 | 12/0/0 | 84/0/0 | WIN |
| M3_full_wipe | ops_at_matched_utility_0.75_complete_grid | 12 | 144 | 0 | 60 | 0 | 3.07639 | 9.70833 | -6.63194 | 2.27538 | [-8.07765, -5.18624] | [-7.81944, -5.35417] | 0.000488281 | 12/0/0 | 84/60/0 | WIN |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_0.75 | 12 | 84 | 60 | 60 | 0 | 15.245 | 37.3625 | -22.1175 | 21.2806 | [-35.6385, -8.59642] | [-35.1538, -12.3488] | 0.000488281 | 12/0/0 | 83/0/1 | WIN |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 12 | 144 | 0 | 60 | 0 | 9.05806 | 22.0393 | -12.9813 | 15.7698 | [-23.0009, -2.96161] | [-22.8338, -6.543] | 0.000488281 | 12/0/0 | 83/60/1 | WIN |
| M3_full_wipe | ops_at_matched_utility_1.00 | 12 | 84 | 60 | 60 | 0 | 6.69213 | 20.5718 | -13.8796 | 4.68705 | [-16.8576, -10.9016] | [-16.3796, -11.3332] | 0.000488281 | 12/0/0 | 84/0/0 | WIN |
| M3_full_wipe | ops_at_matched_utility_1.00_complete_grid | 12 | 144 | 0 | 60 | 0 | 3.875 | 11.5139 | -7.63889 | 2.07356 | [-8.95637, -6.32141] | [-8.77083, -6.54861] | 0.000488281 | 12/0/0 | 84/60/0 | WIN |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_1.00 | 12 | 84 | 60 | 60 | 0 | 18.1187 | 41.3471 | -23.2284 | 22.0072 | [-37.2111, -9.24571] | [-36.8523, -13.6751] | 0.000488281 | 12/0/0 | 83/0/1 | WIN |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 12 | 144 | 0 | 60 | 0 | 10.7492 | 24.4196 | -13.6705 | 16.7333 | [-24.3023, -3.03863] | [-24.0462, -7.26118] | 0.000488281 | 12/0/0 | 83/60/1 | WIN |
| M3_full_wipe | extract_sec | 12 | 144 | 0 | — | — | 15.9226 | 15.9226 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| M3_full_wipe | index_build_sec | 12 | 144 | 0 | — | — | 0.0130292 | 0.000103478 | 0.0129257 | 0.00386364 | [0.0104709, 0.0153806] | [0.0109589, 0.0151825] | 0.000488281 | 0/0/12 | 0/0/144 | LOSS |
| M3_full_wipe | invalidate_or_scan_sec | 12 | 144 | 0 | — | — | 6.3528e-05 | 1.05049e-05 | 5.30231e-05 | 2.47239e-05 | [3.73143e-05, 6.87319e-05] | [3.95707e-05, 6.59423e-05] | 0.000488281 | 0/0/12 | 1/0/143 | LOSS |
| M3_full_wipe | schedule_sec | 12 | 144 | 0 | — | — | 0.015693 | 0.00106012 | 0.0146329 | 0.00813884 | [0.00946174, 0.0198041] | [0.0104398, 0.0191682] | 0.000488281 | 0/0/12 | 0/0/144 | LOSS |
| M3_full_wipe | lean_verify_sec | 12 | 144 | 0 | — | — | 19.2031 | 20.5197 | -1.31662 | 1.88528 | [-2.51447, -0.118766] | [-2.30871, -0.265957] | 0.0371094 | 10/0/2 | 77/0/67 | WIN |
| M3_full_wipe | journal_sec | 12 | 144 | 0 | — | — | 0.0813271 | 0.01978 | 0.0615471 | 0.0566761 | [0.0255367, 0.0975574] | [0.0332282, 0.0940605] | 0.000488281 | 0/0/12 | 16/0/128 | LOSS |
| M3_full_wipe | in_memory_publish_sec | 12 | 144 | 0 | — | — | 0.0813271 | 0.01978 | 0.0615471 | 0.0566761 | [0.0255367, 0.0975574] | [0.0332282, 0.0940605] | 0.000488281 | 0/0/12 | 16/0/128 | LOSS |
| M3_full_wipe | total_e2e_sec | 12 | 144 | 0 | — | — | 35.236 | 36.4634 | -1.22739 | 1.84229 | [-2.39792, -0.0568549] | [-2.19013, -0.196955] | 0.0454102 | 10/0/2 | 75/0/69 | WIN |
| M3_full_wipe | total_e2e_sec_median | 12 | 144 | 0 | — | — | 32.5581 | 33.1 | -0.541925 | 2.26585 | [-1.98158, 0.897729] | [-1.78693, 0.695382] | 0.415527 | 6/0/6 | 75/0/69 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | total_e2e_sec_p95 | 12 | 144 | 0 | — | — | 57.8483 | 58.7545 | -0.906206 | 4.02212 | [-3.46174, 1.64933] | [-3.10086, 1.26778] | 0.45166 | 6/0/6 | 75/0/69 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | cpu_sec | 12 | 144 | 0 | — | — | 32.7501 | 33.8959 | -1.14583 | 1.69912 | [-2.22539, -0.0662618] | [-2.03538, -0.196634] | 0.0429688 | 10/0/2 | 73/0/71 | WIN |
| M3_full_wipe | lean_cpu_sec | 12 | 144 | 0 | — | — | 17.4265 | 18.6432 | -1.21669 | 1.71275 | [-2.30491, -0.128457] | [-2.11255, -0.261478] | 0.0356445 | 10/0/2 | 77/0/67 | WIN |
| M3_full_wipe | peak_rss_kb | 12 | 144 | 0 | — | — | 162105 | 161963 | 142.167 | 232.347 | [-5.45951, 289.793] | [32.1104, 280.594] | 0.0234375 | 2/2/8 | 9/119/16 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | lean_peak_rss_kb | 12 | 144 | 0 | — | — | 966793 | 966118 | 675.222 | 1097.94 | [-22.3738, 1372.82] | [155.86, 1350.29] | 0.0224609 | 4/0/8 | 50/11/83 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | preprocess_sec | 12 | 144 | 0 | — | — | 86.0215 | 85.9995 | 0.0220697 | 0.00839507 | [0.0167357, 0.0274036] | [0.0178388, 0.0268795] | 0.000488281 | 0/0/12 | 0/0/144 | LOSS |
| M3_full_wipe | cold_e2e_sec | 12 | 144 | 0 | — | — | 121.258 | 122.463 | -1.20532 | 1.84216 | [-2.37577, -0.034866] | [-2.16943, -0.176334] | 0.0473633 | 10/0/2 | 73/0/71 | WIN |
| M3_full_wipe | cold_e2e_sec_median | 12 | 144 | 0 | — | — | 109.448 | 110.204 | -0.756339 | 1.70767 | [-1.84134, 0.328666] | [-1.7317, 0.143967] | 0.158691 | 8/0/4 | 73/0/71 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | cold_e2e_sec_p95 | 12 | 144 | 0 | — | — | 188.042 | 185.523 | 2.51906 | 7.01164 | [-1.93592, 6.97404] | [-0.689071, 6.80753] | 0.26123 | 4/0/8 | 73/0/71 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | amortized_e2e_sec | 12 | 144 | 0 | — | — | 52.4403 | 53.6632 | -1.22298 | 1.84226 | [-2.39349, -0.0524591] | [-2.18599, -0.193327] | 0.0458984 | 10/0/2 | 74/0/70 | WIN |
| M3_full_wipe | total_ops | 12 | 144 | 0 | — | — | 12.6181 | 14.9861 | -2.36806 | 2.26453 | [-3.80687, -0.929241] | [-3.69444, -1.27778] | 0.000488281 | 12/0/0 | 48/96/0 | WIN |
| F_01_inc_coarse | normalized_utility_u_tilde | 12 | 144 | 0 | — | — | 0.585185 | 0.27243 | 0.312754 | 0.161713 | [0.210007, 0.415501] | [0.227704, 0.403512] | 0.000488281 | 12/0/0 | 128/16/0 | WIN |
| F_01_inc_coarse | fixed_wall_u_tilde_2s | 12 | 144 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| F_01_inc_coarse | fixed_wall_u_tilde_4s | 12 | 144 | 0 | — | — | 0.0425416 | 0.0296248 | 0.0129168 | 0.0467783 | [-0.0168047, 0.0426383] | [-0.0110947, 0.0399949] | 0.4375 | 4/7/1 | 26/116/2 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | fixed_wall_u_tilde_8s | 12 | 144 | 0 | — | — | 0.185763 | 0.063189 | 0.122574 | 0.15735 | [0.022599, 0.22255] | [0.0464431, 0.215102] | 0.0078125 | 8/4/0 | 83/61/0 | WIN |
| F_01_inc_coarse | fixed_wall_u_tilde_16s | 12 | 144 | 0 | — | — | 0.335652 | 0.126017 | 0.209635 | 0.211263 | [0.075405, 0.343866] | [0.103293, 0.330994] | 0.00195312 | 10/2/0 | 97/47/0 | WIN |
| F_01_inc_coarse | ops_at_matched_utility_0.50 | 12 | 111 | 33 | 33 | 0 | 4.31019 | 10.0162 | -5.70602 | 3.10814 | [-7.68084, -3.7312] | [-7.40052, -4.05781] | 0.000488281 | 12/0/0 | 92/19/0 | WIN |
| F_01_inc_coarse | ops_at_matched_utility_0.50_complete_grid | 12 | 144 | 0 | 33 | 0 | 3.04167 | 7.29167 | -4.25 | 2.6688 | [-5.94567, -2.55433] | [-5.76406, -2.9026] | 0.000488281 | 12/0/0 | 92/52/0 | WIN |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_0.50 | 12 | 111 | 33 | 33 | 0 | 14.4781 | 25.2435 | -10.7654 | 8.37575 | [-16.0871, -5.44372] | [-15.3804, -6.35594] | 0.000488281 | 12/0/0 | 101/0/10 | WIN |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 12 | 144 | 0 | 33 | 0 | 11.0399 | 19.0263 | -7.98641 | 6.80947 | [-12.3129, -3.65988] | [-11.9011, -4.55178] | 0.000488281 | 12/0/0 | 101/33/10 | WIN |
| F_01_inc_coarse | ops_at_matched_utility_0.75 | 12 | 111 | 33 | 33 | 0 | 6.44444 | 13.5394 | -7.09491 | 3.81334 | [-9.51779, -4.67202] | [-9.12512, -4.96753] | 0.000976562 | 11/1/0 | 91/20/0 | WIN |
| F_01_inc_coarse | ops_at_matched_utility_0.75_complete_grid | 12 | 144 | 0 | 33 | 0 | 4.70833 | 9.86111 | -5.15278 | 2.8663 | [-6.97394, -3.33162] | [-6.70139, -3.60417] | 0.000976562 | 11/1/0 | 91/53/0 | WIN |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_0.75 | 12 | 111 | 33 | 33 | 0 | 19.4219 | 34.2074 | -14.7855 | 13.7572 | [-23.5264, -6.04465] | [-22.9504, -8.02081] | 0.000488281 | 12/0/0 | 103/0/8 | WIN |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 12 | 144 | 0 | 33 | 0 | 15.0689 | 26.2033 | -11.1343 | 12.2472 | [-18.9159, -3.3528] | [-18.8103, -5.78059] | 0.000488281 | 12/0/0 | 103/33/8 | WIN |
| F_01_inc_coarse | ops_at_matched_utility_1.00 | 12 | 111 | 33 | 33 | 0 | 7.97917 | 17.0718 | -9.09259 | 3.53399 | [-11.338, -6.8472] | [-10.875, -7.07396] | 0.000488281 | 12/0/0 | 96/14/1 | WIN |
| F_01_inc_coarse | ops_at_matched_utility_1.00_complete_grid | 12 | 144 | 0 | 33 | 0 | 5.86806 | 12.4375 | -6.56944 | 2.37273 | [-8.077, -5.06188] | [-7.83333, -5.26389] | 0.000488281 | 12/0/0 | 96/47/1 | WIN |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_1.00 | 12 | 111 | 33 | 33 | 0 | 24.2334 | 39.9905 | -15.7571 | 12.7705 | [-23.8711, -7.64305] | [-23.2835, -9.43953] | 0.000488281 | 12/0/0 | 106/0/5 | WIN |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 12 | 144 | 0 | 33 | 0 | 19.1697 | 30.7871 | -11.6174 | 11.0439 | [-18.6344, -4.60043] | [-18.4773, -6.70979] | 0.000488281 | 12/0/0 | 106/33/5 | WIN |
| F_01_inc_coarse | extract_sec | 12 | 144 | 0 | — | — | 15.9226 | 15.9226 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| F_01_inc_coarse | index_build_sec | 12 | 144 | 0 | — | — | 0.0130292 | 0.000105315 | 0.0129239 | 0.00386849 | [0.010466, 0.0153818] | [0.0109607, 0.0151838] | 0.000488281 | 0/0/12 | 0/0/144 | LOSS |
| F_01_inc_coarse | invalidate_or_scan_sec | 12 | 144 | 0 | — | — | 6.3528e-05 | 6.17134e-05 | 1.81458e-06 | 1.52847e-05 | [-7.89684e-06, 1.1526e-05] | [-6.58027e-06, 9.76619e-06] | 0.682129 | 4/0/8 | 67/0/77 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | schedule_sec | 12 | 144 | 0 | — | — | 0.015693 | 0.00104054 | 0.0146525 | 0.00806495 | [0.00952827, 0.0197767] | [0.0105211, 0.0191416] | 0.000488281 | 0/0/12 | 0/0/144 | LOSS |
| F_01_inc_coarse | lean_verify_sec | 12 | 144 | 0 | — | — | 19.2031 | 21.0865 | -1.88345 | 2.24819 | [-3.31188, -0.455011] | [-3.25747, -0.775913] | 0.00488281 | 11/0/1 | 89/0/55 | WIN |
| F_01_inc_coarse | journal_sec | 12 | 144 | 0 | — | — | 0.0813271 | 0.0428513 | 0.0384757 | 0.0535018 | [0.00448234, 0.0724692] | [0.0148563, 0.0709566] | 0.00195312 | 1/0/11 | 29/0/115 | LOSS |
| F_01_inc_coarse | in_memory_publish_sec | 12 | 144 | 0 | — | — | 0.0813271 | 0.0428513 | 0.0384757 | 0.0535018 | [0.00448234, 0.0724692] | [0.0148563, 0.0709566] | 0.00195312 | 1/0/11 | 29/0/115 | LOSS |
| F_01_inc_coarse | total_e2e_sec | 12 | 144 | 0 | — | — | 35.236 | 37.0533 | -1.81734 | 2.22505 | [-3.23106, -0.403611] | [-3.17817, -0.723695] | 0.00537109 | 11/0/1 | 86/0/58 | WIN |
| F_01_inc_coarse | total_e2e_sec_median | 12 | 144 | 0 | — | — | 32.5581 | 33.8068 | -1.24865 | 1.79719 | [-2.39053, -0.106768] | [-2.21844, -0.269542] | 0.0351562 | 10/0/2 | 86/0/58 | WIN |
| F_01_inc_coarse | total_e2e_sec_p95 | 12 | 144 | 0 | — | — | 57.8483 | 59.6263 | -1.77793 | 3.06515 | [-3.72543, 0.169578] | [-3.47794, -0.202572] | 0.0678711 | 6/0/6 | 86/0/58 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | cpu_sec | 12 | 144 | 0 | — | — | 32.7501 | 34.4419 | -1.69189 | 2.06409 | [-3.00336, -0.380431] | [-2.95378, -0.67991] | 0.00537109 | 11/0/1 | 86/0/58 | WIN |
| F_01_inc_coarse | lean_cpu_sec | 12 | 144 | 0 | — | — | 17.4265 | 19.1488 | -1.72227 | 2.08841 | [-3.04917, -0.395356] | [-3.00567, -0.701495] | 0.00488281 | 11/0/1 | 92/0/52 | WIN |
| F_01_inc_coarse | peak_rss_kb | 12 | 144 | 0 | — | — | 162105 | 161951 | 153.806 | 234.113 | [5.05752, 302.554] | [41.5278, 292.056] | 0.00585938 | 1/1/10 | 10/112/22 | LOSS |
| F_01_inc_coarse | lean_peak_rss_kb | 12 | 144 | 0 | — | — | 966793 | 966703 | 90.5833 | 596.204 | [-288.227, 469.393] | [-222.046, 425.697] | 0.616699 | 4/0/8 | 63/10/71 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | preprocess_sec | 12 | 144 | 0 | — | — | 86.0215 | 85.9995 | 0.0220598 | 0.00840557 | [0.0167191, 0.0274004] | [0.0178232, 0.026876] | 0.000488281 | 0/0/12 | 0/0/144 | LOSS |
| F_01_inc_coarse | cold_e2e_sec | 12 | 144 | 0 | — | — | 121.258 | 123.053 | -1.79528 | 2.22059 | [-3.20618, -0.38438] | [-3.15289, -0.704306] | 0.00537109 | 11/0/1 | 83/0/61 | WIN |
| F_01_inc_coarse | cold_e2e_sec_median | 12 | 144 | 0 | — | — | 109.448 | 110.663 | -1.21488 | 2.08694 | [-2.54086, 0.111094] | [-2.44228, -0.184518] | 0.0625 | 9/0/3 | 83/0/61 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | cold_e2e_sec_p95 | 12 | 144 | 0 | — | — | 188.042 | 186.93 | 1.11206 | 4.30116 | [-1.62077, 3.84489] | [-1.00507, 3.65853] | 0.411133 | 7/0/5 | 83/0/61 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | amortized_e2e_sec | 12 | 144 | 0 | — | — | 52.4403 | 54.2532 | -1.81293 | 2.22415 | [-3.22609, -0.399766] | [-3.17347, -0.719693] | 0.00537109 | 11/0/1 | 86/0/58 | WIN |
| F_01_inc_coarse | total_ops | 12 | 144 | 0 | — | — | 12.6181 | 14.5417 | -1.92361 | 1.89112 | [-3.12517, -0.722051] | [-3.07639, -1.13194] | 0.000488281 | 12/0/0 | 48/96/0 | WIN |
| F_01_inc_decl_fifo | normalized_utility_u_tilde | 12 | 144 | 0 | — | — | 0.585185 | 0.432254 | 0.15293 | 0.072269 | [0.107013, 0.198848] | [0.113848, 0.19235] | 0.000488281 | 12/0/0 | 120/24/0 | WIN |
| F_01_inc_decl_fifo | fixed_wall_u_tilde_2s | 12 | 144 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| F_01_inc_decl_fifo | fixed_wall_u_tilde_4s | 12 | 144 | 0 | — | — | 0.0425416 | 0.0449735 | -0.00243188 | 0.0246498 | [-0.0180936, 0.0132299] | [-0.0177112, 0.0104155] | 1 | 1/10/1 | 6/136/2 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | fixed_wall_u_tilde_8s | 12 | 144 | 0 | — | — | 0.185763 | 0.149448 | 0.0363151 | 0.0451995 | [0.00759674, 0.0650335] | [0.0136032, 0.0629153] | 0.015625 | 7/5/0 | 60/84/0 | WIN |
| F_01_inc_decl_fifo | fixed_wall_u_tilde_16s | 12 | 144 | 0 | — | — | 0.335652 | 0.26432 | 0.0713322 | 0.0608649 | [0.0326604, 0.110004] | [0.0390763, 0.105754] | 0.00195312 | 10/2/0 | 89/53/2 | WIN |
| F_01_inc_decl_fifo | ops_at_matched_utility_0.50 | 12 | 123 | 21 | 21 | 0 | 5.46991 | 8.11806 | -2.64815 | 2.79285 | [-4.42264, -0.873658] | [-4.27778, -1.30093] | 0.000976562 | 11/1/0 | 56/66/1 | WIN |
| F_01_inc_decl_fifo | ops_at_matched_utility_0.50_complete_grid | 12 | 144 | 0 | 21 | 0 | 4.35417 | 6.09722 | -1.74306 | 1.37779 | [-2.61846, -0.867649] | [-2.53472, -1.04861] | 0.000976562 | 11/1/0 | 56/87/1 | WIN |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_0.50 | 12 | 123 | 21 | 21 | 0 | 16.8055 | 22.6452 | -5.83973 | 7.36399 | [-10.5186, -1.16087] | [-10.1455, -2.16016] | 0.000488281 | 12/0/0 | 87/0/36 | WIN |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 12 | 144 | 0 | 21 | 0 | 13.7881 | 17.6976 | -3.90954 | 4.40194 | [-6.7064, -1.11267] | [-6.40051, -1.69537] | 0.000488281 | 12/0/0 | 87/21/36 | WIN |
| F_01_inc_decl_fifo | ops_at_matched_utility_0.75 | 12 | 123 | 21 | 21 | 0 | 7.64583 | 10.8148 | -3.16898 | 3.49489 | [-5.38953, -0.948431] | [-5.16441, -1.39583] | 0.00585938 | 9/2/1 | 54/62/7 | WIN |
| F_01_inc_decl_fifo | ops_at_matched_utility_0.75_complete_grid | 12 | 144 | 0 | 21 | 0 | 6.23611 | 8.31944 | -2.08333 | 1.97491 | [-3.33813, -0.828538] | [-3.16684, -1.04167] | 0.00585938 | 9/2/1 | 54/83/7 | WIN |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_0.75 | 12 | 123 | 21 | 21 | 0 | 23.3073 | 31.6956 | -8.3883 | 11.1184 | [-15.4526, -1.32401] | [-14.9398, -2.92794] | 0.00439453 | 10/0/2 | 80/0/43 | WIN |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 12 | 144 | 0 | 21 | 0 | 19.6779 | 25.5253 | -5.84745 | 7.50756 | [-10.6175, -1.07738] | [-10.296, -2.22004] | 0.00439453 | 10/0/2 | 80/21/43 | WIN |
| F_01_inc_decl_fifo | ops_at_matched_utility_1.00 | 12 | 123 | 21 | 21 | 0 | 9.59259 | 14.8333 | -5.24074 | 3.77634 | [-7.64011, -2.84137] | [-7.33831, -3.27083] | 0.000976562 | 11/1/0 | 79/43/1 | WIN |
| F_01_inc_decl_fifo | ops_at_matched_utility_1.00_complete_grid | 12 | 144 | 0 | 21 | 0 | 7.875 | 11.6597 | -3.78472 | 1.98016 | [-5.04286, -2.52659] | [-4.80556, -2.70139] | 0.000976562 | 11/1/0 | 79/64/1 | WIN |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_1.00 | 12 | 123 | 21 | 21 | 0 | 28.1222 | 38.1352 | -10.013 | 11.4369 | [-17.2797, -2.74638] | [-16.7231, -4.39718] | 0.000976562 | 11/0/1 | 93/0/30 | WIN |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 12 | 144 | 0 | 21 | 0 | 23.7518 | 30.985 | -7.23319 | 8.10982 | [-12.3859, -2.08045] | [-12.0812, -3.37317] | 0.000976562 | 11/0/1 | 93/21/30 | WIN |
| F_01_inc_decl_fifo | extract_sec | 12 | 144 | 0 | — | — | 15.9226 | 15.9226 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| F_01_inc_decl_fifo | index_build_sec | 12 | 144 | 0 | — | — | 0.0130292 | 0.0136254 | -0.000596152 | 0.0023629 | [-0.00209747, 0.000905165] | [-0.00195185, 0.000587599] | 0.395996 | 5/0/7 | 73/0/71 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | invalidate_or_scan_sec | 12 | 144 | 0 | — | — | 6.3528e-05 | 6.80388e-05 | -4.51078e-06 | 1.54515e-05 | [-1.43282e-05, 5.30662e-06] | [-1.21678e-05, 4.49852e-06] | 0.335938 | 9/0/3 | 86/0/58 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | schedule_sec | 12 | 144 | 0 | — | — | 0.015693 | 0.0154179 | 0.000275177 | 0.00458916 | [-0.00264063, 0.00319099] | [-0.00208929, 0.00290431] | 0.84668 | 7/0/5 | 62/0/82 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | lean_verify_sec | 12 | 144 | 0 | — | — | 19.2031 | 20.1489 | -0.945834 | 1.94386 | [-2.1809, 0.289232] | [-2.06008, 0.0353485] | 0.126465 | 9/0/3 | 81/0/63 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | journal_sec | 12 | 144 | 0 | — | — | 0.0813271 | 0.0819 | -0.000572878 | 0.0188586 | [-0.0125551, 0.0114093] | [-0.0119488, 0.00709025] | 0.98291 | 3/0/9 | 59/0/85 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | in_memory_publish_sec | 12 | 144 | 0 | — | — | 0.0813271 | 0.0819 | -0.000572878 | 0.0188586 | [-0.0125551, 0.0114093] | [-0.0119488, 0.00709025] | 0.98291 | 3/0/9 | 59/0/85 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | total_e2e_sec | 12 | 144 | 0 | — | — | 35.236 | 36.1827 | -0.946695 | 1.94579 | [-2.18299, 0.289601] | [-2.06186, 0.0353729] | 0.126465 | 9/0/3 | 80/0/64 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | total_e2e_sec_median | 12 | 144 | 0 | — | — | 32.5581 | 33.5965 | -1.03839 | 3.3643 | [-3.17596, 1.09918] | [-3.10989, 0.465449] | 0.363281 | 9/0/3 | 80/0/64 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | total_e2e_sec_p95 | 12 | 144 | 0 | — | — | 57.8483 | 60.0952 | -2.24684 | 6.51882 | [-6.3887, 1.89502] | [-6.24968, 0.2327] | 0.210449 | 6/0/6 | 80/0/64 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | cpu_sec | 12 | 144 | 0 | — | — | 32.7501 | 33.6467 | -0.896655 | 1.8061 | [-2.04419, 0.250884] | [-1.93055, 0.0133633] | 0.117676 | 9/0/3 | 81/0/63 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | lean_cpu_sec | 12 | 144 | 0 | — | — | 17.4265 | 18.3048 | -0.878282 | 1.78697 | [-2.01367, 0.257103] | [-1.90382, 0.0232599] | 0.12207 | 9/0/3 | 81/0/63 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | peak_rss_kb | 12 | 144 | 0 | — | — | 162105 | 161864 | 240.889 | 503.548 | [-79.0501, 560.828] | [41, 554.722] | 0.03125 | 2/2/8 | 8/116/20 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | lean_peak_rss_kb | 12 | 144 | 0 | — | — | 966793 | 966825 | -31.5556 | 662.597 | [-452.55, 389.439] | [-375.784, 343.266] | 0.922363 | 7/0/5 | 73/12/59 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | preprocess_sec | 12 | 144 | 0 | — | — | 86.0215 | 86.0214 | 0.000160343 | 0.00690088 | [-0.00422427, 0.00454496] | [-0.00357716, 0.00395439] | 0.941895 | 4/0/8 | 73/0/71 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | cold_e2e_sec | 12 | 144 | 0 | — | — | 121.258 | 122.204 | -0.946534 | 1.94575 | [-2.18281, 0.289738] | [-2.06003, 0.0365457] | 0.12793 | 9/0/3 | 80/0/64 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | cold_e2e_sec_median | 12 | 144 | 0 | — | — | 109.448 | 110.187 | -0.738996 | 2.25666 | [-2.17281, 0.694817] | [-1.97117, 0.476794] | 0.274414 | 9/0/3 | 80/0/64 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | cold_e2e_sec_p95 | 12 | 144 | 0 | — | — | 188.042 | 187.433 | 0.609784 | 2.66913 | [-1.0861, 2.30567] | [-0.610513, 2.2598] | 0.539062 | 6/0/6 | 80/0/64 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | amortized_e2e_sec | 12 | 144 | 0 | — | — | 52.4403 | 53.3869 | -0.946663 | 1.94578 | [-2.18295, 0.289627] | [-2.06193, 0.0353355] | 0.126953 | 9/0/3 | 80/0/64 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | total_ops | 12 | 144 | 0 | — | — | 12.6181 | 13.4722 | -0.854167 | 0.522384 | [-1.18607, -0.52226] | [-1.14583, -0.583333] | 0.000976562 | 11/1/0 | 35/109/0 | WIN |
| F_01_inc_decl_priority | normalized_utility_u_tilde | 12 | 144 | 0 | — | — | 0.585185 | 0.428366 | 0.156819 | 0.0713091 | [0.111511, 0.202126] | [0.117737, 0.195282] | 0.000488281 | 12/0/0 | 120/24/0 | WIN |
| F_01_inc_decl_priority | fixed_wall_u_tilde_2s | 12 | 144 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| F_01_inc_decl_priority | fixed_wall_u_tilde_4s | 12 | 144 | 0 | — | — | 0.0425416 | 0.0421631 | 0.00037856 | 0.0160969 | [-0.00984895, 0.0106061] | [-0.00885559, 0.00999127] | 1 | 1/10/1 | 6/137/1 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | fixed_wall_u_tilde_8s | 12 | 144 | 0 | — | — | 0.185763 | 0.144184 | 0.0415792 | 0.0601179 | [0.00338212, 0.0797763] | [0.0138854, 0.078027] | 0.015625 | 7/5/0 | 60/84/0 | WIN |
| F_01_inc_decl_priority | fixed_wall_u_tilde_16s | 12 | 144 | 0 | — | — | 0.335652 | 0.259413 | 0.0762393 | 0.0628363 | [0.036315, 0.116164] | [0.0423717, 0.111097] | 0.00195312 | 10/2/0 | 88/54/2 | WIN |
| F_01_inc_decl_priority | ops_at_matched_utility_0.50 | 12 | 123 | 21 | 21 | 0 | 5.43056 | 8.17593 | -2.74537 | 2.86359 | [-4.56481, -0.925929] | [-4.40515, -1.34722] | 0.000976562 | 11/1/0 | 60/62/1 | WIN |
| F_01_inc_decl_priority | ops_at_matched_utility_0.50_complete_grid | 12 | 144 | 0 | 21 | 0 | 4.31944 | 6.13889 | -1.81944 | 1.46759 | [-2.75191, -0.88698] | [-2.66667, -1.09028] | 0.000976562 | 11/1/0 | 60/83/1 | WIN |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_0.50 | 12 | 123 | 21 | 21 | 0 | 16.6889 | 22.827 | -6.13808 | 7.56758 | [-10.9463, -1.32987] | [-10.5596, -2.38223] | 0.000488281 | 12/0/0 | 99/0/24 | WIN |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 12 | 144 | 0 | 21 | 0 | 13.6815 | 17.8516 | -4.17011 | 4.58279 | [-7.08187, -1.25834] | [-6.81201, -1.8495] | 0.000488281 | 12/0/0 | 99/21/24 | WIN |
| F_01_inc_decl_priority | ops_at_matched_utility_0.75 | 12 | 123 | 21 | 21 | 0 | 7.5787 | 10.9676 | -3.38889 | 3.62464 | [-5.69188, -1.0859] | [-5.45851, -1.54861] | 0.00390625 | 9/2/1 | 59/60/4 | WIN |
| F_01_inc_decl_priority | ops_at_matched_utility_0.75_complete_grid | 12 | 144 | 0 | 21 | 0 | 6.18056 | 8.44444 | -2.26389 | 2.1168 | [-3.60884, -0.918937] | [-3.45833, -1.15972] | 0.00390625 | 9/2/1 | 59/81/4 | WIN |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_0.75 | 12 | 123 | 21 | 21 | 0 | 23.196 | 31.9718 | -8.77581 | 11.2573 | [-15.9284, -1.62323] | [-15.3606, -3.19903] | 0.00146484 | 11/0/1 | 88/0/35 | WIN |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 12 | 144 | 0 | 21 | 0 | 19.5894 | 25.7678 | -6.17844 | 7.56661 | [-10.986, -1.37084] | [-10.6641, -2.48356] | 0.00146484 | 11/0/1 | 88/21/35 | WIN |
| F_01_inc_decl_priority | ops_at_matched_utility_1.00 | 12 | 123 | 21 | 21 | 0 | 9.5162 | 14.8889 | -5.37269 | 3.76191 | [-7.76289, -2.98248] | [-7.46076, -3.39583] | 0.000976562 | 11/1/0 | 83/39/1 | WIN |
| F_01_inc_decl_priority | ops_at_matched_utility_1.00_complete_grid | 12 | 144 | 0 | 21 | 0 | 7.80556 | 11.7083 | -3.90278 | 1.97389 | [-5.15693, -2.64863] | [-4.93056, -2.83333] | 0.000976562 | 11/1/0 | 83/60/1 | WIN |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_1.00 | 12 | 123 | 21 | 21 | 0 | 28.0042 | 38.2343 | -10.2301 | 11.3996 | [-17.473, -2.98718] | [-16.9639, -4.67596] | 0.000488281 | 12/0/0 | 103/0/20 | WIN |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 12 | 144 | 0 | 21 | 0 | 23.6486 | 31.0643 | -7.41574 | 7.88132 | [-12.4233, -2.40819] | [-12.1141, -3.6469] | 0.000488281 | 12/0/0 | 103/21/20 | WIN |
| F_01_inc_decl_priority | extract_sec | 12 | 144 | 0 | — | — | 15.9226 | 15.9226 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| F_01_inc_decl_priority | index_build_sec | 12 | 144 | 0 | — | — | 0.0130292 | 0.0170411 | -0.00401187 | 0.0122953 | [-0.0118239, 0.00380018] | [-0.0113067, -1.69554e-07] | 0.102539 | 8/0/4 | 77/0/67 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | invalidate_or_scan_sec | 12 | 144 | 0 | — | — | 6.3528e-05 | 7.16339e-05 | -8.10587e-06 | 1.66729e-05 | [-1.86993e-05, 2.4876e-06] | [-1.73173e-05, 7.80197e-07] | 0.119629 | 9/0/3 | 77/0/67 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | schedule_sec | 12 | 144 | 0 | — | — | 0.015693 | 0.0188766 | -0.00318355 | 0.00498343 | [-0.00634987, -1.72271e-05] | [-0.00615755, -0.000774141] | 0.0273438 | 9/0/3 | 82/0/62 | WIN |
| F_01_inc_decl_priority | lean_verify_sec | 12 | 144 | 0 | — | — | 19.2031 | 20.0839 | -0.880849 | 1.6358 | [-1.92019, 0.158491] | [-1.77093, -0.00104301] | 0.0966797 | 11/0/1 | 85/0/59 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | journal_sec | 12 | 144 | 0 | — | — | 0.0813271 | 0.0798604 | 0.00146668 | 0.0115805 | [-0.00589121, 0.00882457] | [-0.00518962, 0.00704751] | 0.683105 | 3/0/9 | 61/0/83 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | in_memory_publish_sec | 12 | 144 | 0 | — | — | 0.0813271 | 0.0798604 | 0.00146668 | 0.0115805 | [-0.00589121, 0.00882457] | [-0.00518962, 0.00704751] | 0.683105 | 3/0/9 | 61/0/83 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | total_e2e_sec | 12 | 144 | 0 | — | — | 35.236 | 36.1225 | -0.886561 | 1.63833 | [-1.92751, 0.154387] | [-1.77819, -0.00419001] | 0.0957031 | 11/0/1 | 85/0/59 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | total_e2e_sec_median | 12 | 144 | 0 | — | — | 32.5581 | 33.3335 | -0.775381 | 2.86773 | [-2.59745, 1.04669] | [-2.56588, 0.514923] | 0.469238 | 8/0/4 | 85/0/59 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | total_e2e_sec_p95 | 12 | 144 | 0 | — | — | 57.8483 | 60.3845 | -2.53618 | 6.74658 | [-6.82275, 1.7504] | [-6.71618, 0.094549] | 0.145996 | 7/0/5 | 85/0/59 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | cpu_sec | 12 | 144 | 0 | — | — | 32.7501 | 33.5793 | -0.829254 | 1.52915 | [-1.80083, 0.142324] | [-1.66346, -0.00840824] | 0.09375 | 11/0/1 | 86/0/58 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | lean_cpu_sec | 12 | 144 | 0 | — | — | 17.4265 | 18.2324 | -0.805853 | 1.51204 | [-1.76656, 0.154851] | [-1.63226, 0.00483548] | 0.0996094 | 11/0/1 | 87/0/57 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | peak_rss_kb | 12 | 144 | 0 | — | — | 162105 | 161856 | 249.111 | 692.813 | [-191.081, 689.304] | [18.9444, 670.167] | 0.0625 | 0/7/5 | 6/125/13 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | lean_peak_rss_kb | 12 | 144 | 0 | — | — | 966793 | 966822 | -28.9444 | 645.926 | [-439.346, 381.457] | [-358.558, 347.003] | 0.910645 | 7/0/5 | 73/13/58 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | preprocess_sec | 12 | 144 | 0 | — | — | 86.0215 | 86.0231 | -0.00157078 | 0.00587651 | [-0.00530454, 0.00216298] | [-0.00484485, 0.00145363] | 0.373047 | 5/0/7 | 72/0/72 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | cold_e2e_sec | 12 | 144 | 0 | — | — | 121.258 | 122.146 | -0.888132 | 1.63829 | [-1.92905, 0.152786] | [-1.77924, -0.00649943] | 0.0952148 | 11/0/1 | 85/0/59 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | cold_e2e_sec_median | 12 | 144 | 0 | — | — | 109.448 | 110.071 | -0.623126 | 2.39717 | [-2.14622, 0.899965] | [-1.96706, 0.641253] | 0.423828 | 10/0/2 | 85/0/59 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | cold_e2e_sec_p95 | 12 | 144 | 0 | — | — | 188.042 | 187.549 | 0.492816 | 2.87163 | [-1.33173, 2.31736] | [-0.979836, 2.16495] | 0.59082 | 5/0/7 | 85/0/59 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | amortized_e2e_sec | 12 | 144 | 0 | — | — | 52.4403 | 53.3271 | -0.886875 | 1.63832 | [-1.92782, 0.154066] | [-1.7784, -0.00478937] | 0.0957031 | 11/0/1 | 85/0/59 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | total_ops | 12 | 144 | 0 | — | — | 12.6181 | 13.4792 | -0.861111 | 0.512881 | [-1.18698, -0.535242] | [-1.15278, -0.597222] | 0.000976562 | 11/1/0 | 36/108/0 | WIN |
| G_11_conservative_reuse | normalized_utility_u_tilde | 12 | 144 | 0 | — | — | 0.585185 | 0.470094 | 0.115091 | 0.131125 | [0.0317783, 0.198404] | [0.0492557, 0.189877] | 0.015625 | 7/5/0 | 75/69/0 | WIN |
| G_11_conservative_reuse | fixed_wall_u_tilde_2s | 12 | 144 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| G_11_conservative_reuse | fixed_wall_u_tilde_4s | 12 | 144 | 0 | — | — | 0.0425416 | 0.031213 | 0.0113286 | 0.0419788 | [-0.0153434, 0.0380007] | [-0.00689884, 0.0371593] | 0.4375 | 3/7/2 | 19/121/4 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | fixed_wall_u_tilde_8s | 12 | 144 | 0 | — | — | 0.185763 | 0.100224 | 0.0855396 | 0.12358 | [0.00702067, 0.164059] | [0.0264487, 0.15765] | 0.03125 | 6/5/1 | 63/78/3 | WIN |
| G_11_conservative_reuse | fixed_wall_u_tilde_16s | 12 | 144 | 0 | — | — | 0.335652 | 0.229183 | 0.106469 | 0.151822 | [0.0100067, 0.202932] | [0.0317231, 0.195499] | 0.03125 | 6/3/3 | 70/70/4 | WIN |
| G_11_conservative_reuse | ops_at_matched_utility_0.50 | 12 | 132 | 12 | 12 | 0 | 6.8125 | 8.77778 | -1.96528 | 2.19718 | [-3.3613, -0.569256] | [-3.15972, -0.826389] | 0.015625 | 7/5/0 | 72/60/0 | WIN |
| G_11_conservative_reuse | ops_at_matched_utility_0.50_complete_grid | 12 | 144 | 0 | 12 | 0 | 5.92361 | 7.875 | -1.95139 | 2.20664 | [-3.35342, -0.549356] | [-3.14583, -0.8125] | 0.015625 | 7/5/0 | 72/72/0 | WIN |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_0.50 | 12 | 132 | 12 | 12 | 0 | 20.7461 | 24.3976 | -3.65148 | 4.22138 | [-6.33362, -0.969343] | [-5.99327, -1.49319] | 0.00537109 | 9/0/3 | 98/0/34 | WIN |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 12 | 144 | 0 | 12 | 0 | 18.5075 | 22.1032 | -3.59566 | 4.25453 | [-6.29886, -0.892458] | [-5.96006, -1.42843] | 0.00585938 | 9/0/3 | 98/12/34 | WIN |
| G_11_conservative_reuse | ops_at_matched_utility_0.75 | 12 | 132 | 12 | 12 | 0 | 9.46296 | 11.8565 | -2.39352 | 2.42161 | [-3.93213, -0.854904] | [-3.69444, -1.09491] | 0.015625 | 7/5/0 | 75/57/0 | WIN |
| G_11_conservative_reuse | ops_at_matched_utility_0.75_complete_grid | 12 | 144 | 0 | 12 | 0 | 8.35417 | 10.6528 | -2.29861 | 2.35044 | [-3.79201, -0.805213] | [-3.5625, -1.05538] | 0.015625 | 7/5/0 | 75/69/0 | WIN |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_0.75 | 12 | 132 | 12 | 12 | 0 | 28.3114 | 32.8972 | -4.5858 | 5.78537 | [-8.26165, -0.909957] | [-7.98481, -1.81419] | 0.00537109 | 9/0/3 | 104/0/28 | WIN |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 12 | 144 | 0 | 12 | 0 | 25.6032 | 30.0907 | -4.48753 | 5.83512 | [-8.19499, -0.780065] | [-7.91906, -1.69311] | 0.00585938 | 9/0/3 | 104/12/28 | WIN |
| G_11_conservative_reuse | ops_at_matched_utility_1.00 | 12 | 132 | 12 | 12 | 0 | 11.9468 | 14.9398 | -2.99306 | 3.0394 | [-4.9242, -1.06191] | [-4.66684, -1.38889] | 0.015625 | 7/5/0 | 80/52/0 | WIN |
| G_11_conservative_reuse | ops_at_matched_utility_1.00_complete_grid | 12 | 144 | 0 | 12 | 0 | 10.625 | 13.4375 | -2.8125 | 2.71921 | [-4.5402, -1.0848] | [-4.27101, -1.33333] | 0.015625 | 7/5/0 | 80/64/0 | WIN |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_1.00 | 12 | 132 | 12 | 12 | 0 | 33.65 | 38.0563 | -4.40633 | 5.31196 | [-7.78139, -1.03127] | [-7.55955, -1.84484] | 0.00488281 | 9/0/3 | 105/0/27 | WIN |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 12 | 144 | 0 | 12 | 0 | 30.6021 | 34.8595 | -4.2574 | 5.34837 | [-7.65559, -0.85921] | [-7.43115, -1.70047] | 0.00585938 | 9/0/3 | 105/12/27 | WIN |
| G_11_conservative_reuse | extract_sec | 12 | 144 | 0 | — | — | 15.9226 | 15.9226 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| G_11_conservative_reuse | index_build_sec | 12 | 144 | 0 | — | — | 0.0130292 | 0.0130745 | -4.53008e-05 | 0.0014538 | [-0.000969001, 0.000878399] | [-0.000840734, 0.000708844] | 0.919434 | 5/0/7 | 79/0/65 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | invalidate_or_scan_sec | 12 | 144 | 0 | — | — | 6.3528e-05 | 0.000127505 | -6.39773e-05 | 3.1364e-05 | [-8.39051e-05, -4.40496e-05] | [-8.02578e-05, -4.69306e-05] | 0.000976562 | 11/0/1 | 134/0/10 | WIN |
| G_11_conservative_reuse | schedule_sec | 12 | 144 | 0 | — | — | 0.015693 | 0.00230891 | 0.0133841 | 0.00792066 | [0.00835157, 0.0184167] | [0.00934072, 0.0177894] | 0.000488281 | 0/0/12 | 0/0/144 | LOSS |
| G_11_conservative_reuse | lean_verify_sec | 12 | 144 | 0 | — | — | 19.2031 | 20.1241 | -0.921091 | 1.31746 | [-1.75817, -0.0840169] | [-1.68501, -0.25087] | 0.0297852 | 8/0/4 | 77/0/67 | WIN |
| G_11_conservative_reuse | journal_sec | 12 | 144 | 0 | — | — | 0.0813271 | 0.0437258 | 0.0376013 | 0.0525715 | [0.00419897, 0.0710036] | [0.0142625, 0.0693011] | 0.00341797 | 2/0/10 | 31/0/113 | LOSS |
| G_11_conservative_reuse | in_memory_publish_sec | 12 | 144 | 0 | — | — | 0.0813271 | 0.0437258 | 0.0376013 | 0.0525715 | [0.00419897, 0.0710036] | [0.0142625, 0.0693011] | 0.00341797 | 2/0/10 | 31/0/113 | LOSS |
| G_11_conservative_reuse | total_e2e_sec | 12 | 144 | 0 | — | — | 35.236 | 36.1062 | -0.87019 | 1.28079 | [-1.68396, -0.0564168] | [-1.61739, -0.216568] | 0.0361328 | 8/0/4 | 74/0/70 | WIN |
| G_11_conservative_reuse | total_e2e_sec_median | 12 | 144 | 0 | — | — | 32.5581 | 34.1288 | -1.57065 | 2.16034 | [-2.94326, -0.198036] | [-2.79713, -0.429563] | 0.0283203 | 9/0/3 | 74/0/70 | WIN |
| G_11_conservative_reuse | total_e2e_sec_p95 | 12 | 144 | 0 | — | — | 57.8483 | 59.5489 | -1.70056 | 3.15705 | [-3.70645, 0.305337] | [-3.54401, -0.137306] | 0.09375 | 7/0/5 | 74/0/70 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | cpu_sec | 12 | 144 | 0 | — | — | 32.7501 | 33.5686 | -0.818503 | 1.17741 | [-1.56659, -0.0704119] | [-1.50371, -0.217253] | 0.0317383 | 8/0/4 | 73/0/71 | WIN |
| G_11_conservative_reuse | lean_cpu_sec | 12 | 144 | 0 | — | — | 17.4265 | 18.2786 | -0.852081 | 1.18661 | [-1.60601, -0.0981478] | [-1.54454, -0.249549] | 0.0239258 | 8/0/4 | 79/0/65 | WIN |
| G_11_conservative_reuse | peak_rss_kb | 12 | 144 | 0 | — | — | 162105 | 162007 | 98.2222 | 291.009 | [-86.6758, 283.12] | [7.80556, 270.167] | 0.015625 | 0/5/7 | 3/134/7 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | lean_peak_rss_kb | 12 | 144 | 0 | — | — | 966793 | 966570 | 223.611 | 416.057 | [-40.7391, 487.961] | [12.6368, 459.417] | 0.0957031 | 4/0/8 | 61/10/73 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | preprocess_sec | 12 | 144 | 0 | — | — | 86.0215 | 86.0057 | 0.0158439 | 0.00665827 | [0.0116134, 0.0200743] | [0.012472, 0.0196621] | 0.000488281 | 0/0/12 | 0/0/144 | LOSS |
| G_11_conservative_reuse | cold_e2e_sec | 12 | 144 | 0 | — | — | 121.258 | 122.112 | -0.854346 | 1.27794 | [-1.66631, -0.042381] | [-1.59967, -0.201476] | 0.0424805 | 8/0/4 | 74/0/70 | WIN |
| G_11_conservative_reuse | cold_e2e_sec_median | 12 | 144 | 0 | — | — | 109.448 | 110.292 | -0.843962 | 2.13345 | [-2.19949, 0.511566] | [-2.17516, 0.111089] | 0.227539 | 6/0/6 | 74/0/70 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | cold_e2e_sec_p95 | 12 | 144 | 0 | — | — | 188.042 | 187.325 | 0.717727 | 2.24416 | [-0.708147, 2.1436] | [-0.611557, 1.77405] | 0.305664 | 1/0/11 | 74/0/70 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | amortized_e2e_sec | 12 | 144 | 0 | — | — | 52.4403 | 53.3073 | -0.867021 | 1.28022 | [-1.68043, -0.0536111] | [-1.61423, -0.213588] | 0.0371094 | 8/0/4 | 74/0/70 | WIN |
| G_11_conservative_reuse | total_ops | 12 | 144 | 0 | — | — | 12.6181 | 13.6111 | -0.993056 | 1.87334 | [-2.18332, 0.19721] | [-2.15972, -0.208333] | 0.03125 | 6/6/0 | 24/113/7 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | normalized_utility_u_tilde | 12 | 144 | 0 | — | — | 0.585185 | 0.55069 | 0.0344944 | 0.119492 | [-0.0414273, 0.110416] | [0, 0.103483] | 1 | 1/11/0 | 11/133/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | fixed_wall_u_tilde_2s | 12 | 144 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| G_11_no_cas_history | fixed_wall_u_tilde_4s | 12 | 144 | 0 | — | — | 0.0425416 | 0.0475806 | -0.00503892 | 0.0119746 | [-0.0126472, 0.00256935] | [-0.0121649, 0] | 0.5 | 0/10/2 | 1/138/5 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | fixed_wall_u_tilde_8s | 12 | 144 | 0 | — | — | 0.185763 | 0.151954 | 0.0338095 | 0.112084 | [-0.0374052, 0.105024] | [-0.000695933, 0.0996223] | 0.25 | 4/5/3 | 15/120/9 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | fixed_wall_u_tilde_16s | 12 | 144 | 0 | — | — | 0.335652 | 0.295731 | 0.0399211 | 0.130334 | [-0.0428889, 0.122731] | [-0.000161148, 0.11628] | 0.128906 | 7/3/2 | 22/116/6 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | ops_at_matched_utility_0.50 | 12 | 132 | 12 | 12 | 0 | 7.55556 | 7.61111 | -0.0555556 | 0.19245 | [-0.177833, 0.0667214] | [-0.166667, 0] | 1 | 1/11/0 | 2/130/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | ops_at_matched_utility_0.50_complete_grid | 12 | 144 | 0 | 12 | 0 | 6.66667 | 6.70833 | -0.0416667 | 0.144338 | [-0.133374, 0.050041] | [-0.125, 0] | 1 | 1/11/0 | 2/142/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_0.50 | 12 | 132 | 12 | 12 | 0 | 22.6888 | 22.9433 | -0.254484 | 0.338595 | [-0.469617, -0.0393514] | [-0.459913, -0.0927534] | 0.0126953 | 9/0/3 | 76/0/56 | WIN |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 12 | 144 | 0 | 12 | 0 | 20.4502 | 20.6883 | -0.238093 | 0.327474 | [-0.44616, -0.0300262] | [-0.439918, -0.0847731] | 0.012207 | 9/0/3 | 76/12/56 | WIN |
| G_11_no_cas_history | ops_at_matched_utility_0.75 | 12 | 132 | 12 | 12 | 0 | 10.5532 | 10.9329 | -0.37963 | 1.31508 | [-1.21519, 0.45593] | [-1.13889, 0] | 1 | 1/11/0 | 9/123/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | ops_at_matched_utility_0.75_complete_grid | 12 | 144 | 0 | 12 | 0 | 9.44444 | 9.72917 | -0.284722 | 0.986307 | [-0.911392, 0.341947] | [-0.854167, 0] | 1 | 1/11/0 | 9/135/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_0.75 | 12 | 132 | 12 | 12 | 0 | 31.4567 | 31.9237 | -0.467027 | 0.675756 | [-0.896382, -0.0376717] | [-0.860626, -0.141004] | 0.0151367 | 9/0/3 | 76/0/56 | WIN |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 12 | 144 | 0 | 12 | 0 | 28.7486 | 29.1619 | -0.413283 | 0.542545 | [-0.758, -0.0685666] | [-0.718595, -0.14004] | 0.0131836 | 9/0/3 | 76/12/56 | WIN |
| G_11_no_cas_history | ops_at_matched_utility_1.00 | 12 | 132 | 12 | 12 | 0 | 13.7593 | 14.4815 | -0.722222 | 2.50185 | [-2.31182, 0.867378] | [-2.16667, 0] | 1 | 1/11/0 | 9/123/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | ops_at_matched_utility_1.00_complete_grid | 12 | 144 | 0 | 12 | 0 | 12.4375 | 12.9792 | -0.541667 | 1.87639 | [-1.73387, 0.650534] | [-1.625, 0] | 1 | 1/11/0 | 9/135/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_1.00 | 12 | 132 | 12 | 12 | 0 | 37.0059 | 37.802 | -0.796109 | 1.26483 | [-1.59974, 0.00752472] | [-1.56801, -0.230204] | 0.0146484 | 9/0/3 | 84/0/48 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 12 | 144 | 0 | 12 | 0 | 33.958 | 34.6585 | -0.700585 | 0.974285 | [-1.31962, -0.0815543] | [-1.28154, -0.239875] | 0.0102539 | 9/0/3 | 84/12/48 | WIN |
| G_11_no_cas_history | extract_sec | 12 | 144 | 0 | — | — | 15.9226 | 15.9226 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| G_11_no_cas_history | index_build_sec | 12 | 144 | 0 | — | — | 0.0130292 | 0.0138616 | -0.000832375 | 0.00107802 | [-0.00151732, -0.000147434] | [-0.00140163, -0.00022513] | 0.0258789 | 9/0/3 | 77/0/67 | WIN |
| G_11_no_cas_history | invalidate_or_scan_sec | 12 | 144 | 0 | — | — | 6.3528e-05 | 6.68541e-05 | -3.32606e-06 | 1.48887e-05 | [-1.27859e-05, 6.13374e-06] | [-1.02775e-05, 5.55651e-06] | 0.480469 | 8/0/4 | 73/0/71 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | schedule_sec | 12 | 144 | 0 | — | — | 0.015693 | 0.00232677 | 0.0133663 | 0.0078629 | [0.00837041, 0.0183621] | [0.00933972, 0.0177284] | 0.000488281 | 0/0/12 | 1/0/143 | LOSS |
| G_11_no_cas_history | lean_verify_sec | 12 | 144 | 0 | — | — | 19.2031 | 19.904 | -0.700943 | 0.988633 | [-1.32909, -0.0727959] | [-1.29077, -0.230561] | 0.0112305 | 9/0/3 | 87/0/57 | WIN |
| G_11_no_cas_history | journal_sec | 12 | 144 | 0 | — | — | 0.0813271 | 0.0689464 | 0.0123807 | 0.055656 | [-0.0229814, 0.0477429] | [-0.00720668, 0.0458767] | 0.892578 | 9/0/3 | 79/0/65 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | in_memory_publish_sec | 12 | 144 | 0 | — | — | 0.0813271 | 0.0689464 | 0.0123807 | 0.055656 | [-0.0229814, 0.0477429] | [-0.00720668, 0.0458767] | 0.892578 | 9/0/3 | 79/0/65 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | total_e2e_sec | 12 | 144 | 0 | — | — | 35.236 | 35.912 | -0.676036 | 0.945998 | [-1.27709, -0.0749773] | [-1.23425, -0.217882] | 0.015625 | 9/0/3 | 88/0/56 | WIN |
| G_11_no_cas_history | total_e2e_sec_median | 12 | 144 | 0 | — | — | 32.5581 | 33.4494 | -0.89132 | 1.65164 | [-1.94072, 0.158079] | [-1.79825, 0.00179] | 0.090332 | 8/0/4 | 88/0/56 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | total_e2e_sec_p95 | 12 | 144 | 0 | — | — | 57.8483 | 58.3152 | -0.466897 | 2.63195 | [-2.13916, 1.20536] | [-2.07278, 0.698652] | 0.748535 | 7/0/5 | 88/0/56 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | cpu_sec | 12 | 144 | 0 | — | — | 32.7501 | 33.3766 | -0.626523 | 0.879798 | [-1.18552, -0.0675261] | [-1.14797, -0.202236] | 0.0146484 | 9/0/3 | 81/0/63 | WIN |
| G_11_no_cas_history | lean_cpu_sec | 12 | 144 | 0 | — | — | 17.4265 | 18.0559 | -0.629407 | 0.886811 | [-1.19286, -0.0659547] | [-1.15813, -0.206854] | 0.0112305 | 9/0/3 | 81/0/63 | WIN |
| G_11_no_cas_history | peak_rss_kb | 12 | 144 | 0 | — | — | 162105 | 162057 | 48.3333 | 100.592 | [-15.5798, 112.246] | [-2.61111, 104.835] | 0.171875 | 2/5/5 | 6/130/8 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | lean_peak_rss_kb | 12 | 144 | 0 | — | — | 966793 | 966794 | -0.861111 | 80.9326 | [-52.2832, 50.561] | [-39.3618, 47.6667] | 0.977051 | 9/0/3 | 73/11/60 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | preprocess_sec | 12 | 144 | 0 | — | — | 86.0215 | 86.0076 | 0.0139145 | 0.00865039 | [0.00841826, 0.0194107] | [0.00921407, 0.0184461] | 0.000976562 | 1/0/11 | 4/0/140 | LOSS |
| G_11_no_cas_history | cold_e2e_sec | 12 | 144 | 0 | — | — | 121.258 | 121.92 | -0.662121 | 0.946484 | [-1.26349, -0.0607542] | [-1.22061, -0.204257] | 0.0166016 | 9/0/3 | 86/0/58 | WIN |
| G_11_no_cas_history | cold_e2e_sec_median | 12 | 144 | 0 | — | — | 109.448 | 110.543 | -1.095 | 1.84928 | [-2.26997, 0.0799821] | [-2.17515, -0.170947] | 0.0493164 | 8/0/4 | 86/0/58 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | cold_e2e_sec_p95 | 12 | 144 | 0 | — | — | 188.042 | 188.379 | -0.336843 | 2.1894 | [-1.72792, 1.05423] | [-1.54397, 0.829872] | 0.619141 | 6/0/6 | 86/0/58 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | amortized_e2e_sec | 12 | 144 | 0 | — | — | 52.4403 | 53.1135 | -0.673253 | 0.946089 | [-1.27437, -0.0721367] | [-1.23144, -0.215081] | 0.015625 | 9/0/3 | 88/0/56 | WIN |
| G_11_no_cas_history | total_ops | 12 | 144 | 0 | — | — | 12.6181 | 13.1597 | -0.541667 | 1.87639 | [-1.73387, 0.650534] | [-1.625, 0] | 1 | 1/11/0 | 9/135/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | normalized_utility_u_tilde | 12 | 144 | 0 | — | — | 0.585185 | 0.57885 | 0.00633477 | 0.0149319 | [-0.00315249, 0.015822] | [0, 0.0154425] | 0.5 | 2/10/0 | 17/127/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | fixed_wall_u_tilde_2s | 12 | 144 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| G_11_no_quarantine | fixed_wall_u_tilde_4s | 12 | 144 | 0 | — | — | 0.0425416 | 0.0498014 | -0.00725979 | 0.0205632 | [-0.0203251, 0.00580548] | [-0.0190672, 0] | 0.5 | 0/10/2 | 2/136/6 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | fixed_wall_u_tilde_8s | 12 | 144 | 0 | — | — | 0.185763 | 0.174898 | 0.0108657 | 0.0249513 | [-0.0049876, 0.0267189] | [-0.00112795, 0.0258639] | 0.1875 | 4/5/3 | 22/116/6 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | fixed_wall_u_tilde_16s | 12 | 144 | 0 | — | — | 0.335652 | 0.322758 | 0.0128942 | 0.0229906 | [-0.00171328, 0.0275018] | [0.00167079, 0.0268494] | 0.0546875 | 7/3/2 | 26/111/7 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | ops_at_matched_utility_0.50 | 12 | 135 | 9 | 9 | 0 | 7.42593 | 7.52315 | -0.0972222 | 0.28831 | [-0.280406, 0.0859615] | [-0.263889, 0] | 0.5 | 2/10/0 | 8/127/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | ops_at_matched_utility_0.50_complete_grid | 12 | 144 | 0 | 9 | 0 | 6.70139 | 6.79861 | -0.0972222 | 0.28831 | [-0.280406, 0.0859615] | [-0.263889, 0] | 0.5 | 2/10/0 | 8/136/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_0.50 | 12 | 135 | 9 | 9 | 0 | 22.7083 | 23.0665 | -0.358201 | 0.646998 | [-0.769284, 0.0528812] | [-0.7451, -0.0479523] | 0.0654297 | 7/0/5 | 75/0/60 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 12 | 144 | 0 | 9 | 0 | 20.6182 | 20.9579 | -0.339721 | 0.634029 | [-0.742565, 0.0631216] | [-0.725962, -0.0394023] | 0.0693359 | 7/0/5 | 75/9/60 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | ops_at_matched_utility_0.75 | 12 | 135 | 9 | 9 | 0 | 10.3102 | 10.4213 | -0.111111 | 0.280542 | [-0.289359, 0.0671366] | [-0.291667, 0] | 0.5 | 2/10/0 | 11/124/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | ops_at_matched_utility_0.75_complete_grid | 12 | 144 | 0 | 9 | 0 | 9.39583 | 9.50694 | -0.111111 | 0.280542 | [-0.289359, 0.0671366] | [-0.291667, 0] | 0.5 | 2/10/0 | 11/133/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_0.75 | 12 | 135 | 9 | 9 | 0 | 31.194 | 31.6742 | -0.48023 | 1.01506 | [-1.12517, 0.164706] | [-1.10453, -0.0142099] | 0.105469 | 7/0/5 | 68/0/67 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 12 | 144 | 0 | 9 | 0 | 28.6846 | 29.1517 | -0.46706 | 1.01103 | [-1.10944, 0.175316] | [-1.08853, -0.00859073] | 0.114258 | 7/0/5 | 68/9/67 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | ops_at_matched_utility_1.00 | 12 | 135 | 9 | 9 | 0 | 13.5023 | 13.5926 | -0.0902778 | 0.24479 | [-0.24581, 0.0652544] | [-0.229167, 0] | 0.5 | 2/10/0 | 9/126/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | ops_at_matched_utility_1.00_complete_grid | 12 | 144 | 0 | 9 | 0 | 12.375 | 12.4653 | -0.0902778 | 0.24479 | [-0.24581, 0.0652544] | [-0.229167, 0] | 0.5 | 2/10/0 | 9/135/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_1.00 | 12 | 135 | 9 | 9 | 0 | 36.8595 | 37.4291 | -0.56951 | 1.5401 | [-1.54805, 0.409025] | [-1.52828, 0.00970154] | 0.116699 | 7/0/5 | 69/0/66 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 12 | 144 | 0 | 9 | 0 | 34.0111 | 34.5774 | -0.566284 | 1.53704 | [-1.54287, 0.410304] | [-1.51646, 0.00330317] | 0.109863 | 7/0/5 | 69/9/66 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | extract_sec | 12 | 144 | 0 | — | — | 15.9226 | 15.9226 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/12/0 | 0/144/0 | TIE |
| G_11_no_quarantine | index_build_sec | 12 | 144 | 0 | — | — | 0.0130292 | 0.0134609 | -0.000431703 | 0.00154127 | [-0.00141098, 0.000547573] | [-0.00128062, 0.0004077] | 0.345703 | 6/0/6 | 72/0/72 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | invalidate_or_scan_sec | 12 | 144 | 0 | — | — | 6.3528e-05 | 7.43609e-05 | -1.08329e-05 | 2.86566e-05 | [-2.90404e-05, 7.37463e-06] | [-2.69713e-05, 3.9632e-06] | 0.233398 | 8/0/4 | 70/0/74 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | schedule_sec | 12 | 144 | 0 | — | — | 0.015693 | 0.0143386 | 0.00135443 | 0.00430774 | [-0.00138258, 0.00409144] | [-0.000528197, 0.00405839] | 0.351562 | 6/0/6 | 63/0/81 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | lean_verify_sec | 12 | 144 | 0 | — | — | 19.2031 | 19.6932 | -0.49013 | 1.55936 | [-1.4809, 0.500641] | [-1.45483, 0.0940454] | 0.324707 | 6/0/6 | 70/0/74 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | journal_sec | 12 | 144 | 0 | — | — | 0.0813271 | 0.0812703 | 5.67538e-05 | 0.00447729 | [-0.00278798, 0.00290149] | [-0.00259362, 0.00225166] | 0.966309 | 3/0/9 | 65/0/79 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | in_memory_publish_sec | 12 | 144 | 0 | — | — | 0.0813271 | 0.0812703 | 5.67538e-05 | 0.00447729 | [-0.00278798, 0.00290149] | [-0.00259362, 0.00225166] | 0.966309 | 3/0/9 | 65/0/79 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | total_e2e_sec | 12 | 144 | 0 | — | — | 35.236 | 35.7251 | -0.489165 | 1.56497 | [-1.4835, 0.505167] | [-1.45822, 0.0978439] | 0.33252 | 6/0/6 | 71/0/73 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | total_e2e_sec_median | 12 | 144 | 0 | — | — | 32.5581 | 33.9875 | -1.42942 | 3.02722 | [-3.35282, 0.493987] | [-3.29441, -0.120693] | 0.0727539 | 9/0/3 | 71/0/73 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | total_e2e_sec_p95 | 12 | 144 | 0 | — | — | 57.8483 | 57.3755 | 0.472805 | 0.635747 | [0.068871, 0.87674] | [0.143974, 0.833452] | 0.0224609 | 4/0/8 | 71/0/73 | LOSS |
| G_11_no_quarantine | cpu_sec | 12 | 144 | 0 | — | — | 32.7501 | 33.2115 | -0.461432 | 1.44915 | [-1.38218, 0.459316] | [-1.35623, 0.0819962] | 0.299805 | 7/0/5 | 72/0/72 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | lean_cpu_sec | 12 | 144 | 0 | — | — | 17.4265 | 17.8864 | -0.459892 | 1.42012 | [-1.3622, 0.442412] | [-1.33678, 0.0689337] | 0.271973 | 7/0/5 | 74/0/70 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | peak_rss_kb | 12 | 144 | 0 | — | — | 162105 | 162001 | 104.667 | 190.093 | [-16.1128, 225.446] | [18.9444, 224.169] | 0.0625 | 2/4/6 | 8/125/11 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | lean_peak_rss_kb | 12 | 144 | 0 | — | — | 966793 | 966816 | -22.7222 | 203.452 | [-151.99, 106.545] | [-141.697, 78.8632] | 0.714844 | 5/0/7 | 70/11/63 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | preprocess_sec | 12 | 144 | 0 | — | — | 86.0215 | 86.0209 | 0.000598941 | 0.00520163 | [-0.00270602, 0.0039039] | [-0.00210052, 0.00355416] | 0.71875 | 6/0/6 | 64/0/80 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | cold_e2e_sec | 12 | 144 | 0 | — | — | 121.258 | 121.746 | -0.488566 | 1.56308 | [-1.4817, 0.50457] | [-1.45485, 0.096448] | 0.332031 | 6/0/6 | 71/0/73 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | cold_e2e_sec_median | 12 | 144 | 0 | — | — | 109.448 | 110.163 | -0.714379 | 2.21881 | [-2.12414, 0.695386] | [-2.06655, 0.217446] | 0.355957 | 7/0/5 | 71/0/73 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | cold_e2e_sec_p95 | 12 | 144 | 0 | — | — | 188.042 | 187.322 | 0.719972 | 1.07843 | [0.0347704, 1.40517] | [0.162249, 1.33748] | 0.0390625 | 3/0/9 | 71/0/73 | LOSS |
| G_11_no_quarantine | amortized_e2e_sec | 12 | 144 | 0 | — | — | 52.4403 | 52.9293 | -0.489045 | 1.56459 | [-1.48314, 0.505047] | [-1.45755, 0.0974859] | 0.332031 | 6/0/6 | 71/0/73 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | total_ops | 12 | 144 | 0 | — | — | 12.6181 | 12.6042 | 0.0138889 | 0.145788 | [-0.0787405, 0.106518] | [-0.0625, 0.104167] | 1 | 1/10/1 | 3/138/3 | NULL_OR_INCONCLUSIVE |

### Historical

| Control | Metric | N | Pairs | Excluded | Zero common | Missing crossings | Treatment | Control mean | Δ | SD | t 95% | Bootstrap 95% | p | Stream W/T/L | Cell W/T/L | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Flat-CAS | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.461769 | 0.461769 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.0209543 | 0.0218022 | -0.000847945 | 0.0062526 | [-0.0107972, 0.00910134] | [-0.00694444, 0.00440061] | 1 | 1/2/1 | 1/45/2 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | ops_at_matched_utility_0.50 | 4 | 42 | 6 | 6 | 0 | 9.4375 | 9.4375 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/42/0 | TIE |
| Flat-CAS | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 6 | 0 | 7.91667 | 7.91667 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_0.50 | 4 | 42 | 6 | 6 | 0 | 44.7324 | 45.0306 | -0.298209 | 0.582421 | [-1.22497, 0.628553] | [-0.628541, 0.290243] | 0.5 | 3/0/1 | 27/0/15 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 6 | 0 | 39.1984 | 39.4976 | -0.299176 | 0.495293 | [-1.0873, 0.488947] | [-0.604156, 0.183324] | 0.375 | 3/0/1 | 27/6/15 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | ops_at_matched_utility_0.75 | 4 | 42 | 6 | 6 | 0 | 12.5278 | 12.5278 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/42/0 | TIE |
| Flat-CAS | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 6 | 0 | 10.625 | 10.625 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_0.75 | 4 | 42 | 6 | 6 | 0 | 62.8038 | 63.1609 | -0.357097 | 1.14058 | [-2.17201, 1.45782] | [-1.26252, 0.715674] | 0.625 | 3/0/1 | 21/0/21 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 6 | 0 | 56.2005 | 56.5892 | -0.38866 | 1.00033 | [-1.98041, 1.20309] | [-1.26252, 0.536755] | 0.625 | 3/0/1 | 21/6/21 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | ops_at_matched_utility_1.00 | 4 | 42 | 6 | 6 | 0 | 15.7917 | 15.7917 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/42/0 | TIE |
| Flat-CAS | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 6 | 0 | 13.5417 | 13.5417 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_1.00 | 4 | 42 | 6 | 6 | 0 | 74.1395 | 74.8013 | -0.661743 | 1.67657 | [-3.32953, 2.00605] | [-2.20031, 0.784505] | 0.625 | 3/0/1 | 21/0/21 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 6 | 0 | 66.6989 | 67.3956 | -0.696752 | 1.55811 | [-3.17606, 1.78256] | [-2.20031, 0.588379] | 0.625 | 3/0/1 | 21/6/21 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | extract_sec | 4 | 48 | 0 | — | — | 29.6879 | 29.6879 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | index_build_sec | 4 | 48 | 0 | — | — | 0.0174148 | 0.000132465 | 0.0172823 | 0.00302232 | [0.0124731, 0.0220915] | [0.0148419, 0.0197228] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 4.98462e-05 | 0.0229548 | -0.0229049 | 0.0120873 | [-0.0421385, -0.00367133] | [-0.0339848, -0.0145011] | 0.125 | 4/0/0 | 48/0/0 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | schedule_sec | 4 | 48 | 0 | — | — | 0.0197377 | 0.019445 | 0.000292724 | 0.00329309 | [-0.00494732, 0.00553277] | [-0.002329, 0.00343576] | 0.875 | 2/0/2 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | lean_verify_sec | 4 | 48 | 0 | — | — | 39.7368 | 40.3669 | -0.630082 | 1.58547 | [-3.15291, 1.89275] | [-2.16597, 0.704614] | 0.625 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | journal_sec | 4 | 48 | 0 | — | — | 0.0668087 | 0.0709622 | -0.00415353 | 0.011869 | [-0.0230398, 0.0147327] | [-0.0156299, 0.00340014] | 0.75 | 2/0/2 | 29/0/19 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.0668087 | 0.0709622 | -0.00415353 | 0.011869 | [-0.0230398, 0.0147327] | [-0.0156299, 0.00340014] | 0.75 | 2/0/2 | 29/0/19 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | total_e2e_sec | 4 | 48 | 0 | — | — | 69.529 | 70.1685 | -0.639527 | 1.60824 | [-3.1986, 1.91955] | [-2.2003, 0.710668] | 0.625 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | total_e2e_sec_median | 4 | 48 | 0 | — | — | 63.0276 | 64.4629 | -1.4353 | 1.87297 | [-4.41562, 1.54502] | [-2.6773, 0.440809] | 0.25 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 117.927 | 119.879 | -1.95135 | 1.86394 | [-4.9173, 1.0146] | [-3.54687, -0.355826] | 0.125 | 4/0/0 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | cpu_sec | 4 | 48 | 0 | — | — | 64.5235 | 65.1431 | -0.619601 | 1.49221 | [-2.99405, 1.75485] | [-2.06875, 0.626576] | 0.625 | 3/0/1 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | lean_cpu_sec | 4 | 48 | 0 | — | — | 36.2174 | 36.8315 | -0.61409 | 1.45591 | [-2.93077, 1.70259] | [-2.02691, 0.598879] | 0.625 | 3/0/1 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | peak_rss_kb | 4 | 48 | 0 | — | — | 166906 | 166625 | 281.5 | 264.356 | [-139.149, 702.149] | [53.3333, 509.667] | 0.125 | 0/0/4 | 6/27/15 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 1.37692e+06 | 1.37692e+06 | -2.83333 | 81.4237 | [-132.397, 126.73] | [-70.75, 63.25] | 0.875 | 2/0/2 | 24/1/23 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | preprocess_sec | 4 | 48 | 0 | — | — | 173.822 | 173.825 | -0.00327031 | 0.0093209 | [-0.0181019, 0.0115613] | [-0.0125323, 0.00221899] | 0.875 | 2/0/2 | 28/0/20 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | cold_e2e_sec | 4 | 48 | 0 | — | — | 243.351 | 243.994 | -0.642798 | 1.61647 | [-3.21496, 1.92937] | [-2.21238, 0.71152] | 0.625 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 221.377 | 223.488 | -2.11184 | 3.71373 | [-8.02121, 3.79753] | [-5.84088, 0.247984] | 0.375 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 380.368 | 381.041 | -0.673136 | 3.59374 | [-6.39158, 5.04531] | [-3.7754, 2.00733] | 0.875 | 2/0/2 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | amortized_e2e_sec | 4 | 48 | 0 | — | — | 104.293 | 104.934 | -0.640182 | 1.60989 | [-3.20187, 1.92151] | [-2.20272, 0.710838] | 0.625 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | total_ops | 4 | 48 | 0 | — | — | 13.7917 | 13.7917 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Lazy_demand_only | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.461769 | 0.461769 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Lazy_demand_only | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Lazy_demand_only | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Lazy_demand_only | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Lazy_demand_only | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.0209543 | 0.0226973 | -0.00174298 | 0.00512556 | [-0.00989888, 0.00641293] | [-0.00694444, 0.00171552] | 1 | 1/2/1 | 1/45/2 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | ops_at_matched_utility_0.50 | 4 | 42 | 6 | 6 | 0 | 9.4375 | 9.39583 | 0.0416667 | 0.0833333 | [-0.0909353, 0.174269] | [0, 0.125] | 1 | 0/3/1 | 0/41/1 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 6 | 0 | 7.91667 | 7.875 | 0.0416667 | 0.0833333 | [-0.0909353, 0.174269] | [0, 0.125] | 1 | 0/3/1 | 0/47/1 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_0.50 | 4 | 42 | 6 | 6 | 0 | 44.7324 | 44.5667 | 0.165647 | 0.581251 | [-0.759252, 1.09055] | [-0.265631, 0.680664] | 0.75 | 2/0/2 | 22/0/20 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 6 | 0 | 39.1984 | 39.0863 | 0.112127 | 0.479398 | [-0.650702, 0.874956] | [-0.265631, 0.510498] | 0.75 | 2/0/2 | 22/6/20 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | ops_at_matched_utility_0.75 | 4 | 42 | 6 | 6 | 0 | 12.5278 | 12.3194 | 0.208333 | 0.0948792 | [0.0573594, 0.359307] | [0.138889, 0.291667] | 0.125 | 0/0/4 | 0/37/5 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 6 | 0 | 10.625 | 10.4375 | 0.1875 | 0.104859 | [0.0206462, 0.354354] | [0.104167, 0.291667] | 0.125 | 0/0/4 | 0/43/5 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_0.75 | 4 | 42 | 6 | 6 | 0 | 62.8038 | 61.7693 | 1.03445 | 0.713281 | [-0.100544, 2.16944] | [0.438555, 1.63034] | 0.125 | 0/0/4 | 22/0/20 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 6 | 0 | 56.2005 | 55.3138 | 0.886708 | 0.592344 | [-0.0558439, 1.82926] | [0.373919, 1.3995] | 0.125 | 0/0/4 | 22/6/20 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | ops_at_matched_utility_1.00 | 4 | 42 | 6 | 6 | 0 | 15.7917 | 15.6458 | 0.145833 | 0.0615932 | [0.0478248, 0.243842] | [0.0972222, 0.194444] | 0.125 | 0/0/4 | 0/38/4 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 6 | 0 | 13.5417 | 13.4167 | 0.125 | 0.0481125 | [0.0484422, 0.201558] | [0.0833333, 0.166667] | 0.125 | 0/0/4 | 0/44/4 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_1.00 | 4 | 42 | 6 | 6 | 0 | 74.1395 | 73.4295 | 0.710018 | 0.948288 | [-0.79892, 2.21896] | [0.118987, 1.64955] | 0.125 | 0/0/4 | 22/0/20 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 6 | 0 | 66.6989 | 66.1484 | 0.55051 | 0.700789 | [-0.564601, 1.66562] | [0.0911554, 1.25452] | 0.125 | 0/0/4 | 22/6/20 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | extract_sec | 4 | 48 | 0 | — | — | 29.6879 | 29.6879 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Lazy_demand_only | index_build_sec | 4 | 48 | 0 | — | — | 0.0174148 | 0.0185348 | -0.00112 | 0.000683033 | [-0.00220686, -3.31458e-05] | [-0.0017801, -0.000559366] | 0.125 | 4/0/0 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 4.98462e-05 | 5.37006e-05 | -3.85445e-06 | 4.63914e-06 | [-1.12364e-05, 3.52747e-06] | [-7.85531e-06, -4.51638e-07] | 0.125 | 4/0/0 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | schedule_sec | 4 | 48 | 0 | — | — | 0.0197377 | 0.0175373 | 0.00220041 | 0.00328843 | [-0.00303221, 0.00743303] | [-0.000218203, 0.00507423] | 0.375 | 1/0/3 | 19/0/29 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | lean_verify_sec | 4 | 48 | 0 | — | — | 39.7368 | 39.1408 | 0.595981 | 0.77865 | [-0.643025, 1.83499] | [0.0950184, 1.37705] | 0.125 | 0/0/4 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | journal_sec | 4 | 48 | 0 | — | — | 0.0668087 | 0.0647947 | 0.00201401 | 0.00314952 | [-0.00299758, 0.00702561] | [-0.000499311, 0.00505599] | 0.25 | 1/0/3 | 19/0/29 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.0668087 | 0.0647947 | 0.00201401 | 0.00314952 | [-0.00299758, 0.00702561] | [-0.000499311, 0.00505599] | 0.25 | 1/0/3 | 19/0/29 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | total_e2e_sec | 4 | 48 | 0 | — | — | 69.529 | 68.9299 | 0.599129 | 0.78442 | [-0.649058, 1.84732] | [0.0961142, 1.38554] | 0.125 | 0/0/4 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | total_e2e_sec_median | 4 | 48 | 0 | — | — | 63.0276 | 62.5893 | 0.438252 | 1.35878 | [-1.72387, 2.60038] | [-0.422254, 1.76333] | 0.875 | 2/0/2 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 117.927 | 119.664 | -1.73686 | 3.00857 | [-6.52417, 3.05044] | [-4.2088, 0.735072] | 0.375 | 3/0/1 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | cpu_sec | 4 | 48 | 0 | — | — | 64.5235 | 63.9794 | 0.544084 | 0.706902 | [-0.580755, 1.66892] | [0.0932745, 1.24376] | 0.125 | 0/0/4 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | lean_cpu_sec | 4 | 48 | 0 | — | — | 36.2174 | 35.6925 | 0.524997 | 0.688843 | [-0.571107, 1.6211] | [0.0913501, 1.20283] | 0.125 | 0/0/4 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | peak_rss_kb | 4 | 48 | 0 | — | — | 166906 | 166825 | 81.0833 | 146.604 | [-152.196, 314.363] | [0, 225.25] | 0.5 | 0/2/2 | 1/40/7 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 1.37692e+06 | 1.37689e+06 | 32.25 | 49.4663 | [-46.462, 110.962] | [-17.4167, 66.5] | 0.25 | 1/0/3 | 19/3/26 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | preprocess_sec | 4 | 48 | 0 | — | — | 173.822 | 173.827 | -0.00440382 | 0.00615 | [-0.0141898, 0.00538221] | [-0.00969061, 0.000882971] | 0.5 | 2/0/2 | 28/0/20 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | cold_e2e_sec | 4 | 48 | 0 | — | — | 243.351 | 242.756 | 0.594726 | 0.780704 | [-0.647548, 1.837] | [0.0936456, 1.37903] | 0.125 | 0/0/4 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 221.377 | 222.169 | -0.792755 | 0.536539 | [-1.64651, 0.0609983] | [-1.18139, -0.313823] | 0.125 | 4/0/0 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 380.368 | 381.099 | -0.730763 | 1.78295 | [-3.56783, 2.1063] | [-2.0503, 0.786268] | 0.375 | 3/0/1 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | amortized_e2e_sec | 4 | 48 | 0 | — | — | 104.293 | 103.695 | 0.598249 | 0.783674 | [-0.648752, 1.84525] | [0.0956205, 1.38424] | 0.125 | 0/0/4 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | total_ops | 4 | 48 | 0 | — | — | 13.7917 | 13.6667 | 0.125 | 0.0481125 | [0.0484422, 0.201558] | [0.0833333, 0.166667] | 0.125 | 0/0/4 | 0/44/4 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.461769 | 0.135766 | 0.326003 | 0.176335 | [0.0454153, 0.606591] | [0.213058, 0.495842] | 0.125 | 4/0/0 | 42/6/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| M3_full_wipe | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| M3_full_wipe | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| M3_full_wipe | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.0209543 | 0.00271516 | 0.0182391 | 0.0306181 | [-0.0304812, 0.0669594] | [0, 0.0477729] | 0.5 | 2/2/0 | 8/40/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | ops_at_matched_utility_0.50 | 4 | 27 | 21 | 21 | 0 | 5.54167 | 10.9583 | -5.41667 | 1.686 | [-8.09947, -2.73387] | [-6.75, -4] | 0.125 | 4/0/0 | 27/0/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 21 | 0 | 2.79167 | 5.95833 | -3.16667 | 1.64992 | [-5.79205, -0.541282] | [-4.75, -2] | 0.125 | 4/0/0 | 27/21/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_0.50 | 4 | 27 | 21 | 21 | 0 | 25.5257 | 42.109 | -16.5833 | 13.9145 | [-38.7244, 5.55774] | [-30.464, -9.07641] | 0.125 | 4/0/0 | 27/0/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 21 | 0 | 14.965 | 25.5947 | -10.6298 | 11.6274 | [-29.1315, 7.872] | [-22.2463, -4.53821] | 0.125 | 4/0/0 | 27/21/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | ops_at_matched_utility_0.75 | 4 | 27 | 21 | 21 | 0 | 6.94444 | 18.9722 | -12.0278 | 0.851651 | [-13.3829, -10.6726] | [-12.6528, -11.2083] | 0.125 | 4/0/0 | 27/0/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 21 | 0 | 3.54167 | 10.3125 | -6.77083 | 1.59915 | [-9.31544, -4.22622] | [-8.35417, -5.66667] | 0.125 | 4/0/0 | 27/21/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_0.75 | 4 | 27 | 21 | 21 | 0 | 29.2615 | 72.1317 | -42.8702 | 25.7476 | [-83.8404, -1.89996] | [-67.8625, -26.7496] | 0.125 | 4/0/0 | 27/0/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 21 | 0 | 17.1049 | 43.5758 | -26.4709 | 22.8104 | [-62.7674, 9.82565] | [-49.0385, -13.3748] | 0.125 | 4/0/0 | 27/21/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | ops_at_matched_utility_1.00 | 4 | 27 | 21 | 21 | 0 | 8.55556 | 20.7361 | -12.1806 | 1.62755 | [-14.7704, -9.59076] | [-13.5833, -10.875] | 0.125 | 4/0/0 | 27/0/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 21 | 0 | 4.41667 | 11.3958 | -6.97917 | 2.49849 | [-10.9548, -3.0035] | [-9.45833, -5.4375] | 0.125 | 4/0/0 | 27/21/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_1.00 | 4 | 27 | 21 | 21 | 0 | 34.8161 | 78.0485 | -43.2324 | 29.4202 | [-90.0464, 3.58164] | [-72.0903, -25.6644] | 0.125 | 4/0/0 | 27/0/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 21 | 0 | 20.4208 | 47.4617 | -27.0409 | 25.4789 | [-67.5835, 13.5018] | [-52.3192, -12.8322] | 0.125 | 4/0/0 | 27/21/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | extract_sec | 4 | 48 | 0 | — | — | 29.6879 | 29.6879 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| M3_full_wipe | index_build_sec | 4 | 48 | 0 | — | — | 0.0174148 | 0.000120948 | 0.0172938 | 0.00300718 | [0.0125087, 0.0220789] | [0.0148654, 0.0197223] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 4.98462e-05 | 8.692e-06 | 4.11542e-05 | 1.51083e-05 | [1.71135e-05, 6.51948e-05] | [2.79414e-05, 5.512e-05] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | schedule_sec | 4 | 48 | 0 | — | — | 0.0197377 | 0.00106068 | 0.018677 | 0.00587796 | [0.00932387, 0.0280301] | [0.0136213, 0.0237327] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | lean_verify_sec | 4 | 48 | 0 | — | — | 39.7368 | 40.3747 | -0.637933 | 2.64511 | [-4.84689, 3.57102] | [-2.74075, 1.39918] | 0.75 | 2/0/2 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | journal_sec | 4 | 48 | 0 | — | — | 0.0668087 | 0.0257986 | 0.0410101 | 0.0472551 | [-0.0341834, 0.116204] | [0.013621, 0.088437] | 0.125 | 0/0/4 | 7/0/41 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.0668087 | 0.0257986 | 0.0410101 | 0.0472551 | [-0.0341834, 0.116204] | [0.013621, 0.088437] | 0.125 | 0/0/4 | 7/0/41 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | total_e2e_sec | 4 | 48 | 0 | — | — | 69.529 | 70.0897 | -0.560754 | 2.60901 | [-4.71228, 3.59077] | [-2.61574, 1.45595] | 0.75 | 2/0/2 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | total_e2e_sec_median | 4 | 48 | 0 | — | — | 63.0276 | 63.7695 | -0.741934 | 3.07588 | [-5.63635, 4.15248] | [-3.33557, 1.79598] | 0.75 | 2/0/2 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 117.927 | 115.516 | 2.41143 | 3.28243 | [-2.81164, 7.63451] | [-0.827281, 4.96328] | 0.25 | 1/0/3 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | cpu_sec | 4 | 48 | 0 | — | — | 64.5235 | 65.0744 | -0.550906 | 2.41405 | [-4.39219, 3.29038] | [-2.45942, 1.31023] | 0.75 | 2/0/2 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | lean_cpu_sec | 4 | 48 | 0 | — | — | 36.2174 | 36.8889 | -0.671503 | 2.48263 | [-4.62192, 3.27891] | [-2.66583, 1.2356] | 0.75 | 2/0/2 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | peak_rss_kb | 4 | 48 | 0 | — | — | 166906 | 166593 | 312.917 | 335.453 | [-220.864, 846.697] | [32, 593.833] | 0.125 | 0/0/4 | 6/32/10 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 1.37692e+06 | 1.37522e+06 | 1704.75 | 1400.05 | [-523.04, 3932.54] | [539, 2870.5] | 0.125 | 0/0/4 | 19/0/29 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | preprocess_sec | 4 | 48 | 0 | — | — | 173.822 | 173.791 | 0.031149 | 0.00650376 | [0.0208, 0.0414979] | [0.0255003, 0.0360009] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | cold_e2e_sec | 4 | 48 | 0 | — | — | 243.351 | 243.881 | -0.529605 | 2.60262 | [-4.67095, 3.61174] | [-2.57974, 1.48231] | 0.75 | 2/0/2 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 221.377 | 222.387 | -1.01082 | 2.60177 | [-5.15083, 3.12918] | [-3.26182, 1.0765] | 0.625 | 3/0/1 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 380.368 | 371.122 | 9.24572 | 8.67729 | [-4.56178, 23.0532] | [3.32072, 17.3345] | 0.125 | 0/0/4 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | amortized_e2e_sec | 4 | 48 | 0 | — | — | 104.293 | 104.848 | -0.554524 | 2.60773 | [-4.70401, 3.59496] | [-2.60854, 1.46122] | 0.75 | 2/0/2 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | total_ops | 4 | 48 | 0 | — | — | 13.7917 | 15 | -1.20833 | 0.721688 | [-2.3567, -0.0599669] | [-1.9375, -0.6875] | 0.125 | 4/0/0 | 12/36/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.461769 | 0.247481 | 0.214288 | 0.0430098 | [0.14585, 0.282726] | [0.178934, 0.249643] | 0.125 | 4/0/0 | 41/7/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_coarse | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_coarse | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_coarse | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.0209543 | 0.00271516 | 0.0182391 | 0.0306181 | [-0.0304812, 0.0669594] | [0, 0.0477729] | 0.5 | 2/2/0 | 8/40/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | ops_at_matched_utility_0.50 | 4 | 33 | 15 | 15 | 0 | 6.36806 | 12.1458 | -5.77778 | 1.83754 | [-8.70171, -2.85385] | [-7.44444, -4.47222] | 0.125 | 4/0/0 | 26/7/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 15 | 0 | 3.85417 | 7.5625 | -3.70833 | 0.595119 | [-4.6553, -2.76137] | [-4.16667, -3.22917] | 0.125 | 4/0/0 | 26/22/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_0.50 | 4 | 33 | 15 | 15 | 0 | 28.9454 | 47.9867 | -19.0413 | 4.93566 | [-26.895, -11.1875] | [-22.6601, -14.6998] | 0.125 | 4/0/0 | 27/0/6 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 15 | 0 | 21.2227 | 34.5182 | -13.2954 | 7.1403 | [-24.6573, -1.93363] | [-20.309, -9.2711] | 0.125 | 4/0/0 | 27/15/6 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | ops_at_matched_utility_0.75 | 4 | 33 | 15 | 15 | 0 | 8.9375 | 16.3403 | -7.40278 | 3.6338 | [-13.185, -1.6206] | [-10.25, -4.54167] | 0.125 | 4/0/0 | 29/4/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 15 | 0 | 5.6875 | 10.1458 | -4.45833 | 1.09819 | [-6.2058, -2.71087] | [-5.39583, -3.39583] | 0.125 | 4/0/0 | 29/19/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_0.75 | 4 | 33 | 15 | 15 | 0 | 38.8769 | 68.3454 | -29.4685 | 13.4602 | [-50.8867, -8.05033] | [-40.1651, -18.772] | 0.125 | 4/0/0 | 32/0/1 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 15 | 0 | 29.1132 | 50.6837 | -21.5705 | 16.7534 | [-48.2289, 5.08786] | [-37.8956, -11.4674] | 0.125 | 4/0/0 | 32/15/1 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | ops_at_matched_utility_1.00 | 4 | 33 | 15 | 15 | 0 | 10.7986 | 20 | -9.20139 | 2.41367 | [-13.0421, -5.3607] | [-11.0833, -7.31944] | 0.125 | 4/0/0 | 28/5/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 15 | 0 | 6.9375 | 12.8542 | -5.91667 | 0.581346 | [-6.84172, -4.99162] | [-6.3125, -5.35417] | 0.125 | 4/0/0 | 28/20/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_1.00 | 4 | 33 | 15 | 15 | 0 | 50.4674 | 80.6597 | -30.1923 | 10.8978 | [-47.5331, -12.8514] | [-39.2433, -21.1412] | 0.125 | 4/0/0 | 32/0/1 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 15 | 0 | 39.1513 | 60.8527 | -21.7014 | 14.3595 | [-44.5506, 1.14771] | [-35.8832, -12.8137] | 0.125 | 4/0/0 | 32/15/1 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | extract_sec | 4 | 48 | 0 | — | — | 29.6879 | 29.6879 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_coarse | index_build_sec | 4 | 48 | 0 | — | — | 0.0174148 | 0.000116663 | 0.0172981 | 0.00301763 | [0.0124964, 0.0220998] | [0.0148623, 0.019734] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 4.98462e-05 | 5.25512e-05 | -2.70502e-06 | 1.7308e-05 | [-3.02459e-05, 2.48359e-05] | [-1.76891e-05, 1.2279e-05] | 0.75 | 2/0/2 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | schedule_sec | 4 | 48 | 0 | — | — | 0.0197377 | 0.00109397 | 0.0186437 | 0.00586845 | [0.00930571, 0.0279817] | [0.0135968, 0.0236906] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | lean_verify_sec | 4 | 48 | 0 | — | — | 39.7368 | 42.2611 | -2.5243 | 3.75693 | [-8.50242, 3.45383] | [-5.90245, 0.192312] | 0.375 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | journal_sec | 4 | 48 | 0 | — | — | 0.0668087 | 0.0504938 | 0.0163149 | 0.0163452 | [-0.00969398, 0.0423238] | [0.0052927, 0.0314292] | 0.125 | 0/0/4 | 12/0/36 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.0668087 | 0.0504938 | 0.0163149 | 0.0163452 | [-0.00969398, 0.0423238] | [0.0052927, 0.0314292] | 0.125 | 0/0/4 | 12/0/36 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | total_e2e_sec | 4 | 48 | 0 | — | — | 69.529 | 72.0009 | -2.47192 | 3.7438 | [-8.42915, 3.48531] | [-5.83453, 0.234352] | 0.375 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | total_e2e_sec_median | 4 | 48 | 0 | — | — | 63.0276 | 64.6674 | -1.63977 | 2.73386 | [-5.98994, 2.71041] | [-3.68489, 0.944929] | 0.375 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 117.927 | 119.496 | -1.56876 | 3.52706 | [-7.18109, 4.04358] | [-4.54226, 1.40475] | 0.5 | 2/0/2 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | cpu_sec | 4 | 48 | 0 | — | — | 64.5235 | 66.8149 | -2.2914 | 3.48208 | [-7.83216, 3.24937] | [-5.41797, 0.235758] | 0.375 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | lean_cpu_sec | 4 | 48 | 0 | — | — | 36.2174 | 38.5494 | -2.33195 | 3.52909 | [-7.94752, 3.28361] | [-5.53136, 0.229383] | 0.375 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | peak_rss_kb | 4 | 48 | 0 | — | — | 166906 | 166574 | 331.833 | 336.027 | [-202.86, 866.527] | [42.6667, 621] | 0.125 | 0/0/4 | 8/27/13 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 1.37692e+06 | 1.37651e+06 | 408.083 | 633.292 | [-599.626, 1415.79] | [42.75, 1047.67] | 0.125 | 0/0/4 | 20/2/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | preprocess_sec | 4 | 48 | 0 | — | — | 173.822 | 173.791 | 0.0311548 | 0.00651307 | [0.0207911, 0.0415186] | [0.0255033, 0.0360081] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | cold_e2e_sec | 4 | 48 | 0 | — | — | 243.351 | 245.792 | -2.44076 | 3.73768 | [-8.38825, 3.50672] | [-5.79852, 0.259855] | 0.375 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 221.377 | 223.538 | -2.16093 | 3.35649 | [-7.50185, 3.17999] | [-4.94344, 0.62158] | 0.5 | 2/0/2 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 380.368 | 375.221 | 5.14724 | 4.9957 | [-2.80204, 13.0965] | [1.04568, 9.2488] | 0.25 | 1/0/3 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | amortized_e2e_sec | 4 | 48 | 0 | — | — | 104.293 | 106.759 | -2.46569 | 3.74258 | [-8.42097, 3.48959] | [-5.82733, 0.239452] | 0.375 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | total_ops | 4 | 48 | 0 | — | — | 13.7917 | 14.9583 | -1.16667 | 0.641901 | [-2.18807, -0.145259] | [-1.8125, -0.6875] | 0.125 | 4/0/0 | 12/36/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.461769 | 0.285474 | 0.176296 | 0.0321705 | [0.125105, 0.227486] | [0.150234, 0.202358] | 0.125 | 4/0/0 | 41/7/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_decl_fifo | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_decl_fifo | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_decl_fifo | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.0209543 | 0.00511901 | 0.0158353 | 0.0258686 | [-0.0253275, 0.056998] | [0, 0.0405614] | 0.5 | 2/2/0 | 8/40/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | ops_at_matched_utility_0.50 | 4 | 33 | 15 | 15 | 0 | 7.01389 | 12.375 | -5.36111 | 3.0927 | [-10.2823, -0.43993] | [-8.06944, -2.70833] | 0.125 | 4/0/0 | 24/9/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 15 | 0 | 4.3125 | 7.5 | -3.1875 | 1.22356 | [-5.13446, -1.24054] | [-4.16667, -2.14583] | 0.125 | 4/0/0 | 24/24/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_0.50 | 4 | 33 | 15 | 15 | 0 | 31.4023 | 46.6336 | -15.2313 | 4.50304 | [-22.3966, -8.06596] | [-18.8162, -11.6464] | 0.125 | 4/0/0 | 28/0/5 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 15 | 0 | 23.1542 | 32.9068 | -9.75262 | 1.13093 | [-11.5522, -7.95306] | [-10.663, -8.84228] | 0.125 | 4/0/0 | 28/15/5 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | ops_at_matched_utility_0.75 | 4 | 33 | 15 | 15 | 0 | 9.6875 | 16.0903 | -6.40278 | 3.89454 | [-12.5999, -0.205696] | [-9.25, -3.04167] | 0.125 | 4/0/0 | 23/10/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 15 | 0 | 6.27083 | 9.97917 | -3.70833 | 1.80598 | [-6.58206, -0.834612] | [-4.64583, -1.89583] | 0.125 | 4/0/0 | 23/25/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_0.75 | 4 | 33 | 15 | 15 | 0 | 45.4974 | 67.6919 | -22.1945 | 7.98874 | [-34.9063, -9.48262] | [-29.2946, -16.5635] | 0.125 | 4/0/0 | 29/0/4 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 15 | 0 | 35.5001 | 50.3948 | -14.8947 | 5.93218 | [-24.3341, -5.45531] | [-19.6955, -10.3414] | 0.125 | 4/0/0 | 29/15/4 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | ops_at_matched_utility_1.00 | 4 | 33 | 15 | 15 | 0 | 11.6944 | 19.7083 | -8.01389 | 2.17466 | [-11.4743, -4.55351] | [-9.68056, -5.91667] | 0.125 | 4/0/0 | 27/6/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 15 | 0 | 7.47917 | 12.625 | -5.14583 | 0.758822 | [-6.35329, -3.93838] | [-5.875, -4.52083] | 0.125 | 4/0/0 | 27/21/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_1.00 | 4 | 33 | 15 | 15 | 0 | 56.0331 | 79.6721 | -23.6389 | 9.39627 | [-38.5905, -8.68736] | [-31.4943, -16.3187] | 0.125 | 4/0/0 | 28/0/5 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 15 | 0 | 43.8756 | 60.2111 | -16.3355 | 8.03188 | [-29.116, -3.55502] | [-23.3167, -9.31231] | 0.125 | 4/0/0 | 28/15/5 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | extract_sec | 4 | 48 | 0 | — | — | 29.6879 | 29.6879 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_decl_fifo | index_build_sec | 4 | 48 | 0 | — | — | 0.0174148 | 0.0191585 | -0.00174375 | 0.00278122 | [-0.00616928, 0.00268178] | [-0.0040872, 0.000599696] | 0.375 | 3/0/1 | 21/0/27 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 4.98462e-05 | 6.12214e-05 | -1.13753e-05 | 7.28601e-06 | [-2.29689e-05, 2.1839e-07] | [-1.7881e-05, -5.16459e-06] | 0.125 | 4/0/0 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | schedule_sec | 4 | 48 | 0 | — | — | 0.0197377 | 0.0190988 | 0.000638901 | 0.00655784 | [-0.00979609, 0.0110739] | [-0.00424407, 0.006959] | 1 | 3/0/1 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | lean_verify_sec | 4 | 48 | 0 | — | — | 39.7368 | 41.502 | -1.76522 | 3.40652 | [-7.18575, 3.65531] | [-4.40697, 0.998217] | 0.375 | 3/0/1 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | journal_sec | 4 | 48 | 0 | — | — | 0.0668087 | 0.0611166 | 0.00569205 | 0.0101358 | [-0.0104363, 0.0218204] | [-0.0041964, 0.0117463] | 0.375 | 1/0/3 | 14/0/34 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.0668087 | 0.0611166 | 0.00569205 | 0.0101358 | [-0.0104363, 0.0218204] | [-0.0041964, 0.0117463] | 0.375 | 1/0/3 | 14/0/34 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | total_e2e_sec | 4 | 48 | 0 | — | — | 69.529 | 71.2895 | -1.76054 | 3.4167 | [-7.19728, 3.6762] | [-4.41169, 1.00722] | 0.375 | 3/0/1 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | total_e2e_sec_median | 4 | 48 | 0 | — | — | 63.0276 | 65.7607 | -2.7331 | 5.59039 | [-11.6287, 6.16245] | [-8.17108, 1.11876] | 0.5 | 3/0/1 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 117.927 | 123.752 | -5.82459 | 11.2256 | [-23.6871, 12.0379] | [-16.5221, 1.2543] | 0.5 | 2/0/2 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | cpu_sec | 4 | 48 | 0 | — | — | 64.5235 | 66.1861 | -1.66264 | 3.17424 | [-6.71356, 3.38829] | [-4.12309, 0.915817] | 0.375 | 3/0/1 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | lean_cpu_sec | 4 | 48 | 0 | — | — | 36.2174 | 37.8711 | -1.65366 | 3.13586 | [-6.64352, 3.3362] | [-4.07581, 0.904487] | 0.375 | 3/0/1 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | peak_rss_kb | 4 | 48 | 0 | — | — | 166906 | 166337 | 569.5 | 826.899 | [-746.281, 1885.28] | [21.3333, 1332.33] | 0.125 | 0/0/4 | 5/28/15 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 1.37692e+06 | 1.37659e+06 | 327.25 | 721.379 | [-820.625, 1475.12] | [-101.833, 1034.92] | 0.75 | 2/0/2 | 20/3/25 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | preprocess_sec | 4 | 48 | 0 | — | — | 173.822 | 173.824 | -0.00174718 | 0.00790161 | [-0.0143204, 0.010826] | [-0.00854836, 0.005054] | 0.75 | 2/0/2 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | cold_e2e_sec | 4 | 48 | 0 | — | — | 243.351 | 245.113 | -1.76229 | 3.41679 | [-7.19917, 3.67459] | [-4.41281, 1.00813] | 0.375 | 3/0/1 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 221.377 | 222.911 | -1.53444 | 4.05467 | [-7.98632, 4.91745] | [-4.49482, 2.05711] | 0.5 | 3/0/1 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 380.368 | 378.507 | 1.86083 | 4.45135 | [-5.22227, 8.94392] | [-1.55136, 5.47763] | 0.625 | 2/0/2 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | amortized_e2e_sec | 4 | 48 | 0 | — | — | 104.293 | 106.054 | -1.76089 | 3.41672 | [-7.19765, 3.67587] | [-4.41191, 1.0074] | 0.375 | 3/0/1 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | total_ops | 4 | 48 | 0 | — | — | 13.7917 | 14.6875 | -0.895833 | 0.393083 | [-1.52132, -0.270351] | [-1.1875, -0.5] | 0.125 | 4/0/0 | 12/36/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.461769 | 0.281667 | 0.180103 | 0.0358882 | [0.122997, 0.237209] | [0.150234, 0.209972] | 0.125 | 4/0/0 | 41/7/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_decl_priority | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_decl_priority | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_decl_priority | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.0209543 | 0.00405063 | 0.0169037 | 0.0279771 | [-0.0276141, 0.0614214] | [0, 0.0437665] | 0.5 | 2/2/0 | 8/40/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | ops_at_matched_utility_0.50 | 4 | 33 | 15 | 15 | 0 | 6.95833 | 12.5694 | -5.61111 | 3.07017 | [-10.4964, -0.72579] | [-8.31944, -2.70833] | 0.125 | 4/0/0 | 27/6/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 15 | 0 | 4.27083 | 7.64583 | -3.375 | 1.35486 | [-5.53089, -1.21911] | [-4.45833, -2.29167] | 0.125 | 4/0/0 | 27/21/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_0.50 | 4 | 33 | 15 | 15 | 0 | 31.2824 | 47.1313 | -15.849 | 4.25563 | [-22.6206, -9.07733] | [-19.4049, -12.2821] | 0.125 | 4/0/0 | 30/0/3 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 15 | 0 | 23.0642 | 33.2555 | -10.1913 | 1.18181 | [-12.0718, -8.31074] | [-10.9413, -9.02967] | 0.125 | 4/0/0 | 30/15/3 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | ops_at_matched_utility_0.75 | 4 | 33 | 15 | 15 | 0 | 9.54861 | 16.4236 | -6.875 | 3.96133 | [-13.1784, -0.571641] | [-9.25, -3.04167] | 0.125 | 4/0/0 | 26/7/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 15 | 0 | 6.16667 | 10.2292 | -4.0625 | 2.14236 | [-7.47147, -0.65353] | [-5.64583, -1.91667] | 0.125 | 4/0/0 | 26/22/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_0.75 | 4 | 33 | 15 | 15 | 0 | 45.2231 | 68.2525 | -23.0294 | 7.18641 | [-34.4646, -11.5943] | [-30.1325, -17.9282] | 0.125 | 4/0/0 | 30/0/3 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 15 | 0 | 35.2943 | 50.7854 | -15.4911 | 5.45365 | [-24.1691, -6.81317] | [-20.0171, -10.4366] | 0.125 | 4/0/0 | 30/15/3 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | ops_at_matched_utility_1.00 | 4 | 33 | 15 | 15 | 0 | 11.6111 | 19.7917 | -8.18056 | 2.22101 | [-11.7147, -4.64644] | [-9.79167, -5.97222] | 0.125 | 4/0/0 | 30/3/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 15 | 0 | 7.41667 | 12.6875 | -5.27083 | 0.989236 | [-6.84493, -3.69674] | [-6.25, -4.52083] | 0.125 | 4/0/0 | 30/18/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_1.00 | 4 | 33 | 15 | 15 | 0 | 55.856 | 79.7207 | -23.8648 | 9.40247 | [-38.8262, -8.90333] | [-32.2835, -16.0538] | 0.125 | 4/0/0 | 31/0/2 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 15 | 0 | 43.7427 | 60.1382 | -16.3955 | 7.56031 | [-28.4256, -4.36533] | [-22.7251, -9.39476] | 0.125 | 4/0/0 | 31/15/2 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | extract_sec | 4 | 48 | 0 | — | — | 29.6879 | 29.6879 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_decl_priority | index_build_sec | 4 | 48 | 0 | — | — | 0.0174148 | 0.0177728 | -0.000358017 | 0.000794834 | [-0.00162277, 0.00090674] | [-0.00106818, 0.000215303] | 0.625 | 2/0/2 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 4.98462e-05 | 6.02692e-05 | -1.0423e-05 | 4.3966e-06 | [-1.7419e-05, -3.42705e-06] | [-1.39838e-05, -6.86229e-06] | 0.125 | 4/0/0 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | schedule_sec | 4 | 48 | 0 | — | — | 0.0197377 | 0.0263064 | -0.00656866 | 0.00657006 | [-0.0170231, 0.00388577] | [-0.0128688, -0.00234329] | 0.125 | 4/0/0 | 32/0/16 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | lean_verify_sec | 4 | 48 | 0 | — | — | 39.7368 | 41.0678 | -1.33103 | 2.97649 | [-6.06729, 3.40523] | [-3.58494, 1.19097] | 0.375 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | journal_sec | 4 | 48 | 0 | — | — | 0.0668087 | 0.0571616 | 0.00964705 | 0.00314897 | [0.00463634, 0.0146578] | [0.0065248, 0.0119597] | 0.125 | 0/0/4 | 18/0/30 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.0668087 | 0.0571616 | 0.00964705 | 0.00314897 | [0.00463634, 0.0146578] | [0.0065248, 0.0119597] | 0.125 | 0/0/4 | 18/0/30 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | total_e2e_sec | 4 | 48 | 0 | — | — | 69.529 | 70.8572 | -1.32825 | 2.97754 | [-6.06617, 3.40968] | [-3.58078, 1.19775] | 0.375 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | total_e2e_sec_median | 4 | 48 | 0 | — | — | 63.0276 | 65.1648 | -2.1372 | 4.93403 | [-9.98834, 5.71393] | [-6.99547, 1.75533] | 0.625 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 117.927 | 123.726 | -5.79845 | 11.763 | [-24.5161, 12.9192] | [-17.149, 1.48931] | 0.5 | 2/0/2 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | cpu_sec | 4 | 48 | 0 | — | — | 64.5235 | 65.7837 | -1.26025 | 2.7735 | [-5.67351, 3.15301] | [-3.35431, 1.10023] | 0.375 | 3/0/1 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | lean_cpu_sec | 4 | 48 | 0 | — | — | 36.2174 | 37.4678 | -1.25036 | 2.74918 | [-5.62493, 3.1242] | [-3.32371, 1.09472] | 0.375 | 3/0/1 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | peak_rss_kb | 4 | 48 | 0 | — | — | 166906 | 166267 | 639 | 1198.05 | [-1267.36, 2545.36] | [0, 1825.5] | 0.5 | 0/2/2 | 3/37/8 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 1.37692e+06 | 1.3766e+06 | 318.25 | 762.675 | [-895.336, 1531.84] | [-133, 1075.75] | 0.75 | 2/0/2 | 21/3/24 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | preprocess_sec | 4 | 48 | 0 | — | — | 173.822 | 173.827 | -0.00463756 | 0.0076395 | [-0.0167937, 0.00751859] | [-0.0109891, 0.00171397] | 0.375 | 3/0/1 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | cold_e2e_sec | 4 | 48 | 0 | — | — | 243.351 | 244.684 | -1.33288 | 2.97737 | [-6.07054, 3.40477] | [-3.58401, 1.19438] | 0.375 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 221.377 | 222.284 | -0.907376 | 4.52973 | [-8.11519, 6.30044] | [-4.7074, 2.89265] | 0.625 | 2/0/2 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 380.368 | 378.264 | 2.1038 | 4.07264 | [-4.37669, 8.58428] | [-1.02521, 5.38926] | 0.375 | 1/0/3 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | amortized_e2e_sec | 4 | 48 | 0 | — | — | 104.293 | 105.623 | -1.32917 | 2.9775 | [-6.06704, 3.4087] | [-3.58143, 1.19708] | 0.375 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | total_ops | 4 | 48 | 0 | — | — | 13.7917 | 14.6875 | -0.895833 | 0.393083 | [-1.52132, -0.270351] | [-1.1875, -0.5] | 0.125 | 4/0/0 | 12/36/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.461769 | 0.440757 | 0.0210122 | 0.0420245 | [-0.0458581, 0.0878826] | [0, 0.0630367] | 1 | 1/3/0 | 11/37/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_conservative_reuse | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_conservative_reuse | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_conservative_reuse | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.0209543 | 0.0222941 | -0.00133976 | 0.00267953 | [-0.00560349, 0.00292396] | [-0.00401929, 0] | 1 | 0/3/1 | 0/46/2 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | ops_at_matched_utility_0.50 | 4 | 42 | 6 | 6 | 0 | 9.27083 | 9.70833 | -0.4375 | 0.875 | [-1.82982, 0.95482] | [-1.3125, 0] | 1 | 1/3/0 | 10/32/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 6 | 0 | 7.75 | 8.1875 | -0.4375 | 0.875 | [-1.82982, 0.95482] | [-1.3125, 0] | 1 | 1/3/0 | 10/38/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_0.50 | 4 | 42 | 6 | 6 | 0 | 42.8651 | 46.1003 | -3.23513 | 4.93837 | [-11.0932, 4.62293] | [-8.10734, -0.283372] | 0.25 | 3/0/1 | 28/0/14 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 6 | 0 | 37.3311 | 40.4019 | -3.07079 | 5.0193 | [-11.0576, 4.91603] | [-8.05618, -0.170199] | 0.25 | 3/0/1 | 28/6/14 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | ops_at_matched_utility_0.75 | 4 | 42 | 6 | 6 | 0 | 12.4444 | 12.7986 | -0.354167 | 0.708333 | [-1.48128, 0.77295] | [-1.0625, 0] | 1 | 1/3/0 | 7/35/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 6 | 0 | 10.5417 | 10.8958 | -0.354167 | 0.708333 | [-1.48128, 0.77295] | [-1.0625, 0] | 1 | 1/3/0 | 7/41/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_0.75 | 4 | 42 | 6 | 6 | 0 | 58.9773 | 64.3746 | -5.39722 | 9.33856 | [-20.257, 9.46252] | [-14.6374, -0.0703483] | 0.25 | 3/0/1 | 28/0/14 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 6 | 0 | 52.3741 | 57.5997 | -5.22563 | 9.42974 | [-20.2304, 9.77919] | [-14.5992, 0.00594148] | 0.375 | 3/0/1 | 28/6/14 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | ops_at_matched_utility_1.00 | 4 | 42 | 6 | 6 | 0 | 15.1042 | 16 | -0.895833 | 1.79167 | [-3.74677, 1.95511] | [-2.6875, 0] | 1 | 1/3/0 | 12/30/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 6 | 0 | 12.8542 | 13.75 | -0.895833 | 1.79167 | [-3.74677, 1.95511] | [-2.6875, 0] | 1 | 1/3/0 | 12/36/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_1.00 | 4 | 42 | 6 | 6 | 0 | 70.3498 | 75.5285 | -5.17869 | 8.77425 | [-19.1405, 8.78309] | [-13.8242, -0.0756394] | 0.25 | 3/0/1 | 29/0/13 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 6 | 0 | 62.9092 | 67.9029 | -4.99376 | 8.86804 | [-19.1048, 9.11728] | [-13.7854, 0.00195782] | 0.375 | 3/0/1 | 29/6/13 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | extract_sec | 4 | 48 | 0 | — | — | 29.6879 | 29.6879 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_conservative_reuse | index_build_sec | 4 | 48 | 0 | — | — | 0.0174148 | 0.0175865 | -0.000171687 | 0.00180501 | [-0.00304386, 0.00270048] | [-0.00193699, 0.000982887] | 1 | 1/0/3 | 29/0/19 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 4.98462e-05 | 0.000110851 | -6.10052e-05 | 3.33651e-05 | [-0.000114097, -7.91383e-06] | [-9.36619e-05, -4.07401e-05] | 0.125 | 4/0/0 | 47/0/1 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | schedule_sec | 4 | 48 | 0 | — | — | 0.0197377 | 0.00246884 | 0.0172689 | 0.00566745 | [0.00825067, 0.026287] | [0.0124025, 0.0221352] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | lean_verify_sec | 4 | 48 | 0 | — | — | 39.7368 | 40.9265 | -1.18967 | 1.56297 | [-3.6767, 1.29735] | [-2.44023, 0.0307582] | 0.375 | 3/0/1 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | journal_sec | 4 | 48 | 0 | — | — | 0.0668087 | 0.0551796 | 0.011629 | 0.0215746 | [-0.022701, 0.045959] | [-0.00219854, 0.0319381] | 0.5 | 2/0/2 | 15/0/33 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.0668087 | 0.0551796 | 0.011629 | 0.0215746 | [-0.022701, 0.045959] | [-0.00219854, 0.0319381] | 0.5 | 2/0/2 | 15/0/33 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | total_e2e_sec | 4 | 48 | 0 | — | — | 69.529 | 70.6899 | -1.16095 | 1.54816 | [-3.62442, 1.30252] | [-2.39176, 0.0513695] | 0.375 | 3/0/1 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | total_e2e_sec_median | 4 | 48 | 0 | — | — | 63.0276 | 66.0126 | -2.98505 | 3.05171 | [-7.841, 1.87091] | [-5.19184, -0.00704519] | 0.25 | 3/0/1 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 117.927 | 119.996 | -2.06812 | 3.68362 | [-7.92959, 3.79334] | [-5.60468, 0.546201] | 0.375 | 3/0/1 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | cpu_sec | 4 | 48 | 0 | — | — | 64.5235 | 65.6105 | -1.08705 | 1.42642 | [-3.3568, 1.1827] | [-2.22322, 0.0269277] | 0.375 | 3/0/1 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | lean_cpu_sec | 4 | 48 | 0 | — | — | 36.2174 | 37.3253 | -1.10783 | 1.45491 | [-3.4229, 1.20725] | [-2.29372, 0.0165316] | 0.375 | 3/0/1 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | peak_rss_kb | 4 | 48 | 0 | — | — | 166906 | 166633 | 273.333 | 498.883 | [-520.501, 1067.17] | [10.6667, 771.083] | 0.25 | 0/1/3 | 3/42/3 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 1.37692e+06 | 1.37664e+06 | 285.5 | 528.404 | [-555.309, 1126.31] | [-0.666667, 808.083] | 0.375 | 1/0/3 | 25/1/22 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | preprocess_sec | 4 | 48 | 0 | — | — | 173.822 | 173.799 | 0.0227968 | 0.00556554 | [0.0139408, 0.0316528] | [0.0181321, 0.0270287] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | cold_e2e_sec | 4 | 48 | 0 | — | — | 243.351 | 244.489 | -1.13815 | 1.54277 | [-3.59305, 1.31675] | [-2.365, 0.0699345] | 0.375 | 3/0/1 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 221.377 | 223.527 | -2.14989 | 3.10797 | [-7.09537, 2.79559] | [-5.29398, -0.086494] | 0.25 | 3/0/1 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 380.368 | 378.459 | 1.90936 | 0.520101 | [1.08176, 2.73695] | [1.47512, 2.30408] | 0.125 | 0/0/4 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | amortized_e2e_sec | 4 | 48 | 0 | — | — | 104.293 | 105.45 | -1.15639 | 1.54708 | [-3.61814, 1.30537] | [-2.38641, 0.0550825] | 0.375 | 3/0/1 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | total_ops | 4 | 48 | 0 | — | — | 13.7917 | 14 | -0.208333 | 0.416667 | [-0.871343, 0.454676] | [-0.625, 0] | 1 | 1/3/0 | 3/43/2 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.461769 | 0.461769 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_cas_history | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_cas_history | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_cas_history | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_cas_history | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.0209543 | 0.0170836 | 0.00387072 | 0.00774143 | [-0.00844763, 0.0161891] | [0, 0.0116121] | 1 | 1/3/0 | 1/46/1 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | ops_at_matched_utility_0.50 | 4 | 42 | 6 | 6 | 0 | 9.4375 | 9.4375 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/42/0 | TIE |
| G_11_no_cas_history | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 6 | 0 | 7.91667 | 7.91667 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_0.50 | 4 | 42 | 6 | 6 | 0 | 44.7324 | 45.3238 | -0.591459 | 0.354687 | [-1.15584, -0.027073] | [-0.929867, -0.363985] | 0.125 | 4/0/0 | 25/0/17 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 6 | 0 | 39.1984 | 39.7358 | -0.537356 | 0.387218 | [-1.15351, 0.0787941] | [-0.929867, -0.288836] | 0.125 | 4/0/0 | 25/6/17 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | ops_at_matched_utility_0.75 | 4 | 42 | 6 | 6 | 0 | 12.5278 | 12.5278 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/42/0 | TIE |
| G_11_no_cas_history | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 6 | 0 | 10.625 | 10.625 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_0.75 | 4 | 42 | 6 | 6 | 0 | 62.8038 | 63.2962 | -0.492372 | 0.529512 | [-1.33494, 0.350199] | [-0.931285, -0.0411646] | 0.25 | 3/0/1 | 22/0/20 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 6 | 0 | 56.2005 | 56.6632 | -0.462624 | 0.506507 | [-1.26859, 0.343341] | [-0.931285, -0.0308734] | 0.25 | 3/0/1 | 22/6/20 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | ops_at_matched_utility_1.00 | 4 | 42 | 6 | 6 | 0 | 15.7917 | 15.7917 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/42/0 | TIE |
| G_11_no_cas_history | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 6 | 0 | 13.5417 | 13.5417 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_1.00 | 4 | 42 | 6 | 6 | 0 | 74.1395 | 74.8476 | -0.708047 | 0.83498 | [-2.03669, 0.620593] | [-1.27032, 0.0717754] | 0.25 | 3/0/1 | 22/0/20 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 6 | 0 | 66.6989 | 67.3887 | -0.689825 | 0.778633 | [-1.9288, 0.549154] | [-1.27032, -0.0204994] | 0.25 | 3/0/1 | 22/6/20 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | extract_sec | 4 | 48 | 0 | — | — | 29.6879 | 29.6879 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_cas_history | index_build_sec | 4 | 48 | 0 | — | — | 0.0174148 | 0.0181983 | -0.000783532 | 0.00100324 | [-0.00237992, 0.000812853] | [-0.00162518, 5.8118e-05] | 0.375 | 3/0/1 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 4.98462e-05 | 5.70229e-05 | -7.17671e-06 | 6.94056e-06 | [-1.82207e-05, 3.86726e-06] | [-1.21598e-05, -7.64166e-07] | 0.25 | 3/0/1 | 28/0/20 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | schedule_sec | 4 | 48 | 0 | — | — | 0.0197377 | 0.00252574 | 0.017212 | 0.00581451 | [0.00795977, 0.0264641] | [0.0122182, 0.0222057] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | lean_verify_sec | 4 | 48 | 0 | — | — | 39.7368 | 40.4247 | -0.687868 | 0.804967 | [-1.96875, 0.593014] | [-1.27105, 0.0254909] | 0.25 | 3/0/1 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | journal_sec | 4 | 48 | 0 | — | — | 0.0668087 | 0.0711011 | -0.00429241 | 0.00874777 | [-0.0182121, 0.00962725] | [-0.0128481, 0.00202145] | 0.5 | 3/0/1 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.0668087 | 0.0711011 | -0.00429241 | 0.00874777 | [-0.0182121, 0.00962725] | [-0.0128481, 0.00202145] | 0.5 | 3/0/1 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | total_e2e_sec | 4 | 48 | 0 | — | — | 69.529 | 70.2047 | -0.675745 | 0.816713 | [-1.97532, 0.623828] | [-1.27031, 0.0435542] | 0.25 | 3/0/1 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | total_e2e_sec_median | 4 | 48 | 0 | — | — | 63.0276 | 64.016 | -0.988406 | 2.44949 | [-4.8861, 2.90928] | [-3.15554, 1.30609] | 0.5 | 3/0/1 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 117.927 | 117.284 | 0.643621 | 1.63759 | [-1.96215, 3.24939] | [-0.673833, 1.96108] | 0.5 | 2/0/2 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | cpu_sec | 4 | 48 | 0 | — | — | 64.5235 | 65.1617 | -0.638223 | 0.743975 | [-1.82205, 0.545607] | [-1.18269, 0.0134344] | 0.25 | 3/0/1 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | lean_cpu_sec | 4 | 48 | 0 | — | — | 36.2174 | 36.8548 | -0.637374 | 0.723762 | [-1.78904, 0.514292] | [-1.171, -0.00477987] | 0.25 | 3/0/1 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | peak_rss_kb | 4 | 48 | 0 | — | — | 166906 | 166868 | 38 | 134.68 | [-176.306, 252.306] | [-65.6667, 169] | 0.75 | 1/1/2 | 4/40/4 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 1.37692e+06 | 1.37689e+06 | 34.3333 | 116.53 | [-151.093, 219.759] | [-27, 150.25] | 1 | 3/0/1 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | preprocess_sec | 4 | 48 | 0 | — | — | 173.822 | 173.8 | 0.0221192 | 0.0050586 | [0.0140699, 0.0301686] | [0.0179574, 0.0260088] | 0.125 | 0/0/4 | 1/0/47 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | cold_e2e_sec | 4 | 48 | 0 | — | — | 243.351 | 244.005 | -0.653625 | 0.816544 | [-1.95293, 0.645679] | [-1.2494, 0.0631952] | 0.25 | 3/0/1 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 221.377 | 223.924 | -2.54786 | 2.39066 | [-6.35194, 1.25622] | [-4.60923, -0.486493] | 0.125 | 4/0/0 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 380.368 | 379.077 | 1.29098 | 1.66053 | [-1.3513, 3.93325] | [0.138248, 2.80113] | 0.125 | 0/0/4 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | amortized_e2e_sec | 4 | 48 | 0 | — | — | 104.293 | 104.965 | -0.671321 | 0.816677 | [-1.97084, 0.628194] | [-1.26613, 0.0474824] | 0.25 | 3/0/1 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | total_ops | 4 | 48 | 0 | — | — | 13.7917 | 13.7917 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_quarantine | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.461769 | 0.461769 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_quarantine | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_quarantine | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_quarantine | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_quarantine | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.0209543 | 0.0165027 | 0.00445157 | 0.00514844 | [-0.00374076, 0.0126439] | [0, 0.00890313] | 0.5 | 2/2/0 | 2/46/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | ops_at_matched_utility_0.50 | 4 | 42 | 6 | 6 | 0 | 9.4375 | 9.4375 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/42/0 | TIE |
| G_11_no_quarantine | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 6 | 0 | 7.91667 | 7.91667 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_0.50 | 4 | 42 | 6 | 6 | 0 | 44.7324 | 45.6212 | -0.888769 | 0.752955 | [-2.08689, 0.309351] | [-1.60212, -0.364405] | 0.125 | 4/0/0 | 22/0/20 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 6 | 0 | 39.1984 | 40.0218 | -0.823444 | 0.779244 | [-2.06339, 0.416507] | [-1.60212, -0.273304] | 0.125 | 4/0/0 | 22/6/20 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | ops_at_matched_utility_0.75 | 4 | 42 | 6 | 6 | 0 | 12.5278 | 12.5278 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/42/0 | TIE |
| G_11_no_quarantine | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 6 | 0 | 10.625 | 10.625 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_0.75 | 4 | 42 | 6 | 6 | 0 | 62.8038 | 63.9289 | -1.1251 | 1.40218 | [-3.35628, 1.10608] | [-2.5246, -0.212557] | 0.125 | 4/0/0 | 19/0/23 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 6 | 0 | 56.2005 | 57.2777 | -1.07713 | 1.42471 | [-3.34416, 1.1899] | [-2.52324, -0.160774] | 0.125 | 4/0/0 | 19/6/23 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | ops_at_matched_utility_1.00 | 4 | 42 | 6 | 6 | 0 | 15.7917 | 15.7917 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/42/0 | TIE |
| G_11_no_quarantine | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 6 | 0 | 13.5417 | 13.5417 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_1.00 | 4 | 42 | 6 | 6 | 0 | 74.1395 | 75.682 | -1.54244 | 2.55465 | [-5.60746, 2.52258] | [-4.13127, 0.0364159] | 0.25 | 3/0/1 | 20/0/22 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 6 | 0 | 66.6989 | 68.2235 | -1.5246 | 2.55978 | [-5.59777, 2.54857] | [-4.09898, -0.00695011] | 0.25 | 3/0/1 | 20/6/22 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | extract_sec | 4 | 48 | 0 | — | — | 29.6879 | 29.6879 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_quarantine | index_build_sec | 4 | 48 | 0 | — | — | 0.0174148 | 0.0184077 | -0.000992865 | 0.00160242 | [-0.00354267, 0.00155694] | [-0.00224743, 0.000564442] | 0.375 | 3/0/1 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 4.98462e-05 | 8.04306e-05 | -3.05844e-05 | 3.439e-05 | [-8.53066e-05, 2.41378e-05] | [-6.31914e-05, -3.79455e-06] | 0.25 | 3/0/1 | 29/0/19 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | schedule_sec | 4 | 48 | 0 | — | — | 0.0197377 | 0.0186838 | 0.00105387 | 0.00312354 | [-0.00391637, 0.00602412] | [-0.00160612, 0.00371386] | 0.625 | 2/0/2 | 21/0/27 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | lean_verify_sec | 4 | 48 | 0 | — | — | 39.7368 | 41.249 | -1.51225 | 2.56051 | [-5.58658, 2.56209] | [-4.09074, 0.0251853] | 0.25 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | journal_sec | 4 | 48 | 0 | — | — | 0.0668087 | 0.0692197 | -0.00241107 | 0.00562968 | [-0.0113692, 0.006547] | [-0.0074889, 0.00157668] | 0.625 | 2/0/2 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.0668087 | 0.0692197 | -0.00241107 | 0.00562968 | [-0.0113692, 0.006547] | [-0.0074889, 0.00157668] | 0.625 | 2/0/2 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | total_e2e_sec | 4 | 48 | 0 | — | — | 69.529 | 71.0436 | -1.51461 | 2.56906 | [-5.60256, 2.57333] | [-4.10024, 0.0267885] | 0.25 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | total_e2e_sec_median | 4 | 48 | 0 | — | — | 63.0276 | 66.9899 | -3.9623 | 4.24085 | [-10.7104, 2.78584] | [-7.94733, -1.19972] | 0.125 | 4/0/0 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 117.927 | 117.165 | 0.762871 | 0.965512 | [-0.773475, 2.29922] | [-0.0646874, 1.59043] | 0.5 | 2/0/2 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | cpu_sec | 4 | 48 | 0 | — | — | 64.5235 | 65.9485 | -1.42503 | 2.36794 | [-5.19295, 2.34289] | [-3.81513, -0.0105618] | 0.25 | 3/0/1 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | lean_cpu_sec | 4 | 48 | 0 | — | — | 36.2174 | 37.6174 | -1.39992 | 2.3265 | [-5.1019, 2.30206] | [-3.74997, -0.0152566] | 0.25 | 3/0/1 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | peak_rss_kb | 4 | 48 | 0 | — | — | 166906 | 166699 | 207 | 294.861 | [-262.19, 676.19] | [10.6667, 480.833] | 0.25 | 0/1/3 | 5/37/6 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 1.37692e+06 | 1.37678e+06 | 139.583 | 109.62 | [-34.8466, 314.013] | [50, 229.167] | 0.125 | 0/0/4 | 15/2/31 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | preprocess_sec | 4 | 48 | 0 | — | — | 173.822 | 173.824 | -0.0015128 | 0.00441615 | [-0.00853988, 0.00551428] | [-0.00492959, 0.00285365] | 0.5 | 3/0/1 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | cold_e2e_sec | 4 | 48 | 0 | — | — | 243.351 | 244.867 | -1.51613 | 2.56476 | [-5.59724, 2.56499] | [-4.09738, 0.0218589] | 0.25 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 221.377 | 223.607 | -2.23019 | 3.56365 | [-7.90075, 3.44038] | [-5.45231, 0.308138] | 0.375 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 380.368 | 378.496 | 1.87147 | 0.895716 | [0.446188, 3.29676] | [1.15923, 2.58371] | 0.125 | 0/0/4 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | amortized_e2e_sec | 4 | 48 | 0 | — | — | 104.293 | 105.808 | -1.51492 | 2.5682 | [-5.60149, 2.57166] | [-4.09967, 0.0258025] | 0.25 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | total_ops | 4 | 48 | 0 | — | — | 13.7917 | 13.7917 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |

### Interventional

| Control | Metric | N | Pairs | Excluded | Zero common | Missing crossings | Treatment | Control mean | Δ | SD | t 95% | Bootstrap 95% | p | Stream W/T/L | Cell W/T/L | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Flat-CAS | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.631995 | 0.631995 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0.0447303 | 0.0447303 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0.217192 | 0.220427 | -0.00323442 | 0.00956973 | [-0.018462, 0.0119932] | [-0.0126179, 0.00227845] | 1 | 2/1/1 | 5/38/5 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.40373 | 0.401832 | 0.00189817 | 0.0091905 | [-0.012726, 0.0165223] | [-0.00586506, 0.00937903] | 0.75 | 2/0/2 | 6/39/3 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | ops_at_matched_utility_0.50 | 4 | 48 | 0 | 0 | 0 | 5.75 | 5.75 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 0 | 0 | 5.75 | 5.75 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_0.50 | 4 | 48 | 0 | 0 | 0 | 13.7425 | 13.8645 | -0.122004 | 0.169219 | [-0.39127, 0.147261] | [-0.264619, 0.00657232] | 0.375 | 3/0/1 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 0 | 0 | 13.7425 | 13.8645 | -0.122004 | 0.169219 | [-0.39127, 0.147261] | [-0.264619, 0.00657232] | 0.375 | 3/0/1 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | ops_at_matched_utility_0.75 | 4 | 48 | 0 | 0 | 0 | 9.20833 | 9.20833 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 0 | 0 | 9.20833 | 9.20833 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_0.75 | 4 | 48 | 0 | 0 | 0 | 18.9106 | 19.1908 | -0.280184 | 0.219576 | [-0.629578, 0.0692105] | [-0.48583, -0.137149] | 0.125 | 4/0/0 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 0 | 0 | 18.9106 | 19.1908 | -0.280184 | 0.219576 | [-0.629578, 0.0692105] | [-0.48583, -0.137149] | 0.125 | 4/0/0 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | ops_at_matched_utility_1.00 | 4 | 48 | 0 | 0 | 0 | 12.9583 | 12.9583 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 0 | 0 | 12.9583 | 12.9583 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_1.00 | 4 | 48 | 0 | 0 | 0 | 22.6761 | 23.0397 | -0.3636 | 0.195591 | [-0.674829, -0.0523708] | [-0.537809, -0.222738] | 0.125 | 4/0/0 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 0 | 0 | 22.6761 | 23.0397 | -0.3636 | 0.195591 | [-0.674829, -0.0523708] | [-0.537809, -0.222738] | 0.125 | 4/0/0 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | extract_sec | 4 | 48 | 0 | — | — | 10.998 | 10.998 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | index_build_sec | 4 | 48 | 0 | — | — | 0.0118794 | 0.000109981 | 0.0117695 | 0.00153909 | [0.00932043, 0.0142185] | [0.0104479, 0.013091] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 8.50984e-05 | 0.0136435 | -0.0135584 | 0.00216625 | [-0.0170054, -0.0101114] | [-0.0154466, -0.0119541] | 0.125 | 4/0/0 | 48/0/0 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | schedule_sec | 4 | 48 | 0 | — | — | 0.0129769 | 0.0130098 | -3.29474e-05 | 0.00158229 | [-0.00255073, 0.00248483] | [-0.00128627, 0.00122038] | 1 | 2/0/2 | 28/0/20 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | lean_verify_sec | 4 | 48 | 0 | — | — | 11.626 | 11.9852 | -0.359149 | 0.196385 | [-0.671642, -0.0466556] | [-0.533822, -0.217337] | 0.125 | 4/0/0 | 28/0/20 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | journal_sec | 4 | 48 | 0 | — | — | 0.0738591 | 0.0742491 | -0.000390003 | 0.00242154 | [-0.00424321, 0.0034632] | [-0.00239298, 0.00161298] | 0.875 | 2/0/2 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.0738591 | 0.0742491 | -0.000390003 | 0.00242154 | [-0.00424321, 0.0034632] | [-0.00239298, 0.00161298] | 0.875 | 2/0/2 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | total_e2e_sec | 4 | 48 | 0 | — | — | 22.7229 | 23.0843 | -0.361364 | 0.198091 | [-0.676572, -0.0461566] | [-0.5378, -0.218262] | 0.125 | 4/0/0 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | total_e2e_sec_median | 4 | 48 | 0 | — | — | 21.8359 | 21.9002 | -0.0643142 | 0.720025 | [-1.21004, 1.08141] | [-0.756587, 0.390466] | 1 | 1/0/3 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 35.3712 | 35.1564 | 0.214859 | 0.517437 | [-0.6085, 1.03822] | [-0.230321, 0.660038] | 0.5 | 2/0/2 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | cpu_sec | 4 | 48 | 0 | — | — | 21.1744 | 21.491 | -0.316654 | 0.172172 | [-0.590618, -0.0426902] | [-0.469298, -0.195301] | 0.125 | 4/0/0 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | lean_cpu_sec | 4 | 48 | 0 | — | — | 10.5035 | 10.8102 | -0.306665 | 0.165467 | [-0.569961, -0.0433698] | [-0.4558, -0.191873] | 0.125 | 4/0/0 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | peak_rss_kb | 4 | 48 | 0 | — | — | 158575 | 158569 | 5.33333 | 20.4251 | [-27.1676, 37.8342] | [-10.6667, 21.3333] | 1 | 1/1/2 | 1/45/2 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 853928 | 853946 | -17.8333 | 34.4808 | [-72.7, 37.0333] | [-42.75, 16.0833] | 0.5 | 3/0/1 | 23/7/18 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | preprocess_sec | 4 | 48 | 0 | — | — | 51.6626 | 51.6603 | 0.00239037 | 0.00597139 | [-0.00711144, 0.0118922] | [-0.00293938, 0.00787424] | 0.625 | 1/0/3 | 28/0/20 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | cold_e2e_sec | 4 | 48 | 0 | — | — | 74.3856 | 74.7446 | -0.358974 | 0.202947 | [-0.681908, -0.0360397] | [-0.538908, -0.212076] | 0.125 | 4/0/0 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 65.4954 | 65.7871 | -0.291673 | 0.327471 | [-0.812753, 0.229406] | [-0.567948, -0.0153986] | 0.25 | 3/0/1 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 114.731 | 115.072 | -0.341625 | 0.335785 | [-0.875933, 0.192684] | [-0.612379, -0.0708706] | 0.25 | 3/0/1 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | amortized_e2e_sec | 4 | 48 | 0 | — | — | 33.0555 | 33.4164 | -0.360886 | 0.199058 | [-0.677631, -0.044141] | [-0.538022, -0.217025] | 0.125 | 4/0/0 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | total_ops | 4 | 48 | 0 | — | — | 13 | 13 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Lazy_demand_only | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.631995 | 0.631995 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Lazy_demand_only | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Lazy_demand_only | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0.0447303 | 0.0447303 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Lazy_demand_only | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0.217192 | 0.218186 | -0.000993644 | 0.00228211 | [-0.00462499, 0.0026377] | [-0.00328947, 0.000383213] | 0.75 | 1/1/2 | 4/39/5 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.40373 | 0.408989 | -0.00525942 | 0.00901196 | [-0.0195995, 0.00908062] | [-0.0128337, 0.00231481] | 0.5 | 1/1/2 | 4/40/4 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | ops_at_matched_utility_0.50 | 4 | 48 | 0 | 0 | 0 | 5.75 | 5.33333 | 0.416667 | 0.340207 | [-0.124678, 0.958012] | [0.104167, 0.729167] | 0.25 | 0/1/3 | 0/43/5 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 0 | 0 | 5.75 | 5.33333 | 0.416667 | 0.340207 | [-0.124678, 0.958012] | [0.104167, 0.729167] | 0.25 | 0/1/3 | 0/43/5 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_0.50 | 4 | 48 | 0 | 0 | 0 | 13.7425 | 13.4753 | 0.267226 | 0.293905 | [-0.200443, 0.734894] | [0.0413988, 0.504727] | 0.125 | 0/0/4 | 21/0/27 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 0 | 0 | 13.7425 | 13.4753 | 0.267226 | 0.293905 | [-0.200443, 0.734894] | [0.0413988, 0.504727] | 0.125 | 0/0/4 | 21/0/27 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | ops_at_matched_utility_0.75 | 4 | 48 | 0 | 0 | 0 | 9.20833 | 8.8125 | 0.395833 | 0.415972 | [-0.26607, 1.05774] | [0.125, 0.791667] | 0.125 | 0/0/4 | 0/40/8 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 0 | 0 | 9.20833 | 8.8125 | 0.395833 | 0.415972 | [-0.26607, 1.05774] | [0.125, 0.791667] | 0.125 | 0/0/4 | 0/40/8 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_0.75 | 4 | 48 | 0 | 0 | 0 | 18.9106 | 18.7805 | 0.130179 | 0.48275 | [-0.637983, 0.898342] | [-0.286111, 0.539461] | 0.625 | 1/0/3 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 0 | 0 | 18.9106 | 18.7805 | 0.130179 | 0.48275 | [-0.637983, 0.898342] | [-0.286111, 0.539461] | 0.625 | 1/0/3 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | ops_at_matched_utility_1.00 | 4 | 48 | 0 | 0 | 0 | 12.9583 | 12.5833 | 0.375 | 0.438326 | [-0.322474, 1.07247] | [0.0833333, 0.791667] | 0.25 | 0/1/3 | 0/41/7 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 0 | 0 | 12.9583 | 12.5833 | 0.375 | 0.438326 | [-0.322474, 1.07247] | [0.0833333, 0.791667] | 0.25 | 0/1/3 | 0/41/7 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_1.00 | 4 | 48 | 0 | 0 | 0 | 22.6761 | 22.6624 | 0.0137542 | 0.520407 | [-0.814329, 0.841837] | [-0.401989, 0.428635] | 0.875 | 2/0/2 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 0 | 0 | 22.6761 | 22.6624 | 0.0137542 | 0.520407 | [-0.814329, 0.841837] | [-0.401989, 0.428635] | 0.875 | 2/0/2 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | extract_sec | 4 | 48 | 0 | — | — | 10.998 | 10.998 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Lazy_demand_only | index_build_sec | 4 | 48 | 0 | — | — | 0.0118794 | 0.0123623 | -0.000482891 | 0.000808462 | [-0.00176933, 0.000803552] | [-0.00112476, 0.000158974] | 0.5 | 2/0/2 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 8.50984e-05 | 7.48285e-05 | 1.02699e-05 | 1.60453e-05 | [-1.52617e-05, 3.58014e-05] | [2.75664e-07, 2.5876e-05] | 0.25 | 1/0/3 | 19/0/29 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | schedule_sec | 4 | 48 | 0 | — | — | 0.0129769 | 0.0131296 | -0.000152726 | 0.000746695 | [-0.00134088, 0.00103543] | [-0.000676961, 0.000541633] | 0.75 | 3/0/1 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | lean_verify_sec | 4 | 48 | 0 | — | — | 11.626 | 11.619 | 0.00701923 | 0.504728 | [-0.796116, 0.810154] | [-0.398701, 0.404356] | 1 | 2/0/2 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | journal_sec | 4 | 48 | 0 | — | — | 0.0738591 | 0.0743869 | -0.00052775 | 0.00351153 | [-0.00611537, 0.00505988] | [-0.00356712, 0.00251162] | 0.75 | 2/0/2 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.0738591 | 0.0743869 | -0.00052775 | 0.00351153 | [-0.00611537, 0.00505988] | [-0.00356712, 0.00251162] | 0.75 | 2/0/2 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | total_e2e_sec | 4 | 48 | 0 | — | — | 22.7229 | 22.7171 | 0.0058558 | 0.50812 | [-0.802677, 0.814389] | [-0.401989, 0.404942] | 1 | 2/0/2 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | total_e2e_sec_median | 4 | 48 | 0 | — | — | 21.8359 | 21.8191 | 0.0168345 | 0.234276 | [-0.355951, 0.38962] | [-0.136951, 0.239377] | 1 | 3/0/1 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 35.3712 | 34.5452 | 0.826037 | 0.895661 | [-0.599159, 2.25123] | [0.107291, 1.54478] | 0.125 | 0/0/4 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | cpu_sec | 4 | 48 | 0 | — | — | 21.1744 | 21.1573 | 0.0170826 | 0.464144 | [-0.721474, 0.755639] | [-0.369138, 0.374134] | 1 | 2/0/2 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | lean_cpu_sec | 4 | 48 | 0 | — | — | 10.5035 | 10.4862 | 0.0172859 | 0.447215 | [-0.694333, 0.728904] | [-0.34924, 0.36375] | 1 | 2/0/2 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | peak_rss_kb | 4 | 48 | 0 | — | — | 158575 | 158523 | 51.5 | 104.462 | [-114.723, 217.723] | [-10.6667, 154.5] | 0.75 | 1/1/2 | 1/45/2 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 853928 | 853944 | -15.8333 | 15.3007 | [-40.1801, 8.51348] | [-29.9167, -5.16667] | 0.125 | 4/0/0 | 22/5/21 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | preprocess_sec | 4 | 48 | 0 | — | — | 51.6626 | 51.6591 | 0.00353575 | 0.00409064 | [-0.00297336, 0.0100449] | [0.000900565, 0.00762767] | 0.125 | 0/0/4 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | cold_e2e_sec | 4 | 48 | 0 | — | — | 74.3856 | 74.3762 | 0.00939156 | 0.50803 | [-0.798998, 0.817781] | [-0.401203, 0.409061] | 1 | 2/0/2 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 65.4954 | 65.6587 | -0.163235 | 0.761203 | [-1.37448, 1.04801] | [-0.816331, 0.48986] | 0.75 | 2/0/2 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 114.731 | 114.598 | 0.133121 | 0.666593 | [-0.927578, 1.19382] | [-0.352645, 0.775295] | 0.875 | 2/0/2 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | amortized_e2e_sec | 4 | 48 | 0 | — | — | 33.0555 | 33.0489 | 0.00656295 | 0.5081 | [-0.801937, 0.815063] | [-0.401832, 0.405766] | 1 | 2/0/2 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | total_ops | 4 | 48 | 0 | — | — | 13 | 12.625 | 0.375 | 0.438326 | [-0.322474, 1.07247] | [0.0833333, 0.791667] | 0.25 | 0/1/3 | 0/41/7 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.631995 | 0.142103 | 0.489892 | 0.101317 | [0.328674, 0.65111] | [0.392158, 0.563222] | 0.125 | 4/0/0 | 47/1/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| M3_full_wipe | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0.0447303 | 0 | 0.0447303 | 0.0619264 | [-0.0538084, 0.143269] | [0, 0.0984767] | 0.5 | 2/2/0 | 12/36/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0.217192 | 0.00866119 | 0.208531 | 0.0990958 | [0.0508476, 0.366215] | [0.135556, 0.304827] | 0.125 | 4/0/0 | 44/4/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.40373 | 0.0584303 | 0.345299 | 0.146623 | [0.11199, 0.578609] | [0.223028, 0.467571] | 0.125 | 4/0/0 | 48/0/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | ops_at_matched_utility_0.50 | 4 | 24 | 24 | 24 | 0 | 1.375 | 13.3333 | -11.9583 | 2.8231 | [-16.4505, -7.46615] | [-14.3333, -9.58333] | 0.125 | 4/0/0 | 24/0/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 24 | 0 | 0.6875 | 6.66667 | -5.97917 | 1.41155 | [-8.22526, -3.73307] | [-7.16667, -4.79167] | 0.125 | 4/0/0 | 24/24/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_0.50 | 4 | 24 | 24 | 24 | 0 | 6.67467 | 18.1514 | -11.4768 | 4.12134 | [-18.0347, -4.91879] | [-14.702, -7.55464] | 0.125 | 4/0/0 | 24/0/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 24 | 0 | 3.33733 | 9.07572 | -5.73838 | 2.06067 | [-9.01737, -2.4594] | [-7.35101, -3.77732] | 0.125 | 4/0/0 | 24/24/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | ops_at_matched_utility_0.75 | 4 | 24 | 24 | 24 | 0 | 3.58333 | 19.3333 | -15.75 | 1.3088 | [-17.8326, -13.6674] | [-16.875, -14.625] | 0.125 | 4/0/0 | 24/0/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 24 | 0 | 1.79167 | 9.66667 | -7.875 | 0.654401 | [-8.9163, -6.8337] | [-8.4375, -7.3125] | 0.125 | 4/0/0 | 24/24/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_0.75 | 4 | 24 | 24 | 24 | 0 | 9.25651 | 26.6794 | -17.4229 | 4.63304 | [-24.7951, -10.0507] | [-21.0903, -13.3193] | 0.125 | 4/0/0 | 24/0/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 24 | 0 | 4.62826 | 13.3397 | -8.71147 | 2.31652 | [-12.3976, -5.02536] | [-10.5452, -6.65964] | 0.125 | 4/0/0 | 24/24/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | ops_at_matched_utility_1.00 | 4 | 24 | 24 | 24 | 0 | 5.625 | 23.0417 | -17.4167 | 1.39111 | [-19.6302, -15.2031] | [-18.7917, -16.6667] | 0.125 | 4/0/0 | 24/0/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 24 | 0 | 2.8125 | 11.5208 | -8.70833 | 0.695555 | [-9.81512, -7.60155] | [-9.39583, -8.33333] | 0.125 | 4/0/0 | 24/24/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_1.00 | 4 | 24 | 24 | 24 | 0 | 11.5029 | 30.1025 | -18.5995 | 3.19123 | [-23.6775, -13.5216] | [-21.3836, -16.2785] | 0.125 | 4/0/0 | 24/0/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 24 | 0 | 5.75147 | 15.0512 | -9.29976 | 1.59562 | [-11.8387, -6.76078] | [-10.6918, -8.13924] | 0.125 | 4/0/0 | 24/24/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | extract_sec | 4 | 48 | 0 | — | — | 10.998 | 10.998 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| M3_full_wipe | index_build_sec | 4 | 48 | 0 | — | — | 0.0118794 | 9.06677e-05 | 0.0117888 | 0.00153936 | [0.00933932, 0.0142382] | [0.010467, 0.0131105] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 8.50984e-05 | 1.26733e-05 | 7.24251e-05 | 1.8113e-05 | [4.36033e-05, 0.000101247] | [5.70769e-05, 8.77733e-05] | 0.125 | 0/0/4 | 1/0/47 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | schedule_sec | 4 | 48 | 0 | — | — | 0.0129769 | 0.00106939 | 0.0119075 | 0.000960498 | [0.0103791, 0.0134359] | [0.0110734, 0.0126215] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | lean_verify_sec | 4 | 48 | 0 | — | — | 11.626 | 12.9345 | -1.30849 | 0.954132 | [-2.82673, 0.209749] | [-2.16607, -0.636212] | 0.125 | 4/0/0 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | journal_sec | 4 | 48 | 0 | — | — | 0.0738591 | 0.0171885 | 0.0566706 | 0.0232627 | [0.0196544, 0.0936868] | [0.0393643, 0.0766308] | 0.125 | 0/0/4 | 2/0/46 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.0738591 | 0.0171885 | 0.0566706 | 0.0232627 | [0.0196544, 0.0936868] | [0.0393643, 0.0766308] | 0.125 | 0/0/4 | 2/0/46 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | total_e2e_sec | 4 | 48 | 0 | — | — | 22.7229 | 23.951 | -1.22802 | 0.93798 | [-2.72056, 0.264513] | [-2.0642, -0.558833] | 0.125 | 4/0/0 | 21/0/27 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | total_e2e_sec_median | 4 | 48 | 0 | — | — | 21.8359 | 21.3866 | 0.449266 | 1.76548 | [-2.36, 3.25853] | [-1.04799, 2.08408] | 0.625 | 1/0/3 | 21/0/27 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 35.3712 | 36.6978 | -1.32653 | 1.9558 | [-4.43865, 1.78558] | [-2.95163, 0.298566] | 0.5 | 2/0/2 | 21/0/27 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | cpu_sec | 4 | 48 | 0 | — | — | 21.1744 | 22.3146 | -1.14024 | 0.859717 | [-2.50824, 0.22776] | [-1.90058, -0.520673] | 0.125 | 4/0/0 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | lean_cpu_sec | 4 | 48 | 0 | — | — | 10.5035 | 11.7017 | -1.19817 | 0.85269 | [-2.55499, 0.158653] | [-1.96428, -0.597487] | 0.125 | 4/0/0 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | peak_rss_kb | 4 | 48 | 0 | — | — | 158575 | 158580 | -5.33333 | 20.4251 | [-37.8342, 27.1676] | [-21.3333, 10.6667] | 1 | 2/1/1 | 2/45/1 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 853928 | 853671 | 256.917 | 490.042 | [-522.85, 1036.68] | [-143, 656.833] | 0.5 | 2/0/2 | 11/5/32 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | preprocess_sec | 4 | 48 | 0 | — | — | 51.6626 | 51.6428 | 0.0198357 | 0.00511702 | [0.0116934, 0.027978] | [0.0168249, 0.02499] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | cold_e2e_sec | 4 | 48 | 0 | — | — | 74.3856 | 75.5938 | -1.20819 | 0.933115 | [-2.69298, 0.276608] | [-2.03948, -0.5418] | 0.125 | 4/0/0 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 65.4954 | 65.4648 | 0.0306457 | 0.238536 | [-0.348919, 0.41021] | [-0.179478, 0.227529] | 0.75 | 2/0/2 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 114.731 | 115.161 | -0.430819 | 2.09737 | [-3.76821, 2.90657] | [-2.19271, 1.33107] | 0.75 | 2/0/2 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | amortized_e2e_sec | 4 | 48 | 0 | — | — | 33.0555 | 34.2795 | -1.22406 | 0.937007 | [-2.71504, 0.266931] | [-2.05926, -0.555427] | 0.125 | 4/0/0 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | total_ops | 4 | 48 | 0 | — | — | 13 | 14.9583 | -1.95833 | 0.786165 | [-3.2093, -0.707369] | [-2.66667, -1.41667] | 0.125 | 4/0/0 | 11/37/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.631995 | 0.217718 | 0.414278 | 0.0953997 | [0.262476, 0.56608] | [0.337117, 0.491439] | 0.125 | 4/0/0 | 47/1/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_coarse | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0.0447303 | 0 | 0.0447303 | 0.0619264 | [-0.0538084, 0.143269] | [0, 0.0984767] | 0.5 | 2/2/0 | 12/36/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0.217192 | 0.0235329 | 0.19366 | 0.0910694 | [0.0487478, 0.338571] | [0.129081, 0.276271] | 0.125 | 4/0/0 | 44/4/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.40373 | 0.0708044 | 0.332925 | 0.125733 | [0.132856, 0.532995] | [0.227241, 0.43861] | 0.125 | 4/0/0 | 48/0/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | ops_at_matched_utility_0.50 | 4 | 39 | 9 | 9 | 0 | 1.8125 | 10.5069 | -8.69444 | 2.27597 | [-12.316, -5.07287] | [-10.6111, -6.77778] | 0.125 | 4/0/0 | 39/0/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 9 | 0 | 1.45833 | 8.60417 | -7.14583 | 2.47148 | [-11.0785, -3.21316] | [-9.20833, -5.08333] | 0.125 | 4/0/0 | 39/9/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_0.50 | 4 | 39 | 9 | 9 | 0 | 7.35962 | 19.0484 | -11.6888 | 5.1857 | [-19.9404, -3.43715] | [-15.4213, -7.03288] | 0.125 | 4/0/0 | 39/0/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 9 | 0 | 5.8733 | 15.3434 | -9.47007 | 4.06168 | [-15.9331, -3.00704] | [-12.0382, -5.4333] | 0.125 | 4/0/0 | 39/9/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | ops_at_matched_utility_0.75 | 4 | 39 | 9 | 9 | 0 | 3.83333 | 13.9861 | -10.1528 | 2.38884 | [-13.9539, -6.35161] | [-12, -8.19444] | 0.125 | 4/0/0 | 39/0/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 9 | 0 | 3.10417 | 11.3125 | -8.20833 | 1.96084 | [-11.3285, -5.08819] | [-9.45833, -6.35417] | 0.125 | 4/0/0 | 39/9/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_0.75 | 4 | 39 | 9 | 9 | 0 | 10.0723 | 22.7196 | -12.6473 | 2.53982 | [-16.6887, -8.60588] | [-15.0764, -10.7999] | 0.125 | 4/0/0 | 39/0/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 9 | 0 | 8.0489 | 18.1752 | -10.1263 | 1.48395 | [-12.4876, -7.76499] | [-11.4482, -9.04924] | 0.125 | 4/0/0 | 39/9/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | ops_at_matched_utility_1.00 | 4 | 39 | 9 | 9 | 0 | 5.36806 | 16.5069 | -11.1389 | 2.6811 | [-15.4051, -6.87267] | [-13.3333, -8.94444] | 0.125 | 4/0/0 | 39/0/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 9 | 0 | 4.3125 | 13.25 | -8.9375 | 1.81605 | [-11.8272, -6.04776] | [-10.375, -7.14583] | 0.125 | 4/0/0 | 39/9/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_1.00 | 4 | 39 | 9 | 9 | 0 | 12.2981 | 24.9862 | -12.6881 | 2.59866 | [-16.8231, -8.55304] | [-15.1599, -10.4131] | 0.125 | 4/0/0 | 39/0/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 9 | 0 | 9.78741 | 19.9106 | -10.1232 | 1.28925 | [-12.1747, -8.07174] | [-11.3766, -9.36849] | 0.125 | 4/0/0 | 39/9/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | extract_sec | 4 | 48 | 0 | — | — | 10.998 | 10.998 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_coarse | index_build_sec | 4 | 48 | 0 | — | — | 0.0118794 | 0.000107001 | 0.0117724 | 0.00156022 | [0.00928979, 0.0142551] | [0.010433, 0.0131119] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 8.50984e-05 | 8.04138e-05 | 4.68465e-06 | 1.95232e-05 | [-2.63811e-05, 3.57504e-05] | [-1.26708e-05, 2.08038e-05] | 0.625 | 1/0/3 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | schedule_sec | 4 | 48 | 0 | — | — | 0.0129769 | 0.00107703 | 0.0118999 | 0.000876081 | [0.0105058, 0.0132939] | [0.0111487, 0.012558] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | lean_verify_sec | 4 | 48 | 0 | — | — | 11.626 | 13.1897 | -1.56368 | 1.02952 | [-3.20186, 0.0745132] | [-2.56081, -0.866739] | 0.125 | 4/0/0 | 29/0/19 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | journal_sec | 4 | 48 | 0 | — | — | 0.0738591 | 0.0257645 | 0.0480946 | 0.0198932 | [0.0164401, 0.0797491] | [0.0321324, 0.0670521] | 0.125 | 0/0/4 | 2/0/46 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.0738591 | 0.0257645 | 0.0480946 | 0.0198932 | [0.0164401, 0.0797491] | [0.0321324, 0.0670521] | 0.125 | 0/0/4 | 2/0/46 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | total_e2e_sec | 4 | 48 | 0 | — | — | 22.7229 | 24.2148 | -1.49189 | 1.01351 | [-3.10461, 0.120834] | [-2.46867, -0.801373] | 0.125 | 4/0/0 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | total_e2e_sec_median | 4 | 48 | 0 | — | — | 21.8359 | 22.6798 | -0.843915 | 1.37398 | [-3.03023, 1.3424] | [-2.09291, 0.364249] | 0.375 | 3/0/1 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 35.3712 | 36.8411 | -1.46982 | 2.31337 | [-5.15091, 2.21126] | [-3.40877, 0.469123] | 0.5 | 2/0/2 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | cpu_sec | 4 | 48 | 0 | — | — | 21.1744 | 22.5586 | -1.38427 | 0.939754 | [-2.87963, 0.111089] | [-2.27239, -0.752869] | 0.125 | 4/0/0 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | lean_cpu_sec | 4 | 48 | 0 | — | — | 10.5035 | 11.9236 | -1.42007 | 0.915406 | [-2.87669, 0.0365455] | [-2.29279, -0.815308] | 0.125 | 4/0/0 | 32/0/16 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | peak_rss_kb | 4 | 48 | 0 | — | — | 158575 | 158569 | 5.33333 | 20.4251 | [-27.1676, 37.8342] | [-10.6667, 21.3333] | 1 | 1/1/2 | 1/45/2 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 853928 | 854102 | -174.417 | 784.031 | [-1421.99, 1073.15] | [-823.5, 474.667] | 0.75 | 2/0/2 | 21/2/25 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | preprocess_sec | 4 | 48 | 0 | — | — | 51.6626 | 51.6428 | 0.0198004 | 0.00512749 | [0.0116414, 0.0279593] | [0.0167962, 0.0249772] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | cold_e2e_sec | 4 | 48 | 0 | — | — | 74.3856 | 75.8577 | -1.47209 | 1.00865 | [-3.07708, 0.132899] | [-2.44396, -0.783779] | 0.125 | 4/0/0 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 65.4954 | 65.7186 | -0.223206 | 0.352666 | [-0.784376, 0.337963] | [-0.532963, 0.0874166] | 0.375 | 3/0/1 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 114.731 | 114.946 | -0.215845 | 1.76927 | [-3.03115, 2.59946] | [-1.35904, 1.45624] | 0.875 | 3/0/1 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | amortized_e2e_sec | 4 | 48 | 0 | — | — | 33.0555 | 34.5434 | -1.48793 | 1.01254 | [-3.09911, 0.123247] | [-2.46373, -0.797854] | 0.125 | 4/0/0 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | total_ops | 4 | 48 | 0 | — | — | 13 | 14.7708 | -1.77083 | 0.928896 | [-3.24891, -0.292753] | [-2.66667, -1.10417] | 0.125 | 4/0/0 | 11/37/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.631995 | 0.501831 | 0.130164 | 0.0427059 | [0.0622098, 0.198119] | [0.0935374, 0.166791] | 0.125 | 4/0/0 | 42/6/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_decl_fifo | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0.0447303 | 0.0447303 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_decl_fifo | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0.217192 | 0.179 | 0.0381926 | 0.0334878 | [-0.0150939, 0.0914791] | [0.0105738, 0.0680229] | 0.25 | 3/1/0 | 28/20/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.40373 | 0.314409 | 0.089321 | 0.0345463 | [0.0343501, 0.144292] | [0.0678568, 0.122555] | 0.125 | 4/0/0 | 43/3/2 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | ops_at_matched_utility_0.50 | 4 | 48 | 0 | 0 | 0 | 4.1875 | 5.04167 | -0.854167 | 0.861671 | [-2.22528, 0.516944] | [-1.54167, -0.166667] | 0.25 | 3/1/0 | 15/32/1 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 0 | 0 | 4.1875 | 5.04167 | -0.854167 | 0.861671 | [-2.22528, 0.516944] | [-1.54167, -0.166667] | 0.25 | 3/1/0 | 15/32/1 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_0.50 | 4 | 48 | 0 | 0 | 0 | 11.0128 | 12.3047 | -1.29185 | 1.0456 | [-2.95563, 0.371933] | [-2.13384, -0.449853] | 0.125 | 4/0/0 | 33/0/15 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 0 | 0 | 11.0128 | 12.3047 | -1.29185 | 1.0456 | [-2.95563, 0.371933] | [-2.13384, -0.449853] | 0.125 | 4/0/0 | 33/0/15 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | ops_at_matched_utility_0.75 | 4 | 48 | 0 | 0 | 0 | 6.45833 | 7.54167 | -1.08333 | 1.59135 | [-3.61553, 1.44887] | [-2.35417, 0.166667] | 0.375 | 3/0/1 | 20/21/7 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 0 | 0 | 6.45833 | 7.54167 | -1.08333 | 1.59135 | [-3.61553, 1.44887] | [-2.35417, 0.166667] | 0.375 | 3/0/1 | 20/21/7 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_0.75 | 4 | 48 | 0 | 0 | 0 | 14.4767 | 16.3646 | -1.88789 | 2.46443 | [-5.80935, 2.03356] | [-3.93783, -0.00463553] | 0.25 | 3/0/1 | 29/0/19 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 0 | 0 | 14.4767 | 16.3646 | -1.88789 | 2.46443 | [-5.80935, 2.03356] | [-3.93783, -0.00463553] | 0.25 | 3/0/1 | 29/0/19 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | ops_at_matched_utility_1.00 | 4 | 48 | 0 | 0 | 0 | 9.27083 | 12.4583 | -3.1875 | 1.7617 | [-5.99076, -0.384242] | [-4.70833, -1.66667] | 0.125 | 4/0/0 | 34/14/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 0 | 0 | 9.27083 | 12.4583 | -3.1875 | 1.7617 | [-5.99076, -0.384242] | [-4.70833, -1.66667] | 0.125 | 4/0/0 | 34/14/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_1.00 | 4 | 48 | 0 | 0 | 0 | 17.8238 | 21.3807 | -3.55684 | 2.37482 | [-7.33571, 0.222028] | [-5.44271, -1.70735] | 0.125 | 4/0/0 | 39/0/9 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 0 | 0 | 17.8238 | 21.3807 | -3.55684 | 2.37482 | [-7.33571, 0.222028] | [-5.44271, -1.70735] | 0.125 | 4/0/0 | 39/0/9 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | extract_sec | 4 | 48 | 0 | — | — | 10.998 | 10.998 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_decl_fifo | index_build_sec | 4 | 48 | 0 | — | — | 0.0118794 | 0.0107218 | 0.00115765 | 0.000817391 | [-0.000143006, 0.0024583] | [0.000458523, 0.00185677] | 0.125 | 0/0/4 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 8.50984e-05 | 7.61199e-05 | 8.97852e-06 | 1.97667e-05 | [-2.24746e-05, 4.04317e-05] | [-6.86078e-06, 2.61903e-05] | 0.5 | 1/0/3 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | schedule_sec | 4 | 48 | 0 | — | — | 0.0129769 | 0.0136377 | -0.000660844 | 0.00299893 | [-0.00543282, 0.00411113] | [-0.00306624, 0.00167939] | 0.75 | 2/0/2 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | lean_verify_sec | 4 | 48 | 0 | — | — | 11.626 | 12.2041 | -0.578068 | 0.735674 | [-1.74869, 0.592553] | [-1.16218, 0.0598136] | 0.25 | 3/0/1 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | journal_sec | 4 | 48 | 0 | — | — | 0.0738591 | 0.0702941 | 0.00356505 | 0.00485788 | [-0.00416492, 0.011295] | [-0.00047079, 0.00725934] | 0.375 | 1/0/3 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.0738591 | 0.0702941 | 0.00356505 | 0.00485788 | [-0.00416492, 0.011295] | [-0.00047079, 0.00725934] | 0.375 | 1/0/3 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | total_e2e_sec | 4 | 48 | 0 | — | — | 22.7229 | 23.2969 | -0.573985 | 0.738018 | [-1.74834, 0.600367] | [-1.16321, 0.0663351] | 0.25 | 3/0/1 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | total_e2e_sec_median | 4 | 48 | 0 | — | — | 21.8359 | 21.8239 | 0.0119744 | 1.52317 | [-2.41173, 2.43568] | [-1.11522, 1.45654] | 1 | 3/0/1 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 35.3712 | 36.0462 | -0.674993 | 1.77747 | [-3.50335, 2.15336] | [-2.19518, 0.84519] | 0.5 | 2/0/2 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | cpu_sec | 4 | 48 | 0 | — | — | 21.1744 | 21.7107 | -0.5363 | 0.669212 | [-1.60117, 0.528566] | [-1.07103, 0.0417782] | 0.25 | 3/0/1 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | lean_cpu_sec | 4 | 48 | 0 | — | — | 10.5035 | 11.022 | -0.518422 | 0.643189 | [-1.54188, 0.505035] | [-1.02942, 0.0452316] | 0.25 | 3/0/1 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | peak_rss_kb | 4 | 48 | 0 | — | — | 158575 | 158529 | 46.1667 | 121.196 | [-146.683, 239.016] | [-21.3333, 165.167] | 1 | 2/1/1 | 2/44/2 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 853928 | 854355 | -427 | 826.354 | [-1741.91, 887.914] | [-1128.5, 274.5] | 0.5 | 2/0/2 | 27/4/17 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | preprocess_sec | 4 | 48 | 0 | — | — | 51.6626 | 51.6577 | 0.00493503 | 0.00616667 | [-0.00487752, 0.0147476] | [0.00149351, 0.011037] | 0.125 | 0/0/4 | 21/0/27 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | cold_e2e_sec | 4 | 48 | 0 | — | — | 74.3856 | 74.9546 | -0.56905 | 0.733718 | [-1.73656, 0.598459] | [-1.15228, 0.068715] | 0.25 | 3/0/1 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 65.4954 | 65.7901 | -0.294712 | 0.531176 | [-1.13993, 0.550507] | [-0.729204, 0.13978] | 0.375 | 3/0/1 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 114.731 | 114.251 | 0.479477 | 1.38953 | [-1.73157, 2.69053] | [-0.631755, 1.7855] | 0.625 | 1/0/3 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | amortized_e2e_sec | 4 | 48 | 0 | — | — | 33.0555 | 33.6285 | -0.572998 | 0.737156 | [-1.74598, 0.599982] | [-1.16103, 0.0668111] | 0.25 | 3/0/1 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | total_ops | 4 | 48 | 0 | — | — | 13 | 13.7083 | -0.708333 | 0.363242 | [-1.28633, -0.130335] | [-0.916667, -0.354167] | 0.125 | 4/0/0 | 10/38/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.631995 | 0.493973 | 0.138023 | 0.0355546 | [0.0814475, 0.194598] | [0.109254, 0.166791] | 0.125 | 4/0/0 | 42/6/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_decl_priority | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0.0447303 | 0.0447303 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_decl_priority | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0.217192 | 0.180998 | 0.0361941 | 0.030333 | [-0.0120726, 0.0844607] | [0.0104552, 0.0623832] | 0.25 | 3/1/0 | 28/20/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.40373 | 0.303726 | 0.100004 | 0.0342545 | [0.0454976, 0.154511] | [0.0710352, 0.128973] | 0.125 | 4/0/0 | 42/4/2 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | ops_at_matched_utility_0.50 | 4 | 48 | 0 | 0 | 0 | 4.125 | 5.02083 | -0.895833 | 0.831595 | [-2.21909, 0.427421] | [-1.5625, -0.25] | 0.25 | 3/1/0 | 16/31/1 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 0 | 0 | 4.125 | 5.02083 | -0.895833 | 0.831595 | [-2.21909, 0.427421] | [-1.5625, -0.25] | 0.25 | 3/1/0 | 16/31/1 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_0.50 | 4 | 48 | 0 | 0 | 0 | 10.7831 | 12.4222 | -1.63914 | 1.55195 | [-4.10865, 0.830362] | [-2.98615, -0.484966] | 0.125 | 4/0/0 | 38/0/10 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 0 | 0 | 10.7831 | 12.4222 | -1.63914 | 1.55195 | [-4.10865, 0.830362] | [-2.98615, -0.484966] | 0.125 | 4/0/0 | 38/0/10 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | ops_at_matched_utility_0.75 | 4 | 48 | 0 | 0 | 0 | 6.39583 | 7.66667 | -1.27083 | 1.48819 | [-3.63887, 1.0972] | [-2.54167, -0.0208333] | 0.25 | 3/0/1 | 22/22/4 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 0 | 0 | 6.39583 | 7.66667 | -1.27083 | 1.48819 | [-3.63887, 1.0972] | [-2.54167, -0.0208333] | 0.25 | 3/0/1 | 22/22/4 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_0.75 | 4 | 48 | 0 | 0 | 0 | 14.417 | 16.6267 | -2.20965 | 2.17006 | [-5.66271, 1.2434] | [-4.12402, -0.506125] | 0.25 | 3/0/1 | 33/0/15 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 0 | 0 | 14.417 | 16.6267 | -2.20965 | 2.17006 | [-5.66271, 1.2434] | [-4.12402, -0.506125] | 0.25 | 3/0/1 | 33/0/15 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | ops_at_matched_utility_1.00 | 4 | 48 | 0 | 0 | 0 | 9.125 | 12.5417 | -3.41667 | 1.57674 | [-5.92561, -0.90772] | [-4.70833, -2.125] | 0.125 | 4/0/0 | 35/13/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 0 | 0 | 9.125 | 12.5417 | -3.41667 | 1.57674 | [-5.92561, -0.90772] | [-4.70833, -2.125] | 0.125 | 4/0/0 | 35/13/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_1.00 | 4 | 48 | 0 | 0 | 0 | 17.6472 | 21.5493 | -3.90212 | 2.04102 | [-7.14984, -0.654396] | [-5.69226, -2.29508] | 0.125 | 4/0/0 | 42/0/6 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 0 | 0 | 17.6472 | 21.5493 | -3.90212 | 2.04102 | [-7.14984, -0.654396] | [-5.69226, -2.29508] | 0.125 | 4/0/0 | 42/0/6 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | extract_sec | 4 | 48 | 0 | — | — | 10.998 | 10.998 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_decl_priority | index_build_sec | 4 | 48 | 0 | — | — | 0.0118794 | 0.0117509 | 0.000128598 | 0.00103811 | [-0.00152327, 0.00178047] | [-0.000655909, 0.0011604] | 1 | 3/0/1 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 8.50984e-05 | 7.76474e-05 | 7.45103e-06 | 1.18023e-05 | [-1.1329e-05, 2.62311e-05] | [-2.29978e-06, 1.72018e-05] | 0.5 | 2/0/2 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | schedule_sec | 4 | 48 | 0 | — | — | 0.0129769 | 0.0152444 | -0.0022675 | 0.00374655 | [-0.00822909, 0.0036941] | [-0.00522097, 0.000704911] | 0.375 | 3/0/1 | 29/0/19 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | lean_verify_sec | 4 | 48 | 0 | — | — | 11.626 | 12.3436 | -0.717551 | 0.438594 | [-1.41545, -0.0196504] | [-1.10763, -0.38368] | 0.125 | 4/0/0 | 32/0/16 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | journal_sec | 4 | 48 | 0 | — | — | 0.0738591 | 0.0749377 | -0.00107859 | 0.0102576 | [-0.0174007, 0.0152435] | [-0.00993291, 0.00777573] | 0.75 | 2/0/2 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.0738591 | 0.0749377 | -0.00107859 | 0.0102576 | [-0.0174007, 0.0152435] | [-0.00993291, 0.00777573] | 0.75 | 2/0/2 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | total_e2e_sec | 4 | 48 | 0 | — | — | 22.7229 | 23.4437 | -0.720756 | 0.443293 | [-1.42613, -0.0153785] | [-1.12027, -0.377167] | 0.125 | 4/0/0 | 32/0/16 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | total_e2e_sec_median | 4 | 48 | 0 | — | — | 21.8359 | 21.4786 | 0.357258 | 1.13294 | [-1.44551, 2.16003] | [-0.421858, 1.39686] | 0.875 | 2/0/2 | 32/0/16 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 35.3712 | 36.3488 | -0.977583 | 1.20117 | [-2.88891, 0.933746] | [-1.96623, 0.0110617] | 0.375 | 3/0/1 | 32/0/16 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | cpu_sec | 4 | 48 | 0 | — | — | 21.1744 | 21.8419 | -0.667569 | 0.422208 | [-1.3394, 0.00425774] | [-1.03907, -0.350004] | 0.125 | 4/0/0 | 33/0/15 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | lean_cpu_sec | 4 | 48 | 0 | — | — | 10.5035 | 11.1475 | -0.643972 | 0.396087 | [-1.27424, -0.0137083] | [-0.985431, -0.347327] | 0.125 | 4/0/0 | 33/0/15 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | peak_rss_kb | 4 | 48 | 0 | — | — | 158575 | 158523 | 51.5 | 103 | [-112.396, 215.396] | [0, 154.5] | 1 | 0/3/1 | 2/43/3 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 853928 | 854364 | -436.667 | 726.241 | [-1592.28, 718.944] | [-1032.33, 159] | 0.375 | 3/0/1 | 29/2/17 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | preprocess_sec | 4 | 48 | 0 | — | — | 51.6626 | 51.6599 | 0.00272239 | 0.00278499 | [-0.00170915, 0.00715392] | [0.000668354, 0.0051119] | 0.125 | 0/0/4 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | cold_e2e_sec | 4 | 48 | 0 | — | — | 74.3856 | 75.1036 | -0.718034 | 0.440654 | [-1.41921, -0.0168542] | [-1.11521, -0.375848] | 0.125 | 4/0/0 | 32/0/16 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 65.4954 | 65.8805 | -0.385065 | 0.341651 | [-0.928708, 0.158578] | [-0.716225, -0.182707] | 0.125 | 4/0/0 | 32/0/16 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 114.731 | 114.234 | 0.496728 | 1.26056 | [-1.5091, 2.50255] | [-0.311395, 1.7113] | 0.75 | 2/0/2 | 32/0/16 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | amortized_e2e_sec | 4 | 48 | 0 | — | — | 33.0555 | 33.7757 | -0.720212 | 0.442765 | [-1.42475, -0.0156739] | [-1.11926, -0.376903] | 0.125 | 4/0/0 | 32/0/16 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | total_ops | 4 | 48 | 0 | — | — | 13 | 13.7292 | -0.729167 | 0.321851 | [-1.2413, -0.21703] | [-0.916667, -0.416667] | 0.125 | 4/0/0 | 11/37/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.631995 | 0.438486 | 0.193509 | 0.0516297 | [0.111355, 0.275664] | [0.144707, 0.228147] | 0.125 | 4/0/0 | 42/6/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_conservative_reuse | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0.0447303 | 0 | 0.0447303 | 0.0619264 | [-0.0538084, 0.143269] | [0, 0.0984767] | 0.5 | 2/2/0 | 12/36/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0.217192 | 0.0639494 | 0.153243 | 0.0492739 | [0.0748373, 0.231649] | [0.116341, 0.194619] | 0.125 | 4/0/0 | 44/4/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.40373 | 0.2157 | 0.18803 | 0.110363 | [0.012417, 0.363642] | [0.106134, 0.282884] | 0.125 | 4/0/0 | 46/2/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | ops_at_matched_utility_0.50 | 4 | 48 | 0 | 0 | 0 | 3.85417 | 8.625 | -4.77083 | 0.432344 | [-5.45879, -4.08288] | [-5.125, -4.41667] | 0.125 | 4/0/0 | 48/0/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 0 | 0 | 3.85417 | 8.625 | -4.77083 | 0.432344 | [-5.45879, -4.08288] | [-5.125, -4.41667] | 0.125 | 4/0/0 | 48/0/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_0.50 | 4 | 48 | 0 | 0 | 0 | 9.87701 | 17.3717 | -7.49465 | 2.27336 | [-11.1121, -3.87723] | [-9.44692, -5.54238] | 0.125 | 4/0/0 | 48/0/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 0 | 0 | 9.87701 | 17.3717 | -7.49465 | 2.27336 | [-11.1121, -3.87723] | [-9.44692, -5.54238] | 0.125 | 4/0/0 | 48/0/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | ops_at_matched_utility_0.75 | 4 | 48 | 0 | 0 | 0 | 6.45833 | 11.5 | -5.04167 | 0.845741 | [-6.38743, -3.6959] | [-5.75, -4.33333] | 0.125 | 4/0/0 | 47/1/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 0 | 0 | 6.45833 | 11.5 | -5.04167 | 0.845741 | [-6.38743, -3.6959] | [-5.75, -4.33333] | 0.125 | 4/0/0 | 47/1/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_0.75 | 4 | 48 | 0 | 0 | 0 | 13.5567 | 21.1577 | -7.601 | 1.26668 | [-9.61657, -5.58544] | [-8.51722, -6.33999] | 0.125 | 4/0/0 | 48/0/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 0 | 0 | 13.5567 | 21.1577 | -7.601 | 1.26668 | [-9.61657, -5.58544] | [-8.51722, -6.33999] | 0.125 | 4/0/0 | 48/0/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | ops_at_matched_utility_1.00 | 4 | 48 | 0 | 0 | 0 | 8.83333 | 14.125 | -5.29167 | 0.984839 | [-6.85876, -3.72457] | [-6, -4.41667] | 0.125 | 4/0/0 | 47/1/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 0 | 0 | 8.83333 | 14.125 | -5.29167 | 0.984839 | [-6.85876, -3.72457] | [-6, -4.41667] | 0.125 | 4/0/0 | 47/1/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_1.00 | 4 | 48 | 0 | 0 | 0 | 16.7769 | 23.4877 | -6.7108 | 1.12932 | [-8.5078, -4.91381] | [-7.44092, -5.63081] | 0.125 | 4/0/0 | 48/0/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 0 | 0 | 16.7769 | 23.4877 | -6.7108 | 1.12932 | [-8.5078, -4.91381] | [-7.44092, -5.63081] | 0.125 | 4/0/0 | 48/0/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | extract_sec | 4 | 48 | 0 | — | — | 10.998 | 10.998 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_conservative_reuse | index_build_sec | 4 | 48 | 0 | — | — | 0.0118794 | 0.0123978 | -0.000518364 | 0.00138692 | [-0.00272527, 0.00168854] | [-0.00163902, 0.000545665] | 0.75 | 2/0/2 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 8.50984e-05 | 0.000169193 | -8.40941e-05 | 2.07406e-05 | [-0.000117097, -5.10912e-05] | [-0.00010094, -6.72478e-05] | 0.125 | 4/0/0 | 47/0/1 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | schedule_sec | 4 | 48 | 0 | — | — | 0.0129769 | 0.00238793 | 0.010589 | 0.000825836 | [0.00927487, 0.0119031] | [0.00983163, 0.0111656] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | lean_verify_sec | 4 | 48 | 0 | — | — | 11.626 | 12.4687 | -0.842658 | 0.767349 | [-2.06368, 0.378367] | [-1.5997, -0.230588] | 0.125 | 4/0/0 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | journal_sec | 4 | 48 | 0 | — | — | 0.0738591 | 0.0284601 | 0.045399 | 0.0194514 | [0.0144474, 0.0763505] | [0.0307823, 0.0629617] | 0.125 | 0/0/4 | 3/0/45 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.0738591 | 0.0284601 | 0.045399 | 0.0194514 | [0.0144474, 0.0763505] | [0.0307823, 0.0629617] | 0.125 | 0/0/4 | 3/0/45 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | total_e2e_sec | 4 | 48 | 0 | — | — | 22.7229 | 23.5102 | -0.787271 | 0.753846 | [-1.98681, 0.412266] | [-1.5292, -0.175778] | 0.125 | 4/0/0 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | total_e2e_sec_median | 4 | 48 | 0 | — | — | 21.8359 | 22.8551 | -1.0192 | 1.06119 | [-2.70779, 0.669385] | [-1.76487, -0.0625658] | 0.25 | 3/0/1 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 35.3712 | 36.2341 | -0.862812 | 2.42269 | [-4.71785, 2.99222] | [-2.88813, 0.999961] | 0.75 | 2/0/2 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | cpu_sec | 4 | 48 | 0 | — | — | 21.1744 | 21.9078 | -0.733468 | 0.686916 | [-1.8265, 0.359569] | [-1.40351, -0.176592] | 0.125 | 4/0/0 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | lean_cpu_sec | 4 | 48 | 0 | — | — | 10.5035 | 11.2758 | -0.772274 | 0.675358 | [-1.84692, 0.302371] | [-1.43977, -0.235121] | 0.125 | 4/0/0 | 29/0/19 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | peak_rss_kb | 4 | 48 | 0 | — | — | 158575 | 158553 | 21.3333 | 1.45519e-11 | [21.3333, 21.3333] | [21.3333, 21.3333] | 0.125 | 0/0/4 | 0/44/4 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 853928 | 853592 | 335.25 | 504.121 | [-466.918, 1137.42] | [-151.583, 648] | 0.25 | 1/0/3 | 15/3/30 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | preprocess_sec | 4 | 48 | 0 | — | — | 51.6626 | 51.6486 | 0.0139931 | 0.00477231 | [0.00639928, 0.0215869] | [0.0113811, 0.018733] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | cold_e2e_sec | 4 | 48 | 0 | — | — | 74.3856 | 75.1589 | -0.773278 | 0.749473 | [-1.96586, 0.4193] | [-1.51033, -0.164319] | 0.125 | 4/0/0 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 65.4954 | 65.289 | 0.206433 | 0.277963 | [-0.235868, 0.648735] | [-0.0418904, 0.422227] | 0.25 | 1/0/3 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 114.731 | 113.459 | 1.27157 | 1.65288 | [-1.35854, 3.90168] | [0.310146, 2.94145] | 0.125 | 0/0/4 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | amortized_e2e_sec | 4 | 48 | 0 | — | — | 33.0555 | 33.84 | -0.784472 | 0.752971 | [-1.98262, 0.413673] | [-1.52542, -0.173486] | 0.125 | 4/0/0 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | total_ops | 4 | 48 | 0 | — | — | 13 | 14.1458 | -1.14583 | 0.864353 | [-2.52121, 0.229546] | [-2, -0.604167] | 0.125 | 4/0/0 | 10/35/3 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.631995 | 0.631995 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_cas_history | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_cas_history | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0.0447303 | 0.0447303 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_cas_history | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0.217192 | 0.210603 | 0.006589 | 0.00698088 | [-0.00451914, 0.0176971] | [0.00116339, 0.0122834] | 0.25 | 3/1/0 | 7/39/2 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.40373 | 0.402716 | 0.00101334 | 0.00707832 | [-0.0102498, 0.0122765] | [-0.00606186, 0.00566366] | 0.75 | 3/0/1 | 7/39/2 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | ops_at_matched_utility_0.50 | 4 | 48 | 0 | 0 | 0 | 5.75 | 5.75 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_cas_history | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 0 | 0 | 5.75 | 5.75 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_0.50 | 4 | 48 | 0 | 0 | 0 | 13.7425 | 13.9622 | -0.219752 | 0.124731 | [-0.418227, -0.0212765] | [-0.326588, -0.126307] | 0.125 | 4/0/0 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 0 | 0 | 13.7425 | 13.9622 | -0.219752 | 0.124731 | [-0.418227, -0.0212765] | [-0.326588, -0.126307] | 0.125 | 4/0/0 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | ops_at_matched_utility_0.75 | 4 | 48 | 0 | 0 | 0 | 9.20833 | 9.20833 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_cas_history | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 0 | 0 | 9.20833 | 9.20833 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_0.75 | 4 | 48 | 0 | 0 | 0 | 18.9106 | 19.3504 | -0.439762 | 0.0947179 | [-0.590479, -0.289044] | [-0.526102, -0.367324] | 0.125 | 4/0/0 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 0 | 0 | 18.9106 | 19.3504 | -0.439762 | 0.0947179 | [-0.590479, -0.289044] | [-0.526102, -0.367324] | 0.125 | 4/0/0 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | ops_at_matched_utility_1.00 | 4 | 48 | 0 | 0 | 0 | 12.9583 | 12.9583 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_cas_history | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 0 | 0 | 12.9583 | 12.9583 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_1.00 | 4 | 48 | 0 | 0 | 0 | 22.6761 | 23.3081 | -0.631937 | 0.102097 | [-0.794397, -0.469478] | [-0.720324, -0.556387] | 0.125 | 4/0/0 | 37/0/11 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 0 | 0 | 22.6761 | 23.3081 | -0.631937 | 0.102097 | [-0.794397, -0.469478] | [-0.720324, -0.556387] | 0.125 | 4/0/0 | 37/0/11 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | extract_sec | 4 | 48 | 0 | — | — | 10.998 | 10.998 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_cas_history | index_build_sec | 4 | 48 | 0 | — | — | 0.0118794 | 0.0132207 | -0.00134128 | 0.00119817 | [-0.00324783, 0.000565269] | [-0.0021567, -0.000153839] | 0.25 | 3/0/1 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 8.50984e-05 | 8.42915e-05 | 8.06945e-07 | 2.55458e-05 | [-3.98422e-05, 4.14561e-05] | [-1.69678e-05, 2.3911e-05] | 1 | 3/0/1 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | schedule_sec | 4 | 48 | 0 | — | — | 0.0129769 | 0.00227167 | 0.0107052 | 0.000995378 | [0.00912135, 0.0122891] | [0.00981929, 0.01141] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | lean_verify_sec | 4 | 48 | 0 | — | — | 11.626 | 12.2492 | -0.623138 | 0.105125 | [-0.790416, -0.455861] | [-0.710156, -0.54244] | 0.125 | 4/0/0 | 36/0/12 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | journal_sec | 4 | 48 | 0 | — | — | 0.0738591 | 0.0815805 | -0.00772138 | 0.00791222 | [-0.0203115, 0.00486873] | [-0.0149122, -0.00214935] | 0.125 | 4/0/0 | 33/0/15 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.0738591 | 0.0815805 | -0.00772138 | 0.00791222 | [-0.0203115, 0.00486873] | [-0.0149122, -0.00214935] | 0.125 | 4/0/0 | 33/0/15 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | total_e2e_sec | 4 | 48 | 0 | — | — | 22.7229 | 23.3445 | -0.621504 | 0.112631 | [-0.800724, -0.442284] | [-0.715418, -0.535532] | 0.125 | 4/0/0 | 37/0/11 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | total_e2e_sec_median | 4 | 48 | 0 | — | — | 21.8359 | 22.6424 | -0.806498 | 0.756389 | [-2.01008, 0.397086] | [-1.47435, -0.120149] | 0.25 | 3/0/1 | 37/0/11 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 35.3712 | 35.5414 | -0.170134 | 0.641721 | [-1.19126, 0.850987] | [-0.630582, 0.476882] | 0.75 | 3/0/1 | 37/0/11 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | cpu_sec | 4 | 48 | 0 | — | — | 21.1744 | 21.7347 | -0.560299 | 0.11248 | [-0.739279, -0.381319] | [-0.656086, -0.464512] | 0.125 | 4/0/0 | 33/0/15 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | lean_cpu_sec | 4 | 48 | 0 | — | — | 10.5035 | 11.0494 | -0.54586 | 0.105646 | [-0.713966, -0.377754] | [-0.636544, -0.455177] | 0.125 | 4/0/0 | 32/0/16 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | peak_rss_kb | 4 | 48 | 0 | — | — | 158575 | 158559 | 16 | 32 | [-34.9191, 66.9191] | [0, 48] | 1 | 0/3/1 | 1/45/2 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 853928 | 853963 | -35.75 | 26.6991 | [-78.2342, 6.73425] | [-59.5833, -16.1667] | 0.125 | 4/0/0 | 28/6/14 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | preprocess_sec | 4 | 48 | 0 | — | — | 51.6626 | 51.6529 | 0.00970155 | 0.0104136 | [-0.00686888, 0.026272] | [-0.000415915, 0.0179893] | 0.25 | 1/0/3 | 1/0/47 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | cold_e2e_sec | 4 | 48 | 0 | — | — | 74.3856 | 74.9974 | -0.611803 | 0.110248 | [-0.787231, -0.436374] | [-0.699605, -0.524] | 0.125 | 4/0/0 | 37/0/11 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 65.4954 | 65.659 | -0.163582 | 0.504905 | [-0.966998, 0.639835] | [-0.637267, 0.205053] | 0.75 | 2/0/2 | 37/0/11 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 114.731 | 116.022 | -1.29154 | 1.24265 | [-3.26888, 0.685795] | [-2.53947, -0.639227] | 0.125 | 4/0/0 | 37/0/11 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | amortized_e2e_sec | 4 | 48 | 0 | — | — | 33.0555 | 33.675 | -0.619564 | 0.112081 | [-0.797909, -0.441218] | [-0.71182, -0.533225] | 0.125 | 4/0/0 | 37/0/11 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | total_ops | 4 | 48 | 0 | — | — | 13 | 13 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_quarantine | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.631995 | 0.62131 | 0.0106855 | 0.021371 | [-0.0233205, 0.0446915] | [0, 0.0320565] | 1 | 1/3/0 | 6/42/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_quarantine | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0.0447303 | 0.0447303 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_quarantine | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0.217192 | 0.202721 | 0.0144714 | 0.0358403 | [-0.0425585, 0.0715013] | [-0.00886156, 0.050336] | 0.75 | 2/1/1 | 12/33/3 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.40373 | 0.376486 | 0.0272439 | 0.0362972 | [-0.030513, 0.0850009] | [-0.00346806, 0.0579559] | 0.375 | 3/0/1 | 14/32/2 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | ops_at_matched_utility_0.50 | 4 | 48 | 0 | 0 | 0 | 5.6875 | 5.9375 | -0.25 | 0.5 | [-1.04561, 0.545612] | [-0.75, 0] | 1 | 1/3/0 | 6/42/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 0 | 0 | 5.6875 | 5.9375 | -0.25 | 0.5 | [-1.04561, 0.545612] | [-0.75, 0] | 1 | 1/3/0 | 6/42/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_0.50 | 4 | 48 | 0 | 0 | 0 | 13.6911 | 13.9953 | -0.304196 | 0.524533 | [-1.13885, 0.530454] | [-0.758262, 0.0864201] | 0.5 | 2/0/2 | 34/0/14 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 0 | 0 | 13.6911 | 13.9953 | -0.304196 | 0.524533 | [-1.13885, 0.530454] | [-0.758262, 0.0864201] | 0.5 | 2/0/2 | 34/0/14 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | ops_at_matched_utility_0.75 | 4 | 48 | 0 | 0 | 0 | 9.0625 | 9.29167 | -0.229167 | 0.458333 | [-0.958477, 0.500144] | [-0.6875, 0] | 1 | 1/3/0 | 6/42/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 0 | 0 | 9.0625 | 9.29167 | -0.229167 | 0.458333 | [-0.958477, 0.500144] | [-0.6875, 0] | 1 | 1/3/0 | 6/42/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_0.75 | 4 | 48 | 0 | 0 | 0 | 18.4438 | 18.8702 | -0.426432 | 0.883201 | [-1.8318, 0.978939] | [-1.20575, 0.204413] | 0.5 | 2/0/2 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 0 | 0 | 18.4438 | 18.8702 | -0.426432 | 0.883201 | [-1.8318, 0.978939] | [-1.20575, 0.204413] | 0.5 | 2/0/2 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | ops_at_matched_utility_1.00 | 4 | 48 | 0 | 0 | 0 | 12.8125 | 13.0208 | -0.208333 | 0.416667 | [-0.871343, 0.454676] | [-0.625, 0] | 1 | 1/3/0 | 7/41/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 0 | 0 | 12.8125 | 13.0208 | -0.208333 | 0.416667 | [-0.871343, 0.454676] | [-0.625, 0] | 1 | 1/3/0 | 7/41/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_1.00 | 4 | 48 | 0 | 0 | 0 | 22.5686 | 22.8324 | -0.26379 | 0.419413 | [-0.93117, 0.40359] | [-0.618855, 0.0912747] | 0.375 | 3/0/1 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 0 | 0 | 22.5686 | 22.8324 | -0.26379 | 0.419413 | [-0.93117, 0.40359] | [-0.618855, 0.0912747] | 0.375 | 3/0/1 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | extract_sec | 4 | 48 | 0 | — | — | 10.998 | 10.998 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_quarantine | index_build_sec | 4 | 48 | 0 | — | — | 0.0118794 | 0.0112572 | 0.000622271 | 0.00116469 | [-0.00123101, 0.00247555] | [-0.000291984, 0.00153726] | 0.375 | 1/0/3 | 21/0/27 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 8.50984e-05 | 8.20838e-05 | 3.01459e-06 | 3.13438e-05 | [-4.68604e-05, 5.28895e-05] | [-2.27913e-05, 3.21892e-05] | 0.875 | 2/0/2 | 16/0/32 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | schedule_sec | 4 | 48 | 0 | — | — | 0.0129769 | 0.013065 | -8.81555e-05 | 0.000462272 | [-0.000823734, 0.000647423] | [-0.000487532, 0.000305549] | 0.75 | 2/0/2 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | lean_verify_sec | 4 | 48 | 0 | — | — | 11.626 | 11.7753 | -0.149237 | 0.344328 | [-0.69714, 0.398666] | [-0.451573, 0.103785] | 0.625 | 2/0/2 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | journal_sec | 4 | 48 | 0 | — | — | 0.0738591 | 0.0728394 | 0.00101967 | 0.00505111 | [-0.00701777, 0.00905711] | [-0.00369595, 0.00447111] | 0.75 | 1/0/3 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.0738591 | 0.0728394 | 0.00101967 | 0.00505111 | [-0.00701777, 0.00905711] | [-0.00369595, 0.00447111] | 0.75 | 1/0/3 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | total_e2e_sec | 4 | 48 | 0 | — | — | 22.7229 | 22.8706 | -0.147693 | 0.349531 | [-0.703875, 0.40849] | [-0.455499, 0.10838] | 0.75 | 2/0/2 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | total_e2e_sec_median | 4 | 48 | 0 | — | — | 21.8359 | 21.9683 | -0.132412 | 1.59055 | [-2.66333, 2.39851] | [-1.36089, 1.17187] | 1 | 2/0/2 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 35.3712 | 34.9997 | 0.371564 | 0.550607 | [-0.504575, 1.2477] | [-0.172292, 0.750846] | 0.25 | 1/0/3 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | cpu_sec | 4 | 48 | 0 | — | — | 21.1744 | 21.3102 | -0.135793 | 0.328277 | [-0.658155, 0.38657] | [-0.434432, 0.118613] | 0.625 | 3/0/1 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | lean_cpu_sec | 4 | 48 | 0 | — | — | 10.5035 | 10.6418 | -0.138256 | 0.317636 | [-0.643686, 0.367173] | [-0.42499, 0.107852] | 0.625 | 3/0/1 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | peak_rss_kb | 4 | 48 | 0 | — | — | 158575 | 158569 | 5.33333 | 26.8439 | [-37.3812, 48.0479] | [-16, 32] | 1 | 1/2/1 | 2/44/2 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 853928 | 853998 | -70.0833 | 162.29 | [-328.323, 188.157] | [-226.75, 28.3333] | 0.75 | 2/0/2 | 23/3/22 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | preprocess_sec | 4 | 48 | 0 | — | — | 51.6626 | 51.6588 | 0.00380865 | 0.00629459 | [-0.00620745, 0.0138248] | [-0.00062098, 0.0100019] | 0.375 | 1/0/3 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | cold_e2e_sec | 4 | 48 | 0 | — | — | 74.3856 | 74.5295 | -0.143884 | 0.343386 | [-0.690287, 0.402519] | [-0.445497, 0.108267] | 0.75 | 2/0/2 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 65.4954 | 65.5835 | -0.0880228 | 0.812696 | [-1.3812, 1.20516] | [-0.560828, 0.712122] | 0.875 | 3/0/1 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 114.731 | 114.95 | -0.218979 | 0.654996 | [-1.26122, 0.823265] | [-0.810618, 0.334738] | 0.625 | 3/0/1 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | amortized_e2e_sec | 4 | 48 | 0 | — | — | 33.0555 | 33.2024 | -0.146931 | 0.348302 | [-0.701157, 0.407295] | [-0.453498, 0.108357] | 0.75 | 2/0/2 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | total_ops | 4 | 48 | 0 | — | — | 13 | 13.0625 | -0.0625 | 0.125 | [-0.261403, 0.136403] | [-0.1875, 0] | 1 | 1/3/0 | 2/46/0 | NULL_OR_INCONCLUSIVE |

### Constructed

| Control | Metric | N | Pairs | Excluded | Zero common | Missing crossings | Treatment | Control mean | Δ | SD | t 95% | Bootstrap 95% | p | Stream W/T/L | Cell W/T/L | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Flat-CAS | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.661789 | 0.661789 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0.0828946 | 0.0958184 | -0.0129238 | 0.0168469 | [-0.0397309, 0.0138833] | [-0.0265668, 0] | 0.5 | 0/2/2 | 2/41/5 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0.340097 | 0.328113 | 0.0119841 | 0.0274362 | [-0.0316729, 0.0556412] | [-0.00203079, 0.0393555] | 1 | 1/0/3 | 4/38/6 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.582273 | 0.581971 | 0.000301481 | 0.0127945 | [-0.0200574, 0.0206604] | [-0.0107319, 0.0123176] | 1 | 1/1/2 | 2/43/3 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | ops_at_matched_utility_0.50 | 4 | 45 | 3 | 3 | 0 | 7.15278 | 7.15278 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/45/0 | TIE |
| Flat-CAS | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 3 | 0 | 6.5 | 6.5 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_0.50 | 4 | 45 | 3 | 3 | 0 | 9.70131 | 9.7488 | -0.0474865 | 0.224539 | [-0.404779, 0.309806] | [-0.21917, 0.140294] | 0.75 | 2/0/2 | 21/0/24 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 3 | 0 | 8.96502 | 8.99584 | -0.030821 | 0.204424 | [-0.356105, 0.294463] | [-0.185839, 0.140294] | 1 | 2/0/2 | 21/3/24 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | ops_at_matched_utility_0.75 | 4 | 45 | 3 | 3 | 0 | 9.46528 | 9.46528 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/45/0 | TIE |
| Flat-CAS | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 3 | 0 | 8.625 | 8.625 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_0.75 | 4 | 45 | 3 | 3 | 0 | 12.417 | 12.5312 | -0.11419 | 0.359721 | [-0.686586, 0.458206] | [-0.416885, 0.188504] | 0.625 | 2/0/2 | 20/0/25 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 3 | 0 | 11.4922 | 11.5775 | -0.0853844 | 0.325708 | [-0.603658, 0.43289] | [-0.359273, 0.188504] | 0.75 | 2/0/2 | 20/3/25 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | ops_at_matched_utility_1.00 | 4 | 45 | 3 | 3 | 0 | 12.0694 | 12.0694 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/45/0 | TIE |
| Flat-CAS | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 3 | 0 | 10.9375 | 10.9375 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_1.00 | 4 | 45 | 3 | 3 | 0 | 13.9817 | 14.1082 | -0.126481 | 0.400397 | [-0.763601, 0.51064] | [-0.453732, 0.20077] | 0.625 | 2/0/2 | 19/0/26 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 3 | 0 | 12.8769 | 12.967 | -0.0900461 | 0.348248 | [-0.644187, 0.464094] | [-0.380863, 0.20077] | 0.625 | 2/0/2 | 19/3/26 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | extract_sec | 4 | 48 | 0 | — | — | 7.08195 | 7.08195 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Flat-CAS | index_build_sec | 4 | 48 | 0 | — | — | 0.00979336 | 0.000110738 | 0.00968262 | 0.00148589 | [0.00731823, 0.012047] | [0.00838364, 0.0110844] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 5.56394e-05 | 0.0120391 | -0.0119835 | 0.00381016 | [-0.0180463, -0.00592066] | [-0.0152129, -0.00875409] | 0.125 | 4/0/0 | 48/0/0 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | schedule_sec | 4 | 48 | 0 | — | — | 0.0143645 | 0.0137808 | 0.000583713 | 0.00169202 | [-0.00210867, 0.0032761] | [-0.000417692, 0.00226596] | 0.875 | 2/0/2 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | lean_verify_sec | 4 | 48 | 0 | — | — | 6.24635 | 6.33256 | -0.086212 | 0.331351 | [-0.613465, 0.441041] | [-0.362467, 0.190043] | 0.625 | 2/0/2 | 21/0/27 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | journal_sec | 4 | 48 | 0 | — | — | 0.103314 | 0.10241 | 0.000903496 | 0.012802 | [-0.0194674, 0.0212744] | [-0.0101445, 0.0104464] | 1 | 2/0/2 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.103314 | 0.10241 | 0.000903496 | 0.012802 | [-0.0194674, 0.0212744] | [-0.0101445, 0.0104464] | 1 | 2/0/2 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | total_e2e_sec | 4 | 48 | 0 | — | — | 13.456 | 13.543 | -0.0870363 | 0.343492 | [-0.633609, 0.459536] | [-0.374283, 0.200211] | 0.625 | 2/0/2 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | total_e2e_sec_median | 4 | 48 | 0 | — | — | 12.8109 | 13.1715 | -0.360585 | 1.27297 | [-2.38617, 1.665] | [-1.47332, 0.566694] | 0.875 | 2/0/2 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 20.2463 | 19.8037 | 0.442576 | 0.279148 | [-0.00161029, 0.886762] | [0.200426, 0.695079] | 0.125 | 0/0/4 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | cpu_sec | 4 | 48 | 0 | — | — | 12.5523 | 12.6276 | -0.0753091 | 0.315706 | [-0.577668, 0.42705] | [-0.339257, 0.188638] | 0.625 | 2/0/2 | 21/0/27 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | lean_cpu_sec | 4 | 48 | 0 | — | — | 5.55861 | 5.63254 | -0.073927 | 0.292993 | [-0.540145, 0.392291] | [-0.317939, 0.170085] | 0.625 | 2/0/2 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | peak_rss_kb | 4 | 48 | 0 | — | — | 160835 | 160717 | 117.667 | 116.095 | [-67.0666, 302.4] | [21.3333, 214] | 0.25 | 0/1/3 | 1/42/5 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 669531 | 669519 | 11.75 | 98.3988 | [-144.824, 168.324] | [-61, 96.4167] | 0.875 | 2/0/2 | 23/3/22 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | preprocess_sec | 4 | 48 | 0 | — | — | 32.5799 | 32.5822 | -0.00234622 | 0.00441558 | [-0.0093724, 0.00467996] | [-0.00600976, 0.00131731] | 0.5 | 2/0/2 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | cold_e2e_sec | 4 | 48 | 0 | — | — | 46.0358 | 46.1252 | -0.0893825 | 0.343279 | [-0.635616, 0.456851] | [-0.377278, 0.198513] | 0.625 | 2/0/2 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 41.4724 | 41.6081 | -0.135682 | 0.579471 | [-1.05775, 0.786385] | [-0.60552, 0.334155] | 0.75 | 2/0/2 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 69.0284 | 69.1571 | -0.128678 | 1.28549 | [-2.17418, 1.91682] | [-1.35078, 0.780826] | 0.875 | 2/0/2 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | amortized_e2e_sec | 4 | 48 | 0 | — | — | 19.9719 | 20.0594 | -0.0875055 | 0.343445 | [-0.634003, 0.458992] | [-0.374882, 0.199871] | 0.625 | 2/0/2 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| Flat-CAS | total_ops | 4 | 48 | 0 | — | — | 11.0625 | 11.0625 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Lazy_demand_only | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.661789 | 0.661789 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Lazy_demand_only | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Lazy_demand_only | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0.0828946 | 0.108653 | -0.025758 | 0.0536943 | [-0.111198, 0.0596816] | [-0.0797003, 0.00242614] | 1 | 1/2/1 | 3/41/4 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0.340097 | 0.329608 | 0.0104894 | 0.0211943 | [-0.0232355, 0.0442143] | [-0.000241873, 0.0317101] | 1 | 1/2/1 | 4/41/3 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.582273 | 0.591615 | -0.00934218 | 0.0280573 | [-0.0539876, 0.0353032] | [-0.037759, 0.00950533] | 1 | 2/1/1 | 3/41/4 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | ops_at_matched_utility_0.50 | 4 | 45 | 3 | 3 | 0 | 7.15278 | 7.04861 | 0.104167 | 0.208333 | [-0.227338, 0.435671] | [0, 0.3125] | 1 | 0/3/1 | 0/44/1 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 3 | 0 | 6.5 | 6.39583 | 0.104167 | 0.208333 | [-0.227338, 0.435671] | [0, 0.3125] | 1 | 0/3/1 | 0/47/1 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_0.50 | 4 | 45 | 3 | 3 | 0 | 9.70131 | 9.69319 | 0.00812524 | 0.17113 | [-0.26418, 0.280431] | [-0.101601, 0.178859] | 1 | 3/0/1 | 21/0/24 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 3 | 0 | 8.96502 | 8.9493 | 0.0157222 | 0.163979 | [-0.245205, 0.276649] | [-0.0788102, 0.178859] | 1 | 3/0/1 | 21/3/24 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | ops_at_matched_utility_0.75 | 4 | 45 | 3 | 3 | 0 | 9.46528 | 9.04861 | 0.416667 | 0.378838 | [-0.18615, 1.01948] | [0.104167, 0.770833] | 0.25 | 0/1/3 | 0/37/8 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 3 | 0 | 8.625 | 8.20833 | 0.416667 | 0.378838 | [-0.18615, 1.01948] | [0.104167, 0.770833] | 0.25 | 0/1/3 | 0/40/8 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_0.75 | 4 | 45 | 3 | 3 | 0 | 12.417 | 12.2563 | 0.16068 | 0.326407 | [-0.358707, 0.680067] | [-0.117813, 0.465278] | 0.5 | 1/0/3 | 18/0/27 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 3 | 0 | 11.4922 | 11.3183 | 0.173834 | 0.306946 | [-0.314587, 0.662254] | [-0.0783534, 0.465278] | 0.375 | 1/0/3 | 18/3/27 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | ops_at_matched_utility_1.00 | 4 | 45 | 3 | 3 | 0 | 12.0694 | 11.8819 | 0.1875 | 0.219163 | [-0.161237, 0.536237] | [0, 0.375] | 0.5 | 0/2/2 | 0/43/2 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 3 | 0 | 10.9375 | 10.75 | 0.1875 | 0.219163 | [-0.161237, 0.536237] | [0, 0.375] | 0.5 | 0/2/2 | 0/46/2 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_1.00 | 4 | 45 | 3 | 3 | 0 | 13.9817 | 13.9577 | 0.0240207 | 0.141002 | [-0.200345, 0.248386] | [-0.102509, 0.124645] | 0.875 | 1/0/3 | 21/0/24 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 3 | 0 | 12.8769 | 12.8421 | 0.0348539 | 0.121036 | [-0.157742, 0.22745] | [-0.0700091, 0.124645] | 0.5 | 1/0/3 | 21/3/24 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | extract_sec | 4 | 48 | 0 | — | — | 7.08195 | 7.08195 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| Lazy_demand_only | index_build_sec | 4 | 48 | 0 | — | — | 0.00979336 | 0.00996215 | -0.000168793 | 0.00137322 | [-0.00235389, 0.00201631] | [-0.00134252, 0.00100494] | 0.75 | 2/0/2 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 5.56394e-05 | 5.79479e-05 | -2.30846e-06 | 1.16358e-05 | [-2.08237e-05, 1.62068e-05] | [-1.37713e-05, 5.88904e-06] | 0.875 | 2/0/2 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | schedule_sec | 4 | 48 | 0 | — | — | 0.0143645 | 0.0134443 | 0.000920194 | 0.00282133 | [-0.00356918, 0.00540957] | [-0.000770926, 0.003673] | 0.875 | 2/0/2 | 21/0/27 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | lean_verify_sec | 4 | 48 | 0 | — | — | 6.24635 | 6.20909 | 0.0372543 | 0.110953 | [-0.139297, 0.213806] | [-0.0515511, 0.12606] | 0.5 | 2/0/2 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | journal_sec | 4 | 48 | 0 | — | — | 0.103314 | 0.100074 | 0.00323982 | 0.0115705 | [-0.0151714, 0.021651] | [-0.005109, 0.0148801] | 0.875 | 2/0/2 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.103314 | 0.100074 | 0.00323982 | 0.0115705 | [-0.0151714, 0.021651] | [-0.005109, 0.0148801] | 0.875 | 2/0/2 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | total_e2e_sec | 4 | 48 | 0 | — | — | 13.456 | 13.4147 | 0.041235 | 0.109727 | [-0.133366, 0.215836] | [-0.0509756, 0.124761] | 0.375 | 1/0/3 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | total_e2e_sec_median | 4 | 48 | 0 | — | — | 12.8109 | 12.7151 | 0.0957921 | 0.658543 | [-0.952097, 1.14368] | [-0.382842, 0.67961] | 0.875 | 2/0/2 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 20.2463 | 20.0802 | 0.166131 | 0.274874 | [-0.271255, 0.603518] | [-0.0689043, 0.401167] | 0.5 | 2/0/2 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | cpu_sec | 4 | 48 | 0 | — | — | 12.5523 | 12.5192 | 0.0331047 | 0.119452 | [-0.156971, 0.22318] | [-0.0729614, 0.117406] | 0.625 | 1/0/3 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | lean_cpu_sec | 4 | 48 | 0 | — | — | 5.55861 | 5.53357 | 0.0250375 | 0.110509 | [-0.150807, 0.200882] | [-0.0676431, 0.108735] | 0.875 | 1/0/3 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | peak_rss_kb | 4 | 48 | 0 | — | — | 160835 | 160783 | 51.5 | 103 | [-112.396, 215.396] | [0, 154.5] | 1 | 0/3/1 | 1/46/1 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 669531 | 669525 | 6.25 | 35.8302 | [-50.7639, 63.2639] | [-24.6667, 37.1667] | 0.75 | 2/0/2 | 21/9/18 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | preprocess_sec | 4 | 48 | 0 | — | — | 32.5799 | 32.5804 | -0.000523456 | 0.00232301 | [-0.00421988, 0.00317297] | [-0.00188885, 0.00174174] | 0.625 | 3/0/1 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | cold_e2e_sec | 4 | 48 | 0 | — | — | 46.0358 | 45.9951 | 0.0407116 | 0.109151 | [-0.132972, 0.214395] | [-0.0523666, 0.122872] | 0.375 | 1/0/3 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 41.4724 | 41.7206 | -0.248171 | 0.383632 | [-0.858615, 0.362272] | [-0.537643, 0.0760835] | 0.375 | 3/0/1 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 69.0284 | 69.1894 | -0.160964 | 0.510994 | [-0.97407, 0.652142] | [-0.66353, 0.198747] | 0.75 | 2/0/2 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | amortized_e2e_sec | 4 | 48 | 0 | — | — | 19.9719 | 19.9308 | 0.0411304 | 0.109608 | [-0.133281, 0.215542] | [-0.0512538, 0.124383] | 0.375 | 1/0/3 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| Lazy_demand_only | total_ops | 4 | 48 | 0 | — | — | 11.0625 | 10.875 | 0.1875 | 0.219163 | [-0.161237, 0.536237] | [0, 0.375] | 0.5 | 0/2/2 | 0/46/2 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.661789 | 0.137393 | 0.524396 | 0.255658 | [0.117587, 0.931204] | [0.317276, 0.731515] | 0.125 | 4/0/0 | 45/3/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| M3_full_wipe | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0.0828946 | 0.00148087 | 0.0814137 | 0.132318 | [-0.129134, 0.291961] | [0.00375548, 0.210512] | 0.25 | 3/1/0 | 21/27/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0.340097 | 0.0374819 | 0.302615 | 0.261507 | [-0.113501, 0.718732] | [0.0775619, 0.527669] | 0.125 | 4/0/0 | 44/4/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.582273 | 0.100353 | 0.481919 | 0.334689 | [-0.0506457, 1.01448] | [0.200429, 0.763409] | 0.125 | 4/0/0 | 45/3/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | ops_at_matched_utility_0.50 | 4 | 33 | 15 | 15 | 0 | 3.91667 | 9.5 | -5.58333 | 3.97795 | [-11.9131, 0.74647] | [-9.45833, -3.25] | 0.125 | 4/0/0 | 33/0/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 15 | 0 | 2.97917 | 6.375 | -3.39583 | 1.62357 | [-5.9793, -0.812363] | [-4.9375, -2.33333] | 0.125 | 4/0/0 | 33/15/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_0.50 | 4 | 33 | 15 | 15 | 0 | 6.10064 | 9.69496 | -3.59431 | 2.05248 | [-6.86026, -0.328367] | [-5.30706, -1.88157] | 0.125 | 4/0/0 | 32/0/1 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 15 | 0 | 4.5147 | 6.99889 | -2.48418 | 1.71024 | [-5.20556, 0.237188] | [-3.82956, -1.13881] | 0.125 | 4/0/0 | 32/15/1 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | ops_at_matched_utility_0.75 | 4 | 33 | 15 | 15 | 0 | 5.16667 | 13.875 | -8.70833 | 7.68039 | [-20.9296, 3.51288] | [-16.25, -4.33333] | 0.125 | 4/0/0 | 33/0/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 15 | 0 | 3.89583 | 9.14583 | -5.25 | 3.37131 | [-10.6145, 0.114509] | [-8.60417, -2.8125] | 0.125 | 4/0/0 | 33/15/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_0.75 | 4 | 33 | 15 | 15 | 0 | 7.21697 | 13.2763 | -6.05933 | 5.3536 | [-14.5781, 2.45945] | [-11.4272, -2.7633] | 0.125 | 4/0/0 | 32/0/1 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 15 | 0 | 5.44101 | 9.20252 | -3.76151 | 2.42862 | [-7.62599, 0.102975] | [-6.04189, -1.78518] | 0.125 | 4/0/0 | 32/15/1 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | ops_at_matched_utility_1.00 | 4 | 33 | 15 | 15 | 0 | 5.89583 | 17.9375 | -12.0417 | 7.13673 | [-23.3978, -0.685542] | [-18.7083, -6.75] | 0.125 | 4/0/0 | 33/0/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 15 | 0 | 4.39583 | 11.625 | -7.22917 | 2.59038 | [-11.351, -3.10729] | [-9.6875, -5.5] | 0.125 | 4/0/0 | 33/15/0 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_1.00 | 4 | 33 | 15 | 15 | 0 | 8.03706 | 15.8903 | -7.85327 | 4.7735 | [-15.449, -0.257573] | [-12.1935, -4.23386] | 0.125 | 4/0/0 | 32/0/1 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 15 | 0 | 6.07518 | 10.7459 | -4.67075 | 1.77088 | [-7.48862, -1.85288] | [-6.36106, -3.32556] | 0.125 | 4/0/0 | 32/15/1 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | extract_sec | 4 | 48 | 0 | — | — | 7.08195 | 7.08195 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| M3_full_wipe | index_build_sec | 4 | 48 | 0 | — | — | 0.00979336 | 9.88176e-05 | 0.00969454 | 0.0014958 | [0.00731439, 0.0120747] | [0.0083849, 0.0110993] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 5.56394e-05 | 1.01495e-05 | 4.54899e-05 | 3.03245e-05 | [-2.76308e-06, 9.3743e-05] | [2.12007e-05, 6.97792e-05] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | schedule_sec | 4 | 48 | 0 | — | — | 0.0143645 | 0.00105028 | 0.0133142 | 0.0131674 | [-0.00763808, 0.0342665] | [0.00295567, 0.0236728] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | lean_verify_sec | 4 | 48 | 0 | — | — | 6.24635 | 8.24978 | -2.00343 | 1.97034 | [-5.13868, 1.13183] | [-3.69549, -0.311368] | 0.125 | 4/0/0 | 35/0/13 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | journal_sec | 4 | 48 | 0 | — | — | 0.103314 | 0.0163531 | 0.0869604 | 0.0868828 | [-0.0512896, 0.22521] | [0.015475, 0.158446] | 0.125 | 0/0/4 | 7/0/41 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.103314 | 0.0163531 | 0.0869604 | 0.0868828 | [-0.0512896, 0.22521] | [0.015475, 0.158446] | 0.125 | 0/0/4 | 7/0/41 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | total_e2e_sec | 4 | 48 | 0 | — | — | 13.456 | 15.3494 | -1.89339 | 1.89052 | [-4.90163, 1.11484] | [-3.51845, -0.268329] | 0.125 | 4/0/0 | 34/0/14 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | total_e2e_sec_median | 4 | 48 | 0 | — | — | 12.8109 | 14.144 | -1.33311 | 2.01224 | [-4.53503, 1.86882] | [-2.94023, 0.274021] | 0.375 | 3/0/1 | 34/0/14 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 20.2463 | 24.0498 | -3.80352 | 4.31441 | [-10.6687, 3.06166] | [-7.52, -0.0870319] | 0.25 | 3/0/1 | 34/0/14 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | cpu_sec | 4 | 48 | 0 | — | — | 12.5523 | 14.2986 | -1.74634 | 1.75104 | [-4.53264, 1.03996] | [-3.24963, -0.243039] | 0.125 | 4/0/0 | 33/0/15 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | lean_cpu_sec | 4 | 48 | 0 | — | — | 5.55861 | 7.339 | -1.78039 | 1.74506 | [-4.55717, 0.996392] | [-3.27807, -0.282709] | 0.125 | 4/0/0 | 35/0/13 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | peak_rss_kb | 4 | 48 | 0 | — | — | 160835 | 160716 | 118.917 | 128.048 | [-84.8369, 322.67] | [13.1667, 224.667] | 0.25 | 0/1/3 | 1/42/5 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 669531 | 669467 | 64 | 274.042 | [-372.062, 500.062] | [-137.417, 335.417] | 0.875 | 2/0/2 | 20/6/22 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | preprocess_sec | 4 | 48 | 0 | — | — | 32.5799 | 32.5646 | 0.0152243 | 0.00329988 | [0.00997347, 0.0204752] | [0.012414, 0.0180346] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | cold_e2e_sec | 4 | 48 | 0 | — | — | 46.0358 | 47.914 | -1.87817 | 1.89375 | [-4.89155, 1.13521] | [-3.50604, -0.250294] | 0.125 | 4/0/0 | 33/0/15 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 41.4724 | 42.7612 | -1.28884 | 1.60506 | [-3.84284, 1.26516] | [-2.68172, 0.212059] | 0.25 | 3/0/1 | 33/0/15 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 69.0284 | 70.2862 | -1.25772 | 3.10137 | [-6.1927, 3.67725] | [-3.78038, 1.26493] | 0.625 | 2/0/2 | 33/0/15 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | amortized_e2e_sec | 4 | 48 | 0 | — | — | 19.9719 | 21.8623 | -1.89035 | 1.89116 | [-4.89961, 1.11892] | [-3.51597, -0.264722] | 0.125 | 4/0/0 | 34/0/14 | NULL_OR_INCONCLUSIVE |
| M3_full_wipe | total_ops | 4 | 48 | 0 | — | — | 11.0625 | 15 | -3.9375 | 3.51608 | [-9.53237, 1.65737] | [-6.95833, -0.916667] | 0.125 | 4/0/0 | 25/23/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.661789 | 0.352093 | 0.309696 | 0.241357 | [-0.0743569, 0.69375] | [0.116106, 0.543688] | 0.125 | 4/0/0 | 40/8/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_coarse | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0.0828946 | 0.0888744 | -0.00597984 | 0.0462657 | [-0.0795989, 0.0676392] | [-0.0509954, 0.0287795] | 1 | 2/1/1 | 14/32/2 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0.340097 | 0.166034 | 0.174063 | 0.228439 | [-0.189434, 0.53756] | [0.0365532, 0.395291] | 0.125 | 4/0/0 | 39/9/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.582273 | 0.304531 | 0.277742 | 0.2676 | [-0.14807, 0.703553] | [0.0947576, 0.54895] | 0.125 | 4/0/0 | 41/7/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | ops_at_matched_utility_0.50 | 4 | 39 | 9 | 9 | 0 | 4.75 | 7.39583 | -2.64583 | 1.56994 | [-5.14395, -0.147715] | [-3.83333, -1.33333] | 0.125 | 4/0/0 | 27/12/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 9 | 0 | 3.8125 | 5.70833 | -1.89583 | 0.831595 | [-3.21909, -0.572579] | [-2.41667, -1.0625] | 0.125 | 4/0/0 | 27/21/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_0.50 | 4 | 39 | 9 | 9 | 0 | 7.12927 | 8.6955 | -1.56623 | 0.828662 | [-2.88482, -0.247647] | [-2.10965, -0.790837] | 0.125 | 4/0/0 | 35/0/4 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 9 | 0 | 6.02353 | 7.21726 | -1.19373 | 0.707924 | [-2.32019, -0.0672614] | [-1.82854, -0.586346] | 0.125 | 4/0/0 | 35/9/4 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | ops_at_matched_utility_0.75 | 4 | 39 | 9 | 9 | 0 | 6.5625 | 10.2917 | -3.72917 | 2.59038 | [-7.85104, 0.392706] | [-5.60417, -1.125] | 0.25 | 3/1/0 | 23/16/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 9 | 0 | 5.33333 | 8.125 | -2.79167 | 2.13275 | [-6.18534, 0.60201] | [-4.45833, -1.10417] | 0.25 | 3/1/0 | 23/25/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_0.75 | 4 | 39 | 9 | 9 | 0 | 9.31647 | 11.5572 | -2.24074 | 1.71573 | [-4.97085, 0.489373] | [-3.68595, -0.65839] | 0.125 | 4/0/0 | 32/0/7 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 9 | 0 | 8.04474 | 9.7509 | -1.70617 | 1.41738 | [-3.96153, 0.549201] | [-2.85639, -0.555944] | 0.125 | 4/0/0 | 32/9/7 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | ops_at_matched_utility_1.00 | 4 | 39 | 9 | 9 | 0 | 7.77083 | 14.7083 | -6.9375 | 4.58125 | [-14.2273, 0.35229] | [-10.6667, -3.20833] | 0.125 | 4/0/0 | 29/9/1 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 9 | 0 | 6.35417 | 11.2083 | -4.85417 | 2.24472 | [-8.42602, -1.28231] | [-6.5, -2.875] | 0.125 | 4/0/0 | 29/18/1 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_1.00 | 4 | 39 | 9 | 9 | 0 | 9.93479 | 14.3256 | -4.39081 | 3.1339 | [-9.37754, 0.595916] | [-6.9421, -1.83953] | 0.125 | 4/0/0 | 35/0/4 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 9 | 0 | 8.57046 | 11.598 | -3.02757 | 1.55535 | [-5.50248, -0.552657] | [-4.21561, -1.72438] | 0.125 | 4/0/0 | 35/9/4 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | extract_sec | 4 | 48 | 0 | — | — | 7.08195 | 7.08195 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_coarse | index_build_sec | 4 | 48 | 0 | — | — | 0.00979336 | 9.22801e-05 | 0.00970108 | 0.00148452 | [0.00733888, 0.0120633] | [0.00840139, 0.0111006] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 5.56394e-05 | 5.21753e-05 | 3.46412e-06 | 1.15777e-05 | [-1.49585e-05, 2.18868e-05] | [-8.1047e-06, 1.12925e-05] | 0.625 | 1/0/3 | 16/0/32 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | schedule_sec | 4 | 48 | 0 | — | — | 0.0143645 | 0.000950611 | 0.0134139 | 0.0130345 | [-0.0073269, 0.0341547] | [0.00314549, 0.0236823] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | lean_verify_sec | 4 | 48 | 0 | — | — | 6.24635 | 7.80871 | -1.56237 | 1.59276 | [-4.0968, 0.972068] | [-3.11938, -0.577353] | 0.125 | 4/0/0 | 38/0/10 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | journal_sec | 4 | 48 | 0 | — | — | 0.103314 | 0.0522958 | 0.0510177 | 0.0940468 | [-0.0986318, 0.200667] | [-0.000428753, 0.144708] | 0.375 | 1/0/3 | 15/0/33 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.103314 | 0.0522958 | 0.0510177 | 0.0940468 | [-0.0986318, 0.200667] | [-0.000428753, 0.144708] | 0.375 | 1/0/3 | 15/0/33 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | total_e2e_sec | 4 | 48 | 0 | — | — | 13.456 | 14.9442 | -1.4882 | 1.50093 | [-3.87653, 0.900116] | [-2.943, -0.542019] | 0.125 | 4/0/0 | 37/0/11 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | total_e2e_sec_median | 4 | 48 | 0 | — | — | 12.8109 | 14.0731 | -1.26226 | 1.43475 | [-3.54526, 1.02074] | [-2.59292, -0.272491] | 0.125 | 4/0/0 | 37/0/11 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 20.2463 | 22.5415 | -2.29521 | 4.01441 | [-8.68303, 4.09262] | [-6.06495, 0.305857] | 0.5 | 2/0/2 | 37/0/11 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | cpu_sec | 4 | 48 | 0 | — | — | 12.5523 | 13.9523 | -1.40001 | 1.37651 | [-3.59034, 0.790316] | [-2.73999, -0.544693] | 0.125 | 4/0/0 | 37/0/11 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | lean_cpu_sec | 4 | 48 | 0 | — | — | 5.55861 | 6.97338 | -1.41477 | 1.39859 | [-3.64024, 0.810692] | [-2.79138, -0.550524] | 0.125 | 4/0/0 | 38/0/10 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | peak_rss_kb | 4 | 48 | 0 | — | — | 160835 | 160710 | 124.25 | 121.733 | [-69.4543, 317.954] | [23.8333, 224.667] | 0.125 | 0/0/4 | 1/40/7 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 669531 | 669493 | 38.0833 | 236.369 | [-338.033, 414.2] | [-128.167, 265.917] | 0.875 | 2/0/2 | 22/6/20 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | preprocess_sec | 4 | 48 | 0 | — | — | 32.5799 | 32.5646 | 0.0152242 | 0.00330935 | [0.00995826, 0.0204901] | [0.0124048, 0.0180436] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | cold_e2e_sec | 4 | 48 | 0 | — | — | 46.0358 | 47.5088 | -1.47298 | 1.50317 | [-3.86487, 0.918905] | [-2.92891, -0.523976] | 0.125 | 4/0/0 | 37/0/11 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 41.4724 | 42.7329 | -1.26051 | 1.43935 | [-3.55083, 1.02981] | [-2.47092, -0.180347] | 0.125 | 4/0/0 | 37/0/11 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 69.0284 | 70.6236 | -1.59521 | 2.4315 | [-5.46427, 2.27386] | [-3.85439, 0.480183] | 0.25 | 3/0/1 | 37/0/11 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | amortized_e2e_sec | 4 | 48 | 0 | — | — | 19.9719 | 21.4571 | -1.48516 | 1.50138 | [-3.87419, 0.903873] | [-2.94018, -0.538411] | 0.125 | 4/0/0 | 37/0/11 | NULL_OR_INCONCLUSIVE |
| F_01_inc_coarse | total_ops | 4 | 48 | 0 | — | — | 11.0625 | 13.8958 | -2.83333 | 3.15275 | [-7.85006, 2.18339] | [-5.85417, -0.916667] | 0.125 | 4/0/0 | 25/23/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.661789 | 0.509458 | 0.152331 | 0.121951 | [-0.0417206, 0.346382] | [0.047146, 0.257516] | 0.125 | 4/0/0 | 37/11/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_decl_fifo | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0.0828946 | 0.0901902 | -0.00729563 | 0.0466969 | [-0.0816008, 0.0670096] | [-0.0531335, 0.0312466] | 1 | 1/2/1 | 6/40/2 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0.340097 | 0.269345 | 0.0707528 | 0.0550018 | [-0.0167673, 0.158273] | [0.0251271, 0.116378] | 0.125 | 4/0/0 | 32/16/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.582273 | 0.473432 | 0.10884 | 0.0728483 | [-0.00707766, 0.224758] | [0.0483948, 0.169286] | 0.125 | 4/0/0 | 38/10/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | ops_at_matched_utility_0.50 | 4 | 42 | 6 | 6 | 0 | 5.20833 | 6.9375 | -1.72917 | 1.74983 | [-4.51354, 1.05521] | [-3.4375, -0.708333] | 0.125 | 4/0/0 | 17/25/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 6 | 0 | 4.5625 | 5.75 | -1.1875 | 0.688446 | [-2.28297, -0.0920283] | [-1.8125, -0.708333] | 0.125 | 4/0/0 | 17/31/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_0.50 | 4 | 42 | 6 | 6 | 0 | 8.00138 | 8.99743 | -0.996048 | 1.00273 | [-2.59161, 0.599517] | [-1.98565, -0.439994] | 0.125 | 4/0/0 | 26/0/16 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 6 | 0 | 7.19726 | 7.8814 | -0.684142 | 0.384252 | [-1.29557, -0.0727121] | [-1.04993, -0.439994] | 0.125 | 4/0/0 | 26/6/16 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | ops_at_matched_utility_0.75 | 4 | 42 | 6 | 6 | 0 | 6.79167 | 8.8125 | -2.02083 | 2.36328 | [-5.78133, 1.73966] | [-4.04167, 0] | 0.5 | 2/2/0 | 11/31/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 6 | 0 | 5.97917 | 7.4375 | -1.45833 | 1.76973 | [-4.27437, 1.3577] | [-2.91667, 0] | 0.5 | 2/2/0 | 11/37/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_0.75 | 4 | 42 | 6 | 6 | 0 | 9.94791 | 11.0304 | -1.08253 | 1.31196 | [-3.17015, 1.00509] | [-2.18224, 0.0171738] | 0.375 | 3/0/1 | 22/0/20 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 6 | 0 | 9.05684 | 9.81658 | -0.759735 | 0.920314 | [-2.22416, 0.70469] | [-1.53664, 0.0171738] | 0.375 | 3/0/1 | 22/6/20 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | ops_at_matched_utility_1.00 | 4 | 42 | 6 | 6 | 0 | 7.8125 | 12.3333 | -4.52083 | 5.28116 | [-12.9243, 3.88267] | [-9.45833, -0.916667] | 0.25 | 3/1/0 | 18/23/1 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 6 | 0 | 6.875 | 9.89583 | -3.02083 | 2.64083 | [-7.22298, 1.18131] | [-5.125, -0.916667] | 0.25 | 3/1/0 | 18/29/1 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_1.00 | 4 | 42 | 6 | 6 | 0 | 10.5096 | 13.3529 | -2.84331 | 3.74285 | [-8.79902, 3.1124] | [-6.47193, -0.468731] | 0.25 | 3/0/1 | 26/0/16 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 6 | 0 | 9.55593 | 11.3631 | -1.8072 | 1.80474 | [-4.67893, 1.06454] | [-3.3636, -0.468731] | 0.25 | 3/0/1 | 26/6/16 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | extract_sec | 4 | 48 | 0 | — | — | 7.08195 | 7.08195 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_decl_fifo | index_build_sec | 4 | 48 | 0 | — | — | 0.00979336 | 0.0109957 | -0.00120235 | 0.00239204 | [-0.00500862, 0.00260391] | [-0.0035232, 0.000259139] | 0.5 | 2/0/2 | 29/0/19 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 5.56394e-05 | 6.6775e-05 | -1.11356e-05 | 8.22452e-06 | [-2.42226e-05, 1.95147e-06] | [-1.7842e-05, -4.42913e-06] | 0.125 | 4/0/0 | 33/0/15 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | schedule_sec | 4 | 48 | 0 | — | — | 0.0143645 | 0.013517 | 0.000847474 | 0.00484161 | [-0.00685661, 0.00855156] | [-0.0028519, 0.00504334] | 0.75 | 2/0/2 | 14/0/34 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | lean_verify_sec | 4 | 48 | 0 | — | — | 6.24635 | 6.74056 | -0.494215 | 0.601417 | [-1.4512, 0.462773] | [-1.03991, -0.0166132] | 0.25 | 3/0/1 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | journal_sec | 4 | 48 | 0 | — | — | 0.103314 | 0.114289 | -0.0109757 | 0.0309556 | [-0.060233, 0.0382815] | [-0.0417986, 0.00525556] | 1 | 1/0/3 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.103314 | 0.114289 | -0.0109757 | 0.0309556 | [-0.060233, 0.0382815] | [-0.0417986, 0.00525556] | 1 | 1/0/3 | 23/0/25 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | total_e2e_sec | 4 | 48 | 0 | — | — | 13.456 | 13.9615 | -0.50556 | 0.579672 | [-1.42795, 0.416828] | [-1.03498, -0.0629102] | 0.25 | 3/0/1 | 30/0/18 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | total_e2e_sec_median | 4 | 48 | 0 | — | — | 12.8109 | 13.2049 | -0.394036 | 1.44036 | [-2.68596, 1.89789] | [-1.31403, 0.989055] | 0.625 | 3/0/1 | 30/0/18 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 20.2463 | 20.4872 | -0.240947 | 0.956415 | [-1.76282, 1.28092] | [-1.02969, 0.5478] | 0.75 | 2/0/2 | 30/0/18 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | cpu_sec | 4 | 48 | 0 | — | — | 12.5523 | 13.0433 | -0.491028 | 0.511986 | [-1.30571, 0.323656] | [-0.947874, -0.0918645] | 0.25 | 3/0/1 | 30/0/18 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | lean_cpu_sec | 4 | 48 | 0 | — | — | 5.55861 | 6.02137 | -0.462764 | 0.506743 | [-1.2691, 0.343577] | [-0.913597, -0.0505736] | 0.25 | 3/0/1 | 30/0/18 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | peak_rss_kb | 4 | 48 | 0 | — | — | 160835 | 160728 | 107 | 113.284 | [-73.2606, 287.261] | [10.6667, 203.333] | 0.25 | 0/1/3 | 1/44/3 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 669531 | 669526 | 5.08333 | 156.838 | [-244.481, 254.648] | [-97.8333, 154.417] | 1 | 3/0/1 | 26/5/17 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | preprocess_sec | 4 | 48 | 0 | — | — | 32.5799 | 32.5826 | -0.00270682 | 0.00528603 | [-0.0111181, 0.00570443] | [-0.00721352, 0.00119412] | 0.5 | 2/0/2 | 26/0/22 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | cold_e2e_sec | 4 | 48 | 0 | — | — | 46.0358 | 46.5441 | -0.508267 | 0.579342 | [-1.43013, 0.413595] | [-1.03485, -0.0645604] | 0.25 | 3/0/1 | 30/0/18 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 41.4724 | 41.8602 | -0.387839 | 0.82391 | [-1.69886, 0.923185] | [-1.13369, 0.279609] | 0.5 | 3/0/1 | 30/0/18 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 69.0284 | 69.5394 | -0.51095 | 0.769932 | [-1.73608, 0.714183] | [-1.11957, 0.24896] | 0.25 | 3/0/1 | 30/0/18 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | amortized_e2e_sec | 4 | 48 | 0 | — | — | 19.9719 | 20.478 | -0.506101 | 0.579602 | [-1.42838, 0.416175] | [-1.03496, -0.0632403] | 0.25 | 3/0/1 | 30/0/18 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_fifo | total_ops | 4 | 48 | 0 | — | — | 11.0625 | 12.0208 | -0.958333 | 0.817913 | [-2.25982, 0.343149] | [-1.72917, -0.229167] | 0.25 | 3/1/0 | 13/35/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.661789 | 0.509458 | 0.152331 | 0.121951 | [-0.0417206, 0.346382] | [0.047146, 0.257516] | 0.125 | 4/0/0 | 37/11/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_decl_priority | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0.0828946 | 0.0817589 | 0.00113568 | 0.0308047 | [-0.0478815, 0.0501528] | [-0.0265668, 0.0299738] | 1 | 1/2/1 | 6/41/1 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0.340097 | 0.251554 | 0.0885436 | 0.0839475 | [-0.0450357, 0.222123] | [0.0274766, 0.161692] | 0.125 | 4/0/0 | 32/16/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.582273 | 0.470462 | 0.11181 | 0.0733965 | [-0.00497996, 0.2286] | [0.0505519, 0.173068] | 0.125 | 4/0/0 | 38/10/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | ops_at_matched_utility_0.50 | 4 | 42 | 6 | 6 | 0 | 5.20833 | 6.9375 | -1.72917 | 1.74983 | [-4.51354, 1.05521] | [-3.4375, -0.708333] | 0.125 | 4/0/0 | 17/25/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 6 | 0 | 4.5625 | 5.75 | -1.1875 | 0.688446 | [-2.28297, -0.0920283] | [-1.8125, -0.708333] | 0.125 | 4/0/0 | 17/31/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_0.50 | 4 | 42 | 6 | 6 | 0 | 8.00138 | 8.92749 | -0.926109 | 0.722818 | [-2.07627, 0.224056] | [-1.59494, -0.440591] | 0.125 | 4/0/0 | 31/0/11 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 6 | 0 | 7.19726 | 7.87717 | -0.679911 | 0.282575 | [-1.12955, -0.230272] | [-0.919231, -0.440591] | 0.125 | 4/0/0 | 31/6/11 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | ops_at_matched_utility_0.75 | 4 | 42 | 6 | 6 | 0 | 6.79167 | 8.8125 | -2.02083 | 2.36328 | [-5.78133, 1.73966] | [-4.04167, 0] | 0.5 | 2/2/0 | 11/31/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 6 | 0 | 5.97917 | 7.4375 | -1.45833 | 1.76973 | [-4.27437, 1.3577] | [-2.91667, 0] | 0.5 | 2/2/0 | 11/37/0 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_0.75 | 4 | 42 | 6 | 6 | 0 | 9.94791 | 11.0363 | -1.08834 | 1.07009 | [-2.79109, 0.614406] | [-2.01495, -0.161733] | 0.125 | 4/0/0 | 25/0/17 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 6 | 0 | 9.05684 | 9.89136 | -0.83452 | 0.874663 | [-2.2263, 0.557264] | [-1.54329, -0.161733] | 0.125 | 4/0/0 | 25/6/17 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | ops_at_matched_utility_1.00 | 4 | 42 | 6 | 6 | 0 | 7.8125 | 12.3333 | -4.52083 | 5.28116 | [-12.9243, 3.88267] | [-9.45833, -0.916667] | 0.25 | 3/1/0 | 18/23/1 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 6 | 0 | 6.875 | 9.89583 | -3.02083 | 2.64083 | [-7.22298, 1.18131] | [-5.125, -0.916667] | 0.25 | 3/1/0 | 18/29/1 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_1.00 | 4 | 42 | 6 | 6 | 0 | 10.5096 | 13.433 | -2.92345 | 3.38598 | [-8.3113, 2.4644] | [-6.1661, -0.706406] | 0.125 | 4/0/0 | 30/0/12 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 6 | 0 | 9.55593 | 11.5056 | -1.94962 | 1.61826 | [-4.52464, 0.625393] | [-3.24461, -0.706406] | 0.125 | 4/0/0 | 30/6/12 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | extract_sec | 4 | 48 | 0 | — | — | 7.08195 | 7.08195 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| F_01_inc_decl_priority | index_build_sec | 4 | 48 | 0 | — | — | 0.00979336 | 0.0215995 | -0.0118062 | 0.020759 | [-0.0448383, 0.021226] | [-0.0325986, -0.000616717] | 0.25 | 3/0/1 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 5.56394e-05 | 7.6985e-05 | -2.13456e-05 | 1.72363e-05 | [-4.87724e-05, 6.0812e-06] | [-3.52512e-05, -4.5647e-06] | 0.25 | 3/0/1 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | schedule_sec | 4 | 48 | 0 | — | — | 0.0143645 | 0.015079 | -0.000714487 | 0.00305483 | [-0.0055754, 0.00414643] | [-0.00354768, 0.00137399] | 0.875 | 2/0/2 | 21/0/27 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | lean_verify_sec | 4 | 48 | 0 | — | — | 6.24635 | 6.84032 | -0.593967 | 0.58659 | [-1.52736, 0.339428] | [-1.07265, -0.141011] | 0.125 | 4/0/0 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | journal_sec | 4 | 48 | 0 | — | — | 0.103314 | 0.107482 | -0.00416842 | 0.0153751 | [-0.0286336, 0.0202967] | [-0.0193284, 0.0047188] | 1 | 1/0/3 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.103314 | 0.107482 | -0.00416842 | 0.0153751 | [-0.0286336, 0.0202967] | [-0.0193284, 0.0047188] | 1 | 1/0/3 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | total_e2e_sec | 4 | 48 | 0 | — | — | 13.456 | 14.0666 | -0.610681 | 0.617544 | [-1.59333, 0.371969] | [-1.12368, -0.140759] | 0.125 | 4/0/0 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | total_e2e_sec_median | 4 | 48 | 0 | — | — | 12.8109 | 13.3571 | -0.546196 | 0.522249 | [-1.37721, 0.284819] | [-0.991427, -0.100964] | 0.25 | 3/0/1 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 20.2463 | 21.0788 | -0.832498 | 2.40466 | [-4.65884, 2.99385] | [-3.13705, 0.666912] | 0.875 | 2/0/2 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | cpu_sec | 4 | 48 | 0 | — | — | 12.5523 | 13.1123 | -0.559942 | 0.569194 | [-1.46566, 0.345774] | [-1.0379, -0.128185] | 0.125 | 4/0/0 | 30/0/18 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | lean_cpu_sec | 4 | 48 | 0 | — | — | 5.55861 | 6.08183 | -0.523223 | 0.513004 | [-1.33953, 0.293081] | [-0.943819, -0.126684] | 0.125 | 4/0/0 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | peak_rss_kb | 4 | 48 | 0 | — | — | 160835 | 160778 | 56.8333 | 99.9517 | [-102.212, 215.879] | [0, 154.5] | 0.5 | 0/2/2 | 1/45/2 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 669531 | 669500 | 31.5833 | 182.895 | [-259.443, 322.61] | [-108.167, 182.25] | 0.75 | 2/0/2 | 23/8/17 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | preprocess_sec | 4 | 48 | 0 | — | — | 32.5799 | 32.5827 | -0.00279717 | 0.00462426 | [-0.0101554, 0.00456106] | [-0.00675235, 0.00115801] | 0.5 | 2/0/2 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | cold_e2e_sec | 4 | 48 | 0 | — | — | 46.0358 | 46.6493 | -0.613478 | 0.616018 | [-1.5937, 0.366744] | [-1.12241, -0.143234] | 0.125 | 4/0/0 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 41.4724 | 42.0493 | -0.576937 | 0.498903 | [-1.3708, 0.216929] | [-1.07861, -0.271997] | 0.125 | 4/0/0 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 69.0284 | 70.1505 | -1.12208 | 2.26348 | [-4.72378, 2.47962] | [-3.24776, 0.395884] | 0.5 | 2/0/2 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | amortized_e2e_sec | 4 | 48 | 0 | — | — | 19.9719 | 20.5832 | -0.61124 | 0.617236 | [-1.5934, 0.37092] | [-1.12342, -0.141254] | 0.125 | 4/0/0 | 31/0/17 | NULL_OR_INCONCLUSIVE |
| F_01_inc_decl_priority | total_ops | 4 | 48 | 0 | — | — | 11.0625 | 12.0208 | -0.958333 | 0.817913 | [-2.25982, 0.343149] | [-1.72917, -0.229167] | 0.25 | 3/1/0 | 13/35/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.661789 | 0.531038 | 0.130751 | 0.195664 | [-0.180594, 0.442097] | [0, 0.31045] | 0.5 | 2/2/0 | 22/26/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_conservative_reuse | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0.0828946 | 0.093639 | -0.0107445 | 0.0178401 | [-0.039132, 0.0176431] | [-0.0265668, 0.00219298] | 0.5 | 1/1/2 | 7/37/4 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0.340097 | 0.236722 | 0.103376 | 0.193074 | [-0.203848, 0.410599] | [-0.00111276, 0.294353] | 0.5 | 2/1/1 | 19/26/3 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.582273 | 0.449554 | 0.132719 | 0.216895 | [-0.21241, 0.477847] | [-0.0043904, 0.338188] | 0.5 | 2/0/2 | 24/22/2 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | ops_at_matched_utility_0.50 | 4 | 42 | 6 | 6 | 0 | 7.3125 | 8 | -0.6875 | 0.982191 | [-2.25038, 0.875385] | [-1.5625, 0] | 0.5 | 2/2/0 | 14/28/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 6 | 0 | 6.16667 | 6.8125 | -0.645833 | 0.986893 | [-2.2162, 0.924534] | [-1.5625, 0] | 0.5 | 2/2/0 | 14/34/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_0.50 | 4 | 42 | 6 | 6 | 0 | 9.4963 | 9.72096 | -0.224666 | 0.450263 | [-0.941135, 0.491803] | [-0.638545, 0.0905631] | 0.5 | 2/0/2 | 22/0/20 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 6 | 0 | 8.31441 | 8.53594 | -0.221533 | 0.438779 | [-0.919729, 0.476662] | [-0.638545, 0.0684573] | 0.5 | 2/0/2 | 22/6/20 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | ops_at_matched_utility_0.75 | 4 | 42 | 6 | 6 | 0 | 9.48611 | 11.2708 | -1.78472 | 2.21252 | [-5.30534, 1.73589] | [-3.56944, 0] | 0.5 | 2/2/0 | 21/21/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 6 | 0 | 8.0625 | 9.5625 | -1.5 | 1.76515 | [-4.30874, 1.30874] | [-3, 0] | 0.5 | 2/2/0 | 21/27/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_0.75 | 4 | 42 | 6 | 6 | 0 | 12.4 | 13.1592 | -0.75919 | 1.17818 | [-2.63393, 1.11555] | [-1.71405, 0.195673] | 0.5 | 2/0/2 | 28/0/14 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 6 | 0 | 10.8789 | 11.5148 | -0.635945 | 0.943253 | [-2.13687, 0.86498] | [-1.43657, 0.164674] | 0.5 | 2/0/2 | 28/6/14 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | ops_at_matched_utility_1.00 | 4 | 42 | 6 | 6 | 0 | 11.9028 | 14.6944 | -2.79167 | 4.09013 | [-9.29998, 3.71664] | [-6.5, 0] | 0.5 | 2/2/0 | 21/21/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 6 | 0 | 10.1875 | 12.4375 | -2.25 | 3.06866 | [-7.13292, 2.63292] | [-4.875, 0] | 0.5 | 2/2/0 | 21/27/0 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_1.00 | 4 | 42 | 6 | 6 | 0 | 13.8231 | 15.1526 | -1.3295 | 2.16811 | [-4.77945, 2.12045] | [-3.31798, 0.150352] | 0.5 | 2/0/2 | 28/0/14 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 6 | 0 | 12.1201 | 13.1877 | -1.06763 | 1.62874 | [-3.65933, 1.52406] | [-2.48536, 0.119009] | 0.5 | 2/0/2 | 28/6/14 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | extract_sec | 4 | 48 | 0 | — | — | 7.08195 | 7.08195 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_conservative_reuse | index_build_sec | 4 | 48 | 0 | — | — | 0.00979336 | 0.00923921 | 0.000554148 | 0.00133011 | [-0.00156236, 0.00267066] | [-0.000427017, 0.00171782] | 0.625 | 2/0/2 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 5.56394e-05 | 0.000102472 | -4.68326e-05 | 3.34697e-05 | [-0.00010009, 6.42521e-06] | [-6.94214e-05, -1.5305e-05] | 0.25 | 3/0/1 | 40/0/8 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | schedule_sec | 4 | 48 | 0 | — | — | 0.0143645 | 0.00206997 | 0.0122945 | 0.0128496 | [-0.008152, 0.0327411] | [0.00218955, 0.0223995] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | lean_verify_sec | 4 | 48 | 0 | — | — | 6.24635 | 6.97729 | -0.730942 | 1.78324 | [-3.56848, 2.1066] | [-2.51095, 0.225566] | 1 | 1/0/3 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | journal_sec | 4 | 48 | 0 | — | — | 0.103314 | 0.0475376 | 0.0557759 | 0.0887078 | [-0.0853779, 0.19693] | [0.00499052, 0.145106] | 0.125 | 0/0/4 | 13/0/35 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.103314 | 0.0475376 | 0.0557759 | 0.0887078 | [-0.0853779, 0.19693] | [0.00499052, 0.145106] | 0.125 | 0/0/4 | 13/0/35 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | total_e2e_sec | 4 | 48 | 0 | — | — | 13.456 | 14.1183 | -0.662351 | 1.69419 | [-3.35819, 2.03349] | [-2.35786, 0.265386] | 1 | 1/0/3 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | total_e2e_sec_median | 4 | 48 | 0 | — | — | 12.8109 | 13.5186 | -0.707696 | 1.61485 | [-3.27728, 1.86189] | [-2.25776, 0.420932] | 0.625 | 3/0/1 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 20.2463 | 22.417 | -2.17074 | 3.96188 | [-8.47497, 4.13349] | [-6.0041, 0.179417] | 0.5 | 2/0/2 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | cpu_sec | 4 | 48 | 0 | — | — | 12.5523 | 13.1873 | -0.634989 | 1.55752 | [-3.11335, 1.84337] | [-2.19908, 0.212391] | 1 | 1/0/3 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | lean_cpu_sec | 4 | 48 | 0 | — | — | 5.55861 | 6.23475 | -0.676145 | 1.56619 | [-3.16831, 1.81602] | [-2.24236, 0.148488] | 1 | 1/0/3 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | peak_rss_kb | 4 | 48 | 0 | — | — | 160835 | 160835 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_conservative_reuse | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 669531 | 669481 | 50.0833 | 198.723 | [-266.129, 366.296] | [-91.8333, 229.333] | 0.875 | 2/0/2 | 21/6/21 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | preprocess_sec | 4 | 48 | 0 | — | — | 32.5799 | 32.5691 | 0.0107417 | 0.00225133 | [0.00715935, 0.0143241] | [0.00886186, 0.0126216] | 0.125 | 0/0/4 | 0/0/48 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | cold_e2e_sec | 4 | 48 | 0 | — | — | 46.0358 | 46.6874 | -0.651609 | 1.69568 | [-3.34982, 2.0466] | [-2.34837, 0.277644] | 1 | 1/0/3 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 41.4724 | 42.0608 | -0.588431 | 1.76645 | [-3.39924, 2.22238] | [-2.36288, 0.62068] | 0.75 | 2/0/2 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 69.0284 | 70.0562 | -1.02775 | 3.0165 | [-5.82767, 3.77217] | [-4.06256, 0.695437] | 1 | 1/0/3 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | amortized_e2e_sec | 4 | 48 | 0 | — | — | 19.9719 | 20.6321 | -0.660203 | 1.69449 | [-3.35651, 2.03611] | [-2.35596, 0.267837] | 1 | 1/0/3 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| G_11_conservative_reuse | total_ops | 4 | 48 | 0 | — | — | 11.0625 | 12.6875 | -1.625 | 3.25 | [-6.79648, 3.54648] | [-4.875, 0] | 1 | 1/3/0 | 11/35/2 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.661789 | 0.558306 | 0.103483 | 0.206966 | [-0.225846, 0.432813] | [0, 0.31045] | 1 | 1/3/0 | 11/37/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_cas_history | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0.0828946 | 0.0980113 | -0.0151168 | 0.0179621 | [-0.0436985, 0.013465] | [-0.0302335, 0] | 0.5 | 0/2/2 | 1/42/5 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0.340097 | 0.245258 | 0.0948395 | 0.196307 | [-0.217529, 0.407208] | [-0.00473487, 0.29125] | 1 | 1/0/3 | 8/33/7 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.582273 | 0.467393 | 0.114879 | 0.225681 | [-0.24423, 0.473989] | [-0.00031979, 0.340202] | 0.375 | 3/0/1 | 14/31/3 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | ops_at_matched_utility_0.50 | 4 | 42 | 6 | 6 | 0 | 7.47917 | 7.64583 | -0.166667 | 0.333333 | [-0.697074, 0.363741] | [-0.5, 0] | 1 | 1/3/0 | 2/40/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 6 | 0 | 6.33333 | 6.45833 | -0.125 | 0.25 | [-0.522806, 0.272806] | [-0.375, 0] | 1 | 1/3/0 | 2/46/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_0.50 | 4 | 42 | 6 | 6 | 0 | 9.59163 | 9.54387 | 0.0477573 | 0.0648017 | [-0.0553566, 0.150871] | [-0.00946707, 0.0966564] | 0.25 | 1/0/3 | 20/0/22 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 6 | 0 | 8.40974 | 8.36691 | 0.0428283 | 0.0513067 | [-0.038812, 0.124469] | [-0.00250926, 0.0802179] | 0.25 | 1/0/3 | 20/6/22 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | ops_at_matched_utility_0.75 | 4 | 42 | 6 | 6 | 0 | 9.92361 | 11.0625 | -1.13889 | 2.27778 | [-4.76334, 2.48556] | [-3.41667, 0] | 1 | 1/3/0 | 9/33/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 6 | 0 | 8.5 | 9.35417 | -0.854167 | 1.70833 | [-3.57251, 1.86417] | [-2.5625, 0] | 1 | 1/3/0 | 9/39/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_0.75 | 4 | 42 | 6 | 6 | 0 | 12.6557 | 13.1246 | -0.468946 | 1.17608 | [-2.34035, 1.40246] | [-1.63733, 0.194116] | 0.875 | 2/0/2 | 23/0/19 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 6 | 0 | 11.1345 | 11.472 | -0.337463 | 0.895508 | [-1.76242, 1.08749] | [-1.228, 0.191571] | 0.875 | 2/0/2 | 23/6/19 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | ops_at_matched_utility_1.00 | 4 | 42 | 6 | 6 | 0 | 12.5278 | 14.6944 | -2.16667 | 4.33333 | [-9.06197, 4.72863] | [-6.5, 0] | 1 | 1/3/0 | 9/33/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 6 | 0 | 10.8125 | 12.4375 | -1.625 | 3.25 | [-6.79648, 3.54648] | [-4.875, 0] | 1 | 1/3/0 | 9/39/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_1.00 | 4 | 42 | 6 | 6 | 0 | 14.2019 | 15.2503 | -1.04834 | 2.24214 | [-4.61608, 2.5194] | [-3.27621, 0.160572] | 0.875 | 2/0/2 | 25/0/17 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 6 | 0 | 12.4989 | 13.2789 | -0.779994 | 1.68789 | [-3.4658, 1.90582] | [-2.45715, 0.146567] | 0.75 | 2/0/2 | 25/6/17 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | extract_sec | 4 | 48 | 0 | — | — | 7.08195 | 7.08195 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_cas_history | index_build_sec | 4 | 48 | 0 | — | — | 0.00979336 | 0.0101657 | -0.000372311 | 0.0010901 | [-0.00210691, 0.00136228] | [-0.00120947, 0.000521493] | 0.375 | 3/0/1 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 5.56394e-05 | 5.92478e-05 | -3.60841e-06 | 8.32977e-06 | [-1.68629e-05, 9.64611e-06] | [-1.01872e-05, 2.97035e-06] | 0.5 | 2/0/2 | 22/0/26 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | schedule_sec | 4 | 48 | 0 | — | — | 0.0143645 | 0.0021829 | 0.0121816 | 0.0126831 | [-0.00800005, 0.0323633] | [0.00216922, 0.022194] | 0.125 | 0/0/4 | 1/0/47 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | lean_verify_sec | 4 | 48 | 0 | — | — | 6.24635 | 7.03817 | -0.791823 | 1.70454 | [-3.50412, 1.92048] | [-2.47685, 0.153095] | 0.75 | 2/0/2 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | journal_sec | 4 | 48 | 0 | — | — | 0.103314 | 0.0541576 | 0.0491559 | 0.0922282 | [-0.0975997, 0.195912] | [-0.00144594, 0.140347] | 0.5 | 2/0/2 | 19/0/29 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.103314 | 0.0541576 | 0.0491559 | 0.0922282 | [-0.0975997, 0.195912] | [-0.00144594, 0.140347] | 0.5 | 2/0/2 | 19/0/29 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | total_e2e_sec | 4 | 48 | 0 | — | — | 13.456 | 14.1868 | -0.730859 | 1.61049 | [-3.2935, 1.83179] | [-2.32505, 0.161891] | 0.875 | 2/0/2 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | total_e2e_sec_median | 4 | 48 | 0 | — | — | 12.8109 | 13.6899 | -0.879057 | 1.84602 | [-3.81649, 2.05838] | [-2.3585, 0.547473] | 0.5 | 2/0/2 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 20.2463 | 22.1205 | -1.87418 | 4.23127 | [-8.60708, 4.85872] | [-6.01486, 0.648359] | 0.75 | 2/0/2 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | cpu_sec | 4 | 48 | 0 | — | — | 12.5523 | 13.2334 | -0.681047 | 1.504 | [-3.07425, 1.71215] | [-2.17146, 0.150409] | 0.875 | 2/0/2 | 24/0/24 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | lean_cpu_sec | 4 | 48 | 0 | — | — | 5.55861 | 6.2636 | -0.704988 | 1.52695 | [-3.13471, 1.72474] | [-2.21579, 0.139033] | 0.75 | 2/0/2 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | peak_rss_kb | 4 | 48 | 0 | — | — | 160835 | 160744 | 91 | 118.22 | [-97.1136, 279.114] | [-10.6667, 192.667] | 0.5 | 1/1/2 | 1/45/2 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 669531 | 669532 | -1.16667 | 80.313 | [-128.963, 126.629] | [-67.1667, 60.6667] | 1 | 2/0/2 | 22/5/21 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | preprocess_sec | 4 | 48 | 0 | — | — | 32.5799 | 32.5699 | 0.0099226 | 0.00238141 | [0.00613324, 0.013712] | [0.00786041, 0.0119848] | 0.125 | 0/0/4 | 2/0/46 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | cold_e2e_sec | 4 | 48 | 0 | — | — | 46.0358 | 46.7568 | -0.720936 | 1.61175 | [-3.28559, 1.84372] | [-2.31618, 0.171802] | 0.875 | 2/0/2 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 41.4724 | 42.0459 | -0.573546 | 1.49518 | [-2.95271, 1.80562] | [-2.06026, 0.335562] | 0.875 | 2/0/2 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 69.0284 | 70.0384 | -1.00996 | 2.81461 | [-5.48864, 3.46871] | [-3.65747, 0.894089] | 0.75 | 2/0/2 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | amortized_e2e_sec | 4 | 48 | 0 | — | — | 19.9719 | 20.7008 | -0.728874 | 1.61074 | [-3.29192, 1.83417] | [-2.32328, 0.163873] | 0.875 | 2/0/2 | 27/0/21 | NULL_OR_INCONCLUSIVE |
| G_11_no_cas_history | total_ops | 4 | 48 | 0 | — | — | 11.0625 | 12.6875 | -1.625 | 3.25 | [-6.79648, 3.54648] | [-4.875, 0] | 1 | 1/3/0 | 9/39/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | normalized_utility_u_tilde | 4 | 48 | 0 | — | — | 0.661789 | 0.65347 | 0.00831882 | 0.0166376 | [-0.0181554, 0.034793] | [0, 0.0249565] | 1 | 1/3/0 | 11/37/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | fixed_wall_u_tilde_2s | 4 | 48 | 0 | — | — | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_quarantine | fixed_wall_u_tilde_4s | 4 | 48 | 0 | — | — | 0.0828946 | 0.104674 | -0.0217794 | 0.0335977 | [-0.0752408, 0.031682] | [-0.0531335, 0] | 0.5 | 0/2/2 | 2/40/6 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | fixed_wall_u_tilde_8s | 4 | 48 | 0 | — | — | 0.340097 | 0.321972 | 0.0181256 | 0.0274442 | [-0.0255442, 0.0617954] | [-0.00168043, 0.0420939] | 0.5 | 2/0/2 | 10/35/3 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | fixed_wall_u_tilde_16s | 4 | 48 | 0 | — | — | 0.582273 | 0.575285 | 0.00698724 | 0.0133407 | [-0.0142408, 0.0282152] | [-0.000681199, 0.0201432] | 0.5 | 2/1/1 | 10/33/5 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | ops_at_matched_utility_0.50 | 4 | 45 | 3 | 3 | 0 | 7.15278 | 7.19444 | -0.0416667 | 0.0833333 | [-0.174269, 0.0909353] | [-0.125, 0] | 1 | 1/3/0 | 2/43/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | ops_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 3 | 0 | 6.5 | 6.54167 | -0.0416667 | 0.0833333 | [-0.174269, 0.0909353] | [-0.125, 0] | 1 | 1/3/0 | 2/46/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_0.50 | 4 | 45 | 3 | 3 | 0 | 9.70131 | 9.58295 | 0.118361 | 0.103784 | [-0.0467837, 0.283505] | [0.0159985, 0.176033] | 0.25 | 1/0/3 | 19/0/26 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_0.50_complete_grid | 4 | 48 | 0 | 3 | 0 | 8.96502 | 8.85655 | 0.108475 | 0.100563 | [-0.0515422, 0.268493] | [0.0159985, 0.176033] | 0.25 | 1/0/3 | 19/3/26 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | ops_at_matched_utility_0.75 | 4 | 45 | 3 | 3 | 0 | 9.34028 | 9.44444 | -0.104167 | 0.208333 | [-0.435671, 0.227338] | [-0.3125, 0] | 1 | 1/3/0 | 5/40/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | ops_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 3 | 0 | 8.5 | 8.60417 | -0.104167 | 0.208333 | [-0.435671, 0.227338] | [-0.3125, 0] | 1 | 1/3/0 | 5/43/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_0.75 | 4 | 45 | 3 | 3 | 0 | 12.3343 | 12.2235 | 0.110844 | 0.0871569 | [-0.027842, 0.24953] | [0.0258302, 0.177759] | 0.25 | 1/0/3 | 18/0/27 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_0.75_complete_grid | 4 | 48 | 0 | 3 | 0 | 11.4095 | 11.3071 | 0.102383 | 0.0856104 | [-0.0338423, 0.238608] | [0.0226128, 0.172515] | 0.25 | 1/0/3 | 18/3/27 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | ops_at_matched_utility_1.00 | 4 | 45 | 3 | 3 | 0 | 11.9028 | 11.9653 | -0.0625 | 0.125 | [-0.261403, 0.136403] | [-0.1875, 0] | 1 | 1/3/0 | 2/43/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | ops_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 3 | 0 | 10.7708 | 10.8333 | -0.0625 | 0.125 | [-0.261403, 0.136403] | [-0.1875, 0] | 1 | 1/3/0 | 2/46/0 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_1.00 | 4 | 45 | 3 | 3 | 0 | 13.8706 | 13.7729 | 0.0976998 | 0.120787 | [-0.0944997, 0.289899] | [-0.0236241, 0.187217] | 0.25 | 1/0/3 | 18/0/27 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | e2e_wall_sec_at_matched_utility_1.00_complete_grid | 4 | 48 | 0 | 3 | 0 | 12.7658 | 12.6762 | 0.0895374 | 0.118912 | [-0.0996775, 0.278752] | [-0.0241703, 0.179601] | 0.25 | 1/0/3 | 18/3/27 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | extract_sec | 4 | 48 | 0 | — | — | 7.08195 | 7.08195 | 0 | 0 | [0, 0] | [0, 0] | 1 | 0/4/0 | 0/48/0 | TIE |
| G_11_no_quarantine | index_build_sec | 4 | 48 | 0 | — | — | 0.00979336 | 0.0107179 | -0.000924515 | 0.00160035 | [-0.00347104, 0.00162201] | [-0.00230211, 0.000453077] | 0.5 | 2/0/2 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | invalidate_or_scan_sec | 4 | 48 | 0 | — | — | 5.56394e-05 | 6.05682e-05 | -4.92878e-06 | 4.8624e-06 | [-1.2666e-05, 2.80838e-06] | [-9.19981e-06, -7.71277e-07] | 0.25 | 3/0/1 | 25/0/23 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | schedule_sec | 4 | 48 | 0 | — | — | 0.0143645 | 0.0112669 | 0.00309758 | 0.00715012 | [-0.00827986, 0.014475] | [-0.00074009, 0.0102417] | 0.875 | 2/0/2 | 19/0/29 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | lean_verify_sec | 4 | 48 | 0 | — | — | 6.24635 | 6.05525 | 0.191096 | 0.272901 | [-0.24315, 0.625342] | [-0.00780506, 0.439301] | 0.375 | 1/0/3 | 17/0/31 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | journal_sec | 4 | 48 | 0 | — | — | 0.103314 | 0.101752 | 0.00156167 | 0.00197971 | [-0.0015885, 0.00471183] | [0.000320216, 0.00354492] | 0.125 | 0/0/4 | 19/0/29 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | in_memory_publish_sec | 4 | 48 | 0 | — | — | 0.103314 | 0.101752 | 0.00156167 | 0.00197971 | [-0.0015885, 0.00471183] | [0.000320216, 0.00354492] | 0.125 | 0/0/4 | 19/0/29 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | total_e2e_sec | 4 | 48 | 0 | — | — | 13.456 | 13.2611 | 0.194812 | 0.27675 | [-0.24556, 0.635183] | [-0.0048814, 0.448465] | 0.25 | 1/0/3 | 18/0/30 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | total_e2e_sec_median | 4 | 48 | 0 | — | — | 12.8109 | 13.0044 | -0.193546 | 0.503519 | [-0.994757, 0.607665] | [-0.51636, 0.283263] | 0.625 | 3/0/1 | 18/0/30 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | total_e2e_sec_p95 | 4 | 48 | 0 | — | — | 20.2463 | 19.9623 | 0.283982 | 0.270555 | [-0.146531, 0.714494] | [0.0225316, 0.455772] | 0.25 | 1/0/3 | 18/0/30 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | cpu_sec | 4 | 48 | 0 | — | — | 12.5523 | 12.3758 | 0.176525 | 0.25139 | [-0.223493, 0.576543] | [-0.00638038, 0.399822] | 0.375 | 1/0/3 | 18/0/30 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | lean_cpu_sec | 4 | 48 | 0 | — | — | 5.55861 | 5.40011 | 0.158501 | 0.235067 | [-0.215543, 0.532545] | [-0.0121975, 0.367286] | 0.375 | 1/0/3 | 20/0/28 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | peak_rss_kb | 4 | 48 | 0 | — | — | 160835 | 160733 | 101.667 | 133.049 | [-110.044, 313.378] | [-10.6667, 214] | 0.5 | 1/1/2 | 1/44/3 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | lean_peak_rss_kb | 4 | 48 | 0 | — | — | 669531 | 669669 | -137.667 | 240.183 | [-519.851, 244.518] | [-377, 34.5] | 0.375 | 3/0/1 | 32/6/10 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | preprocess_sec | 4 | 48 | 0 | — | — | 32.5799 | 32.5804 | -0.00049903 | 0.00433533 | [-0.0073975, 0.00639944] | [-0.00394027, 0.00285665] | 0.875 | 2/0/2 | 19/0/29 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | cold_e2e_sec | 4 | 48 | 0 | — | — | 46.0358 | 45.8415 | 0.194313 | 0.273072 | [-0.240206, 0.628831] | [-0.00436218, 0.445273] | 0.25 | 1/0/3 | 18/0/30 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | cold_e2e_sec_median | 4 | 48 | 0 | — | — | 41.4724 | 41.2973 | 0.175072 | 0.22329 | [-0.180232, 0.530376] | [-0.0140297, 0.364174] | 0.375 | 1/0/3 | 18/0/30 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | cold_e2e_sec_p95 | 4 | 48 | 0 | — | — | 69.0284 | 68.521 | 0.507424 | 0.17137 | [0.234735, 0.780112] | [0.382283, 0.666432] | 0.125 | 0/0/4 | 18/0/30 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | amortized_e2e_sec | 4 | 48 | 0 | — | — | 19.9719 | 19.7772 | 0.194712 | 0.276013 | [-0.244486, 0.63391] | [-0.00477756, 0.447826] | 0.25 | 1/0/3 | 18/0/30 | NULL_OR_INCONCLUSIVE |
| G_11_no_quarantine | total_ops | 4 | 48 | 0 | — | — | 11.0625 | 10.9583 | 0.104167 | 0.208333 | [-0.227338, 0.435671] | [0, 0.3125] | 1 | 0/3/1 | 1/44/3 | NULL_OR_INCONCLUSIVE |

## Operations and resources across all K budgets

One operation is one attempted pinned Lean 4.15.0 declaration check, including failures. Cache restorations cost zero checks. Demand counts all checks outside the E1 and E2 completeness drains, including blind work for structural controls. At each edit, combined jobs sum those blocked by prerequisites, ready but unstarted, and quarantined. Each arm starts with its own E0 state. Arm positions rotate in a cyclic Latin square. After all oracle workers exit, one worker measures extraction serially across layouts before comparators start. Reported elapsed time adds the measured extraction cost to each arm at each edit. The single-worker audit remeasures extraction in isolation. `journal_sec` and `in_memory_publish_sec` are identical measurements of in-memory publication, delivery and trace creation, counted once. Durable checkpoint persistence occurs after the cell, outside arm timers. Resource pairs are median / p95. Times are in seconds and RSS in KiB. The worker’s own high-water mark `peak_rss_kb` can reflect earlier activity. `lean_cpu_sec` and `lean_peak_rss_kb` give the summed CPU time and maximum child RSS across that arm’s verification invocations, or zero if none ran. Warm elapsed time starts at the edit. Cold adds measured E0 preparation and amortized adds one fifth of E0 for the five-budget scenario. Cold oracle work is excluded.

| Population | Arm | Cells | Ops | Demand | Drain | Failed | Blocked | Unstarted | Quarantined | Combined | CAS hits |
|---|---|---|---|---|---|---|---|---|---|---|---|
| overall | M3_full_wipe | 180 | 5174 | 5174 | 0 | 27 | 5053 | 5428 | 45 | 10526 | 0 |
| overall | F_01_inc_coarse | 180 | 4665 | 4665 | 0 | 30 | 4052 | 5056 | 45 | 9153 | 0 |
| overall | Flat-CAS | 180 | 3777 | 3307 | 470 | 21 | 3406 | 4118 | 45 | 7569 | 605 |
| overall | F_01_inc_decl_fifo | 180 | 3900 | 3900 | 0 | 36 | 2697 | 4679 | 45 | 7421 | 605 |
| overall | F_01_inc_decl_priority | 180 | 3901 | 3901 | 0 | 36 | 2140 | 5243 | 45 | 7428 | 605 |
| overall | Lazy_demand_only | 180 | 3744 | 2853 | 891 | 21 | 3406 | 4186 | 45 | 7637 | 605 |
| overall | G_11_formal | 180 | 3777 | 3307 | 470 | 21 | 3406 | 4118 | 45 | 7569 | 605 |
| overall | G_11_conservative_reuse | 180 | 4531 | 3828 | 703 | 15 | 5086 | 4228 | 45 | 9359 | 0 |
| overall | G_11_no_cas_history | 180 | 3976 | 3441 | 535 | 21 | 3628 | 4302 | 45 | 7975 | 0 |
| overall | G_11_no_quarantine | 180 | 3784 | 3315 | 469 | 50 | 3661 | 3896 | 0 | 7557 | 605 |
| historical | M3_full_wipe | 60 | 1776 | 1776 | 0 | 0 | 1872 | 1632 | 0 | 3504 | 0 |
| historical | F_01_inc_coarse | 60 | 1665 | 1665 | 0 | 0 | 1502 | 1625 | 0 | 3127 | 0 |
| historical | Flat-CAS | 60 | 1474 | 1280 | 194 | 0 | 1498 | 1498 | 0 | 2996 | 0 |
| historical | F_01_inc_decl_fifo | 60 | 1517 | 1517 | 0 | 0 | 1299 | 1678 | 0 | 2977 | 0 |
| historical | F_01_inc_decl_priority | 60 | 1517 | 1517 | 0 | 0 | 1035 | 1942 | 0 | 2977 | 0 |
| historical | Lazy_demand_only | 60 | 1468 | 1102 | 366 | 0 | 1498 | 1509 | 0 | 3007 | 0 |
| historical | G_11_formal | 60 | 1474 | 1280 | 194 | 0 | 1498 | 1498 | 0 | 2996 | 0 |
| historical | G_11_conservative_reuse | 60 | 1619 | 1351 | 268 | 0 | 1644 | 1539 | 0 | 3183 | 0 |
| historical | G_11_no_cas_history | 60 | 1474 | 1280 | 194 | 0 | 1498 | 1498 | 0 | 2996 | 0 |
| historical | G_11_no_quarantine | 60 | 1474 | 1280 | 194 | 0 | 1498 | 1498 | 0 | 2996 | 0 |
| interventional | M3_full_wipe | 60 | 1665 | 1665 | 0 | 18 | 1733 | 1727 | 15 | 3475 | 0 |
| interventional | F_01_inc_coarse | 60 | 1549 | 1549 | 0 | 21 | 1398 | 1856 | 15 | 3269 | 0 |
| interventional | Flat-CAS | 60 | 1126 | 1004 | 122 | 16 | 995 | 1248 | 15 | 2258 | 0 |
| interventional | F_01_inc_decl_fifo | 60 | 1160 | 1160 | 0 | 27 | 625 | 1544 | 15 | 2184 | 0 |
| interventional | F_01_inc_decl_priority | 60 | 1161 | 1161 | 0 | 27 | 446 | 1730 | 15 | 2191 | 0 |
| interventional | Lazy_demand_only | 60 | 1108 | 878 | 230 | 16 | 995 | 1285 | 15 | 2295 | 0 |
| interventional | G_11_formal | 60 | 1126 | 1004 | 122 | 16 | 995 | 1248 | 15 | 2258 | 0 |
| interventional | G_11_conservative_reuse | 60 | 1519 | 1303 | 216 | 10 | 1975 | 1355 | 15 | 3345 | 0 |
| interventional | G_11_no_cas_history | 60 | 1126 | 1004 | 122 | 16 | 995 | 1248 | 15 | 2258 | 0 |
| interventional | G_11_no_quarantine | 60 | 1132 | 1011 | 121 | 27 | 1023 | 1230 | 0 | 2253 | 0 |
| constructed | M3_full_wipe | 60 | 1733 | 1733 | 0 | 9 | 1448 | 2069 | 30 | 3547 | 0 |
| constructed | F_01_inc_coarse | 60 | 1451 | 1451 | 0 | 9 | 1152 | 1575 | 30 | 2757 | 0 |
| constructed | Flat-CAS | 60 | 1177 | 1023 | 154 | 5 | 913 | 1372 | 30 | 2315 | 605 |
| constructed | F_01_inc_decl_fifo | 60 | 1223 | 1223 | 0 | 9 | 773 | 1457 | 30 | 2260 | 605 |
| constructed | F_01_inc_decl_priority | 60 | 1223 | 1223 | 0 | 9 | 659 | 1571 | 30 | 2260 | 605 |
| constructed | Lazy_demand_only | 60 | 1168 | 873 | 295 | 5 | 913 | 1392 | 30 | 2335 | 605 |
| constructed | G_11_formal | 60 | 1177 | 1023 | 154 | 5 | 913 | 1372 | 30 | 2315 | 605 |
| constructed | G_11_conservative_reuse | 60 | 1393 | 1174 | 219 | 5 | 1467 | 1334 | 30 | 2831 | 0 |
| constructed | G_11_no_cas_history | 60 | 1376 | 1157 | 219 | 5 | 1135 | 1556 | 30 | 2721 | 0 |
| constructed | G_11_no_quarantine | 60 | 1178 | 1024 | 154 | 23 | 1140 | 1168 | 0 | 2308 | 605 |

| Population | Arm | extract_sec | index_build_sec | invalidate_or_scan_sec | schedule_sec | lean_verify_sec | journal_sec | in_memory_publish_sec | total_e2e_sec | cpu_sec | lean_cpu_sec | peak_rss_kb | lean_peak_rss_kb | preprocess_sec | cold_e2e_sec | amortized_e2e_sec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overall | M3_full_wipe | 11.458 / 61.0662 | 8.85215e-05 / 0.000193864 | 9.00053e-06 / 1.73222e-05 | 0.00111587 / 0.0065212 | 16.3539 / 141.09 | 0.0158241 / 0.536417 | 0.0158241 / 0.536417 | 26.9919 / 181.838 | 25.2561 / 168.243 | 14.6167 / 129.31 | 160892 / 182452 | 859198 / 1.77022e+06 | 49.3031 / 348.015 | 79.1755 / 468.762 | 38.9762 / 232.723 |
| overall | F_01_inc_coarse | 11.458 / 61.0662 | 8.4468e-05 / 0.000198397 | 5.47365e-05 / 0.000113194 | 0.00109232 / 0.00509689 | 15.7604 / 150.707 | 0.0355743 / 0.44878 | 0.0355743 / 0.44878 | 27.3826 / 177.284 | 25.5448 / 164.291 | 14.226 / 138.032 | 160892 / 182452 | 859284 / 1.76998e+06 | 49.3031 / 348.015 | 78.7983 / 463.519 | 37.2513 / 251.454 |
| overall | Flat-CAS | 11.458 / 61.0662 | 0.00010414 / 0.000202437 | 0.0113742 / 0.0360249 | 0.012772 / 0.0479849 | 13.5731 / 109.76 | 0.0631696 / 0.470362 | 0.0631696 / 0.470362 | 24.0052 / 147.777 | 22.4091 / 136.909 | 12.1988 / 98.8229 | 160892 / 182416 | 859708 / 1.77007e+06 | 49.3233 / 348.04 | 76.5168 / 468.729 | 35.4213 / 218.903 |
| overall | F_01_inc_decl_fifo | 11.458 / 61.0662 | 0.0101474 / 0.0282392 | 5.15885e-05 / 0.000137671 | 0.0130577 / 0.0418063 | 14.1522 / 111.538 | 0.0578435 / 0.511885 | 0.0578435 / 0.511885 | 25.2427 / 152.498 | 23.4788 / 141.517 | 12.8754 / 100.822 | 161020 / 182419 | 859620 / 1.77017e+06 | 49.317 / 348.036 | 75.3915 / 452.977 | 34.7052 / 234.533 |
| overall | F_01_inc_decl_priority | 11.458 / 61.0662 | 0.0117699 / 0.0300656 | 5.44e-05 / 0.000152956 | 0.0132325 / 0.0432274 | 13.7148 / 110.383 | 0.0574513 / 0.528837 | 0.0574513 / 0.528837 | 24.8768 / 151.712 | 23.1567 / 140.383 | 12.5429 / 100.984 | 161148 / 182452 | 859728 / 1.77021e+06 | 49.3155 / 348.036 | 75.5284 / 451.614 | 35.2183 / 234.893 |
| overall | Lazy_demand_only | 11.458 / 61.0662 | 0.0106863 / 0.02925 | 4.89565e-05 / 0.000144359 | 0.0125981 / 0.0461758 | 13.8092 / 106.757 | 0.0596964 / 0.497825 | 0.0596964 / 0.497825 | 23.9102 / 151.751 | 22.3708 / 140.833 | 12.4806 / 97.7347 | 161148 / 182452 | 859542 / 1.77002e+06 | 49.3169 / 348.037 | 76.0755 / 451.599 | 34.7058 / 234.372 |
| overall | G_11_formal | 11.458 / 61.0662 | 0.0107455 / 0.0292026 | 4.87395e-05 / 0.00014281 | 0.0133556 / 0.0478505 | 13.3858 / 107.073 | 0.0618666 / 0.510622 | 0.0618666 / 0.510622 | 24.1107 / 151.214 | 22.3255 / 140.362 | 12.0972 / 97.1558 | 161148 / 182821 | 859630 / 1.77014e+06 | 49.3142 / 348.041 | 76.1 / 451.978 | 35.3126 / 233.304 |
| overall | G_11_conservative_reuse | 11.458 / 61.0662 | 0.0110794 / 0.0262508 | 0.00011058 / 0.000272977 | 0.00218592 / 0.0132799 | 15.4237 / 130.565 | 0.0332165 / 0.435154 | 0.0332165 / 0.435154 | 26.3674 / 179.355 | 24.5805 / 166.337 | 13.9463 / 119.092 | 161148 / 182821 | 859104 / 1.77016e+06 | 49.3088 / 348.022 | 78.0192 / 460.662 | 36.8519 / 235.181 |
| overall | G_11_no_cas_history | 11.458 / 61.0662 | 0.0102915 / 0.029362 | 5.11085e-05 / 0.000146138 | 0.00205036 / 0.00796179 | 14.6856 / 109.811 | 0.0590549 / 0.422361 | 0.0590549 / 0.422361 | 24.6576 / 152.407 | 22.9993 / 141.043 | 13.3762 / 100.576 | 161148 / 183448 | 859668 / 1.77009e+06 | 49.3071 / 348.022 | 75.9067 / 464.319 | 35.2277 / 232.577 |
| overall | G_11_no_quarantine | 11.458 / 61.0662 | 0.010203 / 0.0307731 | 5.166e-05 / 0.000188501 | 0.0124304 / 0.0403065 | 13.069 / 116.048 | 0.0596562 / 0.500517 | 0.0596562 / 0.500517 | 24.2867 / 158.946 | 22.6461 / 147.531 | 11.7226 / 106.402 | 161148 / 183448 | 859572 / 1.77001e+06 | 49.3194 / 348.036 | 76.7856 / 466.221 | 34.554 / 220.705 |
| historical | M3_full_wipe | 18.4507 / 97.3618 | 9.5867e-05 / 0.000249454 | 7.56845e-06 / 2.06908e-05 | 0.00114946 / 0.00689123 | 40.5056 / 241.116 | 0.0201147 / 0.838387 | 0.0201147 / 0.838387 | 63.9697 / 283.618 | 59.4009 / 262.511 | 36.7637 / 220.997 | 170450 / 183691 | 1.33397e+06 / 1.77035e+06 | 134.787 / 557.948 | 190.85 / 730.16 | 88.1739 / 351.057 |
| historical | F_01_inc_coarse | 18.4507 / 97.3618 | 8.88365e-05 / 0.000253018 | 3.91675e-05 / 9.09282e-05 | 0.00117236 / 0.00483393 | 41.089 / 205.534 | 0.0421944 / 0.812561 | 0.0421944 / 0.812561 | 64.8062 / 251.634 | 60.1308 / 233.074 | 37.1756 / 186.969 | 170574 / 183811 | 1.3344e+06 / 1.77026e+06 | 134.787 / 557.948 | 193.772 / 707.053 | 88.2228 / 360.169 |
| historical | Flat-CAS | 18.4507 / 97.3618 | 0.000113944 / 0.00022691 | 0.0171246 / 0.0553966 | 0.0184256 / 0.0544749 | 40.5948 / 171.994 | 0.0693913 / 0.711881 | 0.0693913 / 0.711881 | 63.9651 / 225.615 | 59.3496 / 208.737 | 36.7464 / 157.486 | 170486 / 183464 | 1.33424e+06 / 1.77027e+06 | 134.82 / 558.006 | 195.901 / 704.68 | 92.5958 / 300.959 |
| historical | F_01_inc_decl_fifo | 18.4507 / 97.3618 | 0.0149924 / 0.033531 | 4.44005e-05 / 0.000126908 | 0.0195752 / 0.0482567 | 40.3236 / 195.867 | 0.0556616 / 0.740618 | 0.0556616 / 0.740618 | 64.4962 / 264.4 | 59.9494 / 245.048 | 36.8587 / 176.434 | 170090 / 183464 | 1.33436e+06 / 1.7703e+06 | 134.817 / 557.988 | 192.568 / 697.852 | 90.2397 / 310.71 |
| historical | F_01_inc_decl_priority | 18.4507 / 97.3618 | 0.0148898 / 0.0357623 | 4.37705e-05 / 0.000137433 | 0.0205491 / 0.0765631 | 39.5549 / 199.344 | 0.0545994 / 0.743777 | 0.0545994 / 0.743777 | 64.6041 / 266.38 | 59.9385 / 246.865 | 36.1978 / 179.611 | 169904 / 183464 | 1.3342e+06 / 1.77035e+06 | 134.841 / 557.99 | 192.953 / 696.732 | 89.2695 / 311 |
| historical | Lazy_demand_only | 18.4507 / 97.3618 | 0.0158564 / 0.0353799 | 4.58705e-05 / 0.000100295 | 0.0163572 / 0.0525749 | 40.2402 / 196.311 | 0.0576093 / 0.80545 | 0.0576093 / 0.80545 | 64.8407 / 270.694 | 60.2002 / 250.549 | 36.7805 / 179.892 | 171084 / 183489 | 1.3342e+06 / 1.7703e+06 | 134.825 / 558 | 194.023 / 698.353 | 92.5279 / 327.537 |
| historical | G_11_formal | 18.4507 / 97.3618 | 0.0150938 / 0.0324654 | 4.1002e-05 / 0.000118777 | 0.018153 / 0.0551759 | 40.5651 / 197.954 | 0.0717572 / 0.821976 | 0.0717572 / 0.821976 | 66.0205 / 258.784 | 61.3363 / 239.617 | 36.9768 / 181.236 | 171084 / 183490 | 1.33442e+06 / 1.77027e+06 | 134.827 / 557.995 | 192.655 / 698.376 | 92.0038 / 330.492 |
| historical | G_11_conservative_reuse | 18.4507 / 97.3618 | 0.0139623 / 0.0335375 | 9.06125e-05 / 0.000215846 | 0.0022998 / 0.0133976 | 41.9096 / 213.248 | 0.0615858 / 0.789181 | 0.0615858 / 0.789181 | 64.5505 / 272.768 | 59.9423 / 252.678 | 37.8712 / 193.768 | 170494 / 183490 | 1.33417e+06 / 1.77026e+06 | 134.797 / 557.96 | 194.128 / 723.721 | 95.3969 / 377.166 |
| historical | G_11_no_cas_history | 18.4507 / 97.3618 | 0.0160049 / 0.0304246 | 4.17715e-05 / 0.000111011 | 0.00247473 / 0.00835329 | 41.074 / 189.987 | 0.0674035 / 0.786163 | 0.0674035 / 0.786163 | 66.9647 / 250.947 | 62.2001 / 232.401 | 37.195 / 173.552 | 171084 / 183691 | 1.33429e+06 / 1.7703e+06 | 134.798 / 557.961 | 194.064 / 710.148 | 92.9144 / 322.402 |
| historical | G_11_no_quarantine | 18.4507 / 97.3618 | 0.0154805 / 0.0366334 | 4.22035e-05 / 0.000206666 | 0.0181578 / 0.0556515 | 40.2493 / 192.288 | 0.0685513 / 0.774916 | 0.0685513 / 0.774916 | 65.9433 / 253.683 | 61.2167 / 234.917 | 36.4431 / 176.156 | 170494 / 183691 | 1.334e+06 / 1.77027e+06 | 134.827 / 557.99 | 193.368 / 722.056 | 91.3599 / 325.219 |
| interventional | M3_full_wipe | 10.1484 / 15.9861 | 7.9345e-05 / 0.000146739 | 1.025e-05 / 1.65954e-05 | 0.00111587 / 0.00546704 | 14.4245 / 80.8198 | 0.0144575 / 0.31351 | 0.0144575 / 0.31351 | 24.8171 / 94.0028 | 23.1109 / 87.3669 | 13.0491 / 73.1949 | 156150 / 180734 | 859198 / 946332 | 44.7409 / 109.534 | 75.7865 / 159.618 | 36.9235 / 107.259 |
| interventional | F_01_inc_coarse | 10.1484 / 15.9861 | 8.28275e-05 / 0.000183263 | 6.4162e-05 / 0.000161741 | 0.00111715 / 0.00509689 | 14.8301 / 75.6205 | 0.0234458 / 0.303409 | 0.0234458 / 0.303409 | 26.4402 / 89.5179 | 24.7104 / 83.2163 | 13.5657 / 68.7003 | 156150 / 180734 | 859284 / 946296 | 44.7409 / 109.534 | 75.4901 / 158.22 | 36.2349 / 105.976 |
| interventional | Flat-CAS | 10.1484 / 15.9861 | 0.000104205 / 0.000160645 | 0.0108744 / 0.0265363 | 0.0111288 / 0.0320785 | 11.5473 / 38.5256 | 0.0626537 / 0.368372 | 0.0626537 / 0.368372 | 23.2328 / 53.088 | 21.5349 / 49.1943 | 10.3742 / 34.8232 | 156150 / 180734 | 859708 / 946361 | 44.7566 / 109.553 | 72.4782 / 141.897 | 32.8751 / 67.566 |
| interventional | F_01_inc_decl_fifo | 10.1484 / 15.9861 | 0.00947447 / 0.0197336 | 6.17885e-05 / 0.000138213 | 0.0127823 / 0.023689 | 13.0285 / 38.7945 | 0.0578435 / 0.317375 | 0.0578435 / 0.317375 | 23.42 / 53.3616 | 21.8148 / 49.5598 | 11.7939 / 35.1811 | 155864 / 180734 | 859620 / 946338 | 44.7528 / 109.551 | 71.263 / 140.937 | 34.4553 / 66.6495 |
| interventional | F_01_inc_decl_priority | 10.1484 / 15.9861 | 0.0111762 / 0.0200302 | 7.3735e-05 / 0.000147284 | 0.0120744 / 0.0319282 | 12.4674 / 37.9927 | 0.0574513 / 0.310983 | 0.0574513 / 0.310983 | 23.9124 / 52.5673 | 22.2078 / 48.9084 | 11.2 / 34.5275 | 155864 / 180734 | 859728 / 946384 | 44.7637 / 109.551 | 71.6905 / 139.942 | 34.5218 / 65.681 |
| interventional | Lazy_demand_only | 10.1484 / 15.9861 | 0.0101084 / 0.0276874 | 6.5677e-05 / 0.000147478 | 0.0112217 / 0.0254076 | 11.4045 / 38.6397 | 0.0674969 / 0.343255 | 0.0674969 / 0.343255 | 23.1334 / 53.2177 | 21.5606 / 49.4126 | 10.2119 / 34.995 | 155864 / 180734 | 859542 / 946332 | 44.7576 / 109.553 | 71.9918 / 140.924 | 32.5188 / 66.6459 |
| interventional | G_11_formal | 10.1484 / 15.9861 | 0.00864511 / 0.0264302 | 6.23555e-05 / 0.000191836 | 0.0104904 / 0.0292702 | 11.6912 / 39.1423 | 0.0612859 / 0.346868 | 0.0612859 / 0.346868 | 23.3965 / 53.7159 | 21.8084 / 49.9338 | 10.5528 / 35.5229 | 156150 / 180734 | 859630 / 946332 | 44.7548 / 109.563 | 70.3131 / 141.424 | 32.7051 / 67.1545 |
| interventional | G_11_conservative_reuse | 10.1484 / 15.9861 | 0.0106834 / 0.0248447 | 0.000136641 / 0.000296185 | 0.00217802 / 0.0127834 | 14.1165 / 75.5566 | 0.0283999 / 0.295227 | 0.0283999 / 0.295227 | 26.1138 / 88.9116 | 24.3889 / 82.4911 | 12.8053 / 68.4005 | 156150 / 180734 | 859104 / 946332 | 44.7458 / 109.543 | 75.9958 / 154.715 | 35.9268 / 102.399 |
| interventional | G_11_no_cas_history | 10.1484 / 15.9861 | 0.00942916 / 0.030557 | 6.66535e-05 / 0.000158629 | 0.00178183 / 0.00652784 | 12.526 / 39.0538 | 0.0642115 / 0.389988 | 0.0642115 / 0.389988 | 23.8125 / 53.6783 | 22.0841 / 49.8868 | 11.2153 / 35.437 | 156150 / 180734 | 859668 / 946368 | 44.7472 / 109.544 | 70.5984 / 140.692 | 33.9162 / 66.2153 |
| interventional | G_11_no_quarantine | 10.1484 / 15.9861 | 0.00922681 / 0.0229711 | 6.6478e-05 / 0.000135402 | 0.0103715 / 0.0276732 | 11.5889 / 38.9834 | 0.0584994 / 0.325725 | 0.0584994 / 0.325725 | 23.2935 / 53.7143 | 21.6568 / 49.8176 | 10.4576 / 35.2814 | 156150 / 180734 | 859572 / 946334 | 44.7554 / 109.551 | 71.1121 / 140.718 | 33.0594 / 66.4322 |
| constructed | M3_full_wipe | 7.52837 / 11.9143 | 8.91195e-05 / 0.000145185 | 9.54402e-06 / 1.63105e-05 | 0.0011219 / 0.00611628 | 7.86295 / 50.0824 | 0.0137857 / 0.43913 | 0.0137857 / 0.43913 | 15.8037 / 58.7397 | 14.7019 / 54.7086 | 7.04829 / 44.6778 | 157668 / 181966 | 669456 / 670224 | 29.0558 / 59.8984 | 47.0764 / 107.89 | 23.1884 / 68.9092 |
| constructed | F_01_inc_coarse | 7.52837 / 11.9143 | 7.9783e-05 / 0.000141486 | 5.34865e-05 / 0.000102863 | 0.00105075 / 0.00369265 | 7.30265 / 40.7989 | 0.0408998 / 0.343813 | 0.0408998 / 0.343813 | 14.6009 / 49.209 | 13.7371 / 45.8756 | 6.57218 / 36.2407 | 157668 / 181966 | 669456 / 670294 | 29.0557 / 59.8983 | 45.3635 / 89.6133 | 22.3352 / 56.1056 |
| constructed | Flat-CAS | 7.52837 / 11.9143 | 0.000100207 / 0.000157249 | 0.00879809 / 0.0207472 | 0.0082115 / 0.0393005 | 6.10554 / 35.6215 | 0.0605169 / 0.429292 | 0.0605169 / 0.429292 | 13.5643 / 43.59 | 12.5163 / 40.5526 | 5.41573 / 31.7846 | 157354 / 181966 | 669456 / 670288 | 29.0708 / 59.9238 | 45.672 / 84.28 | 20.2039 / 49.763 |
| constructed | F_01_inc_decl_fifo | 7.52837 / 11.9143 | 0.0087132 / 0.0249802 | 5.05635e-05 / 0.000137671 | 0.00659901 / 0.0439729 | 7.30082 / 32.5858 | 0.0579849 / 0.487511 | 0.0579849 / 0.487511 | 13.9279 / 40.5414 | 13.0198 / 37.6951 | 6.46451 / 29.0924 | 157354 / 181966 | 669456 / 670270 | 29.068 / 59.9216 | 45.241 / 82.6039 | 20.4164 / 46.7149 |
| constructed | F_01_inc_decl_priority | 7.52837 / 11.9143 | 0.00881062 / 0.0298356 | 4.52845e-05 / 0.000202157 | 0.00913019 / 0.0402269 | 6.87303 / 32.1978 | 0.0571685 / 0.603752 | 0.0571685 / 0.603752 | 13.2694 / 39.9951 | 12.3519 / 37.2007 | 6.13243 / 28.8118 | 157354 / 181966 | 669456 / 670251 | 29.0688 / 59.9314 | 45.0101 / 82.4758 | 20.293 / 46.4845 |
| constructed | Lazy_demand_only | 7.52837 / 11.9143 | 0.00767546 / 0.0182609 | 4.4938e-05 / 0.000146792 | 0.00846939 / 0.0460795 | 5.88099 / 32.3227 | 0.0561256 / 0.465117 | 0.0561256 / 0.465117 | 13.0738 / 39.9124 | 12.2083 / 37.1171 | 5.10616 / 28.8273 | 157354 / 181966 | 669456 / 670293 | 29.0652 / 59.9235 | 45.3577 / 82.4342 | 19.9497 / 46.5173 |
| constructed | G_11_formal | 7.52837 / 11.9143 | 0.00813746 / 0.0182033 | 4.8019e-05 / 0.000110293 | 0.00870052 / 0.0427895 | 6.02441 / 33.487 | 0.0538549 / 0.597531 | 0.0538549 / 0.597531 | 13.0644 / 40.5956 | 12.205 / 37.7392 | 5.37275 / 29.8107 | 157722 / 181966 | 669456 / 670325 | 29.0736 / 59.9208 | 45.495 / 83.7516 | 19.768 / 47.7625 |
| constructed | G_11_conservative_reuse | 7.52837 / 11.9143 | 0.00725698 / 0.0183049 | 9.07555e-05 / 0.000204989 | 0.00192212 / 0.00836523 | 7.39122 / 39.3583 | 0.0327642 / 0.318691 | 0.0327642 / 0.318691 | 14.1814 / 47.7623 | 13.2205 / 44.4516 | 6.54636 / 34.9459 | 157722 / 182209 | 669458 / 670225 | 29.0585 / 59.9052 | 45.7192 / 91.0214 | 21.5294 / 54.6595 |
| constructed | G_11_no_cas_history | 7.52837 / 11.9143 | 0.00801007 / 0.0197809 | 5.00855e-05 / 0.00013697 | 0.00204857 / 0.00821083 | 7.24055 / 36.4019 | 0.0458425 / 0.299856 | 0.0458425 / 0.299856 | 14.8899 / 44.7842 | 13.8957 / 41.6652 | 6.50003 / 32.2944 | 156804 / 182209 | 669478 / 670286 | 29.0598 / 59.9045 | 45.7872 / 91.9129 | 21.4157 / 51.6814 |
| constructed | G_11_no_quarantine | 7.52837 / 11.9143 | 0.00859926 / 0.0244114 | 4.57375e-05 / 0.000123264 | 0.00790609 / 0.0372779 | 5.56154 / 31.9758 | 0.0555888 / 0.476315 | 0.0555888 / 0.476315 | 12.9319 / 39.9338 | 12.0771 / 37.0993 | 4.94379 / 28.5056 | 157668 / 182452 | 669482 / 670909 | 29.0653 / 59.9217 | 44.3221 / 80.5357 | 19.9414 / 46.1065 |

### Single-worker timing audit

Matched ratios divide G_11_formal elapsed time by the control time. Values below one favor G_11_formal. Full audit scope is M = 64 at b = 4 and ∞.

| Population | Control | M | Budget | Pairs | Isolated median / p95 | Parallel median / p95 |
|---|---|---|---|---|---|---|
| overall | Flat-CAS | 64 | 4 | 12 | 0.999313 / 1.01027 | 0.963932 / 1.06102 |
| historical | Flat-CAS | 64 | 4 | 4 | 1.00056 / 1.00876 | 0.939171 / 0.979485 |
| overall | Lazy_demand_only | 64 | 4 | 12 | 0.998215 / 1.01097 | 0.973155 / 1.03363 |
| historical | Lazy_demand_only | 64 | 4 | 4 | 0.998215 / 1.00404 | 0.983187 / 1.00449 |
| overall | F_01_inc_coarse | 64 | 4 | 12 | 1.01124 / 1.06744 | 0.955486 / 1.10066 |
| historical | F_01_inc_coarse | 64 | 4 | 4 | 1.01406 / 1.09803 | 0.923401 / 1.12311 |
| overall | M3_full_wipe | 64 | 4 | 12 | 1.02408 / 1.08596 | 0.971532 / 1.22273 |
| historical | M3_full_wipe | 64 | 4 | 4 | 1.04004 / 1.11982 | 0.945549 / 1.19632 |
| interventional | M3_full_wipe | 64 | 4 | 4 | 1.02737 / 1.04041 | 1.0429 / 1.18638 |
| interventional | Flat-CAS | 64 | 4 | 4 | 1.00302 / 1.00973 | 1.03411 / 1.06853 |
| interventional | Lazy_demand_only | 64 | 4 | 4 | 0.997631 / 1.01423 | 0.972336 / 0.987789 |
| interventional | F_01_inc_coarse | 64 | 4 | 4 | 1.0156 / 1.03005 | 0.985667 / 1.04684 |
| constructed | F_01_inc_coarse | 64 | 4 | 4 | 1.00246 / 1.01557 | 0.942192 / 1.03199 |
| constructed | M3_full_wipe | 64 | 4 | 4 | 1.00761 / 1.01189 | 0.934475 / 0.974943 |
| constructed | Flat-CAS | 64 | 4 | 4 | 0.997715 / 1.00004 | 0.935139 / 0.990992 |
| constructed | Lazy_demand_only | 64 | 4 | 4 | 0.99888 / 1.00555 | 0.976672 / 1.05513 |
| overall | Lazy_demand_only | 64 | ∞ | 12 | 0.992593 / 1.04636 | 0.998761 / 1.09569 |
| historical | Lazy_demand_only | 64 | ∞ | 4 | 0.997546 / 1.00335 | 0.948366 / 1.14286 |
| overall | F_01_inc_coarse | 64 | ∞ | 12 | 0.708582 / 1.01542 | 0.837122 / 1.11932 |
| historical | F_01_inc_coarse | 64 | ∞ | 4 | 0.832865 / 0.999523 | 0.971053 / 1.08173 |
| overall | M3_full_wipe | 64 | ∞ | 12 | 0.675849 / 1.00853 | 0.744414 / 1.10085 |
| historical | M3_full_wipe | 64 | ∞ | 4 | 0.855702 / 1.0016 | 0.934975 / 1.06561 |
| overall | Flat-CAS | 64 | ∞ | 12 | 0.997354 / 1.04222 | 1.02047 / 1.17168 |
| historical | Flat-CAS | 64 | ∞ | 4 | 1.00077 / 1.00347 | 1.12666 / 1.17629 |
| interventional | Flat-CAS | 64 | ∞ | 4 | 0.999253 / 1.02242 | 1.00959 / 1.02036 |
| interventional | Lazy_demand_only | 64 | ∞ | 4 | 0.991196 / 1.00322 | 0.993603 / 1.00651 |
| interventional | F_01_inc_coarse | 64 | ∞ | 4 | 0.648362 / 0.71809 | 0.685134 / 0.788715 |
| interventional | M3_full_wipe | 64 | ∞ | 4 | 0.607145 / 0.704917 | 0.605473 / 0.775355 |
| constructed | Flat-CAS | 64 | ∞ | 4 | 0.969929 / 1.05104 | 1.00709 / 1.14015 |
| constructed | Lazy_demand_only | 64 | ∞ | 4 | 1.00254 / 1.06481 | 1.00566 / 1.03278 |
| constructed | F_01_inc_coarse | 64 | ∞ | 4 | 0.941669 / 1.01964 | 0.94243 / 1.13808 |
| constructed | M3_full_wipe | 64 | ∞ | 4 | 0.727469 / 0.997668 | 0.789364 / 1.11484 |

## Lake_cold and Lake_warm · B-service references

Pinned Lake 5.0.0-1165156 builds measure deployable module products separately from K checks. Cold builds use fresh endpoint layouts. Warm E0 measures a no-op.

| Population | Arm | Epoch | Builds | Failed | Modules built | Wall s median / p95 | CPU s median / p95 | Peak KiB median / p95 |
|---|---|---|---|---|---|---|---|---|
| constructed | Lake_cold | 0 | 12 | 0 | 51 | 2.53168 / 3.57471 | 3.07115 / 4.66448 | 424716 / 514108 |
| constructed | Lake_cold | 2 | 12 | 0 | 51 | 2.21648 / 3.05889 | 2.7829 / 4.41195 | 441486 / 515028 |
| constructed | Lake_warm | 0 | 12 | 0 | 0 | 1.19996 / 1.48702 | 1.24518 / 1.46071 | 493872 / 494545 |
| constructed | Lake_warm | 1 | 12 | 0 | 36 | 2.50213 / 3.31399 | 2.75559 / 3.47184 | 424332 / 501644 |
| constructed | Lake_warm | 2 | 12 | 0 | 30 | 2.58391 / 3.24749 | 2.68565 / 3.43214 | 498448 / 502589 |
| historical | Lake_cold | 0 | 12 | 0 | 51 | 15.203 / 24.1918 | 17.4114 / 28.8959 | 1.33912e+06 / 1.75819e+06 |
| historical | Lake_cold | 2 | 12 | 0 | 51 | 13.9149 / 15.7376 | 17.7646 / 26.0567 | 1.33925e+06 / 1.75841e+06 |
| historical | Lake_warm | 0 | 12 | 0 | 0 | 3.21091 / 6.28531 | 6.04149 / 10.145 | 468460 / 500059 |
| historical | Lake_warm | 1 | 12 | 0 | 48 | 18.1149 / 24.9271 | 21.8624 / 29.1867 | 1.33921e+06 / 1.75809e+06 |
| historical | Lake_warm | 2 | 12 | 0 | 30 | 11.9257 / 18.812 | 13.1273 / 23.438 | 1.33815e+06 / 1.75869e+06 |
| interventional | Lake_cold | 0 | 12 | 0 | 60 | 9.95359 / 13.0124 | 13.2221 / 16.6922 | 870302 / 953135 |
| interventional | Lake_cold | 2 | 12 | 0 | 60 | 7.41108 / 12.1053 | 9.39728 / 16.9466 | 870072 / 951510 |
| interventional | Lake_warm | 0 | 12 | 0 | 0 | 1.84143 / 2.57443 | 2.509 / 4.00956 | 454610 / 497251 |
| interventional | Lake_warm | 1 | 12 | 0 | 48 | 8.46343 / 14.4418 | 10.5297 / 18.7359 | 870070 / 951428 |
| interventional | Lake_warm | 2 | 12 | 0 | 30 | 7.01866 / 10.0461 | 7.35578 / 11.2555 | 869436 / 951205 |
| overall | Lake_cold | 0 | 36 | 0 | 162 | 9.54596 / 20.0074 | 12.873 / 25.3526 | 870302 / 1.75552e+06 |
| overall | Lake_cold | 2 | 36 | 0 | 162 | 5.96046 / 15.3866 | 7.74132 / 21.4055 | 870072 / 1.75582e+06 |
| overall | Lake_warm | 0 | 36 | 0 | 0 | 1.7456 / 6.23499 | 2.509 / 9.65911 | 475564 / 497770 |
| overall | Lake_warm | 1 | 36 | 0 | 132 | 8.46343 / 21.2331 | 10.5297 / 27.1744 | 870070 / 1.75612e+06 |
| overall | Lake_warm | 2 | 36 | 0 | 90 | 6.37323 / 16.981 | 7.10139 / 20.8579 | 869436 / 1.75624e+06 |
| zero_demand | Lake_cold | 0 | 2 | 0 | 8 | 2.19203 / 2.21331 | 2.31047 / 2.36351 | 426830 / 428477 |
| zero_demand | Lake_cold | 2 | 2 | 0 | 8 | 1.35515 / 1.61555 | 1.50886 / 1.82293 | 427158 / 428679 |
| zero_demand | Lake_warm | 0 | 2 | 0 | 0 | 0.93046 / 1.08408 | 0.86363 / 1.05049 | 449348 / 475333 |
| zero_demand | Lake_warm | 1 | 2 | 0 | 8 | 1.82229 / 2.27545 | 2.0358 / 2.58925 | 426368 / 428179 |
| zero_demand | Lake_warm | 2 | 2 | 0 | 4 | 1.5438 / 1.54492 | 1.55472 / 1.59745 | 492340 / 497625 |

## Exact_small_DAG_ref · offline opportunity loss

The offline scheduler knows both epochs. It enumerates closed helper sets with carryover and assigns sink queries to available checks in either epoch, paying each query once across all alternate routes. Loss is its normalized optimum minus G_11_formal utility. Any sound arm exceeding that bound is listed as a violation. The strict subset has at most 20 pending declarations at the start of E1. The full M = 16 analysis includes that subset and covers 48 finite cells when complete. Means use cells with both exact and greedy measurements.

| Subset | Cells | Compared | Mean optimal | Mean greedy | Mean loss | Violation cells |
|---|---|---|---|---|---|---|
| Strict (E1 pending ≤ 20) | 32 | 32 | 0.814475 | 0.797158 | 0.0173161 | 0 |
| Full M = 16 | 48 | 48 | 0.706122 | 0.690109 | 0.0160126 | 0 |

| Stream | M | Budget | E1 pending | Strict | Optimal | Greedy | Loss | Violations |
|---|---|---|---|---|---|---|---|---|
| H1_pr20242_archimedean | 16 | 2 | 22 | False | 0 | 0 | 0 | None |
| H2_pr14265_ring_generators | 16 | 2 | 21 | False | 0 | 0 | 0 | None |
| H3_pr19888_ordinal_cancel | 16 | 2 | 21 | False | 0.115385 | 0.115385 | 0 | None |
| H4_pr20383_lp_norm | 16 | 2 | 15 | True | 0.601942 | 0.524272 | 0.0776699 | None |
| I1_number_theory_primes | 16 | 2 | 16 | True | 0.455556 | 0.444444 | 0.0111111 | None |
| I2_order_lattices | 16 | 2 | 13 | True | 0.451613 | 0.451613 | 0 | None |
| I3_algebra_groups | 16 | 2 | 9 | True | 0.714286 | 0.642857 | 0.0714286 | None |
| I4_combinatorics_finset | 16 | 2 | 14 | True | 0.404494 | 0.404494 | 0 | None |
| C1_disjoint_sparse | 16 | 2 | 4 | True | 0.932584 | 0.932584 | 0 | None |
| C2_dense_diamond_demand | 16 | 2 | 20 | True | 0.25 | 0.25 | 0 | None |
| C3_noop_del_env_andrec | 16 | 2 | 23 | False | 0 | 0 | 0 | None |
| C4_cache_friendly_revert | 16 | 2 | 19 | True | 0.723684 | 0.723684 | 0 | None |
| H1_pr20242_archimedean | 16 | 4 | 22 | False | 0.160494 | 0.160494 | 0 | None |
| H2_pr14265_ring_generators | 16 | 4 | 21 | False | 0.0927835 | 0.0927835 | 0 | None |
| H3_pr19888_ordinal_cancel | 16 | 4 | 21 | False | 0.410256 | 0.384615 | 0.025641 | None |
| H4_pr20383_lp_norm | 16 | 4 | 15 | True | 0.805825 | 0.737864 | 0.0679612 | None |
| I1_number_theory_primes | 16 | 4 | 16 | True | 0.7 | 0.633333 | 0.0666667 | None |
| I2_order_lattices | 16 | 4 | 13 | True | 0.709677 | 0.655914 | 0.0537634 | None |
| I3_algebra_groups | 16 | 4 | 9 | True | 0.940476 | 0.892857 | 0.047619 | None |
| I4_combinatorics_finset | 16 | 4 | 14 | True | 0.595506 | 0.595506 | 0 | None |
| C1_disjoint_sparse | 16 | 4 | 4 | True | 1 | 1 | 0 | None |
| C2_dense_diamond_demand | 16 | 4 | 20 | True | 0.5125 | 0.5125 | 0 | None |
| C3_noop_del_env_andrec | 16 | 4 | 23 | False | 0.384615 | 0.318681 | 0.0659341 | None |
| C4_cache_friendly_revert | 16 | 4 | 19 | True | 0.907895 | 0.842105 | 0.0657895 | None |
| H1_pr20242_archimedean | 16 | 8 | 22 | False | 0.679012 | 0.654321 | 0.0246914 | None |
| H2_pr14265_ring_generators | 16 | 8 | 21 | False | 0.680412 | 0.670103 | 0.0103093 | None |
| H3_pr19888_ordinal_cancel | 16 | 8 | 21 | False | 0.846154 | 0.769231 | 0.0769231 | None |
| H4_pr20383_lp_norm | 16 | 8 | 15 | True | 1 | 1 | 0 | None |
| I1_number_theory_primes | 16 | 8 | 16 | True | 0.988889 | 0.988889 | 0 | None |
| I2_order_lattices | 16 | 8 | 13 | True | 1 | 1 | 0 | None |
| I3_algebra_groups | 16 | 8 | 9 | True | 1 | 1 | 0 | None |
| I4_combinatorics_finset | 16 | 8 | 14 | True | 0.696629 | 0.696629 | 0 | None |
| C1_disjoint_sparse | 16 | 8 | 4 | True | 1 | 1 | 0 | None |
| C2_dense_diamond_demand | 16 | 8 | 20 | True | 0.975 | 0.975 | 0 | None |
| C3_noop_del_env_andrec | 16 | 8 | 23 | False | 0.648352 | 0.637363 | 0.010989 | None |
| C4_cache_friendly_revert | 16 | 8 | 19 | True | 1 | 0.907895 | 0.0921053 | None |
| H1_pr20242_archimedean | 16 | 16 | 22 | False | 1 | 1 | 0 | None |
| H2_pr14265_ring_generators | 16 | 16 | 21 | False | 1 | 1 | 0 | None |
| H3_pr19888_ordinal_cancel | 16 | 16 | 21 | False | 1 | 1 | 0 | None |
| H4_pr20383_lp_norm | 16 | 16 | 15 | True | 1 | 1 | 0 | None |
| I1_number_theory_primes | 16 | 16 | 16 | True | 1 | 1 | 0 | None |
| I2_order_lattices | 16 | 16 | 13 | True | 1 | 1 | 0 | None |
| I3_algebra_groups | 16 | 16 | 9 | True | 1 | 1 | 0 | None |
| I4_combinatorics_finset | 16 | 16 | 14 | True | 0.696629 | 0.696629 | 0 | None |
| C1_disjoint_sparse | 16 | 16 | 4 | True | 1 | 1 | 0 | None |
| C2_dense_diamond_demand | 16 | 16 | 20 | True | 1 | 1 | 0 | None |
| C3_noop_del_env_andrec | 16 | 16 | 23 | False | 0.813187 | 0.813187 | 0 | None |
| C4_cache_friendly_revert | 16 | 16 | 19 | True | 1 | 1 | 0 | None |

## Z1 and Z2 · separate zero-demand controls

Z1 has no obligations. Z2 deadlines have already elapsed. Neither enters utility inference.

| Stream | Budget | Arm | Ops | Demand | Drain | Failed | Blocked | Unstarted | Quarantined | Combined | CAS hits | Unsafe | Elapsed s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Z1_zero_demand_churn | 2 | M3_full_wipe | 4 | 4 | 0 | 0 | 2 | 2 | 0 | 4 | 0 | 0 | 5.08069 |
| Z1_zero_demand_churn | 2 | F_01_inc_coarse | 4 | 4 | 0 | 0 | 1 | 2 | 0 | 3 | 0 | 0 | 5.06021 |
| Z1_zero_demand_churn | 2 | Flat-CAS | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.35935 |
| Z1_zero_demand_churn | 2 | F_01_inc_decl_fifo | 4 | 4 | 0 | 0 | 1 | 2 | 0 | 3 | 0 | 0 | 4.9783 |
| Z1_zero_demand_churn | 2 | F_01_inc_decl_priority | 4 | 4 | 0 | 0 | 1 | 2 | 0 | 3 | 0 | 0 | 5.1201 |
| Z1_zero_demand_churn | 2 | Lazy_demand_only | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.3594 |
| Z1_zero_demand_churn | 2 | G_11_formal | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.35975 |
| Z1_zero_demand_churn | 2 | G_11_conservative_reuse | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.35935 |
| Z1_zero_demand_churn | 2 | G_11_no_cas_history | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.35923 |
| Z1_zero_demand_churn | 2 | G_11_no_quarantine | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.3594 |
| Z1_zero_demand_churn | 2 | M0_unchecked_stale | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 3.35924 |
| Z2_expired_deadline_churn | 2 | F_01_inc_coarse | 4 | 4 | 0 | 0 | 33 | 2 | 0 | 35 | 0 | 0 | 6.03544 |
| Z2_expired_deadline_churn | 2 | Flat-CAS | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.38704 |
| Z2_expired_deadline_churn | 2 | F_01_inc_decl_fifo | 4 | 4 | 0 | 0 | 33 | 2 | 0 | 35 | 0 | 0 | 6.10415 |
| Z2_expired_deadline_churn | 2 | F_01_inc_decl_priority | 4 | 4 | 0 | 0 | 33 | 2 | 0 | 35 | 0 | 0 | 6.03807 |
| Z2_expired_deadline_churn | 2 | Lazy_demand_only | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.38906 |
| Z2_expired_deadline_churn | 2 | G_11_formal | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.38824 |
| Z2_expired_deadline_churn | 2 | G_11_conservative_reuse | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.38951 |
| Z2_expired_deadline_churn | 2 | G_11_no_cas_history | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.38663 |
| Z2_expired_deadline_churn | 2 | G_11_no_quarantine | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.38633 |
| Z2_expired_deadline_churn | 2 | M0_unchecked_stale | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 4.3867 |
| Z2_expired_deadline_churn | 2 | M3_full_wipe | 4 | 4 | 0 | 0 | 34 | 2 | 0 | 36 | 0 | 0 | 6.10053 |
| Z1_zero_demand_churn | 4 | Flat-CAS | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.36004 |
| Z1_zero_demand_churn | 4 | F_01_inc_decl_fifo | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5.93233 |
| Z1_zero_demand_churn | 4 | F_01_inc_decl_priority | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5.93266 |
| Z1_zero_demand_churn | 4 | Lazy_demand_only | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.35945 |
| Z1_zero_demand_churn | 4 | G_11_formal | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.35946 |
| Z1_zero_demand_churn | 4 | G_11_conservative_reuse | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.35927 |
| Z1_zero_demand_churn | 4 | G_11_no_cas_history | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.35932 |
| Z1_zero_demand_churn | 4 | G_11_no_quarantine | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.35942 |
| Z1_zero_demand_churn | 4 | M0_unchecked_stale | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 3.35919 |
| Z1_zero_demand_churn | 4 | M3_full_wipe | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6.78587 |
| Z1_zero_demand_churn | 4 | F_01_inc_coarse | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5.83943 |
| Z2_expired_deadline_churn | 4 | F_01_inc_decl_fifo | 8 | 8 | 0 | 0 | 0 | 30 | 0 | 30 | 0 | 0 | 7.88699 |
| Z2_expired_deadline_churn | 4 | F_01_inc_decl_priority | 8 | 8 | 0 | 0 | 0 | 30 | 0 | 30 | 0 | 0 | 7.8631 |
| Z2_expired_deadline_churn | 4 | Lazy_demand_only | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.38651 |
| Z2_expired_deadline_churn | 4 | G_11_formal | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.3867 |
| Z2_expired_deadline_churn | 4 | G_11_conservative_reuse | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.38699 |
| Z2_expired_deadline_churn | 4 | G_11_no_cas_history | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.38639 |
| Z2_expired_deadline_churn | 4 | G_11_no_quarantine | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.3866 |
| Z2_expired_deadline_churn | 4 | M0_unchecked_stale | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 4.38648 |
| Z2_expired_deadline_churn | 4 | M3_full_wipe | 8 | 8 | 0 | 0 | 0 | 32 | 0 | 32 | 0 | 0 | 7.7 |
| Z2_expired_deadline_churn | 4 | F_01_inc_coarse | 8 | 8 | 0 | 0 | 0 | 30 | 0 | 30 | 0 | 0 | 7.74936 |
| Z2_expired_deadline_churn | 4 | Flat-CAS | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.3868 |
| Z1_zero_demand_churn | 8 | F_01_inc_decl_priority | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5.87378 |
| Z1_zero_demand_churn | 8 | Lazy_demand_only | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.3595 |
| Z1_zero_demand_churn | 8 | G_11_formal | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.35953 |
| Z1_zero_demand_churn | 8 | G_11_conservative_reuse | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.35939 |
| Z1_zero_demand_churn | 8 | G_11_no_cas_history | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.35917 |
| Z1_zero_demand_churn | 8 | G_11_no_quarantine | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.35945 |
| Z1_zero_demand_churn | 8 | M0_unchecked_stale | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 3.35912 |
| Z1_zero_demand_churn | 8 | M3_full_wipe | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6.92147 |
| Z1_zero_demand_churn | 8 | F_01_inc_coarse | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6.06101 |
| Z1_zero_demand_churn | 8 | Flat-CAS | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.35937 |
| Z1_zero_demand_churn | 8 | F_01_inc_decl_fifo | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5.80451 |
| Z2_expired_deadline_churn | 8 | Lazy_demand_only | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.38751 |
| Z2_expired_deadline_churn | 8 | G_11_formal | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.38667 |
| Z2_expired_deadline_churn | 8 | G_11_conservative_reuse | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.38669 |
| Z2_expired_deadline_churn | 8 | G_11_no_cas_history | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.38627 |
| Z2_expired_deadline_churn | 8 | G_11_no_quarantine | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.3867 |
| Z2_expired_deadline_churn | 8 | M0_unchecked_stale | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 4.3867 |
| Z2_expired_deadline_churn | 8 | M3_full_wipe | 16 | 16 | 0 | 0 | 0 | 24 | 0 | 24 | 0 | 0 | 11.4024 |
| Z2_expired_deadline_churn | 8 | F_01_inc_coarse | 16 | 16 | 0 | 0 | 0 | 22 | 0 | 22 | 0 | 0 | 11.3146 |
| Z2_expired_deadline_churn | 8 | Flat-CAS | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.38689 |
| Z2_expired_deadline_churn | 8 | F_01_inc_decl_fifo | 16 | 16 | 0 | 0 | 0 | 22 | 0 | 22 | 0 | 0 | 11.2558 |
| Z2_expired_deadline_churn | 8 | F_01_inc_decl_priority | 16 | 16 | 0 | 0 | 0 | 22 | 0 | 22 | 0 | 0 | 11.041 |
| Z1_zero_demand_churn | 16 | G_11_formal | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.35987 |
| Z1_zero_demand_churn | 16 | G_11_conservative_reuse | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.3593 |
| Z1_zero_demand_churn | 16 | G_11_no_cas_history | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.35941 |
| Z1_zero_demand_churn | 16 | G_11_no_quarantine | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.35948 |
| Z1_zero_demand_churn | 16 | M0_unchecked_stale | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 3.35921 |
| Z1_zero_demand_churn | 16 | M3_full_wipe | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6.79142 |
| Z1_zero_demand_churn | 16 | F_01_inc_coarse | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5.86711 |
| Z1_zero_demand_churn | 16 | Flat-CAS | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.35948 |
| Z1_zero_demand_churn | 16 | F_01_inc_decl_fifo | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5.93081 |
| Z1_zero_demand_churn | 16 | F_01_inc_decl_priority | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5.84751 |
| Z1_zero_demand_churn | 16 | Lazy_demand_only | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 8 | 0 | 0 | 3.35937 |
| Z2_expired_deadline_churn | 16 | G_11_conservative_reuse | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.38712 |
| Z2_expired_deadline_churn | 16 | G_11_no_cas_history | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.38674 |
| Z2_expired_deadline_churn | 16 | G_11_no_quarantine | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.38676 |
| Z2_expired_deadline_churn | 16 | M0_unchecked_stale | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 4.38692 |
| Z2_expired_deadline_churn | 16 | M3_full_wipe | 32 | 32 | 0 | 0 | 0 | 8 | 0 | 8 | 0 | 0 | 18.7966 |
| Z2_expired_deadline_churn | 16 | F_01_inc_coarse | 32 | 32 | 0 | 0 | 0 | 6 | 0 | 6 | 0 | 0 | 18.0981 |
| Z2_expired_deadline_churn | 16 | Flat-CAS | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.38643 |
| Z2_expired_deadline_churn | 16 | F_01_inc_decl_fifo | 32 | 32 | 0 | 0 | 0 | 6 | 0 | 6 | 0 | 0 | 17.1533 |
| Z2_expired_deadline_churn | 16 | F_01_inc_decl_priority | 32 | 32 | 0 | 0 | 0 | 6 | 0 | 6 | 0 | 0 | 17.5161 |
| Z2_expired_deadline_churn | 16 | Lazy_demand_only | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.38652 |
| Z2_expired_deadline_churn | 16 | G_11_formal | 0 | 0 | 0 | 0 | 38 | 2 | 0 | 40 | 0 | 0 | 4.38641 |
| Z1_zero_demand_churn | ∞ | G_11_no_cas_history | 6 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5.88078 |
| Z1_zero_demand_churn | ∞ | G_11_no_quarantine | 6 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5.89751 |
| Z1_zero_demand_churn | ∞ | M0_unchecked_stale | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 3.35973 |
| Z1_zero_demand_churn | ∞ | M3_full_wipe | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6.96405 |
| Z1_zero_demand_churn | ∞ | F_01_inc_coarse | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5.9166 |
| Z1_zero_demand_churn | ∞ | Flat-CAS | 6 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5.75728 |
| Z1_zero_demand_churn | ∞ | F_01_inc_decl_fifo | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5.78556 |
| Z1_zero_demand_churn | ∞ | F_01_inc_decl_priority | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5.88476 |
| Z1_zero_demand_churn | ∞ | Lazy_demand_only | 6 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5.76889 |
| Z1_zero_demand_churn | ∞ | G_11_formal | 6 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5.71771 |
| Z1_zero_demand_churn | ∞ | G_11_conservative_reuse | 6 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5.78155 |
| Z2_expired_deadline_churn | ∞ | G_11_no_quarantine | 38 | 0 | 38 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 21.2349 |
| Z2_expired_deadline_churn | ∞ | M0_unchecked_stale | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 4.38671 |
| Z2_expired_deadline_churn | ∞ | M3_full_wipe | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 21.008 |
| Z2_expired_deadline_churn | ∞ | F_01_inc_coarse | 38 | 38 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 19.7496 |
| Z2_expired_deadline_churn | ∞ | Flat-CAS | 38 | 0 | 38 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 19.996 |
| Z2_expired_deadline_churn | ∞ | F_01_inc_decl_fifo | 38 | 38 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 19.6813 |
| Z2_expired_deadline_churn | ∞ | F_01_inc_decl_priority | 38 | 38 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 19.9243 |
| Z2_expired_deadline_churn | ∞ | Lazy_demand_only | 38 | 0 | 38 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 19.8445 |
| Z2_expired_deadline_churn | ∞ | G_11_formal | 38 | 0 | 38 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 19.9286 |
| Z2_expired_deadline_churn | ∞ | G_11_conservative_reuse | 38 | 0 | 38 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 19.8282 |
| Z2_expired_deadline_churn | ∞ | G_11_no_cas_history | 38 | 0 | 38 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 19.9584 |
