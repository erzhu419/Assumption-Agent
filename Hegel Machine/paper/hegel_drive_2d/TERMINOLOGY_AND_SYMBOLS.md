# Canonical Terminology & Symbols (`HegelDrive-2D`)

> **Rule**: Every concept has **one** canonical name and **one** mathematical symbol across Abstract, Main Text, Figures, Tables, and Appendices. Never introduce internal repo nicknames (`FG2`, `FG4`, `E8 v3`, `B3a`, `P0_C_G`, `M_00`) without their clean academic definitions.

---

## 1. Canonical System, Method & Arm Names

| Canonical Manuscript Name | Compact Symbol / Table Tag | Definition (Frozen Across All Sections) | Forbidden Synonyms / Internal Nicknames |
| :--- | :---: | :--- | :--- |
| **Frozen Base Planner** | $A$ | Unmodified frozen neural planner (`WoTE` 256-anchor on NAVSIM v2; `GTRS-Dense` vocabulary-only 8,192-anchor in DEV check) | `A0`, `base_raw`, `native_wote` |
| **Shared Action Shield** | $M_{00}$ (or `Shield`) | Frozen kinematic and non-regressive predicted-safety admissibility filter over the Top-15 shortlist (`A1`), shared identically by all policy comparators | `M_00_v3`, `repaired_A`, `action_filter_only` |
| **Horizontal-Only Parent** | $M_{01}$ (or $P$) | Global policy certified on held-out development trips without vertical predicate splitting ($M_{01} = M_{00}$ on WoTE and GTRS-Dense) | `parent_only`, `root@1` |
| **Discovery + Shared Action Shield** | $M_{10}$ | Vertically discovered local expert rules deployed directly through the identical Shared Action Shield **without** horizontal release certification | *NEVER call "unshielded"*! Avoid `uncertified_only` without mentioning shared shield |
| **Support-Matched Uncertified Policy** | $G$ | Intermediate diagnostic comparator restoring only pre-bridge-eligible rejected child rules under their original local support guards (`KnowledgeGuard`) | `G_reconstructed`, `resurrected_M10` |
| **HegelDrive-2D (Certified)** | $D$ (or $M_{11}$) | Full two-axis architecture combining vertical conflict-driven rule discovery with horizontal multi-regime empirical release certification and runtime support guards | `D_v3`, `hegel_drive_2d_v1` |
| **Oracle GT Tree** | $B$ | Privileged upper-bound reference fitting the same tree on ground-truth prefix simulator features (DEV / synthetic reference only) | `oracle_gt`, `B_tree` |
| **Fixed Shortlist Expert** | `ShortlistFixed` | Single best discovery expert applied globally over the Top-15 shortlist through the Shared Action Shield | `fixed_exp` |
| **Linear / Nonlinear Calibrated Rerankers** | `CalibratedReward` / `StrongFlat` | Discovery-fitted linear and nonlinear Ridge trajectory rerankers over the identical Top-15 shortlist and Shared Action Shield | `ridge_lin`, `ridge_nl` |
| **Frozen / Online Post-Hoc Retrieval Baselines** | `EvoAD-Matched`, `Retrieval-A1`, `PAR-A2` | Matched-authority post-hoc memory retrieval and continuous action-refinement comparators adapted from EvoAD | `evoad_frozen_matched`, `HegelDrive2D_TrackB_A1` |
| **Online HegelDrive (Held-Out Screened)** | `Screened Online` | Streaming extension of $D$ executing a propose–validate–deploy cycle with trip-clustered held-out release screening (compared against an Identical-Proposal Ungated control) | `B3a`, `b3a_primary` |

---

## 2. Canonical Methodological & Evaluation Terms

| Canonical Term | Symbol | Exact Definition | Guardrail |
| :--- | :---: | :--- | :--- |
| **Empirical Release Certification** | $\mathcal{C}_{\mathrm{emp}}$ | Held-out multi-regime statistical and physical veto gate authorizing a candidate refinement only when paired trip-clustered margins pass across $R, I$ and continuation vetoes $B_0, B_1$ incur zero new severe harms | Define prominently in §1 & §3; NEVER call "formal" or "distribution-free" guarantee |
| **Empirical Release Margin** | $\hat{\mu} - 0.5\,\widehat{\mathrm{SE}} > 0$ | Half-standard-error trip-clustered lower bound used in bridge and online release gates | NEVER call a 95% confidence interval |
| **2×2 Orthogonal Synergy** | $I_{VH}$ | $I_{VH} = (J(D) - J(M_{10})) - (J(M_{01}) - J(M_{00}))$; reduces to $J(D) - J(M_{10})$ when $M_{01} = M_{00}$ | Report with trip-clustered 95% bootstrap CI and LOTO range |
| **Shared Candidate Authority** | $\mathcal{A}_1$ | Strict restriction of all compared selectors to the identical frozen Top-15 candidate shortlist per frame | Contrast clearly with $\mathcal{A}_2$ kinematic trajectory expansion |
| **Multi-Regime Traffic Modes** | $R, I, B_0, B_1$ | LogReplay ($R$), reactive IDM traffic ($I$), intent-preserving kinematic continuation ($B_0$), and reactive-braking continuation ($B_1$) | State explicitly that `navhard_two_stage` runs reactive IDM in both stages |
| **Predicted Head Deltas** | $\Delta \hat{p}_{\mathrm{NC}}, \Delta \hat{p}_{\mathrm{TTC}}, \Delta \hat{p}_{\mathrm{DAC}}$ | Predicted subscore difference between the candidate chosen by $D$ and native $A$ (e.g., $\Delta \hat{p}_{\mathrm{NC}} = \hat{p}_{\mathrm{NC}}(a_D) - \hat{p}_{\mathrm{NC}}(a_A)$) | Distinguish clearly from realized simulator metrics ($\mathrm{NC}, \mathrm{DAC}, \mathrm{EP}, \mathrm{TTC}, \mathrm{EPDMS}$) |
| **Rescue Enrichment Factor** | $\rho_{\mathrm{rescue}}$ | Ratio of observed child-induced rescues to uniform-thinning expectation given exact nested edit share $\rho = |E_D| / |E_{M_{10}}| = 303/3448 = 8.79\%$ (`5.31×`, exact hypergeometric $p = 1.31 \times 10^{-4}$) | Verify exact nesting ($E_D \subseteq E_{M_{10}}$) explicitly |
| **Local Support Guard** | $\mathcal{G}(q)$ | Axis-scaled neighborhood check over runtime state $q = (v, f_{\mathrm{safe}})$ returning `ACTIVE`, `GRAY` (fallback to incumbent), or `OUT` | Replace internal `KnowledgeGuard` class name in main prose |
| **Transfer Efficiency** | $\eta_{\mathrm{transfer}}$ | Ratio $(J(D) - J(A)) / (J(B) - J(A))$ on held-out lockbox (`56.2%` Replay, `71.7%` reactive IDM) | Use `71.7%` (from `71.74297%`), never `71.8%` |
| **Parent Trip** | $s \in \mathcal{S}$ | Independent driving sequence grouping correlated 2 Hz frames; the atomic cluster unit for all split firewalls, clustered SEs, bootstraps, and LOTO diagnostics | Explicitly distinguish *token-disjoint* vs. *trip-disjoint* on Track B |
