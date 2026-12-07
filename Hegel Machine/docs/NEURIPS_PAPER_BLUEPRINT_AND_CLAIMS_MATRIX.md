# Paper Blueprint & Zero-Overclaim Matrix (NeurIPS / ICML Submission Plan)

**Working Title**:
> ***Evidence–Action Separation in Continual Discovery: Sound Certified Refutation, Typed Explaining-Away, and the Build–Use Divide***

---

## 1. Core Thesis (100% Grounded in All 6 Frozen Ledgers — Internal + External)

Modern continual scientific and program discovery agents face two intertwined failure modes: (i) wasting verification budgets on provably infeasible hypotheses, and (ii) conflating **epistemic knowledge building** (identifying conceptual boundaries across scopes) with **finite-budget satisficing usage** (finding one valid program quickly).

We establish four empirically grounded, theoretically delineated laws across three distinct domains — continuous 4D physics discovery (`sci4d`), discrete integer pipeline synthesis (`prog`), controlled scoped symbolic discovery (`W1–W6`, `G0-9`), and the independent external **SyGuS-Comp 2019 `PBE_SLIA_Track`** benchmark (90 canonical FlashFill/StackOverflow task families):

1. **Universal Dominance of Sound Certified Refutation Firewalls (`C0`)**: Separating proof-certified action exclusion ($\mathcal{A}_s^{\text{search}} = \mathcal{A}_s \setminus \mathcal{R}_s^{\text{cert}}$) from empirical ranking yields **`0` soundness conflicts** everywhere and massive universal gains (`+11.9 pp` on `sci4d`, `+58.64 pp [48/0/0]` on `prog`, and **`+3.51 pp` [`+54.8%` relative solve rate, `48/0/0`] + `-14.1%` verifier evals on external SyGuS-Comp 2019**).
2. **Untyped Negative Poisoning vs. Typed Proof Explaining-Away (and the Uncalibrated-Prior Inversion Trap)**:
   - Retaining raw *untyped* certified refutations as negative training labels (`y = 0`) can actively **poison** shared feature learning (`-4.22 pp [3/0/45]` on `prog` vs discarding them!).
   - Explicitly typing each certified refutation by its independent proof kind (`proof_kind_vec`, zero-mean prior `w0 = 0`) eliminates poisoning via linear explaining-away (`+6.33 pp [48/0/0]` over untyped retention and `+2.11 pp [42/0/6]` over discarding refuted rows on `prog`, while remaining safe and tied `-0.16 pp` on sparse external SyGuS-SLIA).
   - **Critical External Falsification**: Hardcoding an uncalibrated signed prior (`w0[-1] = -2.0`) boosts dense internal `prog` (`+1.52 pp`) **but catastrophically inverts sparse external SyGuS-SLIA (`-2.90 pp [4/1/43]`)** by inducing positive residual imputation onto refuted candidates!
3. **The Build–Use Objective Divide**: Knowledge building (`W1–W6`, hierarchical scoped symbolic transport + exact Kronecker WMC + Cross-Task Brier) and finite-budget satisficing usage (`prog`, `SyGuS-SLIA`) optimize mathematically incompatible objectives — explaining why `CrossBrier` achieves `6.9×` shared-invariant preference in epistemic building yet pays a satisficing tax (`-0.44 pp` vs BALD, `-1.03 pp` vs pure MAP) in native program search, and why myopic BALD also trails exploitative `C0`-filtered ranking externally (`-0.78 pp [16/2/30]` on SyGuS-SLIA).
4. **Failure of Un-Typed Online Rank-1 Reranking (`P1` Negative Result)**: Naive Sherman-Morrison reranking after a single un-typed online verification failure degrades satisficing rescue (`-0.755 pp [14/0/34]` on `prog`), mirroring untyped offline poisoning at single-step scale.

---

## 2. Formal Theory Section (4 Clean, Provable Propositions)

1. **Proposition 1 (Evidence–Action Separation & Zero-False-Exclusion Safety)**: If independent prover $R \cap F^\star = \varnothing$, then $F^\star \cap (\mathcal{A} \setminus R) = F^\star$, and retaining typed proof records $\mathcal{D}_{\text{cert}}^-$ in $\mathcal{D}_{\text{train}}$ preserves `C0` soundness under arbitrary empirical model misspecification.
2. **Proposition 2 (Satisficing Coverage vs. Epistemic Acquisition)**: Finite-budget satisficing $J(\pi) = P(\exists t \le B: Y_{a_t}=1)$ equals monotone submodular union coverage $f(S) = P(\bigcup_{a \in S} E_a)$, whose $(1-1/e)$-greedy step is $a^\star = \arg\max_a P(Y_a=1 \mid \text{prior failures})$ — strictly distinct from both BALD, CrossBrier, and unconditional Trial-0 MAP (constructive 3-candidate counterexample: `0.8` vs `1.0`).
3. **Proposition 3 (CrossBrier vs. BALD Directional Heterogeneity Watershed)**: Under linear-Gaussian surrogate $\theta \sim \mathcal{N}(m, \Sigma)$ and usage second moment $W = \int z z^\top d\nu(z)$, $U_{\text{CB}}(x) = r_x \frac{v_x}{\sigma^2 + v_x}$ with $r_x = \frac{x^\top \Sigma W \Sigma x}{x^\top \Sigma x}$. CrossBrier strictly dominates BALD iff usage heterogeneity $r_a / r_b > \frac{v_b(\sigma^2+v_a)}{v_a(\sigma^2+v_b)}$ aligns with the true downstream metric, ties BALD when $\Sigma^{1/2}W\Sigma^{1/2} = cI$, and inverts under satisficing search.
4. **Proposition 4 (Untyped Negative Poisoning & Uncalibrated Signed-Prior Inversion)**: In regularized least-squares over $[x_{\text{base}}; x_{\text{proof}}]$ with target $y=0$ on refuted rows: (a) omitting $x_{\text{proof}}$ shrinks $w_{\text{base}}$ toward $0$ proportionally to refuted-row leverage (untyped poisoning); (b) including $x_{\text{proof}}$ with $w_0 = 0$ projects certified variance into $w_{\text{proof}}$ (explaining-away); (c) forcing an uncalibrated negative prior $w_{0,\text{ref}} \ll 0$ creates a positive pseudo-target $-w_{\text{ref}} > 0$ for $x_{\text{base}}^\top w_{\text{base}}$ on refuted rows, which provably dominates true positives whenever positive prevalence $\pi_+ \ll |w_{\text{ref}}|$ — predicting the exact SyGuS-SLIA `-2.90 pp` inversion!

---

## 3. Paper Structure (9 Pages Main + Appendix)

- **§1 Introduction**: Dialectical motivation (`ice cream → sun cream → shoe cream` refined into four-way separation: Build / Use / Revise / Certify); summary of findings including honest external falsification.
- **§2 Related Work**: Direct positioning against **EPIG** (Bickford Smith et al., AISTATS 2023), **Bayesian Active Search** (Garnett ICML 2012; Jiang ICML 2017), **CEGIS / CEGIS(T)**, and **SyGuS neural-guided synthesis** (Euphony PLDI'18, Probe OOPSLA'20, Bustle ICLR'21).
- **§3 DO-CDA Architecture & Theory**: L0–L3 layers + Propositions 1–4.
- **§4 Controlled Epistemic Discovery (`W1–W6`, `G0-9`)**: Exact DPDT v2 scoped transport, Kronecker $O(k 2^k)$ WMC (`<1e-12`), honest reporting of RB-SMC `0.02048 > 0.02` threshold miss.
- **§5 Continual Internal Discovery (`sci4d`, `prog`, `G0-10`, Stage-3 `N=48`, P1/P2 `N=48`)**:
  - `G0-10` coarse-CNF falsification (`55.56%`).
  - Stage-3 `N=48` honest Build–Use divide (`Transfer PASS 47/0/1`, `CrossBrier FAIL -0.44 pp`).
  - P1 `FTR` negative result (`-0.755 pp [14/0/34]`).
  - P2 `48/0/0` causal waterfall (`B00 → B01 → B11_Base [-4.22 pp] → B11_ProofZeroW0 [+6.33 pp] → B11_Full [+1.52 pp]` + `-626.5` verif calls).
- **§6 Independent External Validation (`SyGuS-Comp 2019 PBE_SLIA`, `N=48`)**:
  - 90 canonical official FlashFill/StackOverflow families, 9-kind sound static string abstract interpreter (`0` false refutations across `~85k` ASTs).
  - Universal `C0` win (`B01 = 0.0991`, `+54.8%` relative solve rate `48/0/0` vs `B00`, `2.74×` vs `NoLearn_C0`).
  - Honest external falsification of `w0[-1] = -2.0` (`-2.90 pp [4/1/43]`) confirming Proposition 4, and external confirmation of Build–Use tax (`A10 -0.78 pp`).
- **§7 Discussion, Limitations & Reproducibility**: Full SHA-256 manifest, raw per-block vectors, exact 7-component additive wall-clock ledgers.

---

## 4. Zero-Overclaim Claims–Evidence Matrix

| Claim | Status | Exact Backing Evidence | Hard Boundary / Explicit Caveat |
| :--- | :--- | :--- | :--- |
| Sound `C0` refutation firewall universally improves solve rate & cuts verifier cost with `0` conflicts | **SUPPORTED (Internal + External)** | `sci4d +11.9 pp`; `prog +58.64 pp (48/0/0)`; **SyGuS-SLIA `+3.51 pp` (`+54.8%` rel, `48/0/0`)**, `0` false refutations (~85k ASTs) | Requires domain-appropriate sound static abstract interpreter |
| Untyped negative retention can poison ranking, whereas typed `proof_kind_vec` (`w0=0`) explains away poisoning | **SUPPORTED (Dense Internal) / SAFE-NEUTRAL (Sparse External)** | `prog N=48`: `B11_Base -4.22 pp`, `ProofZeroW0 +6.33 pp (48/0/0)` & `+2.11 pp (42/0/6)` vs `B01`; SyGuS-SLIA: `0.0975` vs `B01 0.0991` (tie) | Gains over `B01` require dense cross-task shared feature covariance |
| Fixed signed prior `w0[-1] = -2.0` is universally beneficial | **REFUTED EXTERNALLY** | `prog +1.52 pp`, **SyGuS-SLIA `-2.90 pp (4/1/43)`** | **DO NOT CLAIM**; report as Proposition 4 inversion warning! |
| Epistemic DPDT v2 scoped transport + CrossBrier cuts probes in structured symbolic building | **SUPPORTED (Controlled Symbolic)** | `W1 -80%`, `W2 -43.3%`, `CrossBrier 6.9×`, Kronecker `<1e-12` | Scoped to identifiable symbolic structures; `G0-9` RB-SMC `0.02048 > 0.02` |
| CrossBrier / BALD / Rank-1 FTR outperform pure `C0`-filtered exploitation in finite-budget program satisficing | **REFUTED (Internal + External)** | `prog`: `A11 -1.03 pp`, `A10 -0.59 pp`, `FTR -0.755 pp (14/0/34)`; SyGuS-SLIA: `A10 -0.78 pp` vs `S+C0`, `-3.67 pp` vs `B01` | Core evidence for the **Build–Use Objective Divide** (Proposition 2–3) |
