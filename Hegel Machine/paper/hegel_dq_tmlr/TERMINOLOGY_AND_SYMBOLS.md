# Canonical Terminology & Mathematical Notation (`hegel_dq_tmlr`)

## 1. Canonical Terms (Strict 1-to-1 Usage — Zero Synonym Drift)
- **System / Method Name**: `Hegel-DQ` (used in Methods & Experiments; never "autonomous scientific discovery" or "self-improving agent").
- **Decision Outcome With Abstention**: **accept** ($1$), **reject** ($0$), **defer** (cost $d = 0.25$ vs. wrong decision cost $1.0$, correct decision cost $0$).
- **Information Cost Scale**: **menu units** (normalized at $24$ menu units per unit of decision loss; never dollars or wall-clock seconds in the retrospective replay).
- **Primary External Benchmark (Wind Tunnel)**: **wind-tunnel impulse replay** (Track W; `wt_intake_impulse_v1` cited in Methods/Table only as the Causal Chamber dataset ID).
- **Secondary External Benchmark (Light Tunnel)**: **light-tunnel infrared sensor replay** (Track L1: gain-correction concealment; Track L2: shared-setting crossover).
- **Secondary Battery Benchmark**: **Cambridge EIS archive** (Track C; unsupported).
- **Computational Reuse Controllers**: **dependency-scoped renewal** (proposed certified controller), **matched indexed renewal** (flat indexed-table equivalent), **lazy on-demand recomputation**, **full recomputation**.
- **Acquisition Comparators**: **never query**, **always query**, **calibration-selected static**, **continuous-session reuse**, **cumulative-updating session**, **direct discriminative predictor**, **repeated updating**, **pooled baseline**, **sham-paired control**, **expired-diagnostic control**, **matched numerical selector**, **whole-panel joint selector**, **full-session cache**, **guarded gain model**.

## 2. Mathematical Symbols (Defined Before First Use — Consistent Everywhere)
| Symbol | Meaning | Domain / Units |
|---|---|---|
| $Y \in \{0, 1\}$ | Binary target decision label (e.g., $\mathbf{1}\{H_{\rm cmd} \ge 22.5^\circ\}$ or $\mathbf{1}\{R \ge 128\}$) | Binary |
| $p \in [0, 1]$ | Predicted probability $\mathbb{P}(Y = 1 \mid \cdot)$ | $[0, 1]$ |
| $\hat{a}(p) \in \{0, 1, \text{defer}\}$ | Bayes-optimal action: $1$ if $p > 0.75$, $0$ if $p < 0.25$, defer otherwise | $\{0, 1, \text{defer}\}$ |
| $\ell(\hat{a}, Y)$ | Action loss: $0$ (correct), $0.25$ (defer), $1$ (wrong) | $\{0, 0.25, 1\}$ |
| $X_0, X_1, \dots, X_H$ | Ordinary pilot and subsequent $H$ measurements ($H = 4$ in Wind Tunnel) | $\mathbb{R}^{d_x}$ |
| $Z_0$ | Optional pilot auxiliary diagnostic trace (e.g., 50-sample exhaust RPM) | $\mathbb{R}^{d_z}$ |
| $s \in \mathcal{S}$ | Latent physical or measurement configuration | Finite set |
| $c$ | Stipulated diagnostic acquisition fee (in loss units; $c = 3/24 = 0.125$ in W) | $\mathbb{R}_{\ge 0}$ |
| $c_{\rm local}, c_{\rm ref}, \rho$ | Local probe fee ($1/24$), shared setting fee ($\rho / 24$), dimensionless fee ratio $\rho = c_{\rm ref} / c_{\rm local}$ | $\rho \in \{0.5, 1, 2, 4, 8, 16\}$ |
| $K$ | Panel multiplicity (number of measurements sharing a configuration) | $K \in \{1, 2, 4, 8\}$ |
| $\Delta_i, M, S$ | Local value of shared configuration on item $i$, myopic maximum $M = \max_i \Delta_i$, panel sum $S = \sum_{i=1}^K \Delta_i$ | Menu units |
| $B(Z)$ | Expected downstream Bayes-risk reduction across $H$ requests from observing diagnostic $Z$ | Loss units |
| $D_i = L_i^{\rm skip} - L_i^{\rm query}$ | Realized gross four-request action-loss reduction on campaign $i$ (excluding fee $c$) | Loss units |
| $A_i \in \{0, 1\}$ | Pre-committed adaptive acquisition indicator ($A_i = \mathbf{1}\{\widehat{B}_i > c\}$) | Binary |
| $J_i(b)$ | Total campaign objective $\sum_{j=1}^H \ell_{ij}(b) + c b$ (lower is better) | Loss units |
| $\Gamma = \min_{b \in \{0,1\}} [\overline{J(b)} - \overline{J(A)}]$ | Advantage of adaptive policy over the better static arm | Loss units |
| $NB(q)$ | Per-root net benefit of structural proposal policy at success probability $q \in [0, 1]$ | Loss units |
| $q^*$ | Break-even structural proposal accuracy solving $NB(q^*) = 0$ ($q^* = 1.1043$) | Dimensionless |
| $\theta, \theta_0, \mathcal{B}$ | Physical model parameters, anchor parameters, certified parameter enclosure box | $\mathbb{R}^p$ |
| $g(\theta), \nabla g(\theta_0), M_{\mathcal{B}}$ | Signed decision margin, anchor gradient, verified curvature (Hessian spectral norm) upper bound on $\mathcal{B}$ | Domain-specific |
| $\varepsilon_{\rm num}, \varepsilon_{\rm disc}$ | Verified solver and discretization error budgets | Domain-specific |
