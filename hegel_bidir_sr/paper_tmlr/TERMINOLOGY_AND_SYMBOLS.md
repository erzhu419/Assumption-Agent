# Terminology and Symbols

## 1. Coupling Classes & Theoretical Objects
| Symbol | Canonical Term | Meaning |
| :--- | :--- | :--- |
| $\mathcal{U}$ | Unrestricted whole-path coupling | Each lane preserves its unconditional full-trajectory law; attains $\min(1, 2p)$ for pass@2. |
| $\mathcal{B}$ | Bicausal online coupling | Each lane preserves its next-token conditional law given both histories; solved by Bellman recursion $V_t(h_1, h_2)$. |
| $\mathcal{L}$ | Shared prefix-order shifted arithmetic lattice | Single prefix-indexed token ordering independent of uniform shift, offsets $\{0, 1/2\}$. |
| $p$ | Single-sample pass probability | Marginal probability that a single trajectory succeeds. |
| $\Delta_2^\star$ | Sharp two-step separation | $\sup_{\text{depth-2 trees}} (P_{\mathcal{U}}^* - P_{\mathcal{B}}^*) = 3 - 2\sqrt{2}$. |
| $G_T$ | Attained single-path depth-$T$ gap | $(2^{1-1/T} - 1)^T \to 1/4$ as $T \to \infty$. |
| $G_3^\star$ | Optimal depth-3 separation | Lower-bounded by $(\sqrt{2}-1)/2 \approx 20.711\text{ pp}$ (strictly exceeds $G_3 \approx 20.268\text{ pp}$). |
| $A, B$ | Touch-certificate indicators | $A = \mathbf{1}_{N=0, \text{any touch}}$, $B = (N-1)_+ - (R-1)_+$; mean gain $\le \min\{\mathbb{E}A, \mathbb{E}B\}$. |
| $(\mathcal{I}, \mathcal{T}, \mathcal{A}, \mathcal{C})$ | Access--cost four-tuple | Information structure, release timing, admissible actions, and fixed/call cost vector. |

## 2. Internal-to-Academic Name Mapping (Do NOT Leak Internal Codes in Main Prose)
| Internal Label | Canonical Academic Name in Paper |
| :--- | :--- |
| `Arm E` (LLM) | Independent sampling (`IID`) |
| `Arm C` (LLM) | Descending-order arithmetic QMC (`Desc-Arith`) |
| `Arm M` / `Z01` | Reflected midpoint arithmetic QMC (`Mirror-Arith`) |
| `Arm R` / `Z02` | Prefix-keyed random-orientation arithmetic QMC (`RandPrefix-Arith`) |
| `Arm S` (Turn 5) | Shared per-timestep random-permutation arithmetic QMC (`SharedPerm-Arith`) |
| `Arm J` (Turn 5) | Independently jittered equal strata (`Jittered-Strata`) |
| `Arm E` (solvers) | Matched-access legal hindsight (`Hindsight`) / Delayed incumbent (`Delayed-Inc`) |
| `Arm C` (solvers) | Empirical pilot-ratio selector (`Pilot-Ratio`) |
| `Arm B` (solvers) | Native majority baseline (`Native`) |
| `Arm D` (solvers) | Exact-key cache (`Exact-Cache`) |
| `Arm F` (solvers) | Forecast early-certificate policy (`Forecast-Early`) |
| `Y02` | Prospective three-regime solver study |
| `Y02b` | Crossed access-by-cost solver ablation |
| `Z03` | 95-route empirical failure-boundary archive |
