# Constructive–Admissibility Duality for Recursive Scientific Discovery (`CAD_RSI`)

> **Isolation Contract**: Independent Paper 2 research directory on branch `paper2/constructive-admissibility-rsi` (git worktree `.worktrees/cad-rsi-paper2`). Strictly isolated from frozen Paper 1 (`Hegel Machine` U4 on `exp/hegel-u4-perf-t2400`) and from parent-repo legacy directories. Zero U4 files are modified here.

## Core Thesis

We study **Constructive–Admissibility Duality** for recursive scientific discovery: how a living theory tree $\mathcal{H}_t$ evolves bidirectionally under two interacting growth operators:

$$\mathfrak{G}_t = \big(\mathcal{G}_t^{\downarrow},\; \mathcal{G}_t^{\uparrow},\; \pi_t\big)$$

- **Stalactite / Admissibility Operator ($\mathcal{G}_t^{\downarrow}$)**: Top-down exclusion using scope-conditioned scientific constraints, invariants, and empirical falsification envelopes;
- **Stalagmite / Constructive Operator ($\mathcal{G}_t^{\uparrow}$)**: Bottom-up construction using human theoretical structural grammars (Layer 1), historical dialectical revision trajectories (Layer 2), and empirical evidence;
- **Regime-Aware Meta-Scheduler ($\pi_t$)**: Dynamically balances $\mathcal{G}^{\uparrow}$, $\mathcal{G}^{\downarrow}$, and bidirectional collaboration $\leftrightarrow$ using three orthogonal information properties $(q_{\mathrm{sel}}, q_{\mathrm{fid}}, q_{\mathrm{id}})$, physically isolated exploration ($B_0$), joint $(M, z)$ active experimentation, and 3-stage conflict diagnosis leading to scope-splitting Hegelian Aufhebung.

We do **NOT** presume bidirectional evolution always beats single-sided baselines. Following the falsification discipline established in `KG_op`, Phase 0 executes a **1-Week Minimal Kill-Gate** with 4 hard Go/Kill thresholds before any large-scale system or LLM-scale literature pipeline is built.

## Structure

- [00_research_charter_and_kill_gate.md](00_research_charter_and_kill_gate.md): Full dual-model (Neon × ChatGPT 6 Pro) research charter, lineage, math specification, Theorem 1 & 2 prototypes, and 4 Kill Gates.
- [workflow/ROADMAP.md](workflow/ROADMAP.md): Adaptive research loop north star (`research-relay-workflow`).
- `src/cad_rsi/`: Deterministic 3-microworld Kill-Gate implementation (`types.py`, `worlds.py`, `data_matrix.py`, `priors_and_experts.py`, `solver_bilevel.py`, `baselines.py`, `metrics_and_gates.py`, `runner.py`).
- `tests/`: Strict math, provenance-isolation, anti-memorization (Gate A/B/C), and equal-budget tests.
- `scripts/run_kill_gate_smoke.py`: Fast end-to-end smoke verification.
