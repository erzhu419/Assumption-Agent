# Round 2 Triage Decision (`batch_002_p0_fairness_and_math_remediation`)

- **Audited Commit**: `899e272ed17637857c1633f3c001158226baeb7d` (`paper2/constructive-admissibility-rsi`)
- **Codex Tier-1 Verdict**: `BLOCK` (`P1-4` & `P2` resolved; 11 partial/residual P0 items + 3 P1 items)
- **Neon Triage**:
  - **Accepted Genuine P0s (9)**: `P0-2`, `P0-3`, `P0-5`, `P0-6`, `P0-7`, `P0-8`, `P0-9`, `P0-10`, `P0-11` (real split-independence leak in scheduler, real `StopIteration` at evals=34, real KKT/fallback & point-selection gap, real supermartingale `E[e_t]≈1.116>1` under shipped LH/LL bias, real evaluator in-sample Gate B comparator fit & retroactive operator assignment, real unmatched acquisition/composer in C/E/D, real KG2/KG4 false-GO loophole).
  - **Downgraded to Quick Hygiene Polish (2)**: `P0-1` (the 2 fits were post-run evaluator comparator fits, NOT learner fits; fixed cleanly alongside `P0-5` by fitting comparator on training data with a fresh evaluator world instance) and `P0-4` (zero learner code parsed `ideal_gas_scaling` or `a_cubic_duffing`, but anonymizing learner-facing IDs/tokens in Gate A cleanly hardens future LLM compatibility).
  - **Accepted P1s (3)**: `P1-1` (expected-cells completeness + scale-relative tolerance in exact sign-flip test), `P1-2` (scale-invariant standardized MI quadrature bounded by $\log |\mathcal{C}|$), `P1-3` (pure data-only `Var/c_exp` acquisition across baselines).

## Execution Routing Decision (Section 2B)
All remaining defects are **localized surgical numerical, statistical, fairness, and edge-case precision bugs** after 2 Gemini build/remediation rounds. Per `research-relay-workflow` Section 2B, Neon routes Round 3 (`batch_003_astra_surgical_p0_closure`) via **Neon Harness $\to$ Codex `gpt-6.2-astra` (`ultra`, `workspace-write`)** under a strict file-scope and thesis-preservation contract, followed by an independent `read-only` confirmation pass before launching the full multi-seed Kill-Gate Phase Diagram sweep.
