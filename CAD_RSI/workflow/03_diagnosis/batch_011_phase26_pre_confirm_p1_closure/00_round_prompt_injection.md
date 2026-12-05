# Round 10 — Code & Experiment Loop Prompt Pack

- **Batch**: `03_diagnosis/batch_011_phase26_pre_confirm_p1_closure`
- **Loop Type**: `code`
- **Codex Audit Enabled**: `True`
- **North-Star Roadmap Anchor**: `/home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/workflow/ROADMAP.md`

## 0. Mandatory North-Star Roadmap Check (Prevent Drift & Allow Principled Pivots)
Always cross-check this round against `/home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/workflow/ROADMAP.md` (original architecture, core research thesis, and prior approved revisions):
1. Does this round's work advance the core thesis and main-contribution ablations rather than drifting into local micro-fixes or shortcuts?
2. If empirical results reveal that an early roadmap assumption was overly vague or flawed, explicitly propose a `ROADMAP_UPDATE` (with evidence) and update `workflow/ROADMAP.md` instead of silently drifting.

## 1. Mandatory Previous-Issue Resolution Check (Injected into Codex & Web Pro Prompts)
Verify **each** open item from the previous round and mark it `RESOLVED`, `PARTIAL`, or `UNRESOLVED` (explicitly catch premature closure claims, cheating/shortcuts, or newly introduced regressions/leaks):

- **[V1-P1-4 | P1 | audit]** 
- **[V1-P1-5 | P1 | audit]** 
- **[R8-P1-2 | P1 | web_audit_6pro]** KG2 threshold clarification: frozen code checks per-bad-prior Retention>=0.70 and Recovery>=0.50 (NOT RejRecall>=70%); in v2_B only wrong_plausible fails (68.1%/38.9%).
- **[R8-P1-4 | P1 | web_audit_6pro]** LOW_q_fid OLS-lottery attribution requires controlled matched-input L2 vs Huber 2x2 (verified seed=2 0.0945->12.4943 was heldout_mse_all, but single cell does not quantify total gap).
- **[R8-P1-5 | P1 | web_audit_6pro]** Retract 16% minimax theorem and fully distribution-free phrasing; state Gaussian-inlier + bounded-bias/contamination envelope accurately; defer E_t^persistent & H_0^transfer.
- **[R8-P1-6 | P1 | web_audit_6pro]** Report FAR_global=0.56%, conditional error 1.45%, coverage 38.3% together; frame val_global_ucb as empirical safeguard benefiting A and F equally.
- **[R9-P1-1 | P1 | codex_audit]** Within-regime KG1 comparator selection should use within-regime IU max-p across active single-sided comparators (including A_fair_coverage) + nested cluster resampling before 40-regime Holm.
- **[R9-P1-2 | P1 | codex_audit]** Reconcile world.fit_call_count before reset in runner.py and check B0 reservation floors + within-cell parity across B0 arms in GLOBAL_INTEGRITY_GATE.
- **[R9-P1-3 | P1 | codex_audit]** Freeze dedicated Phase 2.6 confirmation evaluator over paired raw rows emitting all 5 preregistered fresh-seed continuation criteria directly.

## 2. Standard Code-Loop Audit Questions (Tier-1 Codex & Tier-2 ChatGPT 6 Pro)
1. **Previous-Issue Closure**: Are all defects/counterexamples from the previous audit genuinely resolved in code and verified on fresh runs (no shortcuts or narrative-only patches)?
2. **Convergence & Main-Contribution Ablation**: Do experimental metrics show convergence, and does the core mechanism's ablation beat bare baselines and previous milestones without alternative explanations or leakage?
3. **Roadmap Alignment & Next Direction**: Relative to `workflow/ROADMAP.md`, is there any remaining high-leverage next direction or necessary experiment — OR can we declare the code stage complete?
4. **Dual-Model Convergence Declaration**: Explicitly state at the end of your reply:
   - Severity-tagged issues: `P0` (blocking bug/leak/ledger flaw), `P1` (important), `P2` (minor)
   - `new_direction_proposed`: `yes` / `no`
   - `disagreement_status`: `aligned` / `minor` / `ping_pong` (flag if asking to revert something the other model intentionally changed)
   - `goal_achieved`: `yes` / `no` (whether code stage can be considered complete)
   - `verdict`: `code_stage_complete` | `ready_for_paper` | `milestone_passed` | `needs_targeted_fix` | `strategic_fork`

## 3. PI Triage Constitution (For Antigravity Neon)
- **MUST FIX** all verified `P0` code bugs, data/eval leaks, cheating/shortcuts, numerical mismatches, and premature closures.
- **PI FINAL AUTHORITY**: Antigravity (Gemini) owns breakthrough direction and final triage decisions; GPT's overly conservative scope-shrink suggestions may be overruled with written rationale in `04_triage_decision.md`.
- Only escalate to Tier-2 ChatGPT Web Pro AFTER Tier-1 Codex clears local code/ledger defects.

## 4. Pre-Live-Experiment & Post-Build Mandatory Audit Gate (Hard Anti-Bypass Rule)
- **Plan Review != Code Review**: A prior blueprint/plan review NEVER waives post-build code audit once implementation is written.
- **Quantified Anti-Skip Line**: NEVER skip external review when changed code lines >= `300` (or >= `150` touching core/runner/eval files), even when unit tests pass 100%.
- **Mandatory Gate Before Launching Paid/Large Live Experiments**: Run `loop_controller.py check-pre-experiment <project_root> --experiment-tier <pilot|confirmation|large_sweep>` before burning live LLM/CLI/GPU runs (requires post-build external audit on current `HEAD` for `pilot`, and BOTH Codex `tier1` + ChatGPT Web `6 Pro` `tier2` post-build audits on frozen `HEAD` for `confirmation`/`large_sweep`).
