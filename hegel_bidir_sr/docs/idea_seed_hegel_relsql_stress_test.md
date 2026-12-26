# IDEA_SEED Pre-Implementation Stress-Test (Option 3 Pivot A+B): `Hegel-RelSQL` — Non-Materializing Relational Key-Witness Quotienting & Monotone Pre-Construction Pruning for Multi-Table SQL-by-Example

**Date:** 2026-12-26  
**Repository:** `https://github.com/erzhu419/Assumption-Agent`  
**Active Branch / Worktree:** `feat/hegel-bidir-align-sr` (base `HEAD` before this commit: `20bfb68f2ac3c578b466bf5113ca68af4741e370`; **0 modified bytes** in `Hegel Machine/`, `exp/exit2-audit-toolkit @ 0f5d4a92b`, or `feat/hegel-o2o-universal @ a96a1ff46`)  
**Stage:** Option 3 Technical Pivot Pre-Implementation Stress-Test (**ZERO solver code written yet** — strictly responding to Turn-1 `PIVOT` ruling on `hegel-quotient-code-gpt`)

---

## 1. Systematic 2024–2026 Scout: Why We Abandoned `SLIA / BV / DeepCoder / ARC` AND Ruled Out 4 Other Domains

Following Turn 1's verified `PIVOT` ruling (which confirmed `Simba` PLDI 2023 overlap, the `Arm E1/E2` same-point dominance theorem, `DryadSynth` `753/753` BV saturation, `Probe` `6/70` unrealizable SLIA files, `Herb` vs `Neo-pldi18` DeepCoder split, and `arc-dsl` DAG/higher-order complexity), the user authorized **Option 3**: abandon all four prior domains completely and scout the 2024–2026 PLDI/POPL/OOPSLA/VLDB/IJCAI frontier for a **genuinely relationally coupled, 100%-expressible domain** where ALL strong classical solvers stall and **Pivot A (Relational Quotient Composition)** + **Pivot B (Explanation-Directed Pre-Construction Pruning / Backjumping)** can genuinely beat `E1/E2` on wall-clock time.

### 1.1 Domains Audited & Immediately Rejected (Zero Wishful Thinking)
1. **Recursive Functional Synthesis (`Trio`, POPL 2023 / JFP 2025; `Burst`, POPL 2022):** `Trio` already solves up to **`98%`** of standard `Myth`/`Smyth`/`Burst` benchmarks via block-based pruning — saturated.
2. **Relational Inversion / Comparators (`Relish`, OOPSLA 2018, `https://github.com/utopia-group/relish`):** Small suite (`19` comparators where `Relish` already solves **`95%`** + string encoder/decoder suite largely solved by HFTAs) — too small / near-saturated.
3. **Inductive Logic Programming / Datalog (`Popper`, `Combo`, `Joiner` IJCAI 2024, `NOPI` AAAI 2024, `MaxSynth` — Oxford `logic-and-learning-lab`):** Already implements BOTH Pivot B (ASP learning-from-failures conflict constraints) AND bottom-up SAT rule joining (`Joiner`) — crowded / directly owned.
4. **Blaze String (`108` tasks) & Blaze Matrix (`39` tasks):** Audited via `Foresighter` (PLDI 2026, `arXiv:2604.13290`, Table 5): `ForesighterMatrix` solves **`39/39` (`100%`, `0.086s` avg)** and `ForesighterString` solves **`90/108` (`0.094s` avg, identical to `Blaze`)** — saturated.
5. **Classic `AutoPandas` (OOPSLA 2019, `26` tasks) / `Gauss` (OOPSLA 2021):** Small benchmark scale (`26` real tasks) and `Gauss` requires user-intent graphs + already implements graph conflict learning.

---

## 2. The One Surviving High-Headroom Relational Benchmark: Multi-Table, 17-Example SQL-by-Example (`OutSystems/CUBES` × `ForesighterSQL` PLDI 2026)

### 2.1 Verbatim Audited Empirical Landscape (`arXiv:2604.13290`, `arXiv:2203.04995`, `arXiv:2010.05807`, `OutSystems/CUBES`)

We directly audited the full arXiv HTML of **`Foresighter` (PLDI 2026, `https://arxiv.org/abs/2604.13290`, Zenodo artifact `https://zenodo.org/records/19078478` / DOI `https://doi.org/10.5281/zenodo.19078478`)**, **`CUBES` (FASE 2024 / FAC 2025, `https://arxiv.org/abs/2203.04995`, `https://github.com/OutSystems/CUBES`)**, **`PATSQL` (VLDB 2021, `https://arxiv.org/abs/2010.05807`)**, and the raw CSV/YAML files in `OutSystems/CUBES`:

- **Dataset (`https://github.com/OutSystems/CUBES/blob/main/instances.csv`, `3,866` raw tasks -> `3,817` executable with 17 non-overfitting I/O examples each in `Foresighter` §5):**
  - Breakdown by subset (`instances.csv`): `spider: 3,690` (`https://github.com/OutSystems/CUBES/tree/main/tests-examples/spider`), `scythe: 108` (`recent-posts: 51`, `top-rated-posts: 57`, `https://github.com/OutSystems/CUBES/tree/main/tests-examples/scythe`), `textbook: 35` (`https://github.com/OutSystems/CUBES/tree/main/tests-examples/textbook`), and `33` SQL-tutorial tasks (`https://github.com/OutSystems/CUBES/tree/main/tests-examples`).
  - Breakdown by table count (`instances.csv`): `1` table: `2,267`; **`2` tables: `1,235`; `3` tables: `331`; `4` tables: `29`; `5` tables: `4`** (`1,599` multi-table tasks total; **`920`** tasks with `tables >= 2` AND `sql_hardness in {hard, extra}` or `loc >= 3`!).
  - Public timeout manifest in `OutSystems/CUBES/groups/cubes_timeouts.dis.instances`: **`297` explicit named `CUBES` timeout tasks** (`spider: 262`, `scythe: 29`, `tutorial-subset: 5`, `textbook: 1`), including classic multi-table joins (e.g., `spider/club_1/0009` 3-table join, `spider/tracking_grants_for_research/0009` 3-table join, `spider/store_1/0056` 2-table join+groupby) and `GroupBy` self-joins (`scythe/top_rated_posts/051`, `scythe/top_rated_posts/012`: `IJoin(x, GroupBy(x))`, which ARE expressible in `ForesighterSQL`'s Fig. 9 grammar!).
- **PLDI 2026 SOTA Evaluation (`ForesighterSQL`, `3,817` 17-example tasks, `600s` timeout, Xeon Gold 6154 / 192 GB RAM, SQLite 3.46):**
  - **`ForesighterSQL` (PLDI 2026 SOTA):** Requires **`5.0 hrs` + `51.0 GB`** offline FTA + **`7.2 hrs` + `16.8 GB`** offline reachability oracle (`67.8 GB` total!), solves **`2,604 / 3,817` (`68.2%`)**, median `0.01s`, avg `22.0s`.
  - **`CUBES` (FASE 2024 / FAC 2025, bespoke SMT + `rpy2`/`dplyr` + domain hints):** Solves `~15%` fewer (`~2,264 / 3,817`).
  - **`PATSQL` (VLDB 2021):** Solves `~33%` fewer (`~1,958 / 3,817`).
  - **`BlazeSQL` (CEGAR FTA refinement):** Solves the fewest (up to `391K` refinement steps, avg `8K`; authors note *"predicates discovered locally do not prune away many programs"*).
  - **EXACT VERIFIED EXPRESSIBLE JOINT-MISS HEADROOM (`Foresighter` §5.1–§5.2):**
    - Total unsolved by `ForesighterSQL` at `600s`: `1,213 / 3,817`.
    - Subtract `653` DSL-inexpressible (`HAVING`: 149, scalar subqueries: 98, `INTERSECT`: 97, `EXCEPT`: 66, complex `LIMIT`: 60) ->
    - **`543` EXPRESSIBLE TASKS IN `ForesighterSQL`'S OWN FIG. 9 DSL TIMED OUT AT `600s` DURING CONCRETE FTA CONCRETIZATION (`CFTA`)!**
    - `CUBES` solved `148` of those `543` (`235 - 87` unsupported), leaving **`~395` 100%-FIG.9-EXPRESSIBLE SQL BENCHMARKS MISSED JOINTLY BY BOTH `ForesighterSQL` (PLDI 2026) AND `CUBES` (FASE 2025) AT 10 MINUTES!**

### 2.2 Exact Verified Structural Blind Spot in ALL Existing SQL Synthesizers (Primary-Source Proof!)
Direct inspection of the primary papers and code revealed **WHY** multi-join / complex-filter SQL breaks every existing SOTA synthesizer:

1. **`ForesighterSQL` (PLDI 2026, `arXiv:2604.13290`, Figs. 13, 17, 18 & Table 1c):**
   - Its `IJoin` abstract transformer literally sets:
     $$\llbracket \text{IJoin} \rrbracket^\sharp(\text{NumRows}_{Q_1}(\sigma_{1,1}, \sigma_{1,2}), \text{NumRows}_{Q_2}(\sigma_{2,1}, \sigma_{2,2}), \phi) := \text{NumRows}_{Q'}(0, \sigma_{1,2} \times \sigma_{2,2})$$
     and pure unary column-index shifting on `SubsetOf` and `ColType` — **100% ignoring the join predicate $\phi$ and ALL key-domain / tuple-lineage coupling!**
   - Its `Filter` abstract transformer sets $\llbracket \text{Filter} \rrbracket^\sharp(\text{NumRows}_Q(\sigma_1, \sigma_2), \phi) := \text{NumRows}_{Q'}(0, \sigma_2)$ — **100% ignoring predicate semantics!**
   - Furthermore, it slices on **only 1 example $e_1$**, then runs concrete bottom-up CFTA concretization over SQLite, exploding to up to **`8.6M` CFTA states and `6.9M` SQLite queries** with **`64.7%` median (`60.7%` avg, up to `96.6%` max!) of wall-clock time spent in SQLite execution!** (Note: this makes Amdahl's avoidable fraction $f$ huge — `0.65–0.96` vs `0.05` in DeepCoder — though we MUST separate in-memory speed from algorithmic pruning in our ablation!)
2. **`PATSQL` (VLDB 2021, `arXiv:2010.05807`, Figure 7):**
   - Literally defines its top-down table-inclusion propagation rules as:
     $$\text{Propagate}(\_, \text{Join}) = \top, \quad \text{Propagate}(\_, \text{LeftJoin}) = \top, \quad \text{Propagate}(\_, \text{Group}) = \top$$
     Completely losing ALL backward constraints the instant a query crosses a `Join`, `LeftJoin`, or `GroupBy`!
3. **`Scythe` (PLDI 2017, Wang et al.):**
   - Evaluates abstract queries by setting `WHERE □ = TRUE` and **materializing the full concrete over-approximate join tables in memory**, which explodes on large tables / multi-way joins and lacks multi-example `OE` quotienting or conflict-clause backjumping (`49.5%` on 1-example `CUBES` Table 4 vs `79.4%` `CUBES-Seq`).
4. **`CUBES` (FASE 2024 / FAC 2025, `OutSystems/CUBES/squares/decider.py`):**
   - Evaluates full programs via `rpy2` / `dplyr` and extracts only a 3-valued scalar `RowNumberInfo` (`MORE_ROWS / LESS_ROWS / UNKNOWN`) without fine-grained relational tuple-witness pruning.
5. **`Libra` (VLDB 2023):** Restricted strictly to Select-Project-Join (`SPJ`) — cannot express `GroupBy`, aggregations, `LJoin`, `Distinct`, or `GroupBy` self-joins.
6. **`ECTA` (ICFP 2022, Koppel et al.) & `Simba` (PLDI 2023, Yoon et al.):** `ECTA` handles structural equality constraints across subtrees in type-directed Haskell synthesis (not dynamic multi-example relational join-key lineage over tables); `Simba` performs unary per-hole forward-backward abstract interpretation (misses coupled binary `IJoin(Q1, Q2)` when both unary projections are non-empty!).

---

## 3. Proposed Mechanism Under Stress-Test: `Hegel-RelSQL` (Pivot A + Pivot B Over `ForesighterSQL` Fig. 9 DSL)

We target `ForesighterSQL`'s exact clean Figure 9 SQL grammar (`Project`, `Filter`, `GroupBy`, `Distinct`, `IJoin`, `LJoin`) with **ZERO offline 68 GB presynthesis** and **in-memory columnar evaluation** (shared identically by ALL baselines `E0/E1/E2/F`!).

### 3.1 Pivot A — Non-Materializing Relational Key-Witness Quotient Composition ($S_1 \neq \emptyset, S_2 \neq \emptyset$, Yet $K_1 \cap K_2 = \emptyset$)
Consider a candidate equi-join `IJoin_{c1 = c2}(Q1, Q2)` situated below any non-aggregating chain of `Project / Filter / Distinct / IJoin` (or below `GroupBy` with respect to its **group-key columns**), with output column mapping `(L1 from Q1, L2 from Q2)` covering a subset of output columns of $O_e$:
- For each active example $e \in E_{\text{active}}$ and each required output row $r^* \in O_e$:
  - Define the **left witness key set**:
    $$K_1^{(e)}(r^*; L_1, c_1) := \{\, r_1[c_1] \mid r_1 \in Q_1^{(e)},\; r_1[c_1] \text{ IS NOT NULL},\; \pi_{L_1}(r_1) = \pi_{L_1}(r^*) \,\}$$
  - Define the **right witness key set**:
    $$K_2^{(e)}(r^*; L_2, c_2) := \{\, r_2[c_2] \mid r_2 \in Q_2^{(e)},\; r_2[c_2] \text{ IS NOT NULL},\; \pi_{L_2}(r_2) = \pi_{L_2}(r^*) \,\}$$
- **Sound Necessary Relational Condition (Checked WITHOUT Materializing `Q1 ⋈ Q2`!):**
  $$\forall e \in E_{\text{active}},\; \forall r^* \in O_e:\quad K_1^{(e)}(r^*) \cap K_2^{(e)}(r^*) \neq \emptyset$$
  - *(For inequality joins `c1 < c2`, replace set intersection by exact bound check $\min(K_1) < \max(K_2)$; for `LJoin`, right-side witness is required only on rows $r^*$ where $\pi_{L_2}(r^*)$ has at least one non-NULL value; for bag-preserving queries without `Distinct`, also enforce $\sum_{k \in K_1 \cap K_2} \text{cnt}_1(r^*, k)\cdot \text{cnt}_2(r^*, k) \ge \text{mult}_{O_e}(r^*)$.)*
- **Why Unary Checks (`ForesighterSQL`, `PATSQL`, `Simba`) Miss This:** Both `Q1` and `Q2` contain valid column subsets matching $\pi_{L_1}(O_e)$ and $\pi_{L_2}(O_e)$ ($K_1^{(e)}(r^*) \neq \emptyset$ and $K_2^{(e)}(r^*) \neq \emptyset$), yet the **relational key-witness intersection $K_1 \cap K_2$ is empty** on at least one output row $r^*$!
- **Quotient Indexing:** All subqueries $Q_1$ sharing the identical per-row witness-key map $r^* \mapsto K_1^{(e)}(r^*)$ collapse into one **relational quotient signature**; checking a join candidate intersects pre-indexed key sets per output row **without ever materializing the full join table**!

### 3.2 Pivot B — Monotone Explanation-Directed Pre-Construction Pruning / Backjumping (`F-early`)
Whenever `IJoin_{c1 = c2}(Q1, Q2)` fails on a **single minimal witness conflict $(e, r^*)$** (i.e., $K_1^{(e)}(r^*) \cap K_2^{(e)}(r^*) = \emptyset$):
- **Monotonicity Lemma (Guarded):** For any operator $op \in \{\text{Filter}_\psi,\; \text{Distinct},\; \text{IJoin}_\psi(\cdot, Q_3)\}$, the witness key set is **strictly anti-inflationary**:
  $$K_{op(Q)}^{(e)}(r^*; L, c) \subseteq K_Q^{(e)}(r^*; L, c)$$
  *(Explicitly guarded: `GroupBy` is non-monotone on newly synthesized aggregate columns, though monotone on group-key columns; `LJoin(Q1, Q3)` is monotone on `Q1` columns and non-monotone on NULL-padded `Q3` columns.)*
- **Pre-Construction Descendant Pruning (`F-early` — Strictly Beats Same-Point `E1/E2`!):**
  - If the unfiltered/shallow parent pair `(Q1, Q2)` already yields $K_1^{(e)}(r^*) \cap K_2^{(e)}(r^*) = \emptyset$, then **NO descendant pair** $(Q_1', Q_2')$ obtained by applying ANY sequence of monotone operators (`Filter`, `Distinct`, extra `IJoin`s) to `Q1` or `Q2` can EVER satisfy $K_{Q_1'}^{(e)}(r^*) \cap K_{Q_2'}^{(e)}(r^*) \neq \emptyset$!
  - We record the **minimal witness conflict clause** $(e, r^*, c_1=c_2, L_1, L_2, Q_1, Q_2)$ (checked in O(1) on that single witness row $(e, r^*)$) to **prune the entire monotone descendant family BEFORE constructing ANY filtered or nested-join subqueries**!
  - Furthermore, if a 3-way join `IJoin(IJoin(Q1, Q2), Q3)` fails at an inner join `(Q1, Q2)` because `(Q1, Q2)` already loses a witness for row $r^*$ independent of `Q3`, we **backjump past ALL choices of `Q3` and ALL filter predicates on `Q1, Q2, Q3`**!

---

## 4. Corrected Equal-Evaluator Anti-Illusion Ablation Ladder

Learning directly from Turn 1's `E1/E2` discipline, **ALL arms (`E0`, `E1`, `E2`, `F_A`, `F_{A+B}`) run on the EXACT SAME fast in-memory columnar SQL evaluator** (so `F` gets ZERO credit for merely eliminating SQLite IPC or `rpy2` overhead!):

- **External SOTA References:** `ForesighterSQL` (PLDI 2026), `CUBES` (FASE 2024/2025), `PATSQL` (VLDB 2021), `Scythe` (PLDI 2017), plus **`Raw-LLM / Raw-Reflect` (`gpt-6.3-astra`) on anonymized-schema (`T0.c0, T1.c1`) 17-example tables**!
- **`Arm E0` (Fast In-Memory Unary Baseline):** Shared fast in-memory evaluator + bottom-up `OE` + `Foresighter`-style unary abstraction (`NumRows`, `NumCols`, `SubsetOf`, `ColType`) across active examples.
- **`Arm E1` (Fast In-Memory `Scythe` + `PATSQL` Control):** `E0` + `PATSQL`-style projection lifting + `Scythe`-style eager parent-level concrete over-approximate join evaluation (evaluating unfiltered `IJoin(Q1, Q2)` concretely and checking output row containment before trying `Filter`s).
- **`Arm E2` (Exact-Key Cached `E1`):** `E1` + exact-key caching of positive/negative table/sketch evaluations.
- **`Arm F_A` (Pivot A Only):** Replaces materialized concrete join pruning in `E2` with **non-materializing relational key-witness intersection** ($K_1^{(e)}(r^*) \cap K_2^{(e)}(r^*)$ across multi-example quotient classes).
- **`Arm F_{A+B}` (Full Pivot A + Pivot B):** `F_A` + **monotone witness conflict-clause pre-construction pruning & backjumping** (tracking minimal failing row $(e, r^*)$ to prune all monotone `{Filter, Distinct, IJoin}` descendants & irrelevant outer join branches before construction).

---

## 5. Six Ruthless Stress-Test Questions for `6.3 Astra Pro` (Reply in English)

Please apply the **EXACT SAME merciless PLDI / VLDB / NeurIPS scrutiny** you used in Turn 1 to try to **KILL** `Hegel-RelSQL` **before** we write a single line of code:

1. **Prior-Art Collision Audit (`Scythe`, `PATSQL`, `CUBES`, `ForesighterSQL`, `Gauss`, `ECTA`, `Morpheus`)**:
   - Did we miss ANY prior SQL/relational synthesis paper that **already** performs non-materializing multi-example join-key witness intersection ($K_1(r^*) \cap K_2(r^*) = \emptyset$) + monotone descendant-family conflict pruning (`F-early`)?
   - Specifically: how much of Pivot B (`Filter`/`IJoin` anti-inflation pruning from an unfiltered parent join) is **already functionally captured by `Scythe` (PLDI 2017)** (`WHERE □ = TRUE` abstract query evaluation), and how much is **already captured by `ForesighterSQL` (PLDI 2026)** if you simply slice on 2–3 examples or swap SQLite for an in-memory engine?

2. **Verified Headroom & Trivial-Fix Audit on `ForesighterSQL`'s `543` Expressible Timeouts (`~395` Joint Misses with `CUBES`)**:
   - Look closely at `ForesighterSQL` §5.1 Table 1(c): `64.7%` median (`96.6%` max) of runtime is SQLite execution, and it slices on only $e_1$.
   - **Hard Question**: Would **`Arm E0/E1`** (just swapping SQLite for an in-memory evaluator + `Scythe`-style unfiltered parent check + checking 2–3 examples instead of 1) **ALREADY solve 80–90% of those `543` timeouts** — leaving too little headroom for `Arm F_A / F_{A+B}` to prove a flagship algorithmic advance?!
   - Also check the **exact composition** of `OutSystems/CUBES` (`3,690` Spider + `108` Scythe + `35` Textbook + `33` SQL-tutorial subset): what fraction of the `~395` expressible joint misses are actually multi-join / self-join-GroupBy queries (`IJoin`/`LJoin`) vs single-table complex `Filter` predicate synthesis (`WHERE col1 > c1 OR col2 < c2` — where our join-key witness mechanism wouldn't even fire!!)?

3. **Raw-LLM Ceiling Attack (Anonymized Schema vs Raw Schema on `Spider` / `Scythe` 17-Example PBE)**:
   - Even with anonymized table/column names (`T0.c0, T1.c1`) and ZERO natural language question, `Spider` queries are relatively clean SQL patterns (`2–3` joins + simple `WHERE`/`GROUP BY`). Would `Raw-LLM` / `Raw-Reflect` (`gpt-6.3-astra`, 5–10 execution-feedback turns) ALREADY solve `50–80%` of the multi-join `ForesighterSQL` timeouts, undermining a NeurIPS/ICML story (or is this strictly a **PLDI / VLDB** deterministic-synthesis paper where zero-LLM-call sub-second synthesis is the right venue)?

4. **Soundness & Edge-Case Audit of Section 3.1–3.2 (SQL 3-Valued Logic, Bags, `GroupBy`, `LJoin`, Inequality/Disjunctive Joins)**:
   - Stress-test every potential soundness bug in $K_1^{(e)}(r^*) \cap K_2^{(e)}(r^*) \neq \emptyset$ and monotone descendant pruning:
     - `NULL` semantics in `IJoin` vs `LJoin` vs `GroupBy` (`NULL` groups match in SQL `GROUP BY` but NOT in `IJoin ON a = b`!);
     - Column-mapping ambiguity when multiple columns in `Q1` / `Q2` could map to output columns of $O_e$ (you can only prune a join `(Q1, Q2, c1=c2)` if **NO** valid column mapping `(L1, L2)` survives — how fast does the number of candidate column mappings grow?);
     - Joins sitting **below `GroupBy` / aggregations** (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`): when `O_e` only contains `COUNT(*)` (like `spider/club_1/0009`!), $L_1 = L_2 = \emptyset$ — does $K_1 \cap K_2$ degenerate to mere non-emptiness of the join (`any matching key exists`), which is almost always true?! **CHECK THIS CAREFULLY!**

5. **Killer Ablation Prediction (`Arm F_{A+B}` vs `Arm E1/E2` on Equal Fast In-Memory Evaluator)**:
   - Given equal in-memory execution, how does **non-materializing key-witness intersection (`F_A`)** actually compare in wall-clock speed against **`E1` (actually running an in-memory hash join on small 10–100 row PBE tables!)**?
   - Think brutally: in `OutSystems/CUBES/instances.csv`, input tables often have only `5–100` rows! Executing an in-memory hash join on two 50-row tables takes **10 microseconds**! If `E1` can materialize the actual hash join in 10 microseconds, when (if ever!) does `F_A`'s key-witness index beat `E1`, and when does `F_{A+B}`'s monotone conflict backjumping beat `E2`?!

6. **Concrete Verdict (`GO` / `CONDITIONAL GO (Narrowed)` / `PIVOT` / `NO-GO`) + 1-Week Falsification Gate OR Clean Stop Recommendation**:
   - Give an unflinching verdict. If **`GO` / `CONDITIONAL GO`**, specify the exact smallest 1-week falsification pilot (`N = 30–50` verified expressible tasks from `OutSystems/CUBES`, exact Day-1/Day-3/Day-5 numeric kill gates). If **`NO-GO` / `PIVOT`**, tell us bluntly whether ANY open relational synthesis benchmark survives all checks OR if the honest, highest-EV engineering move is now to **close the symbolic-quotient exploration cleanly** and execute `Exit-2` / `Hegel-O2O`.
