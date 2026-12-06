**`P0_COUNT=0` · `P1_COUNT=4` · `P2_COUNT=1`**  
**Verdict `fix_report_or_bug_first`**

I re-read only the revised report and compared it with the prior audit. Four P1 findings still need correction:

- **§2.1 Certification:** The frozen clean coverage floor is **0.65**. The gate enforces **≤3% operational error for Tree-WithPrior** and **≤1 affected run per dev cell**. The stated all-cell 5% limit and zero formal-MC flags are outside the gate definition. The governing section is **§4.3**.
- **§4.1 E25:** The recall and wire-match counts are corrected. Equal scored utilities leave the claim of identical predictions and identical updates for every improvable sibling unproven.
- **§4.2 Revision:** The 16 paired differences contain **10 gains, 5 exact ties, and 1 regression**. The report gives 9 gains and 6 ties.
- **§4.3 P4:** Clopper–Pearson uses a **lower** confidence bound. The report says `UCB`.

The error clustering and E13 omissions are fixed. One P2 remains in §1. Both runtime readings are now disclosed, but the attribution to a WSL clock step is unverified.