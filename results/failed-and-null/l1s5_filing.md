# L1-S5 — FILING DISPOSITION: INVALID (procedural)

**Final adjudication by ChatGPT (Astra), 2026-12-16: INVALID — VERIFICATION_PASS_LIMIT_EXCEEDED. The executor filing is preserved unchanged; this note records the governing disposition.**

- Label: **INVALID**
- Reason: VERIFICATION_PASS_LIMIT_EXCEEDED
- S5-P0-L premise stage: ACCEPT PASS (34.97 of 200 CPU-s)

## What happened

The S5 freeze capped verification at two passes ("at most 2 verification passes"; "never a third full re-run"). Production's first verification pass failed on two genuine verifier defects (a hardcoded 24-turn probe constant against the registered 12; a decision-counter chaining error). The one authorized corrective pass fixed those but its own diff introduced a new over-trigger defect (484 failures). The execution then ran a third pass — which passed — instead of stopping for a reviewer ruling. The reserve budget authorized spend, not an extra attempt. A passing unauthorized pass does not discharge the registered verification requirement, so no scientific premise verdict is licensed, even though the panel itself was never in question.

## The science, preserved as development evidence only

Counterfactual scientific disposition (had the authorized sequence passed): PREMISE_NO_LIFELONG_PLASTICITY_S5, failed leg 3(b) — LB(G_ret) = −4.0033 against the own-anchor retention gate. That gate has since been retired as a verdict instrument by the L1-R measurement study (see `../causal-retention/l1rc_filing.md`), and S5 no longer counts as a valid negative replication of it. The panel's mechanism reads remain useful development evidence: confidence qualification eliminated wrong-way moves (S4Q 0/268, S5 0/291 vs S4 12/283), and the combined intervention measured +20.04 ΔE early-return advantage over S4.

## Accounting

Formal cap routing uses the supersede convention the freeze registered: production ledger 895.45 of 2,400 CPU-s; study 930.42 of 2,600. Gross consumption across every execution (2,699.11 production / 2,737.87 study) is disclosed on the record. Prospectively, registrations finalized after 2026-12-16 use gross append-only expenditure accounting.

## Rules this filing produced

- Registered pass/attempt limits are hard caps: when one is exhausted — even by an instrument defect, even with reserve budget remaining — stop and get a ruling before any further execution.
- Preserve execution-attempt records before supersession; every corrective execution carries an identifiable reason; verifier corrections are tested on reduced regression fixtures before consuming a full-pass allowance.
