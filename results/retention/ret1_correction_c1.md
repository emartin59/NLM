# RET1 — CORRECTION C1: TERMINAL DISPOSITION CORRECTED TO RETENTION_ESTABLISHED (2026-12-16)

Study SLATE5-RET1 (cross-generation retention; blocks 433xxxx A /
444xxxx B). Operative freeze sha256 `74b02b3d…` (unchanged
throughout). Panel: 57 pairs (R = 57, F_final = 12), all
completed; no problems. This correction record is the governing
terminal document. It supersedes — on one leg only — the
Amendment A1 terminal filing, which reported
RETENTION_NOT_ESTABLISHED with failed leg [d2p]. That filing is
preserved verbatim in the study record; nothing in it was
edited. Correction C1 is a conformance correction under the
existing registration, not a new scientific amendment: no
predicate, estimator, bank, width, or stream assignment
changed, and no new execution of any kind was run for it.

## Corrected verdict panel (57 pairs)

| leg | quantity | point | 95% interval | verdict |
|---|---|---|---|---|
| a1 | κ₃(FULL) − R0 | +0.6384 | [+0.6137, +0.6631] | PASS |
| a2 | κ₃(FULL) | +0.6470 | [+0.6274, +0.6666] | PASS |
| b1 | κ₃(FULL) − κ₃(SNI) | +0.6367 | [+0.6126, +0.6608] | PASS |
| b2 | κ₃(FULL) − κ₃(SCB) | +0.1981 | [+0.1863, +0.2100] | PASS |
| c1 | LOSS = κ₁ − κ₃ (FULL) | −0.0160 | UB +0.0089 (≤ 0.10) | PASS |
| c2 | κ₂ level / κ₁ − κ₂ loss | +0.6494 / −0.0184 | LB +0.6261 / UB +0.0012 | PASS |
| d1 | LOSS(PLES) − LOSS(FULL) | +0.3670 | [+0.3505, +0.3836] | PASS |
| d2p | D_ρ = ρ_FULL − ρ_IND | +1.1327 | **[+1.0764, +1.1890]** (corrected) | **PASS** |

Founder gates clear (index UB 0.0571, payoff UB 0.0236, both
under the +0.10 ceilings). Under the freeze's decision table
(row 4: founder gates clear AND all leg groups pass) the
terminal disposition is **RETENTION_ESTABLISHED**, no failed
legs.

## The defect and its detection

Leg d2p is a pooled-ratio contrast, D_ρ = ρ_FULL − ρ_IND with
ρ_X = mean(κ₃, X)/mean(κ₁, X) over all pairs. The freeze
(addendum §A5, incorporated as governing by the freeze header)
registers its gate as point(D_ρ) ≥ +0.10 ∧ LB > 0 with the
influence-function (linearization) pair-t interval
**LB = D_ρ − t_{0.975, R−1}·s_ψ/√R** — an interval centered on
the estimand.

The production implementation instead gated on the pair-t
interval **of the influence values ψ themselves**. Because
Σψ ≡ 0 identically (empirical mean +3.6e-16), that interval is
symmetric about zero for any panel with nonzero dispersion:
[−0.0563, +0.0563] on this panel. Its lower bound cannot
exceed zero at any true effect size, so the leg was failed on
its evidence conjunct by construction. The independent
verifier replicated the identical construction, so its
all-pass agreement (verification execution #2, the last
authorized) never independently checked the centering.

Detection: terminal acceptance was held on the discrepancy (an
interval centered exactly at zero against a point estimate of
+1.1327), and a read-only reconciliation (R1–R4) established
the defect four ways:

- **R1 (registration):** the operative text specifies the
  estimand-centered interval (§A5 formula above); no
  registered text specifies a zero-centered test.
- **R2 (reconstruction):** independent code from the filed
  per-pair records reproduces every filed quantity
  digit-for-digit, reproduces the filed zero-centered interval
  exactly from the defective construction, and gives the
  registered interval as [+1.076355300586993,
  +1.1890222372986914] (s_ψ = 0.2123101609988749; paired
  bootstrap cross-check [1.0805, 1.1905], 0/20,000 replicates
  ≤ 0 — corroborative only).
- **R3 (calibration identity):** all four design-stage and
  recalibrated calibration executables implement the centered
  form; centering is the sole difference from production,
  which is why calibration predicted a 0.954 joint pass
  probability for a leg the production gate could never pass.
- **R4 (known-answer fixture):** on synthetic panels with true
  D = +0.80 / 0.00 / −0.80 the registered estimator
  distinguishes all three; the planted center-omitting
  implementation passes 0/200 positive-effect panels
  (registered: 200/200).

The correction was then authorized on the existing banks
under the original registration. The corrected result artifact
differs from the original result in exactly five fields (the
d2p interval, its pass flag, the failed-leg list, and the
terminal label) plus a provenance block; the original result
file is unmodified. Verification execution #2's all-pass
stands as a historical fact, with the qualification that its
d2p implementation shared the producer's centering error and
therefore did not independently establish that predicate; the
corrected predicate rests on the authorized reconciliation.

Disposition history, all preserved: INCOMPLETE /
CAP_OR_STOP_LOSS (original) → RETENTION_NOT_ESTABLISHED
(Amendment A1, superseded by this correction) →
**RETENTION_ESTABLISHED (authoritative)**. Final gross spend
9,187.687 CPU-s against the 11,000 ordinary ceiling.

## Licensed claim and its bounds

Under the registered conditions, the selected transmission
system preserved competence across two successive transmission
boundaries, kept intermediate and terminal performance within
the registered loss allowances, and substantially outperformed
matched individual reacquisition, with disruption of
transmitted content reducing performance in support of a
content-dependent contribution to preservation.

Bounds, binding on the claim:

- D_ρ = +1.1327 is a **difference of retention ratios**
  (ρ_FULL = 1.0254 vs ρ_IND = −0.1073; the IND arm's terminal
  normalized competence falls below its blind reference). It
  is **not** a 113% increase in retained knowledge.
- Qualifications carried from the filing: the loss verdicts
  are completion-conditioned and mildly liberal at their
  boundaries (calibrated ≈ 0.098 / 0.100 against the 0.10
  ceilings); a Form P pass licenses "measured advantage at the
  floor with evidence positive"; part of the panel's
  manipulation-check record is reconstructed (documented
  summary entries + bank-recomputed counts for pairs 23–29;
  contemporaneous checkpoints for pairs 30–56).
- The claim is bounded to preservation across **two**
  transmission boundaries. This result does not establish
  indefinite retention, increasing competence across
  generations, compounding knowledge, or autonomous invention
  of a communication system.
