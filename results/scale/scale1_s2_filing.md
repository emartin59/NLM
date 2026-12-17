# SCALE-1 S2 — TERMINAL FILING (2026-12-16)

**Registration:** `SCALE1_S2_freeze.md` (finalized §11,
sha256 `b020ea4782c300d3b21cbe301e44b4def40c5ce9a8531971c136e29ba39899a5`).
Block 961xxxx, registry reservation id 21. Executed after
the shared-registry recovery (slate §301) under Astra's
incident ruling: binding census → certification → P0 →
per-point VCs → production (Amendment 2 checkpointing,
through the execution-control layer) → verification
execution 1 → this filing → **STOP for adjudication.**

**Branch: PREFERRED** (X1 112 / X2 36 / fork 10). The §5
fallback trigger did NOT fire: X2 VC per-chain SD =
21.0067 ≤ 26. No downgrade applies.

## Stage gates

- **Binding census: PASS** (fingerprint
  `0370b7fed4a86f9fcd6777cc31df3420d1e62e7db1c0ccb3f1e8512d79b8ed8b`;
  1,075 drawn numerals; NC1/NC2/NC3 all fired; 0 interval
  intersections). Attempts record in §6 below.
- **Consuming-path certification: ALL PASS** — producer
  path at width 2 on every component, record completeness,
  dump-hash consistency, serialization fidelity, the S2
  known-answer fixtures 8/8, and the §11.1 margin-family
  interchange negative control (slots_ok; protection routes
  at 1.4; the materiality gate discriminates the families).
- **P0: PASS** (determinism X1/X2; Family P audits —
  realized ρ, anchor marginals, per-map DP distributions
  identical across ρ; intervention draw assertions;
  SUPPLIED-REF smoke; Family T witness opportunity form).
- **VCs:** X1 SD 26.025 (SE at 112 = 2.459, MDE 7.97);
  X2 SD 21.007 (SE at 36 = 3.501, MDE 11.35); S2-C paired
  SD 80.058 (SE at 56 = 10.698, MDE 34.68 — far coarser
  than the planning figure ≈15; the S2-C class is
  computed from this measured dispersion per §5, and the
  filed predicate below is the one the executed interval
  supports).

## S2-A — governing reads (STOCK − RESET, PROPORTIONAL)

Four-way language is the registered composite
(materiality + protection + multiplicity, freeze §2):

**X1 (n = 112): +10.03 ΔE/phase [+3.99, +16.07].**
Materiality conjunct PASSES (LB 3.99 > δ 3.625).
**Protection FAILS**: share of histories below
−margin_point = 0.366 > 1/3 bound; worst-decile mean
−1,710.9 vs the −112.0 bound. Composite filing:
**UNRESOLVED** under the four-way language — a
materially positive mean read whose protection conjunct
fails (the S1 D2 pattern at a new scale point); it is
NOT filed as ESTABLISHED POSITIVE BENEFIT.
§D decomposition (mandatory, spec E3, from the verified
records): F = **−29.54**, R = **+69.37** (nF 2,688,
nR 1,792, actual revisit share 0.400, p* = 0.2986,
p_δ = 0.3353). The aggregate is positive because the
actual revisit share (0.400) exceeds both break-evens —
and the first-visit component is strongly negative:
the advantage is, again, entirely revisit exploitation.

**X2 (n = 36): +4.71 ΔE/phase [−1.99, +11.41].**
**UNRESOLVED** (interval spans 0 and δ). Protection
FAILS (share 0.361; worst-decile −5,023.5 vs −448.0).
§D: F = **−31.32**, R = **+58.76** (nF 3,456, nR 2,304,
share 0.400, p* = 0.3477, p_δ = 0.3880).

**Regime reads (same contrast):** FIXED-V is
**OBSERVED ADVERSE** at both points (X1 −21.34
[−27.58, −15.10]; X2 −28.22 [−34.94, −21.50]).
FIXED-TOTAL-SLOTS: X1 +0.02 [−4.37, +4.41] (UNRESOLVED);
X2 −4.93 [−9.96, +0.10] (MATERIALITY EXCLUDED for that
regime read). SUBLINEAR-V (X1 only): +8.83 [+2.66,
+15.01] (positive interval, materiality not
established).

**Descriptive decompositions (§2.5, S1 terms at filed
values):** ΔX−ΔS: X1 +11.75, X2 −9.84. ΔX−ΔL: X1 −41.60,
X2 −57.05. ΔX2−ΔX1 = −5.32. The diagonal does not
widen the S1 advantage: at the larger point the
PROPORTIONAL read is smaller and unresolved, and the
lifetime-axis gap widens further against the diagonal.

## M5 — confronted (§2.5)

Fork battery, fork subpanels (X1 n = 32, X2 n = 10),
history-level registered form, carried − fresh:

- **X1: std −11.15 [−13.74, −8.55]; nat −12.66
  [−21.77, −3.55].** Companions: NO_PH −1.09 (≈ null);
  NO_REGS −11.07 (≈ FULL). The negative transfer at X1
  is carried by the **P/H extrema channel**; removing
  the registers changes nothing, removing P/H removes
  the harm. No material positive fork read (all/any
  materiality flags false).
- **X2: std −8.65 [−9.71, −7.59]; nat −7.28
  [−10.64, −3.92].** (No companions registered at X2.)
- **M5-live co-primary** (§2.5(c), the within-life
  first-visit read): F = −29.54 (X1), −31.32 (X2) —
  negative at both points.

**P-COMP (the S1↔S2 diagonal conjunction): NOT
ESTABLISHED.** The fork reads are significantly
negative at both new scale points — carried state
actively hurts on held-out contexts — completing the
conjunction against compounding: S1's M5 failure is
not erased (per §2.5 it could not have been by a
positive S2 read alone) and S2's own fork evidence is
adverse, not merely null.

## S2-B — spatial transfer (CLOSING, §3)

- X1 (n = 32/form): T contrast −4.70 [−7.93, −1.47];
  T-destroyed +9.42 [−0.99, +19.84]. Witness
  carried − fresh: T +0.832 (SE 0.816); destroyed
  −3.574 (SE 0.870).
- X2 spot (n = 16/form): T contrast −1.05 [−1.98,
  −0.12]; T-destroyed −6.33 [−19.60, +6.93]. Witness:
  T +0.691 (SE 0.213 — interval excludes 0, opportunity
  adequate; the X2 read is NOT instrument-limited on
  the registered floor); destroyed −1.190 (SE 0.276).

Disposition: no positive spatial transfer at either
geometry — the STOCK−RESET contrast on intact Family T
is negative at both points, and the witness's small
positive carried−fresh at X2 does not become a stock
advantage. **The spatial-transfer question is CLOSED
by this component** (no further variants authorized).

## S2-C — STRUCTURAL REUSE (§4)

Benefits (STOCK − RESET-form downstream first-visit,
per chain): ρ=0 **−34.80**, ρ=0.5 **−33.28**, ρ=1
**−45.22** — living a source before its downstream
contexts makes downstream acquisition *worse* at every
ρ under this learner.

- **G_ρ = −10.41 [−23.35, +2.52] → S2C-P files
  MATERIAL_EXCLUDED** (UB 2.52 < δ 3.625 at the
  registered control; not DIRECTIONAL_NEGATIVE, UB > 0;
  not a proven zero).
- **Attribution (destroyed counterparts): G_destroyed
  = −38.98 [−53.78, −24.19]** (dst benefits −32.65 /
  −71.63). The ρ-contrast is *larger* on
  structure-destroyed panels than intact — the intact
  contrast is **not attributable to structural reuse**;
  the ρ manipulation's index-order component dominates
  the contrast in both directions of the comparison.
  The ρ-confound the C-corrections anticipated is
  realized in the data and is filed as the component's
  substantive methodological finding.
- **Interventions (ρ=1 latent worlds):** REMOVED
  −51.74 (Δ vs intact −6.52); UNRELATED −44.26
  (Δ +0.96 — an unrelated source is indistinguishable
  from the true source); MISLEADING −52.39 (Δ −7.17).
  Downstream cost is insensitive to source *identity*
  in the true-source vs unrelated comparison.
- **SUPPLIED-REF** (structure-informed reference;
  grouping supplied, not inferable by STOCK pre-visit):
  benefit ρ=0 −31.72, ρ=0.5 −19.59, ρ=1 **+4.73**;
  its ρ-response is **+36.45** — the supplied structure
  IS exploitable when sources precede downstream
  contexts, and the subject does not exploit it.
- **Four-outcome table (§4.2):** STOCK shows no
  material ρ-response while the structure-informed
  reference demonstrates exploitability ⇒ the
  **bridge-clause premise is SATISFIED**: the licensed
  successor question is a separately registered
  architecture bridge (a mechanism by which grouping
  could be inferred, not supplied). S2-C does not
  amend S1's P-COMP.
- Depth-2 point: benefit −42.44 (descriptive; same
  interference regime; no depth claim is filed).
  Misleading split (ρ=0.5, odd chains): carried in the
  ρ=0.5 panel as registered; no predicate routes on it.

## Verification

**Execution 1: VERIFIED — 0 diffs over the complete
panel (3,444 lives).** Form: attempt 1 verified 1,484
lives (0 diffs) and crashed at global line 1,485 (the
first WITNESS line) on a proven verifier call-contract
defect (`run_life_witness` invoked with a `cfg` kwarg
its signature does not accept; the producer calls it
without `cfg` — one-line correction, semantics
unchanged). The corrective continuation over the
disjoint unverified remainder (X1+X2 dumps; 1,964
lives, 0 diffs; a disclosed 4-line overlap at the X1
head because the verifier takes whole files) completes
execution 1 as ONE logical execution under the
Amendment-2 continuation rule (freeze §8). Execution 2
was not used and remains unauthorized. Record readiness
preceded verification: full roster reconciled
(X1 112, X2 36, S2-B 32/32/16/16, S2-C 10 × 56; all 16
component records assembled).

## Defects and corrections register (all disclosed)

1. Census NC2 negative control could not fire for the
   §11.5 layout (absolute B+3050 injection anchor
   presumed a +3000 production span). Repaired to the
   layout-faithful relative shift (+50 from the span);
   regression over all 31 historical params files:
   identical NC2 outcomes everywhere except 961
   (no-fire → fire). Record:
   `census_registry/incident_2026-12-16/nc2_repair_regression.md`.
2. Census attempt 2 verdict FAIL on a JSON coincidence
   with the recovery owner's own NC2-regression
   evidence file (drawn numerals as JSON integers).
   The file was removed to recoverable trash
   (id 20261216-231254-cfec5baa3bfe414c84c04e64b1ce020b)
   with its content transcribed to markdown; attempt 3
   PASS. Both FAIL records stand in the registry runs
   table (ids 26 = attempt 2; attempt 1 died at the NC
   assertion before recording).
3. Certification harness called a fixtures entry point
   that did not exist (`run_all`); added as an alias of
   the fixtures' main computation (identical semantics).
4. Verifier `cfg` defect (above).
5. Analysis module imported three helpers that existed
   nowhere (`bootstrap_ci`, `fv_idx_of`, `life_diffs`);
   implemented in `scale1_analysis_c.py` under the
   registered contracts (SI-5: the bootstrap is a
   secondary cross-check; no predicate routes on it)
   and certified on known-answer checks before use.
6. Analysis `m5_point` expected an S1-style per-context
   record the S2 producer never emitted; corrected to
   the producer's registered history-level aggregation.
7. Analysis `dp_distribution_identical_rho0_rho1`
   returned false due to a global-configuration leak
   (Family P is K=32; the check ran under X2's K=128
   configuration). The premise itself was re-verified
   directly on production seeds 9618000–9618002: map
   multisets and sorted per-map DP optima are exactly
   identical across ρ (and P0-2 passed at P0). Not a
   premise break.
8. Analysis `m5_live` helper read held-out-context
   phases that do not exist in any life (held-out
   contexts are fork-only) and produced NaN; the
   registered co-primary is the within-life first-visit
   read (§2.5(c)), filed above from the §D
   decomposition. The NaN is a defective duplicate
   computation, not a measurement.
9. COMP-A / M3-noncollapse / DP-violation reads named
   in freeze §2 were not produced by the S2 analysis
   module (no such outputs exist in its result). Gap
   disclosed; the governing reads above are unaffected.
   Adjudication may commission them as a supplementary
   desk computation from the verified records.
10. The BudgetPool meters the driver process only, so
    subprocess units booked ≈0 in the pool; all actuals
    in this filing are reconciled from the artifacts'
    self-metered figures (census/cert/P0/VC outputs,
    per-chain checkpoint cpu, verifier outputs). The
    pool's launch-control function (registration,
    reservation, BudgetStop) operated throughout.

## Spend (gross, append-only)

| Line | CPU-s |
|---|---|
| S2 prior balance after the Phase-3 transfer (design 600.76 + freeze prep 17.72 + retained census components: smokes 99.25 + verify 0.63 + correction cert 14.00; the 31.20 pool-metering reconciliation is inside the transferred census accounting) | 732.36 |
| Census attempts (3.0 est + 50.28 + 32.65) | 85.93 |
| Certification (attempt 1 partial, booked at the full-run figure as an upper bound 197.96; full run 197.96) | 395.92 |
| P0 | 45.29 |
| VCs | 188.49 |
| Production (checkpoint-metered) | 2,707.10 |
| Verification execution 1 (crashed attempt ≈696.3 proportional estimate + continuation 921.6) | 1,617.90 |
| Analysis + filing desk work | 25.00 |
| **S2 FINAL** | **5,797.99 / 7,700** |
| **Program FINAL (SCALE-1)** | **12,746.18 / 15,000** |
| Census-registry infrastructure ledger (separate) | 3,030.00 |

(Stage total 5,797.99 is the ledger-reconciled figure —
`s2_exec/spend_reconciliation.json`.)

## Registry release

The shared census registry is restored, integrity
flag clear, and the S2 binding census is complete:
**the registry is RELEASED-READY for Track C**
(reservation id 22, block 751xxxx, ACTIVE throughout).
Registry mutations are serialized under the mutation
lock; Track C resumes under its own release order.

**STOPPED for adjudication.** No further S2 work is
licensed by this filing.
