# SCALE-1 S1 — TERMINAL FILING (Package C, as amended)

**Study:** SCALE-1 (scaling validation gate), stage S1 — axis points at
Package C scope under Amendment 1, executed under the Amendment 2
checkpoint/recovery protocol.
**Freeze:** `SCALE1_freeze.md` — original sha `3487bc77…`; Amendment 1
amended sha `e2076a9a…`; Amendment 2 amended (current) sha
`5126f8d8…`. **Block:** 931xxxx (binding census PASS, fingerprint
`abae4495…`). **Streams:** production base 9311200 (seed = 9311200 +
1000·p + i); Family T spans 9318500–9318563 / 9318600–9318663.
**Ceilings (restart adjudication):** S1 7,650 / S2 7,100 (provisional,
HELD) / aggregate 15,000. **Materiality:** δ = 3.625 ΔE/phase, frozen
pre-VC. **Analysis:** `scale1_analysis_c.py` on the complete verified
panel; numbers `scale1_s1_analysis_numbers.json`. All intervals are
paired 95% CIs on the stated scale, centered on their estimands.
Reads below are ΔE per phase unless stated.

## 1. Execution and recovery record

Production was killed once by a runtime restart (~12:02 EST
2026-12-16; P0G/S1P/D1 banked complete, 211 chain records lost, Family
T undrawn) and the stage stopped on corrected pricing; the restart
adjudication granted the envelope repair (S1 7,650) and mandated the
Amendment 2 checkpoint protocol. Under that protocol:

- **Incident manifest** written (`prod_s1/incident_manifest.json`):
  freeze hashes (original + both amendments), code hashes, shard
  assignments, preserved point records + hashes, interrupted seed
  ranges with surviving-dump inventory, termination evidence, ledger
  basis (the killed attempt booked at 1,379.6 as explicit unit-cost
  estimates under the gross-accounting rule).
- **Seven deterministic-recovery tests ALL PASS** on development
  material (`scale1_amd2_recovery_numbers.json`): checkpointed ≡
  original producer; forced interruption + recovery reproduces the
  uninterrupted execution; no duplicates on recovery of a completed
  history; damaged checkpoints detected and re-executed; original
  seed mappings preserved; shard count/order does not alter the
  roster or per-history outcomes; interrupted expenditure remains
  represented.
- **Checkpointed production completed the panel.** Roster
  reconciliation (`prod_s1/roster_check.json`, ALL PASS): registered
  1,530 histories = **768 preserved** (P0G/S1P/D1) ⊎ **215
  regenerated** (S2P 77, L1 90, L2 37, D2 11 — the interrupted
  histories, replayed deterministically from their original seeds) ⊎
  **547 previously unexecuted**, verified at regime, arm, and
  fork-group levels with zero structure violations. Regenerated
  chains reproduce the archived interrupted partial dumps exactly
  (prefix property, zero violations). Dump inventory: **14,922 /
  14,922 lives**, multiset-equal to the manifest expectation (0
  missing, 0 extra); Family T 128 lives additional.
- **Second interruption, disclosed:** the resumption session was
  closed by Eric's 13:01 EST research pause with verification
  execution 1 in flight (below). At the 14:27 EST resumption the
  on-disk state was inventoried first; nothing whose state was
  unknown was re-executed. The closed session's charges (2,830.49,
  metered actuals recovered from the incident manifest, recovery-test
  records, per-chain checkpoint spend events, and the roster record)
  were reconciled into the ledger as a labelled append-only entry.

## 2. Verification

**Execution 1 of 2 — VERIFIED: 14,922 / 14,922 lives reproduced
exactly (per-phase dE arrays and terminal state keys), 0 diffs**
(`prod_s1/verification_execution_1.json`). Form: four parallel chunk
invocations of the independent verifier over an exact partition of
the assembled dump, against the immutable verification input
manifest written before the execution (dump sha256 `5d3a31e5…`;
chunk boundaries re-verified byte-exact at resumption).
**Interruption disclosure:** the pause interrupted the execution
after chunks 0–1 (7,461 lives, 0 diffs, results preserved). The
execution had therefore already reached comparison and consumed
execution 1 under the program's verification-consumption boundary;
it was **completed** under the Amendment 2 recovery protocol by
executing only the missing chunks 2–3 against the same input
manifest — no chunk was re-executed, and this completion is part of
execution 1, not a second execution. **Execution 2 remains unused
and was not pre-authorized by the revised budget.** Analysis-side
independent reconstructions also pass: M5 fork reconstruction
256 checked / 0 diffs; WITNESS dual check 76 / 0.

## 3. Governing reads — STOCK − RESET (PROPORTIONAL unless stated)

| Point | Class (filed MDE) | STOCK − RESET ΔE/phase [95% CI] | ΔR | per-life |
|---|---|---|---|---|
| P0G (256) | Limited (5.20) | **+10.26 [+7.10, +13.42]** | +0.0126 | +102.6 |
| S1P (256) | Exploratory (8.07) | **+23.17 [+17.59, +28.75]** | +0.03 | +231.7 |
| S2P (256) | Exploratory (11.11) | **+27.81 [+20.31, +35.32]** | +0.04 | +278.1 |
| D1 (256) | Limited (4.86) | −1.72 [−4.88, +1.43] | −0.00 | −68.8 |
| D2 (32) | Confirmatory (3.36) | **+14.55 [+11.59, +17.52]** | +0.02 | +2,328 |
| L1 (256) | Limited (3.94) | **+51.63 [+49.45, +53.80]** | +0.06 | +2,065 |
| L2 (218) | Confirmatory (3.62) | **+61.76 [+59.38, +64.14]** | +0.08 | +9,882 |

Realized MDEs: P0G 5.23 / S1P 9.23 / S2P 12.42 / D1 5.21 / D2 4.91 /
L1 3.60 / L2 3.94. STOCK − NOLEARN is large and positive at every
point (+578 to +753 ΔE/phase); DP violations 0 everywhere; COMP-A
passes at every point; M3 noncollapse passes at every point.

**Materiality classification (δ = 3.625, registered vocabulary):**
material advantage **established** at P0G, S1P, S2P, D2
(PROPORTIONAL), L1, L2 (lower bounds above δ; positives at the
Exploratory points remain informative under the registered
disclosure rules). At **D1, material advantage is excluded by the
upper bound** under PROPORTIONAL (UB +1.43 < δ) and the contrast is
**significantly negative under FIXED-V** (−15.03 [−19.32, −10.74]).
At D2 the sign is regime-dependent: +14.55 PROPORTIONAL vs **−4.87
[−7.49, −2.24] FIXED-V** and **−3.62 [−6.53, −0.72]
FIXED-TOTAL-SLOTS**. (Cross-stage note: the S0 bridge read at base
was +196.9 ΔE/life on its own bridge draws; the production panel's
+102.6/life governs — the bridge served feasibility only.)

**Protection read** (share of histories below the −14 per-life
margin; PASS requires the registered bound): **PASS only at L1
(0.004) and L2 (0.000)**; FAILS at P0G (0.281), S1P (0.285), S2P
(0.336 PROPORTIONAL; 0.430 FIXED-TOTAL-SLOTS), D1 (0.391; 0.648
FIXED-V), D2 (0.094; 0.625 FIXED-V; 0.562 FIXED-TOTAL-SLOTS). The
accumulated-experience advantage at the size and diversity points
coexists with a harm tail that the lifetime points do not show.

## 4. Lifetime-matched reads (independent points, unpaired)

- **D1 − L1 = −53.35 [−57.18, −49.52]** ΔE/phase (SE 1.95): at
  matched lifetime, lifetime scaling exceeds diversity scaling by
  ~53 ΔE/phase.
- **D2 − L2 = −47.21 [−51.01, −43.41]** ΔE/phase (realized SE
  1.94; registered planning SE 1.5241, planning MDE of the
  difference 4.94): the difference is resolved far beyond its
  registered precision and is decisively negative — diversity
  scaling does not match lifetime scaling at either matched pair.

## 5. Resource-policy comparisons

At the lifetime points the regimes coincide exactly (all
cross-regime differences 0.0 — the L-axis constructions are
regime-invariant as executed). At the size points the gradient is
real: S2P FIXED-V − PROPORTIONAL = −2.43 [−4.49, −0.38];
FIXED-TOTAL-SLOTS − PROPORTIONAL = **−8.99 [−12.61, −5.36]**
(governing contrast under FIXED-TOTAL-SLOTS +18.83 [11.21, 26.44] —
the advantage survives a fixed slot budget at K=128 but is
significantly attenuated). S1P shows the same direction (−2.10
point, ns). FIXED-TOTAL-SLOTS slot maxima: 62 (P0G), 72 (S2P),
72 (D2). At the diversity points the resource restriction reverses
the sign (§3). **P-SIZE is therefore a resource-supported scaling
result on the size axis**: the advantage grows with world size
under proportional resources and persists, attenuated, under the
fixed-slot budget.

## 6. Mechanism subpanels (nested; resolution reported separately)

Subpanel MDEs (KEEP − CLEAR planning form): P0G 9.82 (n=128), S2P
5.62 (n=128), D2 12.93 (n=16), L2 12.56 (n=32) — the enclosing
points' governing-contrast power does not confer on these reads.

- **KEEP − CLEAR (PROPORTIONAL):** P0G +4.62 [−1.31, +10.56] ns;
  S2P −1.28 [−4.68, +2.12] ns; D2 +5.73 [−2.08, +13.55] ns (n=16,
  low resolution); **L2 −14.39 [−21.99, −6.80] — KEEP is worse than
  CLEAR at L2**, with KEEP − STOCK −13.73 [−21.45, −6.02] and
  CLEAR − STOCK +0.66 [−0.01, +1.33]. The D-N qualification (KEEP's
  benefit beyond clearing unestablished) hardens at long lifetime
  into a significant deficit. Phase-resolved: the L2 deficit is in
  the post-early phases (−14.50 [−22.20, −6.81]); early-block reads
  are null at P0G/L2 and noisy at D2.
- **SUPPORT2 (frozen candidate, exploratory; not a pass
  condition):** no established advantage at any mechanism point.
  SUPPORT2 − STOCK: P0G +2.02 ns; S2P −3.23 ns; D2 −5.55 [−9.13,
  −1.97] (n=16 subpanel); L2 −4.51 ns. SUPPORT2 − META-CONTROL:
  P0G −1.03 ns; S2P −1.24 ns; D2 −1.72 ns; L2 +9.23 ns. S5
  acquisition-form read: D2 −25.86 [−34.26, −17.46]; elsewhere ns.
  Nothing in S1 promotes SUPPORT2 beyond its frozen exploratory
  status.
- **META-CONTROL − KEEP ≡ 0.0 exactly** at every mechanism point
  and regime (an identity of the executed construction, filed as
  such; the two arms' reads coincide on this panel).
- **WITNESS − STOCK:** P0G −7.67 [−14.63, −0.72]; S2P −0.71 ns
  (≡ CLEAR − STOCK there); D2 −11.34 [−18.29, −4.38]; L2 +0.27 ns.

## 7. Component reads (filed separately, per the C5 discipline)

- **M5 (fork transfer), negative at every point and regime.** The
  standardized-entry read (std) and natural-entry read (nat) are
  both significantly below their registered references everywhere:
  PROPORTIONAL std / nat — P0G −20.63 / −13.16; S1P −6.35 / −4.53;
  S2P −1.81 / −4.73; D1 −15.49 / −10.39; D2 −10.58 / −4.53; L1
  −19.43 / −21.25; L2 −14.93 / −12.27 (all std CIs exclude 0). The
  carried state, forked at fresh entries, is worth *less* than the
  reference continuation on this construction — while the same
  panel's lifetime contrasts (§3) are strongly positive. The value
  of accumulated experience in S1 is therefore **not** carried by
  entry-transfer of the state's content as M5 measures it; it
  accrues within lived trajectories. (The M5 fork records
  themselves verify exactly: reconstruction 256/0, §2.)
- **M4 / M7 (n=16 checkpoint subpanel):** positive and resolved
  only at D2 (M4 +21.19 [+9.36, +33.03]; M7 +25.50 [+17.21,
  +33.79]); negative and resolved at L1 (M4 −27.87 [−54.76, −0.99];
  M7 −38.66 [−73.11, −4.20]); unresolved elsewhere (P0G −25.66 /
  −21.55; S1P −7.89 / −13.12; S2P +3.05 / −4.52; D1 +4.24 / −10.27;
  L2 +20.02 / +20.23 — all CIs crossing 0).
- **OVERPROV reference:** the overprovisioned attainable reference
  exceeds STOCK materially only on the diversity axis — D1 −4,606
  [−5,722, −3,490] and D2 −11,633 [−16,048, −7,218] ΔE/life
  (minus-stock, n=16); small or null at P0G (−128 [−248, −8]),
  S1P (+32 ns), S2P (−37 ns), L1 (−119 ns), L2 (−243 [−479, −6]).
  Substantial attainable headroom exists exactly where the
  accumulated-experience contrast fails or is regime-fragile.

## 8. Propositions

- **P-SIZE — PASS** at both size points (Holm family over dE and
  dR: S1P and S2P pass, point estimates ≥ δ, 0 DP violations),
  with the §5 qualification: resource-supported scaling —
  proportional-resources growth, attenuated persistence under the
  fixed-slot budget.
- **P-DIV — FAIL**, for two distinct registered reasons, filed
  separately per C5: at **D1** the accumulated-experience contrast
  itself is absent under PROPORTIONAL (Holm p ≈ 0.86; material
  advantage excluded by the upper bound) and significantly
  negative under FIXED-V — a genuine controller/contrast failure
  at moderate diversity, not a precision failure (realized MDE
  5.21 against a −1.72 point). At **D2** the contrast is present
  and material under PROPORTIONAL (+14.55, Holm p ≈ 0) but the
  proposition's **protection conjunct fails** (share below margin
  0.094, worst decile −850) — and the contrast reverses sign under
  both restricted-resource regimes. Component classification: D2
  shows diversity capability under proportional resources with an
  unresolved harm tail; D1 shows no diversity capability on this
  contrast.
- **P-COMP — NOT ESTABLISHED at S1; the conjunction completes at
  S2 by registration** (the diagonal points are S2's). The S1
  component status is adverse and is filed in full: the **M5
  conjunct fails at every point** (§7); **M7** is positive only at
  D2 and significantly negative at L1; **M4** likewise mixed;
  **G_scale on the lifetime axis is strongly positive** (L1 −
  P0G = +41.37 [+37.53, +45.21] ΔE/phase, ΔR +0.0507; L2 − P0G =
  +51.50 [+47.55, +55.46], ΔR +0.0629 — direct per-phase growth,
  not mere persistence). Net: accumulated experience produces a
  growing, durable advantage as lifetimes lengthen and as worlds
  enlarge under proportional resources; it does **not** produce a
  growing advantage as diversity increases, its benefit is not
  carried by entry-transfer (M5), and its harm tail at the size /
  diversity points is unresolved. Under the C5 combinations this is
  **scalable adaptation on the lifetime and size axes without
  demonstrated compounding** — the compounding conjunction stands
  or falls at S2 on the diagonal, against an M5 component that S2
  must confront rather than re-measure identically.

## 9. Family T (as filed; spans 9318500+ / 9318600+)

At the P0 point (n=32 per form): **T witness (all-entry, governing)
+24.31 [+19.67, +28.94]**, opportunity-adequate under C2 (TRUE);
natural-entry read 0.0 exactly, capture 0.0 (descriptive only —
position-confounded, per the T-OP development record). **T-destroyed
witness −20.34 [−26.46, −14.23]**; natural −46.55; capture 2.288;
opportunity-adequate FALSE for the destroyed form, as registered.
The witness contrast (intact vs destroyed) at base size is large
and resolved; the S0/T-OP record stands that this does **not**
extend to X2-size geometry, where transfer routes remain
instrument-limited — an S2 design input, not an S1 result.

## 10. Scope limitation (of record)

The **C2/C2-H invalidation measurements do not appear in Package
C**: their omission from the quoted 118-cell form was recorded at
Amendment 1 as a **prospective scope reduction** (accepted at the
restart adjudication), and no certified axis-level form was priced
in any approved package, so none was preserved inside C. S1
therefore carries **no search-recovery read**; L2-C's recovery
evidence is not pooled into any S1 claim, and the invalidation
companion remains an S2 candidate only in its combined-scale form.

## 11. What S2 must answer (Astra's five priorities, with S1's evidence)

1. **Combined-scale STOCK vs RESET (the diagonal).** S1's axes
   separate cleanly: lifetime scaling is the strong axis (+51.63 /
   +61.76 per phase, protection-clean), size scaling is real but
   resource-supported, diversity scaling fails or is
   regime-fragile. Whether the advantage survives the *combination*
   is exactly what S1 cannot say.
2. **The diversity / lifetime / spatial distinction.** The
   lifetime-matched reads (−53.35 and −47.21 against the diversity
   points) make this the sharpest open contrast: is the D-axis
   failure a property of diversity itself, of its resource
   interaction (the FIXED-V sign reversals), or of the attainable
   headroom the OVERPROV reads expose at D1/D2?
3. **A genuine opportunity for reusable prerequisite knowledge.**
   S1's M5 result (carried state worth less than the reference at
   fresh entries, everywhere) plus Family T's dilution record say
   the current transfer constructions do not deliver reusable
   knowledge at scale; ARCH Study 2/3's compositional chassis is
   the standing candidate form, coordinated design-level only.
4. **The most informative resource-limited comparison.** The
   FIXED-TOTAL-SLOTS attenuation at S2P (−8.99 paired) and the
   D-axis sign reversals under FIXED-V identify where resource
   limits bite; S2's resource comparison should be placed there,
   not spread thin.
5. **Mechanism companions only where S1 justifies them.** S1
   justifies: the KEEP/CLEAR comparison at long lifetime (the L2
   deficit is resolved and significant); a protection/harm-tail
   companion at the size points. S1 does not justify further
   SUPPORT2 or META-CONTROL companions (null/identity reads), and
   the C2/C2-H combined-scale recovery comparison only under
   priority 1's budget discipline.

## 12. Spend (gross, append-only ledger `scale1_spend_ledger.json`)

| Stage | Booked | Ceiling |
|---|---|---|
| S0 (closed; record closure only) | 202.44 | 250 |
| S1 pre-Amendment-2 (through the restart return) | 1,992.40 | — |
| Amendment 2 resumption, closed session (metered, reconciled) | 2,830.49 | — |
| Verification execution 1 (complete panel) | 1,701.97 | — |
| Analysis + filing | 220.89 | — |
| **S1 total** | **6,745.75** | **7,650** |
| S2 | 0 | 7,100 (held) |
| **Program gross** | **6,948.19** | **15,000** |

The contingency-inclusive completion requirement at the restart
adjudication was 7,554.80; the stage completes at 6,745.75 — the
margin came from verification costing 1,701.97 against the 1,870.30
allowance and checkpointed production at 2,828.15 metered against
the 2,673.00 estimate plus its contingency. No S2 funds were used.

## 13. Disposition

**S1 COMPLETE.** Package C executed in full at unchanged scope;
the recovered panel verified in a single (interrupted-and-completed)
first execution with 0 diffs; execution 2 unused. Headline:
accumulated experience yields a material, growing advantage on the
lifetime axis and a resource-supported advantage on the size axis;
the diversity axis fails (D1) or is regime-fragile with a harm tail
(D2); entry-transfer (M5) is negative everywhere, so compounding
(P-COMP) is **not established** and completes, adversely
confronted, at S2. **STOP for the intermediate review. S2 remains
HELD at the provisional 7,100.**

---

# APPENDIX — Intermediate-review documentary completions (2026-12-16)

Appended after Astra's intermediate review accepted the S1 terminal
filing and closed S1 scientifically subject to the four documentary
particulars below. All items are completions **from the existing
record** — no new execution, no new streams; every number below is
either carried verbatim from `scale1_s1_analysis_numbers.json` or
recomputed directly from the verified panel records
(`prod_s1/prod_*.json`, the records whose dumps verified 14,922 /
14,922 in execution 1) and reproduces the filed values where they
overlap. The filed body above is unmodified.

## A.1 (a) — The D2 protection predicate, in full

Registered predicate (freeze T2, P-DIV conjunct (iv); spec
`protection`): at a D point, PASS requires **both** (i) the share of
histories with per-history STOCK − RESET < −margin_point is
**≤ 1/3**, and (ii) the **worst-decile mean ≥ −2·margin_point**,
where margin_point = 1.4 × n_phases ΔE per life. At D2 (160 phases)
margin_point = **224.0 ΔE per history**.

D2, PROPORTIONAL (the governing regime; n = 32 histories, per-history
paired STOCK − RESET totals recomputed from the panel records):

- Histories below −224.0: **3 of 32 → share 0.0938**. Uncertainty:
  exact Clopper–Pearson 95% CI for the share **[0.020, 0.208]** —
  entirely below the 1/3 bound. **Share conjunct: PASS.**
- Worst-decile mean (mean of the 3 lowest per-history totals):
  **−850.0 ΔE**, against the registered bound **−448.0**
  (= −2 × 224.0). It misses the bound by 402 ΔE (the observed tail
  mean is ~1.9× the permitted magnitude). Uncertainty, filed
  honestly: the worst-decile mean is a 3-of-32 order statistic; a
  documentary nonparametric bootstrap (10,000 resamples, rng 8001)
  gives a wide 95% percentile interval [−1,151, +943] — the
  statistic is intrinsically dispersed at n = 32. The registered
  predicate is nevertheless a point-statistic predicate, and on
  its registered statistics it **fails on the worst-decile
  conjunct**. **Worst-decile conjunct: FAIL.**
- **Protection predicate at D2: FAIL** — on the worst-decile
  conjunct, not the share conjunct. This is the conjunct on which
  the P-DIV FAIL at D2 rests: D2's remaining P-DIV conjuncts pass
  (Holm family §A.2; COMP-A PASS; M3 non-collapse PASS), so the
  protection failure is the sole failing conjunct at D2 under
  PROPORTIONAL.

Restricted regimes at D2 (filed as resource-conjunct evidence): the
predicate fails on **both** conjuncts — FIXED-V: share 20/32 =
0.625 [CP95 0.437, 0.763], worst-decile mean −3,354.7;
FIXED-TOTAL-SLOTS: share 18/32 = 0.5625 [CP95 0.377, 0.709],
worst-decile mean −3,599.7.

## A.2 (b) — Governing intervals and multiplicity-adjusted decisions

Governing STOCK − RESET, PROPORTIONAL. ΔE intervals are the paired
95% CIs of §3; ΔR = R_RESET − R_STOCK (positive favours STOCK).
Multiplicity per freeze T4: Holm **within each proposition family
only** (P-SIZE family of 4; P-DIV family of 4); the L-axis reads
are registered component evidence for the P-COMP conjunction and
carry **unadjusted** paired intervals, labelled as such — no Holm
family covers them, and none is constructed here post hoc.

| Point | ΔE/phase [95% CI] | ΔR [95% CI] | Family | Holm-adj. p (ΔE / ΔR) | Decision |
|---|---|---|---|---|---|
| S1P | +23.17 [+17.59, +28.75] | +0.0275 [+0.0210, +0.0340] | P-SIZE | 6.7×10⁻¹⁶ / 2.2×10⁻¹⁶ | both contrasts PASS; estimate ≥ δ; 0 DP viol. → point PASS |
| S2P | +27.81 [+20.31, +35.32] | +0.0351 [+0.0264, +0.0438] | P-SIZE | 1.9×10⁻¹³ / 3.4×10⁻¹⁵ | both contrasts PASS; estimate ≥ δ; 0 DP viol. → point PASS |
| D2 | +14.55 [+11.59, +17.52] | +0.0178 [+0.0141, +0.0214] | P-DIV | ≈0 / ≈0 (raw p underflowed to 0.0) | both contrasts PASS; COMP-A PASS; M3 PASS; **protection FAIL (§A.1) → P-DIV point FAIL** |
| L1 | +51.63 [+49.45, +53.80] | +0.0633 [+0.0606, +0.0659] | — (L-axis component) | unadjusted (T4) | LB 49.45 ≫ δ → material advantage established as a P-COMP component |
| L2 | +61.76 [+59.38, +64.14] | +0.0755 [+0.0726, +0.0784] | — (L-axis component) | unadjusted (T4) | LB 59.38 ≫ δ → material advantage established as a P-COMP component |

(D1, for the record: ΔE −1.72 [−4.88, +1.43], ΔR −0.0021
[−0.0060, +0.0017]; P-DIV Holm-adj. p = 1.0 / 1.0 — both contrasts
FAIL; see §A.4 for what this does and does not claim.)

## A.3 (c) — Direct uncertainty for the lifetime-matched differences

Computed directly from the verified panel records (per-history
paired STOCK − RESET per-phase differences at each point; the two
points of a pair are independent stream spans, so the difference
carries the unpaired Welch-form SE = √(SE₁² + SE₂²)). These are
observed-precision estimates from the data, not planning MDEs;
they reproduce the §4 filed intervals exactly.

- **D1 − L1 = −53.35 ΔE/phase, SE 1.95, 95% CI [−57.18, −49.52]**
  (D1: mean −1.72, SD 25.72, SE 1.61, n = 256; L1: mean +51.63,
  SD 17.78, SE 1.11, n = 256). Welch–Satterthwaite check
  (df ≈ 453): [−57.19, −49.51] — materially identical.
- **D2 − L2 = −47.21 ΔE/phase, SE 1.94, 95% CI [−51.01, −43.41]**
  (D2: mean +14.55, SD 8.56, SE 1.51, n = 32; L2: mean +61.76,
  SD 17.92, SE 1.21, n = 218). Welch–Satterthwaite check
  (df ≈ 79): [−51.07, −43.35] — materially identical. Against the
  registered planning precision for this difference (planning SE
  1.5241, planning MDE 4.94): the realized SE (1.94) is larger
  than planned, and the observed difference (−47.21) exceeds the
  planning MDE by ~9.6×, so the negative resolution of the
  difference does not rest on the planning figure.

## A.4 (d) — What the D1 read is, and is not

The freeze registers four prospective reads: *material advantage
established / positive directional evidence below materiality /
material advantage excluded by upper bound / statistically
unresolved*. D1's PROPORTIONAL read is the third: the paired 95%
CI [−4.88, +1.43] has its **upper bound below the materiality
floor δ = 3.625**, so a *material* advantage (≥ δ) is excluded at
the registered confidence level. That is the claim, and its whole
extent:

- The registered P-DIV family controls error in the **positive
  (advantage) direction only** — its Holm tests are one-sided
  upper-tail tests of the advantage hypothesis (D1: raw p = 0.858,
  Holm-adj. p = 1.0). **No reverse-direction test** — a
  confirmatory test of a negative hypothesis with its own
  registered error control — **was registered or run.** S1
  therefore carries **no confirmatory negative claim at D1**: the
  data remain compatible with any effect in [−4.88, +1.43],
  including small positive effects below materiality, and the
  realized resolution (MDE 5.21) means effects smaller than
  ~5 ΔE/phase were never resolvable at this point in either
  direction.
- The correct filed statement is the §8 component classification:
  **no diversity capability on this contrast at D1, with material
  advantage excluded by the upper bound** — a statement about the
  materiality floor, not a proof that the true effect is zero or
  negative. (The significantly negative FIXED-V read at D1,
  −15.03 [−19.32, −10.74], is a separate regime read filed as
  resource-conjunct component evidence under C5/T4 with an
  unadjusted interval; it is not promoted into a confirmatory
  negative claim about the governing PROPORTIONAL contrast.)

## A.5 — Adjudication outcomes of record (intermediate review)

- **Verification:** the interrupted-and-completed execution 1 is
  accepted as **ONE logical execution** under Amendment 2 (it had
  reached comparison before the pause; only the previously
  unexecuted chunks 2–3 were run, against the immutable
  pre-execution input manifest; no chunk was re-executed and no
  outcome-dependent replacement occurred). **Execution 2 remains
  unused and is NOT authorized for discretionary additional
  analysis.**
- **Standing rule for future studies:** checkpointed continuation
  over disjoint, previously unexecuted verification units —
  explicitly registered in advance, against an immutable input
  manifest, with completed units preserved and no re-execution —
  counts as completion of the **same** logical verification
  execution, not a new one.
- **KEEP is RETIRED** as an active scaling candidate in this
  engine generation: historical comparator only; no further
  threshold adjustments or confirmation variants. (Basis: D-X no
  constructive preservation selectivity; D-N benefit over STOCK
  but none beyond CLEAR; S1 null vs CLEAR at P0G/S2P/D2 and
  −14.39 [−21.99, −6.80] vs CLEAR at L2.)
- **SUPPORT2 is BANKED without confirmation:** no larger
  standalone confirmation and no further support thresholds; it
  remains a frozen exploratory candidate of record.
- **CLEAR is retained** as the essential low-complexity
  comparator for future scaling work.
- **META-CONTROL − KEEP ≡ 0.0 exactly** is an identity of the
  executed construction (the two arms coincide behaviourally on
  this panel); any metadata storage/maintenance cost of the
  META-CONTROL construction is accounted **independently** of
  this behavioural equivalence and is not netted against it.
