# TRACK C — TERMINAL FILING (allocation under unreliable inherited knowledge)

**Status: PRODUCTION COMPLETE — STOPPED for the acceptance check.**
Freeze: `TRACKC_freeze.md` sha256 `c9fbb16e35ee8c2e29b3443b31db3a0ffd8947e1f75ef15c1973ab9e8748e02b` (finalized, §19 conformances recorded pre-execution). Spec: `trackc_spec.json` sha256 `a98aed232005f5f7bbc769ce8720f5c12489a54b0e0993645763bdff63323f70`. Block 751xxxx, reservation registry id 22 (active throughout; revalidated at resumption). Production record: `records/trackc_production_numbers.json` (n\* = 153 careers/condition, R\* = 8 selection replicates; 3,825 checkpointed career records, all V-3-verified). Finalization record: `records/trackc_finalization.json`.

**Dispositions: TC-T1 EARNED · TC-T2 NOT EARNED (component (a) fails; (b) and (c) earned) · TC-T3 NOT EARNED (component (c) fails at the q = 1 pair; (a) and (b) earned) · TC-T4 EARNED (separately reportable, as registered).**

## 1. Execution record

Finalization sequence as registered, with one disclosed deviation (§2). Binding census (resumption, canonical root `/home/hatch/workspace` only): registry update (158,694 examined / 157,800 reused / 894 re-extracted / 20 deleted) → `verify --sample 512` PASS (512/512 rehash OK, seed 20261216) → census run **verdict PASS**, registry-incremental mode (700 drawn values, all distinct, 0 interval intersections, NC1–NC3 all fired; evidence `records/trackc_census_evidence.json`). Consuming-path certification 10/10 PASS and P0 PASS (E-P1…E-P8) stand from the pre-hold stages; VC PASS with no sizing stop (mechanical n\* = 153 driven by the TC-T2a transfer contrast at δ_hw = 0.02, n_req 153 ≤ cap 192; R\* = 8 at the floor, layout cap 21). Production: careers panel 42.73 CPU-s, selection replicates 10.07, aggregation 1.50.

**Verification executions (registered reached-comparison consumption boundary):**
- **V-1 (P0): VERIFIED, 0 field diffs, consumed** (0.076 CPU-s).
- **V-2 (production): CONSUMED, FAILED — 3,825 checkpoint diffs.** Diagnosis (desk, from the preserved record): every diff, without exception, is the integer/string plan-dict key class — the producer's checkpoints store `plans` dicts JSON-serialized (string keys), the verifier's in-memory recompute carries integer keys, and the filed comparison used raw dict equality without the registered canonical comparison semantics. A recursive field-by-field diff of a sample record shows **zero value differences** (scores, episodes, probes, efficiency, evidence, bad maps all identical); a canonicalized (JSON round-trip) comparison over 33 sampled records across 11 conditions gives **0 diffs**, and tamper fixtures (a perturbed score, a perturbed plan entry) are still detected under the canonicalized comparison. All non-checkpoint comparisons inside the failed V-2 run (contrasts, tier dispositions, J_PP, transfer, break predicates, EVOLVE) are computed from the verifier's own recomputed records and produced **no** diffs — the total diff count equals the checkpoint count exactly (3,825 = 25 conditions × 153). This is the Study-2 serialization class; per the standing accounting rule V-2 stands as consumed/failed and is **not** re-run.
- **V-3 (the one conditional corrective execution): VERIFIED, 0 diffs, consumed** (27.51 CPU-s). The sole change is the comparison semantics at the checkpoint comparison (JSON round-trip canonicalization, with the execution labelled V-3 and its report written to `records/trackc_v3_report.json`; V-2's report is preserved untouched at `records/trackc_v2_report.json`). No production record was altered.

## 2. Execution-order deviation (disclosed plainly)

Certification, P0, and VC were executed while the binding census was blocked by the shared-registry incident (a wrong-root registry contention by a parallel study, slate-filed, which also set the registry's integrity flag as a root-mismatch artifact). The census therefore ran **after** VC instead of before certification in the freeze's listed finalization order. **V-1 and production were correctly held behind the census gate** — both verifiers' readiness gates require a PASS census in the finalization record — so nothing downstream of the census was consumed out of order, and no claim-bearing material was produced before the census passed. The registry has since been recovered under a canonical-root ruling (root `/home/hatch/workspace` enforced in registry metadata with hard preflight rejection and an exclusive mutation lock); this study's reservation (id 22) remained active throughout.

## 3. TC-T1 — EARNED (experience improves allocation under unreliable archives)

Δ(ADAPT − REF), E=12, Late, paired careers, n = 153 (point ≥ +0.05 ∧ LB95 > 0 required at **all six**):

| Condition | Δ̂ | 95% CI | Pass |
|---|---|---|---|
| q=0.7, B=18 | +0.1198 | [+0.0992, +0.1403] | ✓ |
| q=0.7, B=24 | +0.1529 | [+0.1265, +0.1794] | ✓ |
| q=0.55, B=18 | +0.2086 | [+0.1853, +0.2319] | ✓ |
| q=0.55, B=24 | +0.2729 | [+0.2427, +0.3031] | ✓ |
| q=0.4, B=18 | +0.3310 | [+0.3053, +0.3567] | ✓ |
| q=0.4, B=24 | +0.4332 | [+0.3999, +0.4666] | ✓ |

The gain grows monotonically as reliability falls — the adaptive allocation is worth most exactly where blind trust is worst. Absolute scores at q=0.55, B=24 (score / efficiency): ADAPT 0.8366 / 0.289, GLOBAL_ONLY 0.8371, CAL 0.5737, REF 0.5637, AVERIFY 0.7991, BUILDONLY 0.7500, ORACLE_Q 0.8297, ORACLE_REAL 0.9137. Decomposition at q=0.4, B=24: AVERIFY − REF +0.405, BUILDONLY − REF +0.356, CAL − REF +0.025 — the supplied Study-4 calibration rule (CAL) captures almost none of the available gain under unreliability, while the evidence-responsive form captures more than always-verify does, at lower probe cost. ADAPT's regret vs the **episode-level** known-q reference at q=0.55, B=24 is −0.0069 [−0.0115, −0.0023] (it slightly exceeds the episode-level oracle, which prices no cross-episode information); regret vs the privileged realized-state reference ORACLE_REAL is +0.0771 [+0.0727, +0.0815] — the remaining headroom is record-state knowledge, not reliability knowledge. (Licensed wording per §6: this is regret against the episode-level reference, **not** near-optimal career learning; on the certified small instance ADAPT's deficit vs the career-level belief-optimal planner is +0.0208.)

## 4. TC-T2 — NOT EARNED (component (a) fails; (b) and (c) earned)

**(a) Fresh-record transfer — FAILS at both governing q values.** First-fresh-episode (episode 6) paired Δ vs RESET_BELIEF, n = 153, sized at δ_hw = 0.02 as registered; predicate LB95 > 0:

| Form | q=0.55 | q=0.4 |
|---|---|---|
| GLOBAL_ONLY (governing) | 0.0000 [−0.0098, +0.0098] | −0.0020 [−0.0080, +0.0040] |
| ADAPT (companion) | −0.0143 [−0.0340, +0.0055] | −0.0069 [−0.0185, +0.0047] |

At production precision the pure transfer effect of the learned global reliability state to previously unobserved records is **zero within ±0.01** — not merely imprecise (the pilot's ±0.03 intervals have tightened onto zero). The subsequent trajectory, reported separately as registered and never pooled into the governing contrast, shows where the phase-2 advantage actually comes from: LOCAL_ONLY's Δ vs RESET_BELIEF grows over episodes 6–11 (q=0.55: 0.000, +0.035, +0.043, +0.058, +0.061, +0.061) — within-phase **record-specific** learning on the fresh records themselves, while GLOBAL_ONLY's trajectory stays ≈ +0.01. A learner can become highly effective at exploiting a particular archive while acquiring little reusable knowledge about unfamiliar records; on this chassis, that is exactly what happens.

**(b) Drift response — EARNED.** ADAPT post-break blind share 0.3653 vs twin 0.6981 (drop 0.333 > 0.10 ✓); verify share 0.1959 vs 0.0043 (rise 0.192 > 0.05 ✓). Full §9 set (ADAPT): pre-break equivalence exact; immediate post-break cost −0.3848; cumulative post-break regret 1.2835; recovery censored 121/153 (recovered-only mean 1.219 episodes); late post-break competence (ep 11) 0.7341 vs twin 0.8738 and vs REF-on-broken-careers 0.4959 — ADAPT's revision recovers most of the attainable ground (the twin's archive is genuinely better; score-parity with it is unattainable in expectation, as registered).

**(c) Invalidation revision — EARNED.** Blind share 0.1949 vs 0.6981 ✓; verify share 0.2966 vs 0.0043 ✓. Immediate cost −0.7337; cumulative regret 1.5703; recovery censored 152/153; late competence 0.7414 vs twin 0.8738 and vs REF-on-broken 0.125 — against the blind-trust counterfactual the revision is worth +0.62 of episode score after wholesale invalidation.

Because the tier requires all three components, **TC-T2 is not earned**: revision (b, c) is established; generalization of learned reliability to unfamiliar records (a) is not — at the registered precision it is measured to be absent, not merely unresolved.

## 5. TC-T3 — NOT EARNED (component (c) fails at the q = 1 pair; (a) and (b) earned)

**(a) Reliable-archive protection — EARNED.** LB95(Δ(ADAPT − REF)) at q=1.0: B=18 **−0.0260**, B=24 **−0.0286**, both ≥ the independently derived margin −0.03125 (point estimates −0.0250 / −0.0279). The adaptation tax is real but inside the priced allowance of three forgone completions per career.
**(b) Heterogeneity competence — EARNED.** Δ(ADAPT − REF) on heterogeneous-stable +0.0827 [+0.0668, +0.0985] (point ≥ +0.05 ∧ LB > 0 ✓).
**(c) Resource accounting — FAILS as registered.** The predicate is ADAPT efficiency (credit/probe) ≥ REF at **every** governing condition (point read). The efficiency contrast is positive at all six unreliable conditions (+0.058 … +0.159) and at heterogeneous-stable (+0.0405), but **negative at both q = 1.0 conditions** (−0.0097 [−0.0101, −0.0093] at B=18; −0.0073 [−0.0076, −0.0071] at B=24): when the archive is fully reliable, ADAPT spends probes on verification that REF does not, and the score it protects (component (a)) does not repay the probe cost in credit/probe terms. The tier therefore fails on its own registered terms — the score-level protection and the efficiency-level protection are different statements, and only the first holds.

**Adaptation-tax accounting in full (§7), q=1.0, ADAPT − REF by episode:** B=18: −0.1246, −0.0944, −0.0519, −0.0176, −0.0041, −0.0004, −0.0016, −0.0012, −0.0008, −0.0008, −0.0016, −0.0012 (total accumulated −0.3002; final-episode −0.0012; recovery censored 12/153, recovered-only mean episode 8.08). B=24: −0.1781, −0.1189, −0.0359, −0.0016, −0.0004, then exactly 0.0000 for episodes 6–11 (total −0.3350; final-episode 0.0000; censored 13/153, mean 9.40). The tax is front-loaded exploration cost that decays to zero — at B=24 exactly, at B=18 to a residual ≈ −0.001/episode.

**E=6 sensitivity (supporting, no gates):** Δ(ADAPT − REF) at E=6 tracks E=12 at the unreliable conditions (q=0.4 B=18 +0.3293; q=0.55 B=24 +0.2707; q=0.7 B=18 +0.1143) and is more negative at q=1.0 B=18 (−0.0488 [−0.0507, −0.0469]) — the same tax amortized over half the episodes, as the design-stage measurements anticipated.

## 6. TC-T4 — EARNED (selection reproducibly improves evidence-dependent allocation; separately reportable)

Outer unit = selection replicate (R\* = 8, streams 7510600 + 100r skipping the P0/VC spans; θ frozen + hash-pinned per replicate before held-out evaluation; held-out grid includes q = 0.4 and q = 1.0, absent from selection training). Selected θ: (0.2, 0.8, 0.0) ×6, (0.2, 0.7, 0.0) ×2. Grid benchmark on replicate 0's stream: best grid θ (0.1, 0.75, 0.0), fitness 0.7954 vs hill-climb 0.7946-class — the climb lands at the enumerated optimum's neighbourhood, as in the pilot.

| Contrast | Δ̂ (replicate-level) | 95% CI | Disposition |
|---|---|---|---|
| (a) EVOLVE − RAND (governing) | +0.1024 | [+0.1013, +0.1035] | **EARNED** (point ≥ +0.05 ∧ LB > 0) |
| (b) EVOLVE − EVOLVE_OFF | +0.0429 | [+0.0418, +0.0441] | **EARNED** (LB > 0 — the advantage depends on the evidence input, not the thresholds alone) |
| (c) EVOLVE − θ0 | +0.0058 | [+0.0046, +0.0069] | Descriptive only — θ0 was already near the selected region; **no claim that selection materially advanced the starting controller is licensed** (Conformance 4) |
| (d) EVOLVE − ADAPT (NI, supporting) | −0.0242 | [−0.0253, −0.0231] | NI predicate met (LB ≥ −0.03125); superiority over ADAPT not met and not claimed |
| (e) EVOLVE − REF (supporting) | +0.1163 | [+0.1152, +0.1174] | Supporting |

Between-replicate SD is 0.0013 for every contrast (selection is highly reproducible in this family — the registered caveat stands: R = 8 is a bounded-investigation width and does not by itself establish high-resolution inference about evolutionary improvement in general).

## 7. Conformance-1 read — ADAPT vs GLOBAL_ONLY, and evidence accounting

Direct paired Δ(ADAPT − GLOBAL_ONLY): q=1.0 B=18 **+0.0196** [+0.0179, +0.0213]; q=0.7 B=18 +0.0018 [−0.0002, +0.0038]; q=0.55 B=24 −0.0005 [−0.0021, +0.0011]; q=0.4 B=24 −0.0005 [−0.0016, +0.0006]; drift twin +0.0196 (identical careers to the stationary q=1 panel); **drift break careers +0.0563 [+0.0460, +0.0667]**. On stationary careers the recounting form and the career-dedup form are indistinguishable in score (the recount buys a slightly more extreme posterior that the DP plan mostly ignores); after a break, the recounting form revises faster and scores higher — evidence-responsive allocation with repeated evidence weighting earns its keep precisely under non-stationarity, while "deduplicated inference about global archive reliability" (GLOBAL_ONLY) is the form whose state means what it says.

Evidence accounting per career (mean updates / mean effective distinct records / over-concentration): ADAPT — q=1.0 B=18: 35.51 / 6.00 / **5.92×**; q=0.7 B=18: 25.52 / 5.89 / 4.34×; q=0.55 B=24: 31.80 / 5.98 / 5.32×; q=0.4 B=24: 29.33 / 5.98 / 4.91×. GLOBAL_ONLY: updates = effective at every condition (ratio 1.00× by construction). **ADAPT's Beta state is therefore not a calibrated Bayesian posterior over archive reliability** (Conformance 1, binding wherever ADAPT is reported); the licensed interpretations of §19 are used throughout this filing.

## 8. ADAPT-PP — record-state adaptation (supporting)

J_PP = Δ(ADAPT_PP − ADAPT), memory charged (12 persistent scalars vs ADAPT's 2; identical signal streams): homogeneous (q=0.55, B=18) +0.0161 [+0.0125, +0.0198]; **heterogeneous-stable +0.0096 [+0.0042, +0.0151] — the registered predicate (LB95 > 0) is met at production width** (the pilot at n=48 was inconclusive); heterogeneous-reassigned +0.0106 [+0.0036, +0.0175]. Under its registered description — **local reliability / record-state adaptation**, not per-prerequisite reliability learning — per-record state is worth a small, real improvement wherever record identity is stable or reassigned, isolating state representation as the only difference.

## 9. Supplied-machinery disclosure (binding)

Supplied (§15): the world family and archive construction; record format/addressing/interpretation; the strategy menu and its costs; the corruption process; the feedback channel; the DP planner; the Beta estimator form; the per-record posterior form; the EVOLVE parameterization and selection protocol; the oracle references; the transfer/break/permutation intervention operators. **Autonomous contributions claimed: none.** ADAPT and EVOLVE operate entirely within supplied machinery — neither establishes autonomous discovery of learning machinery, invention of the learning rule, discovery of record semantics, autonomous writing, or open-ended cumulative capability, and nothing in this filing is cited toward them. B-T4b remains RESERVED.

## 10. Spend (gross, append-only; `records/trackc_envelope_ledger.json`)

| Stage | Spent / cap (CPU-s) |
|---|---|
| Certification | 5.76 |
| P0 (incl. census 60.31 and V-1) | 61.08 / 250 |
| VC (incl. the disclosed crashed first attempt, 43.9) | 63.90 / 750 |
| Production (careers + evolve + aggregate + V-2 + diagnosis) | 81.73 / 2,250 |
| Corrective reserve (V-3) | 27.51 / 500 |
| **Envelope total** | **239.98 / 3,750** |

Ledger note: the resumption append initially duplicated the careers/evolve/aggregate charges (54.298), which were already present from the pre-hold append; an append-only reconciliation entry (−54.298, labelled) removes the double count — the production execution ran once, and all original entries are preserved.

Development allowance (separate, not part of the envelope): 38.905 / 250, unchanged at resumption.

**Filed for the acceptance check. STOP.**

---

# CLOSURE APPENDIX (2026-12-16, under Astra's acceptance ruling)

**Status: ACCEPTED — Track C is closed.** The scientific dispositions below stand as filed; this appendix is documentary only. No new execution of any kind was performed for it (verification authority is exhausted; no additional evolutionary execution is authorized). All establishments are from the preserved records.

## A. Accepted final dispositions (Astra's titles)

- **TC-T1 — "Evidence-responsive allocation improves performance under unreliable archive conditions"** (EARNED).
- **TC-T2 — "Drift response and invalidation recovery succeed. Fresh-record transfer fails."** (NOT EARNED as a tier; components (b) and (c) earned, (a) fails.) **Qualification (registered):** the filing establishes failure of *behaviorally useful* transfer — the learned global reliability state does not change first-fresh-episode behavior at the registered precision. Whether the global belief contains accurate information that does not change the optimal action is a separate question, and it is **unclaimed** by this study.
- **TC-T3 — "Reliable-condition protection and heterogeneity predicates pass. Reliable-condition efficiency fails."** (NOT EARNED as a tier; components (a) and (b) earned, (c) fails at the q = 1 pair.)
- **TC-T4 — "Selection produces evidence-dependent allocation superior to the registered random comparator"** (EARNED, separately reportable; narrow evolutionary scope — see §C for the interval scope).

## B. Census-order appendix (the §2 deviation, four establishments)

The deviation itself is disclosed in §2 and in `records/trackc_finalization.json`. The acceptance ruling accepts it as non-invalidating on the following evidence, each established from the preserved records:

**(a) The eventual binding census covered the exact P0 and VC streams previously consumed.** P0 consumed seeds 7511000–7511015 (`records/trackc_p0_numbers.json`, careers at seeds 7511000…7511015; envelope ledger: "trackc_p0.py premise establishments E-P1..E-P8 on 7511000-7511015"). VC consumed 7512000–7512127 (envelope ledger: "trackc_vc.py 128 careers on 7512000-7512127"). The binding census evidence (`records/trackc_census_evidence.json`) enumerates exactly the spans `"p0": [7511000, 7511015]` and `"vc": [7512000, 7512127]` among its 700 drawn values, all distinct, with the drawn-numeral fingerprint sha256 `bc608decd75a34c9f119f102981b91a36ad514d85d189b071d36990d755eec80`.

**(b) Their allocation and mappings remained unchanged.** Reservation id 22 (base 7510000, spans [[7510000, 7519999]]) is recorded active in the pre-incident registry snapshot and again as active/revalidated in the finalization record; the census `recorded_spans_checked` table contains no conflicting assignment for 751xxxx, and its `span_overlaps` is empty. The finalized freeze sha256 in the finalization record (`c9fbb16e…`) and the spec sha256 (`a98aed23…`) are identical to the values in this filing's header — the registration under which P0/VC ran is the registration the census adjudicated. The P0 and VC records stand in their original form (single ledger entries each; VC's one re-run was its own pre-hold report-assembly correction, results of the crashed attempt discarded and the 43.9 CPU-s booked — part of VC's own record, not a census response).

**(c) No census-dependent replacement or selection occurred.** The binding census returned verdict PASS on the original layout: `problems: []`, `span_overlaps: []`, `interval_intersections: 0`, and `values_coinciding_with_drawn: []` in both the token-boundary scan and the JSON seed-value scan; NC1–NC3 fired as designed. No span was relocated, substituted, or re-drawn in response to the census (contrast the recorded relocations of other studies in the same evidence file, e.g. 941xxxx/951xxxx). Production then consumed exactly the registered spans the census enumerated: production careers on 7513000–7513191 and the 21 selection streams (bases 7510600…7512900 skipping the P0 and VC spans, per the §19 layout registration in `trackc_panel.stream_bases`).

**(d) No registration, sizing rule, or controller checkpoint was altered in response to those outcomes.** The freeze was finalized (its §19 conformances recorded) before any registered execution; the finalization record's sizing entries quote the freeze's own rules and apply them mechanically to the VC record: n\* = max(64, max over governing contrasts of n_req(δ_hw)) with the binding contrast transfer_ep6_ADAPT_q0.55 at n_req 153 ≤ cap 192 (`records/trackc_vc_numbers.json`), and R\* = max(8, n_req_R) = 8 at the floor (pilot Δ(EVOLVE−RAND) +0.0995, n_req_R 2, layout cap 21). Production consumed exactly n\* = 153 and R\* = 8 (`records/trackc_production_numbers.json`: `n_star 153`, `R_star 8`) — no sizing discretion was exercised after VC. The selected controller checkpoints were frozen and hash-pinned per replicate before held-out evaluation, and the θ→hash mapping is identical in the VC pilot and production records (θ (0.2, 0.8, 0.0) → `23e33b9c…`; θ (0.2, 0.7, 0.0) → `f3d8b3ff…` in both) — no checkpoint was substituted between calibration and production.

## C. TC-T4 documentary check (R = 8) — interval scope disclosed

Confirmed from `records/trackc_production_numbers.json` and the producer code (`trackc_prod.run_evolve`, `trackc_panel.t_interval`):

- **Outer unit and degrees of freedom:** the outer sampling unit is the selection replicate (R = 8). Each filed interval is the paired t construction over the 8 replicate-level deltas: mean ± t(0.975, df = 7) · SD/√8, with SD the sample SD (ddof = 1) of the 8 deltas. All five contrasts share SD = 0.001326.
- **Interval reconstruction (verified exactly):** reconstructing from the preserved per-replicate deltas reproduces every filed interval to the filed precision — EVOLVE − RAND: mean 0.1024, SD 0.001326, half-width 0.0011 → [+0.1013, +0.1035] ✓; likewise (b) [+0.0418, +0.0441], (c) [+0.0046, +0.0069], (d) [−0.0253, −0.0231], (e) [+0.1152, +0.1174]. The centering identity (LB+UB)/2 = Δ̂ holds for all five.
- **Evaluation-panel sharing (material):** all replicates were evaluated on **one common held-out panel** — the same 120 careers (seeds 7513000–7513023 × the 5 registered held-out regimes) for every replicate and every contrast. The shared-form scores (THETA0, RAND, REF, ADAPT) were evaluated once into a single panel record and reused; each replicate's EVOLVE / EVOLVE_OFF scores were computed on that same panel with its own selected θ. The eight selection runs selected only **two distinct controllers** — θ (0.2, 0.8, 0.0) in 6 replicates and θ (0.2, 0.7, 0.0) in 2 — so each contrast's 8 deltas take exactly **two distinct values**, and the identical SD across contrasts is a consequence of the shared panel (every contrast is an affine function of the same per-replicate held-out EVOLVE mean).
- **Conditional scope (disclosed explicitly, binding wherever TC-T4 intervals are cited):** the TC-T4 intervals are **conditional on the common held-out evaluation panel**. They quantify variability over the selection streams as realized through two distinct selected controllers on that fixed panel; they do **not** include held-out panel sampling variability, and their effective distinct-outcome count is 2, not 8. They support the registered claim as titled in §A (superiority to the registered random comparator, evidence-dependent, on this panel and family) and nothing broader about evolutionary improvement in general — consistent with the caveat already carried in §6 of this filing.

## D. Plan-key canonicalization injectivity (V-3)

**Question:** whether the V-3 canonicalization (JSON round-trip) is injective over the admissible plan-key domain — i.e., whether the registered schema excludes the ambiguity a JSON round-trip can create (integer 1 vs string "1" collapsing to the same serialized key).

**Establishment: the schema excludes it, and the preserved records confirm the schema holds.**

- **Admissible key domain (registered):** a plan is `{primary: action}` as returned by `dp_plan` / `plan_for` (`trackc.py`), keyed by primary index. Primaries are the integer indices of the registered family: P = 6 primaries, C_p for p ∈ {0, 1, 2, 3, 4, 5} (`trackc_spec.json`: "P = 6 primaries C_p = S XOR parity(b_p)"; assignment families range over "6 primaries", subsets "{0,1,2}"). Every plan-construction site keys by the primary value drawn from `p_assign` / `group_targets`, whose values are exactly these integer indices. No construction site admits a string key, a boolean key, or any non-integer key: the domain is a single type (int) over a fixed finite set {0,…,5}. Actions (values) range over the registered menu {BLIND, VERIFY, BUILD, SKIP}.
- **Injectivity on that domain:** the round-trip map sends each integer key k to its decimal string str(k). Distinct integers have distinct decimal representations, and because no admissible key is a string, there is no admissible pair {1, "1"} to collapse — the collision class requires a mixed-type domain, which the schema does not admit. The map is therefore injective over the admissible key domain, and canonicalization removes exactly the declared representation difference (int vs its serialized form) while preserving every value difference (the V-2-diagnosis tamper fixtures — a perturbed score, a perturbed plan entry — were still detected under the canonicalized comparison).
- **Preserved records confirm the schema holds:** a full scan of the preserved production checkpoints (`records/checkpoints_tc/`, 3,835 files) finds 82,620 stored plans whose serialized keys are **exactly** {"0", "1", "2", "3", "4", "5"} — no other key form occurs anywhere in the produced checkpoints — and whose values fall in the registered action set. Hence no admissible key pair in the produced records could have collided under the round-trip: the only keys present are the six integer primaries, pairwise distinct after serialization. V-3's VERIFIED (0 diffs; `records/trackc_v3_report.json`) therefore rests on an injective canonicalization over the domain the schema admits, not on an assumption.

## E. Minor reconciliation — the P0 subtotal (append-only)

The filing's §10 parenthetical quoted "census 60.31 and V-1" against the P0 subtotal 61.08, leaving ≈0.694 CPU-s unidentified under that reading (60.31 + 0.076 = 60.386; 61.08 − 60.386 = 0.694). Identified from the envelope ledger (`records/trackc_envelope_ledger.json`, stage "P0" entries, which sum to 61.082):

| Component | CPU-s |
|---|---|
| P0 premise establishments (trackc_p0.py, E-P1…E-P8) | 0.770 |
| Census registry update (canonical root) | 26.140 |
| Census registry verify --sample 512 | 2.600 |
| Binding census run | 31.496 |
| V-1 | 0.076 |
| **P0 subtotal** | **61.082 → 61.08** ✓ |

The census components proper sum to 26.140 + 2.600 + 31.496 = **60.236**; the quoted "census 60.31" is that sum **plus V-1's 0.076**, rounded (60.312 → 60.31) — V-1 was already inside the quoted census figure. The ≈0.694 is therefore exactly the P0 premise-establishment charge (0.770) net of the V-1 charge (0.076) that the quoted figure had already absorbed: 0.770 − 0.076 = 0.694. No expenditure is missing, duplicated, or corrected: the P0 subtotal (61.08), the envelope total (**239.98 / 3,750**), and every stage subtotal stand unchanged. A non-additive memorandum entry recording this reconciliation has been appended to the envelope ledger (cpu_s 0.0; the ledger sum remains 239.98).

**Track C is closed subject to nothing further.**
