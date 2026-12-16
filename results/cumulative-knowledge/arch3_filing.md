# ARCH Study 3 — Terminal Production Filing (2026-12-16)

**Study:** ARCH Study 3 — reusable prerequisite knowledge (shared-prerequisite chassis; knowledge leverage as the principal quantity). Operative freeze `ARCH3_freeze.md` sha256 `f6345623fc0bb040cd95cea80d735186e8c4667bfe9923cd66ebc51f447fa84b`; independent specification `arch3_spec.json` sha256 `03498e9d49e8c853ae2c72f9136b49299301f3d54ed1d077c685085e10709c1a`. Block 701xxxx (reservation id 19; binding census PASS, fingerprint `ebe16e58…`). Production numbers: `records/arch3_prod_numbers.json` sha256 `459dc751…`. VC record: `ARCH3_VC_record.md`. P0 record: `ARCH3_P0_record.md` (§288).

**Execution note (pause/resumption).** Production launched 2026-12-16 12:53 EST under Astra's launch ruling; Eric paused all research at 13:01 EST and the executing agent was closed ~8 min in. On resumption (14:27 EST) the on-disk state was inventoried BEFORE any re-execution: the regression fixture, VC, production, and V-2 were all found complete on disk. **Nothing was re-executed.** This filing is written from the existing record. Verification history: V-1 consumed/FAILED at P0 (verifier cap defect, 0 substantive); V-3 corrective consumed/PASSED at P0; **V-2 consumed once at production — VERIFIED, 0 field diffs** (see §7). Verification authority is now exhausted; no corrective execution remains or was used at production.

## 1. Terminal dispositions

| Claim | Disposition |
|---|---|
| **B-T5a** — Repeated causal reuse | **EARNED** |
| **B-T5b** — Prospective reuse (exogenous release governing) | **EARNED** |
| **B-T5c** — Increasing leverage at fixed prerequisite representation | **EARNED** |
| B-T1″ (transmission, this chassis) | EARNED (intact reader 1.0 > 0.5 isolated ceiling, 104/104) |
| B-T2″ (accumulation, this chassis) | EARNED (archive growth 2/4/6 completed per history; final reader 1.0) |
| B-T3″ (vs matched continuous/private learner) | DEMONSTRATED_EQUIVALENCE (parity, pre-registered acceptable; see §5) |
| B-T4b (autonomous cumulative construction) | RESERVED — no field of this production may be cited toward it |

All deterministic production predicates TRUE on 104/104 histories (apparatus, intact, exogenous contrasts, deletion, persistence identity, obsolescence, baselines, all-or-none). The governing claim language is: **increasing knowledge leverage under a fixed shared-prerequisite construction** — an existence result under the supplied dependency structure, not proof of autonomous discovery of reusable knowledge.

## 2. Knowledge leverage (deterministic identities, exact on 104/104 histories)

One shared prerequisite record S (parity of 5 s-bits; derivation 5 probes; recorded once) feeds M downstream targets T_j = S ⊕ parity(b_j), each manufactured at 3 probes given S vs 8 from scratch (infeasible within one 6-probe lifetime, exhaustively certified). Nested ladder: each base history is an M=6 world; M=2/M=4 are its registered prefixes.

| M | Λ_cap^exo | Λ_late^exo | λ_cap = Λ_cap/M | λ_late = Λ_late/(M−2) | Λ_save (accounting identity) | c_target = 3 + 5/M |
|---|---|---|---|---|---|---|
| 2 | 2 | 0 (no late targets exist) | 1.0 | **structurally unavailable** | 5 probes | 5.500 |
| 4 | 4 | 2 | 1.0 | 1.0 | 15 probes | 4.250 |
| 6 | 6 | 4 | 1.0 | 1.0 | 25 probes | 3.833 |

**Binding wording:** λ_late = 1 applies only at M=4 and M=6; at M=2 it is structurally unavailable (denominator zero — the ratio is undefined, not zero). The number of enabled achievements grows with M while the fraction enabled (λ) remains constant at 1.0 and the average acquisition expenditure per target declines — the registered anti-dilution statement. Λ_save is an accounting identity against independent re-derivation, not an estimate. Intact cost ledger (exact): actual probes 5 + 3M = 11/17/23; lifetime capacity 12/18/24; unused budget 1 at every M; prerequisite writes 1; contributing lifetimes 2/3/4. **Prerequisite footprint: 1 cell carrying 1 payload bit, constant in M** (the B-T5c condition), registered separately from the total archive footprint (1 + M cells of 32: 3/5/7).

## 3. Intervention table — the three dependence forms kept separate

| Intervention | Read (exact, 104/104 unless noted) | Dependence form |
|---|---|---|
| Intact succession | M of M targets completed; strict reader 1.0 at every ladder point | — |
| Persistent deletion of S, **before any downstream construction** — endogenous release | 0 completed; reader 0.5; late targets **never posed** (progression itself is archive-enabled) | **Initial prerequisite dependence** |
| Persistent deletion of S, before any downstream construction — **exogenous release** (late targets posed at fixed cohort 3 regardless) | 0 completed; reader 0.5; late targets **posed-and-unsolved** | Initial prerequisite dependence, confound-free (governing arm for B-T5b) |
| Single (one-target) deletion | score exactly 1 − 1/M (0.500 / 0.750 / 0.833); Λ_disp = 2 at every M | Displacement under the supplied staged succession |
| Delayed deletion (a) after creation, before any target record | canonical = reconstruction-aware at tight horizon H (M2 0, M4 2, M6 4); all complete by H+2 | Initial necessity **holds** — nothing exists to reconstruct from |
| Delayed deletion (b) after the first completed target | canonical at H: M4 1, M6 2; reconstruction-aware at H: M4 2, M6 4; all complete by H+2 under both | **Access-pathway dependence** under the canonical policy; recoverability under reconstruction-aware access |
| Delayed deletion (c) after epoch-1 completion, before late release | canonical at H: M4 2, M6 4; reconstruction-aware at H: M4 3, M6 5; all complete by H+2 under both | Same as (b) |
| Unrelated replacement (UR) / structure-destroyed (SD) | all-or-none per history at every ladder point; see §6 for the gated agreement read | Content specificity |

**Qualifications (binding).** (i) After ≥1 completed target, continued *record* necessity fails: S persists redundantly in {C_j} × {b_j} (C_j ⊕ parity(b_j) = S verified per history), recoverable for 3 probes by a reconstruction-aware controller. What post-construction deletion destroys under the registered policy is the successors' **access path**, not the information. (ii) The completed record alone does **not** contain an independently decodable copy of S — reconstruction requires information from the world (re-probing b-bits) as well as the archive. (iii) The H+2 completion result limits tight-horizon displacement: canonical deletion produces a **cost in the registered schedule, not permanent loss of capability**. (iv) Λ_cap and the persistent-deletion theorem are scoped to suppression beginning **before any downstream construction**; post-construction deletion is the redundant-encoding regime and is never quoted as a Λ_cap read.

## 4. Obsolescence and the versioned companion (E3, exact)

Genuine basis rotation to an independent S₂ (a different operation from forced value reversal): the stale record remains intact and still scores **1.0 on epoch-1 (old-basis) targets**. Versioned construction: **old 1.0 / new 1.0 / mixed 1.0** — coexistence of old and new useful knowledge under versioned construction, with the stale record byte-identical. Indiscriminate deletion at rotation: old 0.5 / new 1.0 / mixed **0.75**. Blank recovery (derive S₂ from scratch): 1.0. The flip identity holds exactly per history (flip score = 1 − stale score on the rotated panel) and is filed as the remedy discriminator, not the headline.

**Version-information pathway (adjudicated):** (i) evaluator-directed selection — recovery 1.0, demonstrates versioned storage only; (ii) supplied public version cue — recovery 1.0, storage + selection under supplied machinery, disclosed as such; (iii) controller inference — **NOT AVAILABLE on this chassis** (demonstrated mechanically: the stale-addressed policy behaves identically on rotated and unrotated worlds; no registered feedback channel exists — the L2-B2 evidence-acquisition separation). **Autonomous version discovery is not claimed by any arm.**

**C1 footprint accounting for the versioned construction** (the stationary arm's 1-cell/1-bit claim is NOT transported): **2 basis records retained simultaneously** (stale S in cell 0, rotated S₂ in cell 8; 1 payload bit each) + the environment-written **cue cell 9**, which **consumes ordinary archive storage** (1 of the same 32 cells), carries **1 addressing bit** (values {0,1} selecting between 2 basis slots; the cell's alphabet-4 capacity unused), is written **exactly once, by the environment at cohort 0** (provenance-verified), and read directly **once per epoch-2 cohort invocation** (2 over the M=2 horizon, instrumented count), plus full-grid reads. The cue is an external information contribution; the versioned arm establishes coexistence/selection under that supplied channel. Stale-address panel (descriptive): mean 0.4135 over 104 histories.

## 5. Comparators and generation witnesses (E5, exact)

- **Private memory (PM):** completes all M targets at **identical probes (5 + 3M)** and score 1.0 — parity, as pre-registered. Succession does not outperform equally retained individual knowledge on acquisition expenditure (B-T3″ demonstrated equivalence).
- **PM with turnover:** **0 completions at every M** (probes spent 10/15/20; score 0.5). The external record is the whole difference between retention within a lifetime and inheritance across lifetimes.
- **Blank archive:** 0 completions, score 0.5 (the isolated ceiling). **Foreign archive (descriptive):** panel mean 0.4744.
- **Generations on FREEZE-1 (diagnostic witnesses only, not a factorial):** GEN-A completes 4 late targets; GEN-B (cautious allocation) 2; **GEN-C (budget 4) completes 2 with the archive vs 0 with a blank archive** — strictly enabling for the weakest generation. GEN-C is filed as a separate capability-enabling witness.

## 6. Stochastic compatibility — filed SEPARATELY from the deterministic identities above

The sole gated stochastic estimand is the replacement-arm (UR) agreement proportion: one Bernoulli draw per independent base history, mechanically identical at every ladder point of a nested history. The production estimator uses **104 independent base histories — NOT 312 trials**; no cross-point multiplicity arises for the gated estimand.

- **Production (7013000–7013103): UR agreements 52 / 104**, inside the registered compatible region **42–62**; exact CP95 **[0.4003, 0.5997] contains 0.5** → COMPATIBLE with the intended substitution distribution. Compatibility does **not** establish statistical equivalence to chance. (Exact two-sided p vs 0.5 = 1.0, descriptive.)
- SD agreements 52 / 104, CP95 [0.4003, 0.5997] — descriptive (SD shares the same realized Bernoulli event on this panel).
- **VC (7012000–7012127): 56 / 128**, inside 53–75; CP95 [0.3500, 0.5279] contains 0.5 → VC_PASS. The VC is excluded from the production estimator and did not resize production.

## 7. Verification (V-2 — the final authorized execution)

Record-readiness checks passed before consumption (numbers file parses; freeze and spec sha256 match the operative registration; checkpoint inventory complete — 104 checkpoint files in `records/checkpoints3/`; all checkpoint sha256s match). **V-2: comparison reached; 0 field diffs over the full production record; VERIFIED.** Record: `records/arch3_prod_verification.json`. The pre-production regression fixture (timing-(b) manufacture-cap mutation of the verifier replica, detected in every cell; §VC record) is permanent. Verification history of the study: V-1 consumed/FAILED (P0; verifier defect, 0 substantive), V-3 corrective consumed/PASSED (P0), V-2 consumed/PASSED (production). **Authority exhausted.**

## 8. Limitations (prominent, binding on all citation)

1. The successful protocol **supplies** the dependency structure, the addressing, and the composition operations; the contributor may know the registered task grammar. The study establishes reuse on previously unposed target *instances*, not that an author independently discovered a useful abstraction without knowing the task grammar.
2. The matched private continuous learner achieves the **same acquisition expenditure**; the archive's established advantage is persistence across author turnover, not superiority over uninterrupted learning.
3. Aggregate leverage grows while **normalized leverage stays constant** (λ = 1.0); the study does not demonstrate increasing predictive accuracy or an improving learning algorithm.
4. Post-construction recoverability requires **world observations in addition to derived records**; the archive alone does not contain an independently decodable copy of S after downstream construction.
5. The versioned companion receives an **externally supplied information channel** (the environment-written cue); its footprint accounting (§4) includes that channel.
6. **Autonomous prerequisite discovery and autonomous version inference remain unestablished** (version inference is unevaluable under the current feedback interface). B-T4b remains reserved.

## 9. Spend (gross, append-only ledger `records/arch3_envelope_ledger.json`)

Development 3.626 / 250 (closed). P0 stage 86.95 / 250 (closed). VC stage (regression fixture 0.119 + VC 3.089) **3.208 / 750**. Production stage (production 3.322 + V-2 1.751) **5.073 / 2,250**. Corrective reserve 500 untouched — and no corrective execution authority remained in any case. **Study gross: 98.86 / 3,750.**

**Terminal dispositions of record: B-T5a EARNED · B-T5b EARNED · B-T5c EARNED · B-T1″ EARNED · B-T2″ EARNED · B-T3″ DEMONSTRATED_EQUIVALENCE · B-T4b RESERVED.** Standing line: GENBATT v1 DEV/HO operational; FIN unavailable — Study 3 consumed no battery items. The 104 Study-3 checkpoint sets are preserved; Study 2's 104 checkpoint sets remain immutable integration references. STOPPED for the acceptance check.

---

# APPENDIX — ACCEPTANCE (appended 2026-12-16; the filed body above is unmodified)

**ARCH Study 3 is accepted and scientifically closed** (external review loop — Astra, 2026-12-16). Authoritative terminal record: **B-T5a EARNED · B-T5b EARNED · B-T5c EARNED · B-T1″ EARNED · B-T2″ EARNED · B-T3″ DEMONSTRATED_EQUIVALENCE · B-T4b RESERVED.** No further execution is required or authorized under this registration. Verification authority is exhausted (V-1 consumed/FAILED at P0 — verifier defect, 0 substantive; V-3 corrective consumed/PASSED at P0; V-2 consumed/PASSED at production, 0 diffs). The 104 Study-3 checkpoint sets are preserved unchanged as immutable integration references, as are Study 2's 104 sets and Study 1's 34 sets.

## A1. Scope clarification — the number of distinct contributors (carried wherever the filing describes distinct contributors)

At M=2, one successor can manufacture both targets within its six-probe budget. **Repeated multi-successor reuse is established at M=4 and M=6**; at M=2 the established property is **repeated downstream use within the available successor lifetime**. Any description of this study's reuse in terms of distinct contributors is to be read with this qualification: the multi-successor form of the claim holds at the M=4 and M=6 ladder points, and the M=2 point establishes reuse of the inherited prerequisite across multiple downstream constructions by the successor(s) available within the registered succession.

## A2. Accounting correction — the corrective reserve (§9 qualified)

The filed body's statement that the corrective reserve is "untouched" is qualified as follows. **V-3 was consumed as the corrective PREMISE verification (0.207 CPU-s, charged to the P0 stage)** — the corrective execution that re-verified the P0 record after V-1's comparison failed on a verifier-side defect. The corrected record therefore distinguishes: **no production-stage corrective expenditure** (production verification V-2 passed on its single execution) from that **earlier corrective execution at the premise stage**. The reserve classification is clarified only; the gross arithmetic reconciles exactly and the gross total is preserved: development 3.626 + P0 stage 86.950 + VC stage 3.208 + production stage 5.073 = **98.857 ≈ 98.86 / 3,750**.

## A3. Licensed strongest wording

"Under a supplied compositional protocol, a single inherited prerequisite enabled multiple bounded successors to construct persistent solutions, including solutions to target instances introduced after the prerequisite was recorded. Aggregate downstream leverage increased with the number of applicable targets while the prerequisite representation remained fixed, and acquisition expenditure per target declined."

## A4. Program-level hypothesis (SCALE-1 / ARCH-3 contrast)

The contrast between SCALE-1's Family-T transfer dilution and this study's anti-dilution result supports the program-level hypothesis: **"The benefits of accumulating knowledge depend critically on the dependency structure of future problems."** Binding caveat: in this study the reusable abstraction, its addressing, its interpretation, and its future applicability were **supplied by the experimental construction**. Agents independently discovering which knowledge deserves preservation remains undemonstrated — and defines the next milestone. Nothing in this acceptance licenses an autonomous-discovery, autonomous-writing, or emergence claim; B-T4b remains reserved, and the learner × archive factorial remains held under its own registration.
