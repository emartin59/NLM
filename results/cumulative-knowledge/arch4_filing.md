# ARCH Study 4 — TERMINAL FILING (learner × archive integration factorial)

**Study:** ARCH Study 4 — does improvement in the learner increase
its ability to exploit accumulated external knowledge on genuinely
unfamiliar downstream problems? Learner {Early, Late} × Archive
{Early, Late} paired factorial on the depth-2 shared-prerequisite
family; governing estimand the paired interaction
I = mean_i [Y_LL − Y_LE − Y_EL + Y_EE].

**Registration:** finalized operative freeze `ARCH4_freeze.md`
(pre-amendment sha256 `037e7e18…`), as amended by **Amendment 1**
(Astra sizing ruling, 2026-12-16; post-amendment sha256
`6b11da00…`); independent specification `arch4_spec_final.json`
(sha256 `75321b3a…`). Block **741xxxx**, atomic reservation
registry id 20 (active); binding census PASS. Production panel:
**n = 65** paired histories, streams **7413000–7413064**
inclusive; the remaining production reservation
(7413065–7413511) is unconsumed.

**Dispositions: B-T6a EARNED · B-T6b EARNED · B-T6c EARNED**
(each under its registered predicate and licensed wording, §2–§4
below). Verification: **V-2 VERIFIED, 0 field diffs** (§7).
**Gross spend 73.329 / 3,750 CPU-s** (§8). This filing stops the
study for the acceptance check.

---

## 1. Execution record

Release order executed in full: conformances recorded in the
finalized freeze → reservation + binding census PASS →
consuming-path certification 9/9 → P0 (E1–E7) PASS → **V-1
VERIFIED, 0 diffs** → VC (128 histories, fidelity all-pass) →
**sizing stop** (mechanical n* = 65 > the registered ceiling 64;
preserved as a registered sizing-limit event, slate §295) →
**Amendment 1** (ceiling 64 → 80 only, following inspection of VC
outcomes; governing width n = 65 from the existing VC; no VC
replacement) → sizing regression certification **6/6 PASS**
(producer and independent stdlib implementations both reproduce
the stipulated table 19→32/32, 64→64/64, 65→STOP/65, 80→STOP/80,
81→STOP/STOP, and the actual width 65 from the full-precision VC
dispersions; J half-width boundary 0.05064 / 0.05022 / 0.04982 at
n = 63 / 64 / 65) → production-path certification **8/8 PASS**
(incl. the permanent call-count regression fixture for the P0
unpacking defect: calibrate ×5, run_episode ×10, arity contracts)
→ completion pricing recorded (projected production + V-2
1.65 CPU-s vs the 2,250 cap) → production → record-readiness
checks all-pass → **V-2**.

Checkpoint pins: Early `ce4432d0…` / Late `165ebc0c…`, identical
at design, P0, VC, and production.

## 2. Governing reads (production, n = 65; V-2-verified record)

**Absolute cell means (Conformance 2 item i):**

| cell | EE | EL | LE | LL |
|---|---|---|---|---|
| mean Y | 0.5833 | 0.5833 | 0.7000 | 0.8333 |

**Interaction I (B-T6a gate):** Î = **+0.1333**, 95% CI
**[+0.1155, +0.1511]**, s_I = 0.0719, realized half-width 0.0178
(≤ δ_I = 0.03). Gate Î ≥ +0.05 ∧ LB95 > 0: **PASS**.

**Content attribution J_content (B-T6b conjunct):** Ĵ =
**+0.1487**, 95% CI **[+0.0986, +0.1988]**, s_J = 0.2023. Gate
Ĵ ≥ +0.05 ∧ LB95 > 0: **PASS**. Targeted deletion of the newly
available records removes the interaction **exactly**
(I_delnew = 0 on every one of the 65 histories, deterministic
fidelity form). Realized J half-width 0.0501: the §8 precision
criterion was met on the VC dispersion from which the width was
mechanically determined (0.04982 at s_J^VC = 0.201050); the
production panel's own dispersion (0.2023) yields a realized
half-width marginally above δ_J = 0.05. The governing gate is the
registered conjunction above, which passes; the realized
precision is reported here plainly, not rounded away.

**Descriptive condition interactions (never gated):**
I_foreign = −0.0154 [−0.0589, +0.0281]; I_negctl = −0.0282
[−0.0790, +0.0225]; I_obsolete = −0.0359 [−0.0892, +0.0174]
(obsolete is the separately interpreted robustness condition: a
richer wrong-basis archive does not help). **Negative-control
wording cap: NOT triggered** (Î_negctl = −0.0282 < Î_intact/2 =
+0.0667). Depth-1 companion I₁ = 0 exactly on every history
(registered specificity control, separate estimand).

## 3. Conformance-2 decomposition (binding terminal-record items)

- **(ii) Learner effect at each archive age:** at Archive-Early,
  LE − EE = **+0.1167** [+0.0989, +0.1345]; at Archive-Late,
  LL − EL = **+0.2500** [+0.2500, +0.2500] (deterministic).
- **(iii) Archive effect at each learner generation:** at
  Learner-Early, EL − EE = **0.0000 exactly** — the richer archive
  is worth nothing to the early learner; at Learner-Late,
  LL − LE = **+0.1333** [+0.1155, +0.1511] — the entire archive
  effect exists only for the improved learner.
- **(iv) Paired LL − EE = +0.2500** [+0.2500, +0.2500].
- **(v) Ceilings / headroom (Y units, attained / strategy /
  physical; policy loss = strategy − attained; capability
  restriction = physical − strategy):** EE 0.5833 / 0.6667 /
  0.7295 (0.0833 / 0.0628); EL 0.5833 / 0.6667 / 0.8333 (0.0833 /
  0.1667); LE 0.7000 / 0.7295 / 0.7295 (0.0295 / 0.0000); LL
  **0.8333 / 0.8333 / 0.8333 (0 / 0)** — the combined cell attains
  its physical bound on every history. The claim is throughput /
  archive-dependent allocation under a fixed budget, never
  single-lifetime impossibility (freeze §7).
- **(vi) Late vs REF at both archive ages:** LE − REF_E =
  **−0.0295** [−0.0394, −0.0195] (at the Early archive the
  calibrated Late learner scores *below* the trivial reference —
  its retained VERIFY habit costs exactly this); LL − REF_L =
  **0.0000 exactly** (at the Late archive it exactly matches
  REF). **No claim of superior allocation efficiency over REF is
  made** (none is authorized without its own direct contrast;
  the direct contrast at the Late archive is exactly zero).
- **(vii) Decomposition:** I_REF = **+0.1038** [+0.0897,
  +0.1180]; I − I_REF = **+0.0295** [+0.0195, +0.0394] =
  (LL − REF_L = 0.0000) + (REF_E − LE = +0.0295). **The entire
  excess of I over the trivial-consumer interaction is the
  Early-archive-disadvantage term** — the Late checkpoint's
  retained-VERIFY deficit at the Early archive — not any
  combined-cell superiority. Of Î = +0.1333, +0.1038 is the
  archive effect available to any SUPPORT-equipped consumer over
  the Early learner, and +0.0295 is the Early-archive-side term.
  This decomposition is filed, not hidden, per Conformance 2.

**Partially-capable Early diagnostic (Correction D, registered
definition I_PC,i = LL − LE − PC_L + PC_E):** I_PC = **+0.1244**
[+0.1093, +0.1395] at production (dev +0.1302 vs I +0.1354) —
the interaction survives quality-of-use improvement: a learner
that can already use SUPPORT, but inefficiently, still gains
nearly the full interaction from the richer archive. Diagnostic
only; the registered Early checkpoint remains the production
baseline. **Definitional correction (disclosed):** the producer
and verifier aggregate code both implemented the distinct
contrast (PC_L − PC_E) − (EL − EE) = +0.0090 [+0.0025, +0.0154]
and labelled it I_PC. That contrast is a different descriptive
quantity (the PC comparator's own archive effect relative to the
original Early learner's). The registered-definition I_PC above
is recomputed from the V-2-verified per-history record (all
inputs are verified fields); no gate, disposition, or verified
per-history field is affected. Producer/verifier agreement did
not catch the definitional error because both implementations
shared it — the STAT-IDENTITY failure mode this program's
doctrine names; the correction is filed here rather than by
altering the verified record.

## 4. Claim dispositions

- **B-T6a — FUNCTIONAL LEARNER–ARCHIVE COMPLEMENTARITY:
  EARNED.** Î = +0.1333 ≥ +0.05 with LB95 = +0.1155 > 0;
  independent checkpoint qualification stands (P0 E1/E3:
  checkpoints produced by the registered calibration rule from
  the registered streams, forms exact, hashes pinned); matched
  resources / worlds / targets; fresh acquisition required
  (downstream answers nowhere in the archive); deterministic
  fidelity exact on all 65 histories. Licensed language: *the
  later supplied learner state extracts greater marginal value
  from the accumulated archive than the earlier state, on
  previously unposed downstream targets, under the supplied
  protocol.*
- **B-T6b — CONTENT-DEPENDENT COMPLEMENTARITY: EARNED.**
  B-T6a, plus Ĵ = +0.1487 ≥ +0.05 with LB95 = +0.0986 > 0;
  I_delnew = 0 exactly per history; foreign archives preserve
  occupancy, record age, access budgets and addressing;
  negative-control cap not triggered (Î_negctl < Î_intact/2);
  no privileged pathway (probe-allocation witness, P0 E4/E7
  form, holds on the production apparatus).
- **B-T6c — EXPERIENCE-DEPENDENT IMPROVEMENT IN ARCHIVE
  EXPLOITATION: EARNED, in the conformed licensed form only.**
  B-T6b, plus the Correction-A registration established at P0
  E1: the Late checkpoint's improvement is produced by the
  registered calibration rule whose firing is gated on relevant
  experience (own BUILD completion × prerequisite-record
  presence), against the UPDATE-DISABLED / NO-OPPORTUNITY /
  NO-COMPLETION / DELAYED-OPPORTUNITY controls. **Licensed
  interpretation (verbatim, binding):** *"Encountering a
  registered combination of successful own construction and
  prerequisite-record availability triggers a supplied state
  update that subsequently increases the controller's ability
  to exploit appropriate archived content."* **Mandatory
  limitation:** the MISLEADING-OPPORTUNITY result — the rule
  fires on wrong-valued records; record correctness is never
  checked. B-T6c does **not** imply autonomous strategy
  discovery, learning from measured marginal archive value,
  discrimination of reliable vs unreliable records, or
  superiority over the time-switch controller on the original
  curriculum. It is earned although the time-switch reaches the
  identical final state, because the interventions demonstrate a
  different causal dependency.
- **RESERVED (nothing here is cited toward them):** autonomous
  invention of the learning rule; autonomous discovery of record
  semantics; autonomous writing; evolutionary improvement;
  general intelligence; open-ended cumulative capability.
  **B-T4b remains RESERVED.** Supplied-convention disclosure:
  record format, addressing, composition rules, posing/draw
  schedule, strategy templates and the calibration rule are
  SUPPLIED; autonomous contributions claimed: **none**.
  Downstream targets are **novel instances within a supplied
  structure**.

## 5. Boundary law and ρ (construction/diagnostic statements)

The boundary law held exactly on all 65 production histories:
I_i = (4 − LE completions_i)/12, i.e. I_i = 0 iff the Early
archive already supports a full budget of SUPPORT completions
(n01_i ≥ 4 ⇔ m_new_i ≤ 2). **Empirical m_new distribution
(preserved as registered):** m_new 0 → 2 histories; 1 → 0;
2 → 7; 3 → 15; 4 → 16; 5 → 18; 6 → 7. **I by m_new:** 0 → 0.000
(n=2); 2 → 0.000 (n=7); 3 → +0.0833 (n=15); 4 → +0.1667 (n=16);
5 → +0.1667 (n=18); 6 → +0.2500 (n=7). The law is a theorem of
this construction within its policy and assignment conditions;
**no general monotonic archive-utility law across architectures
or cost structures is inferred.** ρ_E = n01/6 per history,
ρ_L = 1.0; ρ remains a registered future design axis.

## 6. Conformance-3 reporting (fixed-dispersion planning approximations)

The following treat the VC-estimated standard errors as fixed
and are **fixed-dispersion planning approximations**; the J
conjunction value 0.5000 in particular need not hold under
repeated sampling with an estimated production SD. At the
operative width n = 65 and VC dispersions, stipulated true
effect +0.05 — **I:** half-width 0.01521; P(LB95 > 0) = 0.99999;
P(Î ≥ 0.05) = 0.5000; P(complete conjunction) = 0.5000. **J:**
half-width 0.04982; P(LB95 > 0) = 0.50291; P(Ĵ ≥ 0.05) = 0.5000;
P(complete conjunction) = 0.5000. Interval precision, probability
of excluding zero, and probability of clearing the complete
registered conjunction are three distinct quantities and are
carried separately, as registered. Realized production
precision: I half-width 0.0178; J half-width 0.0501 (see §2).

## 7. Verification

**V-2 (production verification): VERIFIED — 0 field diffs.**
Readiness all-pass (post-amendment freeze sha, spec sha, panel,
65 checkpoint files present, P0/V-1 qualification inputs);
comparison reached over: the calibration record, all 65 history
records (world, draw, grids, cells under all six conditions,
REF/PC, bounds, qualification, fidelity flags), all 65
checkpoint files, the aggregate terminal statistics, the claim
dispositions, the Conformance-3 triple, the resource accounting,
and the execution-manifest identity. Report:
`records/arch4_prod_verification.json`. V-1 was consumed/passed
at P0 (0 diffs). **V-3 (conditional corrective) is UNCONSUMED**;
the corrective reserve is untouched. Two pre-production
certification invocations are preserved in the ledger as
disclosed fixture defects of the certification battery itself
(a syntax error in the battery's first invocation, 0.039 CPU-s;
a mis-stipulated crossover known-answer in its second, 0.672
CPU-s, corrected to the averaged main-effects form); the
apparatus under certification was unchanged, and the third
invocation passed 8/8.

## 8. Accounting (gross, append-only)

Envelope: gross max 3,750 (P0 250 / VC 750 / production 2,250 /
corrective reserve 500). Ledger `records/arch4_envelope_ledger.json`
metered total **67.505 CPU-s**, plus design-stage carried
**5.824** (separate 250 development authorization) → **study
gross 73.329 / 3,750**. Stage reads: P0 stage 62.918 / 250 (incl.
census 60.102); VC stage 0.787 / 750; **production stage 3.800 /
2,250** (sizing certification 0.932; production-path
certification 1.398 over three invocations; producer 1.018;
V-2 0.452); corrective reserve **0 / 500** untouched.

**Resource accounting (freeze §12):** calibration 24 probes
(Early checkpoint) / 57 cumulative (Late); archive construction
23 probes per history; downstream evaluation at the matched
12-probe budget per cell (realized ledger probes on the intact
cells: EE 585, EL 585, LE 711, LL 780 over 65 histories). The
cumulative form — calibration + archive construction +
downstream evaluation — accompanies any resource-efficiency
interpretation.

## 9. Terminal-review questions (answered independently)

1. **Does the later learner extract greater marginal value from
   the richer archive?** Yes — the archive effect is exactly 0
   for the Early learner and +0.1333 [+0.1155, +0.1511] for the
   Late learner; the paired interaction is +0.1333 with its
   interval excluding both 0 and the +0.05 floor.
2. **Does the interaction depend on appropriate inherited
   content?** Yes — J_content = +0.1487 [+0.0986, +0.1988]
   against foreign archives; targeted deletion of exactly the
   newly available records removes the interaction exactly;
   irrelevant-record and obsolete archives yield non-positive
   descriptive interactions.
3. **How much reflects increased exploitation capability vs
   Early-archive inefficiency?** Of Î = +0.1333: +0.1038 is the
   interaction a trivial SUPPORT/BUILD consumer (REF) also
   exhibits over the Early learner; the remaining +0.0295 is
   entirely the Early-archive-disadvantage term (REF_E − LE,
   the Late checkpoint's retained-VERIFY cost at the Early
   archive), with LL − REF_L = 0 exactly — the calibrated Late
   learner does not exceed the trivial consumer at the Late
   archive, where both sit at the attainable bound. The earned
   claim is the registered one — greater marginal value
   extraction by the later supplied learner state, produced by
   the experience-gated supplied update — with this decomposition
   on the record.

**STOPPED for the acceptance check.** No further execution is
authorized under this registration.


---

# APPENDIX — ACCEPTANCE AND I_PC CORRECTION (append-only)

Appended 2026-12-16 after the acceptance ruling. The filed body
above is unmodified. This appendix is a read-only documentary
correction: **no V-3 execution was used and no re-verification was
performed**; every number below is recomputed from the preserved
V-2-verified record (`records/arch4_prod_numbers.json`) or read
from the code as executed.

## A. Acceptance dispositions (Astra, 2026-12-16)

**ARCH Study 4 is ACCEPTED and scientifically closed.**

- **B-T6a — EARNED.** Î = +0.1333 [+0.1155, +0.1511].
- **B-T6b — EARNED.** Ĵ = +0.1487 [+0.0986, +0.1988]; targeted
  deletion of the newly available records ⇒ interaction exactly
  zero.
- **B-T6c — EARNED, qualified**, under the conformed licensed
  interpretation (§4). **Authorized terminal wording (verbatim):**
  *"Under a supplied calibration rule, experience with completed
  work and available prerequisite records altered the learner's
  subsequent probe-allocation strategy. The resulting learner
  state extracted greater marginal value from a richer archive on
  previously unposed downstream tasks. The interaction depended
  on appropriate inherited content and survived comparison with a
  partially archive-capable baseline. The combined condition
  attained its resource-constrained ceiling without outperforming
  a simpler competent archive consumer."*
- **Superior allocation efficiency over REF: UNEARNED**
  (LL − REF_L = 0 exactly; no such claim is carried).
- **Autonomous strategy discovery: UNESTABLISHED / RESERVED.**
  **B-T4b remains RESERVED.**
- The realized J half-width (0.0501) marginally above the
  planning value (0.04982) **does not invalidate** the result:
  the precision rule governed prospective sizing from the VC
  dispersion; the production gate governs the realized contrast.
  Both registered predicates clear on the realized contrast.

## B. I_PC correction record

**(a) The registered definition.** The partially-capable-Early
diagnostic interaction (Correction D; freeze §2; spec
"descriptive_companions: PC diagnostic interaction"), per history:

> I_PC,i = Y_LL,i − Y_LE,i − Y_PC^L,i + Y_PC^E,i

— the primary interaction's form with the partially-capable
comparator PC ([VERIFY, SUPPORT, BUILD], SUPPORT recognition
capped at 1 completion per episode) substituted for the Early
learner. This is the form computed at design stage in
`arch4_corrections.py` (ka4_d; dev I_PC = +0.1302).

**(b) The expression originally implemented.** Both the producer
(`arch4_prod.py`, build_history) and the independent verifier
(`arch4_verify_prod.py`, expected_history) computed, per history:

> stored field `I_PC` := (PC_L − PC_E) − (EL − EE)

stored per-history in each record's `I_PC` field and aggregated
at `aggregates.PC_diagnostic.I_PC` = **+0.0090 [+0.0025,
+0.0154]**. **Astra's identification is CONFIRMED, exactly:**
the implemented expression is identically the difference between
the primary interaction and the registered companion,

> (PC_L − PC_E) − (EL − EE) ≡ (LL − LE − EL + EE)
> − (LL − LE − PC_L + PC_E) = I_i − I_PC,i,

an algebraic identity that also holds numerically on every one
of the 65 production histories (verified read-only from the
preserved record). The stored field contained I − I_PC, not
I_PC; the numerical consistency Astra noted (0.1333 − 0.1244 ≈
0.0089 ≈ 0.0090) is the mean of that exact identity, not a
rounding coincidence.

**(c) Corrected reconstruction.** Recomputed from the preserved
production records under the registered definition:

> **I_PC = +0.1244 [+0.1093, +0.1395]**

The diagnostic conclusion is unchanged: the interaction survives
quality-of-use improvement.

**(d) The original field and its corrected interpretation.** The
stored values are the PC comparator's own archive effect
(PC_L − PC_E) relative to the original Early learner's archive
effect (EL − EE) — a distinct descriptive quantity ("how much
more archive growth helps PC than it helps Early"). Under that
interpretation the value +0.0090 [+0.0025, +0.0154] stands as
that contrast. It is not I_PC and may not be cited as I_PC.

**(e) No governing predicate consumes the field —
disposition invariance.** The disposition code
(`arch4_prod.py`) computes gate_I from `aggregates.I` only,
gate_J from `aggregates.J_content` only, delnew_zero_all from
the per-history `I.delnew` fields, checkpoint qualification from
P0 establishments E1/E3, and fidelity from the per-history
fidelity flags; B-T6a/b/c derive from those inputs alone. The
per-history `I_PC` field and the `PC_diagnostic` aggregate are
read by no gate, predicate, or disposition. **Dispositions are
invariant under the correction: B-T6a / B-T6b / B-T6c EARNED
stand unchanged**, and the corrected I_PC supports the same
diagnostic statement filed in §3.

**(f) Narrowed wording (supersedes one §3 sentence).** The §3
statement "no gate, disposition, or verified per-history field
is affected" is narrowed to the precise form: **the original
stored field remains unchanged** — the per-history `I_PC` values
and their aggregate are preserved exactly as produced and as
verified — **but its statistical interpretation was wrong and
has been superseded** by (d) above: the field was labelled and
read as the registered companion estimand I_PC, and it is not
that estimand. **The verifier's historical zero-difference
result (V-2, §7) is preserved alongside this qualification:**
V-2 correctly established that producer and verifier agree on
every stored field; the agreement did not establish spec
fidelity, because both implementations shared the same
definitional error — the STAT-IDENTITY failure mode (the RET1
defect class: shared semantic error).

## C. Fixture and permanent requirements

- **STAT-IDENTITY fixture added:** `arch4_stat_identity_fixture.py`
  (7/7 PASS at filing) pins the distinction between a companion
  estimand and its difference against the primary estimand, with
  exact rational known answers on a stipulated panel (I = 1/6,
  I_PC = 1/24, mutant = 1/8, pairwise distinct), a mutant-detection
  check, an identity check (mutant ≡ I − I_PC), and a read-only
  production regression reproducing both +0.1244 (registered) and
  +0.0090 (stored) from the preserved Study-4 record, including
  the negative control that agreement-only verification passes
  for the mutant. Future factorial companions are certified
  against it.
- **Permanent requirements for future factorial studies**
  (recorded per the acceptance ruling): every terminal record
  carries **absolute cell scores**, **attainable-headroom
  accounting** (attained vs strategy and physical bounds, with
  the policy-loss / capability-restriction split), the **REF
  decomposition**, and **simple competent comparators** — an
  interaction estimate alone, without its absolute cells,
  headroom, and trivial-consumer comparison, is not a complete
  factorial filing.
