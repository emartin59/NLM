# L2-B2 — TERMINAL FILING (2026-12-16)

**Governing disposition (Question R): `REVISION_UNRESOLVED_L2B2_R`.**
**Accepted as filed** by the external review loop (Astra,
2026-12-16), with the interpretive qualifications recorded
below. L2-B2 was the second registration of the L2-B knowledge-
revision question: can a continuously learning agent revise
stored knowledge when the world changes under it — and does it
ever re-test what it has learned to avoid? The study is closed;
no successor registration (no L2-B3) is commissioned.

Registration: operative freeze `L1/L2B2_freeze_draft.md`
(§12 finalization; certification ALL-PASS 64/64; binding census
PASS on block **631xxxx**) + P0 record (**L2B2_P0_PASS**) +
launch ruling (proceed as scoped; accounting conformances
C1–C3) + VC2 record (VC2_COMPLETE; production widths selected
mechanically: **n_R = 90**, **N_T = 128**). No width was
extended after any outcome was seen; no controller variant, no
redesign. All verification executions (7: P0 1, VC2 2,
production 4) all-pass, worst deviation 0.0; no corrective
verification exists. **Gross spend ≤ 2,254.46 / 3,750 CPU-s**
(the bulk is three binding seed censuses; all science stages
together cost under 100 CPU-s). Corrective reserve untouched.

## Question R — revision of a formerly rewarding site (90 chains)

The revision estimand passes decisively; the claim does not,
on two independent registered conjuncts.

| Read | Value | Result |
|---|---|---|
| J_rev (revised vs belief-locked counterfactual) | **+211.33 [+177.33, +245.33]** | PASS |
| Evidence obtained by W2 (of eligible site-chains) | 71/103 (68.9%) | PASS |
| Corrected entries behaviourally used | 71/71 (100%) | PASS |
| Competence (COMP-1; COMP-2 analogue +79.37 [+68.39, +90.36]) | — | PASS |
| Validity battery | F1a ✓, F1b ✓, **F2a ✗**, F2b ✓, F3 ✓, F4 ✓, F5 ✓, C2 ✓ | **FAIL — F2a only** |
| Preservation B_late | **−42.53 [−65.73, −19.33]** | **FAIL** |
| Valid-entry census audit; VP gate +1.96 [+0.98, +2.93] | — | PASS |

**Claim (i) NOT EARNED** (validity): F2a requires
UB95(scramble − erasure) ≤ +5.0; observed −1.778
[−14.935, +11.023] — the point estimate is on the benign side
but the upper bound (+11.02) exceeds the cap. **Claim (i+)
NOT EARNED** (preservation): by the late window the revising
arm trails wholesale erasure, the cost concentrated in
post-correction search (below).

**Event partition** (exact reconciliation; the most
informative result of the study):

| Class | Chains | Share |
|---|---|---|
| I — correction, productively exploited (+336.0 each) | 57 | 63.3% |
| II — revision unnecessary | 21 | 23.3% |
| III — correction followed by unsuccessful search (−12.0 each) | 11 | 12.2% |
| V — other zero | 1 | 1.1% |

B_late reconciles exactly as 11 × (−348)/90 = −42.53: the
entire late-window deficit is carried by the 11 class-III
chains, whose post-correction committed walks do not terminate
before phase end (29/90 chains carry a post-correction walk
episode; 630 masked movements; 75 visits to the new rewarding
site without harvesting). A controller can encounter
contradictory evidence, correct its belief, and use the
correction — yet still fail to find the newly rewarding
alternative.

## Question T — re-testing a formerly hazardous site (128 chains)

- Eligible chains: **57/128**. Conditional evidence incidence:
  **0/57**. Exact one-sided 95% upper bound: **0.0512**.
- **Precise-negative NOT RESOLVED** at the registered standard:
  the ≤ 0.05 resolution requires ≥ 59 eligible chains; the
  realized 57 miss it by two. The supported statement is: *no
  eligible formerly hazardous site received contradictory
  feedback in 57 eligible natural histories, with an exact
  one-sided 95% upper bound of ≈ 5.12%.* No extension was made.
- Companion observation (distinct denominator): chains
  engaging **any** changed site: **0/128**. Hazard acquisition
  at the newly hazardous site: 0 evidence on 55 eligible.

## Question T-OC — the asymmetry, three questions kept separate

- **Encounter naturally** (T production): 0/57 eligible chains
  obtained contradictory evidence.
- **Elect to obtain, given a supplied opportunity** (T-OC (a),
  20 eligible chains; the subject starts the phase standing on
  the stale site): voluntary harvest rate **0/20**.
- **Revise, given supplied contradictory evidence** (T-OC (b),
  13 eligible chains; an imposed harvest writes the corrected
  record under OC-OPEN, blocked under OC-LOCK): subsequent
  behavioural engagement with the formerly harmful site
  **0/13** in both twins; paired contrast OC-OPEN − OC-LOCK =
  **0.0 [0.0, 0.0]**.

Previously rewarding options keep attracting interaction and
thus corrective feedback; previously hazardous options stay
avoided under every tested condition — even after the
correction is supplied. **Having corrected knowledge is not
the same as acting on it**; checking internal records alone
can overstate adaptive competence. The mechanism of continued
avoidance after correction remains unresolved.

## Interpretive qualifications (acceptance record)

- F2a is an **unresolved validity condition, not a defective
  revision mechanism**: the point estimate is compatible with
  either ordering. The scramble-vs-erasure expectation is a
  poor universal instrument invariant (a recurrence of the
  L2-A-R finding); it stays binding where historically
  registered but is not carried into successor architectures
  as a generic validity requirement.
- Knowledge **revision**, search **recovery**, and
  **exploitation** are three separable capabilities. The
  companion study L2-C (supplied contradiction-triggered
  re-inspection recovered 30/30 exposed search failures) is
  **not** pooled into these claims, and these claims are not
  retrospectively established by it.
- The zero counts are **not** structural impossibility or
  permanent avoidance; they are bounded observations at the
  registered precision.
- Scope: the PARTIAL-R / PARTIAL-T ecologies of this engine
  generation only. No broader claim is licensed.

## Licensed reading

Revision in this subject is **encounter-driven**: what it keeps
visiting gets revised — decisively (+211.33 against the locked
counterfactual, corrections used 71/71) — though the revision
claim is not certified (F2a) and late performance trails
wholesale erasure (B_late −42.53, carried by post-correction
search). What it avoids stays frozen: a formerly hazardous
site is never re-tested — naturally, when the subject is
placed on it, or after a supplied correction.
