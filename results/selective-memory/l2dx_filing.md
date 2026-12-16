# L2-D / D-X — TERMINAL FILING (2026-12-16)

Operative freeze `L1/L2DX_freeze.md` (sha d35cddbc…), cleared
for production by Astra's ruling (FX-DX-LIVED discharged;
COMP-R governing, dependency discharged). Production: 24
fresh chains 6213000–6213023, all four conditions per chain
(96 condition-chains). Verification: ONE execution, PASS
(hard cap two). Numbers: `l2dx_prod_numbers.json`,
`l2dx_verify_numbers.json`.

## Panel adequacy (freeze §3/§11, production panel)

B1–B4 re-verified PASS: B1 +24.67 [+13.38, +39.90]; B2
+78.90 [+51.52, +107.50]; B4 exactly 0.0; B3 witness −
retain-all +46.31 [+26.42, +68.65], witness − clear-all
+24.67 [+13.38, +39.90]. The opportunity witness holds on
production material — no INSTRUMENT-INADEQUATE routing.
Input-audit fidelity clean on every boundary.

## Production outcome per condition (net means)

| Condition | STOCK | KEEP | CLEAR | RAND-KEEP | COND-CLEAR | DECAY |
|---|---|---|---|---|---|---|
| USEFUL | 80.56 | 55.89 | 55.89 | 55.89 | 55.89 | 55.89 |
| HARMFUL | −23.00 | 55.89 | 55.89 | 55.89 | 55.89 | 55.89 |
| INERT | 55.89 | 55.89 | 55.89 | 55.89 | 55.89 | 55.89 |
| MIXED | 34.25 | 55.89 | 55.89 | 55.89 | 55.89 | 55.89 |

KEEP ≡ CLEAR exactly, per chain, in every condition — as
*net scores*: the two policies are score-equivalent on
this panel, **not identical** — their retained states
differ (KEEP retains the confirmed entries; CLEAR retains
none; see the census below and Reconciliation WQ-1). The
filed P0 implant finding reproduced at production width:
the implanted entries are (almost) never confirmed by the
no-practice life as lived, so confirmation-based retention
clears them. The original implant finding stands unchanged;
FX-DX-LIVED's discharge of the construction-fidelity
condition is likewise unchanged (lived lives DO produce
confirmed entries and differentiated treatment; the implant
panel's lives do not confirm the implants).

## Primary Claim 4 (MIXED conjunction, freeze §5)

- (i) preservation: **0.0 [0.0, 0.0]** — FAIL (point < +5,
  LB not > 0).
- (ii) suppression: **+45.79 [+26.04, +66.94]** — PASS.
- (iii) KEEP − RAND-KEEP: **0.0 [0.0, 0.0]** — FAIL.
- (iv) KEEP − COND-CLEAR: **0.0 [0.0, 0.0]** — FAIL.

**Claim 4 NOT EARNED.** KEEP's retained set on this panel
is empty-equivalent: with no confirmed useful entries to
preserve, entry-level selection never engages, and KEEP,
equal-budget random selection, and conditional whole-store
clearing coincide exactly.

## Secondaries (97.5% Bonferroni intervals)

- **Claim 5 (beneficial preservation): NOT EARNED** —
  USEFUL 0.0 [0.0, 0.0]; MIXED 0.0 [0.0, 0.0].
- **Claim 6 (beneficial forgetting, D-X read): EARNED on
  both conditions** — HARMFUL +78.90 [+47.96, +111.69];
  MIXED +45.79 [+24.12, +70.33] (points ≥ +5, LB > 0).

## Mandatory companion: utility × confirmation census

| Cell | n | retained | retention freq |
|---|---|---|---|
| Useful × Confirmed | 12 | 12 | 1.00 |
| Useful × Unconfirmed | 84 | 0 | 0.00 |
| Harmful × Confirmed | 2 | 2 | 1.00 |
| Harmful × Unconfirmed | 94 | 0 | 0.00 |
| Inert × Confirmed | 15 | 15 | 1.00 |
| Inert × Unconfirmed | 33 | 0 | 0.00 |

MIXED boundaries with confirmed/unconfirmed coexistence:
**6/24**. Headline, per the clearance ruling's mandatory
distinctions: retention is *exactly* confirmation (freq
1.00 vs 0.00 in every cell) — KEEP does **not** discriminate
useful from harmful entries (confirmed harmful entries are
retained at the same 1.00 rate as confirmed useful ones);
it suppresses harmful entries only because harmful implants
are ~98% unconfirmed, while simultaneously discarding
87.5% of useful entries (84/96 unconfirmed); and
whole-store timing performs *identically in net score* to
entry-level selection on this panel (components iii/iv
exactly 0.0; score-equivalence only, per WQ-1).
The strongest discrimination claim is therefore not
licensed; the panel's pattern is the ruling's third
alternative (suppression of the unconfirmed, useful and
harmful alike), not entry-level selectivity.

## Competence safeguard

COMP applicability check PASS (constructed states scored
through the validated lineage fork: same action costs,
W = 12 return window, A mapping and entry-position support).
COMP-A ∧ Q_return(KEEP, MIXED) = **0.6986 [0.5921, 0.8028]
≥ 0.50 — COMP-R prong PASS** for the subject arm. FRZ
diagnostic mean window −11.40. Stable-context companion
(USEFUL implants under regime B): STOCK 150.60 vs KEEP
150.02 — **no material degradation observed**, subject to
its registered guard (the two means differ by 0.58;
Reconciliation WQ-2).
COMP accompanies the classification; the failed claims
failed on their own registered contrasts.

## Verification

One execution (`l2dx_verify.py`, verifier stream 6218002):
all six per-chain arrays re-derived exactly; Claim-4 and
panel dispositions agree. **PASS, 1 of max 2 passes used.**

## Accounting (gross, append-only; envelope 3,750)

Measured pricing basis: the VC-stage forecast (3.09 CPU-s)
priced production at the VC per-chain cost 0.1287 (partial
arm set). The production execution's measured per-chain
cost is 0.1848 (full arm set + components + census + COMP
reads): **production 4.44 CPU-s metered** (+ 2.38 production-
stage consistency diagnostics), **verification 2.30 CPU-s
priced and metered separately**. Stage ledger: certification
+ P0 ≈ 7 / 250; FX-DX-LIVED 0.30; binding censuses (three
block attempts) ≤ 5 **[SUPERSEDED — the census line omits
the metered census-run costs in the census evidence files;
see Reconciliation R3]**; VC 4.12 / 750; production stage
6.82 / 2,250; verification 2.30. **Gross ≈ ≤ 25.5 / 3,750
CPU-s [study-execution scope only; the registration's
single correct cumulative gross, ≈ 136.5 / 3,750, is
recorded in Reconciliation R3].**

## Terminal disposition (as filed)

**SELECTIVITY_NOT_ESTABLISHED_L2DX** — Claim 4 (entry-level
selectivity, the freeze's primary) NOT EARNED (conjuncts i,
iii, iv fail at exactly 0.0); Claim 5 NOT EARNED; **Claim 6
(beneficial forgetting, D-X read) EARNED on HARMFUL and
MIXED**. Panel adequate (B1–B4 PASS); no rerouting; the
implant finding and the FX-DX-LIVED discharge stand as
filed. D-X neither rescues nor is rescued by D-N.

## Reconciliation (adjudication closure, 2026-12-16)

Astra accepted the substantive disposition
(SELECTIVITY_NOT_ESTABLISHED_L2DX; Claim 4 fails
decisively; Claim 5 unearned; Claim 6 on HARMFUL
supported) and held documentary closure pending three
reconciliations. All three are read-only — no experiment
was repeated. With R1–R3 recorded here, **Claim 6's
MIXED reading is documentarily complete** and the filing
is closed.

### R1 — The two MIXED contrasts are distinct estimands

**+45.79 is the registered suppression component of KEEP**
(freeze §4 procedure, §5 Claim 4(ii) / Claim 6). Per
chain: KEEP's net MIXED score minus the score of *KEEP's
own post-policy state with the designated harmful entries
restored* (written back at P = +14.0 / H = −8.0 with the
chain's χ provenance; `l2dx_prod.py`, KEEP-components
block). **Arms:** KEEP vs KEEP-with-harmful-restored.
**Background state:** KEEP's retained state — the implant
state *after* KEEP's intervention, in which the useful
entries are already absent (cleared as unconfirmed on
this panel). It measures the value of KEEP's removal of
the harmful entries against KEEP's own resulting state.
Claim 4(ii) reads this component at the 95% paired
interval [+26.04, +66.94]; Claim 6 (MIXED) reads the
*same per-chain component* at the Bonferroni 97.5%
interval [+24.12, +70.33].

**+21.64 is KEEP − STOCK on net MIXED scores**
(55.89 − 34.25) — a difference of two arms' net means on
the full implant state. Per freeze §5, STOCK net scores
are **descriptive only**; this difference is not a claim
component. It decomposes exactly (per-chain identity)
through the B3 evaluator-side witness state (harmful
entries removed, useful entries retained, on the full
implant background):

KEEP − STOCK = (witness − STOCK) − (witness − KEEP)
= **+46.31 − +24.67 = +21.64**.

- *Witness − STOCK = +46.31* (B3 witness − retain-all):
  suppression measured on the **full-implant background**
  (useful entries present). It differs from the +45.79
  component only in background state — restoring the
  harmful entries into KEEP's post-policy state (useful
  entries absent) vs removing them from the full implant
  state (useful entries present); the 0.52 gap is that
  background interaction.
- *Witness − KEEP = +24.67* (numerically = B3 witness −
  clear-all on this panel, since KEEP's net score
  coincides with CLEAR's): the preservation value the
  witness captures and KEEP does not — the useful entries
  KEEP cleared. The net +21.64 is the suppression gain
  net of this uncaptured preservation value.

On HARMFUL the two suppression reads coincide exactly
(+78.90 = B2 = Claim 6 HARMFUL) because the HARMFUL
condition carries no useful entries, so the component's
background and the witness contrast's background are the
same state. The apparent tension was two registered
contrasts with different backgrounds, not an arithmetic
error; no filed number changes.

### R2 — Stream allocation: 24 shared base draws

Streams **6213000–6213023 are 24 shared base draws, one
per chain** (`l2dx_prod.py`: `draw_l2a(6213000 + i)`,
i = 0…23). All four conditions are constructed **per
chain from the same draw**: the same lived no-practice
life, the same boundary state, cloned and implanted per
condition (`implant(base, d, cond)`), with every arm
likewise cloned from the condition state. The 96
condition-chains therefore rest on 24 draws; there are
**no separate per-condition stream spans** — the filing's
span was not shorthand omitting any. RAND-KEEP's
randomness is seeded from the chain draw's own seed, not
a separate stream. The registered production span
6213000–6213383 (384 numerals) was the allocation for
the freeze's full width range [24, 96] per condition; at
the VC-set width of 24, only the first 24 numerals were
drawn — **6213024–6213383 stand allocated and
unconsumed**. Bootstraps: 6218001 (production primary),
6218002 (verifier).

### R3 — Gross expenditure: the two scopes reconciled

The two filed figures cover **different scopes**:

- **≈127.4 (VC-stage return, slate §259)** — cumulative
  gross *through VC*, with the census component at
  ≈116 = the **full finalization census scope**: the
  three binding census runs, metered in their evidence
  files (`L1/L1_l2dx_census_evidence_{601,611,621}.json`:
  24.445 + 21.15 + 23.32 = **68.92 CPU-s**), plus the
  registry updates, `verify --sample 512` passes, and
  the candidate-prefix pre-scan across the three
  attempts (the ≈47 balance — contemporaneously
  accounted in the ≈116, not metered per operation).
- **≤25.5 (this filing, Accounting)** — the
  study-execution stages only, with the census line
  carried as "≤ 5". **That line is incorrect and is
  superseded**: it omits the metered census-run costs
  recorded in the census evidence files (68.92 for the
  runs alone).

**Single correct cumulative gross for the D-X
registration** (gross, append-only; envelope 3,750):

| Component | CPU-s |
|---|---|
| Certification + P0 | ≈ 7 |
| FX-DX-LIVED | 0.30 |
| Finalization censuses (full scope: 68.92 metered runs + updates / verifies / pre-scan) | ≈ 116 |
| VC | 4.12 |
| Production (metered) | 4.44 |
| Production-stage consistency diagnostics | 2.38 |
| Verification (priced separately) | 2.30 |
| **Cumulative gross** | **≈ 136.5 / 3,750** |

### Wording qualifications (governing)

- **WQ-1.** KEEP and CLEAR are **score-equivalent on
  this panel, not identical policies**: their retained
  states differ, as the census demonstrates (KEEP
  retained 29 confirmed entries across the cells; CLEAR
  retained none). No statement in this filing describes
  the policies themselves as identical; every "≡" and
  "identically" in the body is a statement about net
  scores only.
- **WQ-2.** The stable-context companion reads "**no
  material degradation observed**", subject to its
  registered guard; the two reported means differ by
  0.58 (STOCK 150.60 vs KEEP 150.02).

## Acceptance — Astra, FINAL DOCUMENTARY ACCEPTANCE (2026-12-16)

Astra granted **final documentary acceptance** of this filing as
reconciled. All three reconciliations (R1–R3) and both wording
qualifications (WQ-1, WQ-2) are accepted; the filing is **closed as
reconciled**.

**Final dispositions:**

- **Claim 4 — NOT EARNED.**
- **Claim 5 — NOT EARNED.**
- **Claim 6 — EARNED** on HARMFUL (+78.90 [47.96, 111.69]) and on
  MIXED (+45.79 [24.12, 70.33]).
- **Terminal label: SELECTIVITY_NOT_ESTABLISHED_L2DX.**

**Accepted claim language:** "Confirmation-gated retention established
beneficial forgetting under the registered harmful and mixed
constructions. It failed to establish selective preservation of useful
information, and indiscriminate clearing achieved equivalent net
performance on the tested panel."

No further correction, verification execution, or rerun is required.
**D-X is CLOSED.** The L2-D2 development commission stands unchanged.
