# SCALE-1 S2 — Closure Appendix (2026-12-16)

Standalone copy of the closure appendix appended to the SCALE-1 S2 terminal filing (`results/scale/scale1_s2_filing.md`) under Astra's terminal adjudication: registry-incident documentary requirements, verification-closure documentation, and the bounded analysis-only completion (COMP-A / M3 / DP-violation recovery). The filing itself is unchanged.

---

# CLOSURE APPENDIX — SCALE-1 S2 (2026-12-16)

Appended under Astra's terminal adjudication of the S2
filing (2026-12-16): documentary completion only. The
terminal filing above is preserved unchanged and stands
scientifically accepted; this appendix discharges the
adjudication's Parts A (registry-incident documentary
requirements), B (verification-closure documentation),
and C (bounded analysis-only completion). No further
verification was run; no production simulation was run.

## Part A — Registry-incident documentary requirements

**(a) NC2 regression evidence — preserved, removal
recorded, sole generation established.** The original
`nc2_repair_regression.json` (the NC2 relative-shift
repair diagnostic's own printout: 31 rows of params
name / block base / `nc2_span` endpoints / fire
booleans — no seed lists, no study data) is preserved
byte-identical at
`census_registry/incident_2026-12-16/archive/nc2_repair_regression.json.archived`,
sha256
`a77641da10c1bd134eb2a39b28691b3576437a86e83825c551f18ae53a8fbf4d`
(5,955 bytes; hash verified after copy; the `.archived`
suffix keeps the preserved bytes off the census's
JSON-value scan surface). Its removal from the scanned
universe stands recorded: recoverable trash id
`20261216-231254-cfec5baa3bfe414c84c04e64b1ce020b`
(entry still active, content hash matching), removed by
the recovery owner during census-attempt-3 preparation
after attempt 2 FAILed on the coincidence; a markdown
transcription stands at
`census_registry/incident_2026-12-16/nc2_repair_regression.md`;
full record in the archive's `ARCHIVE_MANIFEST.md`.
**Sole generation:** the only block-961 numerals in the
file are the `nc2_span` endpoints [9615000, 9615111] in
the `params_scale1_961.json` row — values the check
copied out of block 961's OWN census params (the NC2
control span is by construction a span of the same
block). Every numeral in the file is likewise a `B` or
`nc2_span` endpoint echoed from the params file named
in its row. The coincidence was generated solely by the
diagnostic itself; no foreign seed assignment exists in
the file.

**(b) Planted-numeral distinction — registered.** A
permanent distinction between (1) diagnostic artifacts
containing deliberately planted numerals (params values
echoed by a diagnostic; governed treatment: preserve
only in the hash-identified incident archive under a
non-`.json` suffix or as markdown; operator checks the
archive manifest before a binding census of an affected
block; a FAIL so caused is a diagnostic artifact and
does not impugn the block) and (2) genuine foreign seed
assignments (real collisions: the FAIL stands, the
block is not consumed, the matter routes to
adjudication; never archived away by an operator) is
registered in the census registry README (addendum of
2026-12-16), where future operators will find it,
together with the canonical-root correction. Doubt
resolves to kind 2 and a stop.

**(c) Inaccurate handoff — recorded as a process
incident.** `census_registry/incident_2026-12-16/PROCESS_INCIDENT_handoff.md`:
the handoff to the recovery agent recorded Phase-1
operations (repair update, audited clear, independent
verifies) as completed with figures that were in fact
anticipations — at takeover the repair update was still
running, the clear and verifies were queued behind the
mutation lock, and `integrity_suspect` was still 1. The
successor re-established every fact from persisted
evidence; no harm resulted. Standing rule recorded:
handoffs must distinguish completed / running / queued
/ anticipated operations item by item, and a successor
establishes completion from persisted evidence, never
from a predecessor's summary.

**(d) Arithmetic reconciliation — resolved; no figure
was wrong.** The 31.20 pool-metering reconciliation is
charged EXACTLY ONCE. Primary record:
`s2_exec/unit_results.jsonl`, unit `census_961`, pool
actual **2,790.63** (update log components 2,759.43 +
31.20 unit-wrapper metering). The gross ledger
(`scale1_spend_ledger.json`) reaches the same cumulative
via the log-component census-stop entry (2,858.68) plus
the explicit entry `census_961_pool_metering_reconciliation`
(+31.20) — that ledger snapshot is the one containing
the reconciliation. The stop record's starting figure
already contains it: 618.48 (design + freeze prep) +
2,790.63 (the census unit at its pool actual) + 99.25
(smokes) = **3,508.36**. Hence the post-transfer
balance is 3,508.36 + 14.00 (correction cert) −
2,790.00 (transfer) = **732.36**, and it decomposes
exactly: 600.76 design + 17.72 freeze prep + 99.25
smokes + 0.63 verify (the ordinary component retained
in S2) + 14.00 correction cert = 732.36 — the 31.20
left S2 inside the transferred 2,790.00 (the transfer
note's decomposition of the 2,790.63 pool actual:
update 2,790.00 incl. the wrapper metering, verify
0.63 retained). The alternative figure 763.56 arises
only by adding the 31.20 a second time to a starting
total that already includes it. The filing's 732.36
stands; a non-additive memorandum entry recording this
demonstration is appended to the gross ledger.

## Part B — Verification-closure documentation

Disposition (adjudication wording): **one completed
verification with a disclosed corrective continuation
and a procedural exception granted at adjudication.**
No further verification is authorized and none was run.

**Original and corrected verifier — preserved, exact
diff.** Both versions are preserved in
`L1/scale1/s2_closure_archive/`:
original (attempt 1) `scale1_verify_s2_ORIGINAL_attempt1.py`,
sha256 `608433a8b5dedd5489f21675e6f3541561e2ca77ca04d5764b980d4c4ec98f4e`
(3,892 bytes); corrected `scale1_verify_s2_CORRECTED.py`,
sha256 `d6f1d5ee8dbe088e731d8ff94191ee4b346fb8d6c719cafdfe53de3ec54be6e4`
(3,883 bytes; identical to the live file). The exact
diff is ONE line (`verifier_diff.txt` in the archive):

```
-        ph = P.run_life_witness(draw, seq, cfg=cfg)
+        ph = P.run_life_witness(draw, seq)
```

**Reconstruction proof.** The original is a
reconstruction (the file was corrected in place) proven
against the preserved compiled artifact
`__pycache__/scale1_verify_s2.cpython-312.pyc` (sha256
`8e6abf68cb9c4461a7d68431c91e4cc68cda4f8efbdc55c74f9c8f817f89bd67`,
compiled from the pre-guard development version; header
source size 3,807). Removing the two execution-control
guard lines (added in the recovery Phase-2 guard
installation, after the pyc was compiled) from the
reconstruction yields a 3,807-byte source whose code
objects are IDENTICAL to the pyc's — bytecode,
constants, names, and line tables, zero differences
(`verify_closure_proof.py`, `verification_closure_record.json`
in the archive). The attempt-1 traceback
(`s2_exec/driver_phase2.log`) line numbers — module
110, main 76, execute_line 56 — match the reconstruction
exactly at all three points, pinning the guard lines as
the only additions between the pyc version and the
attempt-1 file.

**The correction could not affect the preceding 1,484
comparisons.** The defective call sits inside the
`arm == "WITNESS"` branch only; all other branches are
byte-identical between the two versions. Manifest
enumeration (below) establishes that the first 1,484
lives in the attempt-1 invocation order contain ZERO
WITNESS lives, and global line 1,485 is the first
WITNESS life — the defective branch was never entered
by any of the 1,484 successful comparisons.

**Manifest reconciliation (immutable life identifiers).**
Identity = (dump file, line number), with content key
(seed, family, arm, cfg, draw parameters, key_hash) —
3,444 lives, 3,444 unique content keys. Attempt 1
compared the first 1,484 (invocation order per
`driver_phase2.log`: the four S2-B dumps, the ten S2-C
dumps, then dump_X1, dump_X2); it crashed on
dump_X1.jsonl line 5 (global 1,485; seed 9615000's
WITNESS life). The corrective continuation compared
dump_X1 + dump_X2 complete (1,964 lives;
`s2_exec/verification_execution_1.json`: VERIFIED,
0 diffs, 921.6 CPU-s metered). Overlap = dump_X1 lines
1–4 (exactly four lives). Union = 1,484 + 1,964 − 4 =
**3,444 unique lives; zero missing.**

**Identical outcomes on the overlap.** Attempt 1's
stdout progress record shows its diff counter at 0 at
every checkpoint through 1,400 and the run died on the
TypeError, not on a mismatch; the continuation
re-compared the four overlap lives and recorded
0 diffs. Both passes agree (match) on all four.

**Separate history recording.** The original failure
and the corrective continuation are recorded separately
as non-additive memorandum entries in the gross spend
ledger (attempt 1 ≈ 696.3 CPU-s proportional estimate;
continuation 921.6 CPU-s metered; both already included
in the filing's 1,617.90 verification line — recorded
separately, not re-added), with execution records at
`s2_exec/driver_phase2.log` (attempt 1, incl. the
traceback quoting the defective line) and
`s2_exec/verification_execution_1.json` (continuation).

## Part C — Analysis-only completion (≤150 CPU-s)

Recovered from the EXISTING VERIFIED RECORDS only
(`s2_prod/prod_X1.json`, `prod_X2.json`) — no new
production simulations, no verification re-runs.
Constructions are the registered S1 forms: `RefCache`,
`arm_phase_stats`, `ci`, and `SPEC` imported verbatim
from `scale1_analysis_c.py`; `compa_m2_m3` ported
line-for-line with S2 point parameters (K, D, nphases,
D_HO) substituted (`scale1_s2_analysis_completion.py`).
**Port validation:** on S1 D1 production chains [:8]
the port reproduces the original S1 implementation's
COMP-A / M2 / M3 outputs EXACTLY (bit-identical JSON)
and its DP-violation counts exactly. Numbers:
`s2_exec/scale1_s2_analysis_completion_numbers.json`.
Metered cost 15.88 CPU-s.

**DP violations — independently calculated bound.**
The own-entry DP bound O is recomputed here from each
life's reconstructed draw (engine `dp_table`), exactly
as the S1 analysis did; a key scan of the production
records finds NO per-phase DP field (no `dp`-named key
anywhere in the prod records), so no producer field is
reproduced — the count is an agreement check against an
independently calculated bound. Sampling unit: one
arm-phase instance (S > O + 1e-9 counts). Coverage and
result — **0 violations everywhere**: X1 (112 chains):
PROPORTIONAL / FIXED-V / FIXED-TOTAL-SLOTS /
SUBLINEAR-V each 0 over 13,440 core-arm (STOCK / RESET
/ NOLEARN) phase instances; all-arms totals 0 over
22,400 (PROPORTIONAL, incl. CLEAR + WITNESS) and 13,440
per other regime. X2 (36 chains): 0 over 17,280
core-arm instances per regime (PROPORTIONAL /
FIXED-V / FIXED-TOTAL-SLOTS); all-arms 0 over 28,800
(PROPORTIONAL) and 17,280 per other regime.

**COMP-A (freeze §2, S1 form).** Unit: one STOCK
first-visit phase, pooled across chains as in S1;
Q = (S−F)/(O−F) with O the own-entry DP and F the
uniform-policy score under the draw's coins; pass =
mean Q ≥ 0.50; phases with O−F ≤ 0 excluded and
counted (> 25% excluded would route
instrument-inadequacy). **X1: mean Q = 0.8442 — PASS;
excluded 0 / 2,688 phases (share 0.0). X2: mean Q =
0.7848 — PASS; excluded 0 / 3,456 (share 0.0).** No
instrument inadequacy at either point. (By-product M2
restricted mean turns to first competence, same run:
X1 STOCK 62.68 / NOLEARN 654.11, STOCK−NOLEARN
+591.43 [478.96, 703.90]; X2 STOCK 70.0 / NOLEARN
716.67, +646.67 [405.29, 888.04].)

**M3 noncollapse (S1 form).** Unit: the chain (per-chain
mean of STOCK return − first-visit per delay bin;
paired interval across chains); noncollapse read at
the largest delay bin with ≥ 8 chains: LB95 > −δ
(−3.625). **X1: largest bin "9+", read +78.46
[+63.17, +93.75], n = 112 — PASS.** Delay curve
[mean, LB, UB, n]: bin 2: +87.39 [55.74, 119.04];
bin 3: +62.10 [32.47, 91.74]; bin 5-8: +84.12
[66.90, 101.34]; bin 9+: as above (no returns at
delays 1 or 4 under this schedule). Matched
STOCK−RESET at returns: +69.37 [60.83, 77.91] —
identical to the filed §D revisit component R.
**X2: largest bin "9+", read +65.99 [+44.58, +87.41],
n = 36 — PASS.** Curve: bin 2: +109.25 [37.53,
180.97]; bin 3: +98.76 [12.69, 184.84]; bin 5-8:
+72.23 [26.21, 118.24]; bin 9+: as above. Matched:
+58.76 [50.29, 67.23] — identical to the filed §D R.

**M5-live reconciliation.** The registered §2.5(c)
estimand is the WITHIN-LIFE first-visit read from the
core records — the §D F stratum, already filed
(X1 F = −29.54; X2 F = −31.32). The executed analysis
module's `m5_live` helper instead selected first-visit
phases whose context index satisfies `seq[i] >= D` —
held-out contexts — but the life schedule contains only
lived contexts (indices < D), so the selected set is
empty for every life and the helper returned NaN by
construction (as it stands in `analysis_result.json`:
mean/se/interval NaN, n = 112 / 36). The helper is
vacuous, not a measurement; the registered read is the
§D F stratum and no number changes.

**Preservation.** Defective analysis version as
executed: `scale1_s2_analysis.py` (sha256
`dd8963100c3ddb780f86d12e4e972ad53d0f7f82490325512b7856a6cd165180`)
and the helper-bearing `scale1_analysis_c.py` (sha256
`7ed82bd4201dc742631c9cfafd0e0a4d8307651ddf62950c5b74ae4ef3c28eb9`),
copies in `L1/scale1/s2_closure_archive/`. Corrected /
supplementary version: `scale1_s2_analysis_completion.py`
(sha256 `54dfc14617bb86d10da562e705a3388fe1b5dc963118d7d47c8936608e202a3c`),
validated as above. Relevant known-answer fixtures
preserved alongside: `scale1_s2_fixtures.py` +
`scale1_s2_fixtures_numbers.json` (the 8/8 S2 fixtures
of the certification).

**Predicate reconciliation — disposition consequences:
NONE.** The recovered reads complete the freeze §2
"as in S1" register at X1/X2, and none alters a filed
disposition: DP violations = 0 satisfies the S1-form
instrument conjunct (no instrument-inadequacy routing;
contrast with S2-C's coarser dispersion, which was a
resolution property, not a DP failure). COMP-A PASSes
at both points — STOCK's absolute first-visit
competence (fraction of own-entry DP headroom over the
uniform policy) is above the registered floor even
though the first-visit CONTRAST against RESET is
negative: the F deficit is relative to fresh learning,
not absolute incompetence, and COMP-A was never a
conjunct of the X-point four-way composite (whose
UNRESOLVED dispositions rest on the protection
conjunct at X1 and on materiality + protection at X2;
in the S1 P-DIV form COMP-A / M3 are additional
conjuncts for a PASS, so passing them cannot rescue a
failed protection conjunct). M3 PASSes at both points,
consistent with the filed decomposition (returns
strongly positive; retention over delay does not
collapse). X1's filed "material mean advantage EARNED"
component read, both UNRESOLVED composites, the
FIXED-V OBSERVED ADVERSE reads, P-COMP NOT
ESTABLISHED, the S2-B closure, and the S2-C
dispositions all stand unchanged. No omitted
measurement required new production or further
verification authority; nothing is filed UNAVAILABLE.

**S2-C descriptive contrast (kept separate from the
registered STOCK result).** G_intact − G_destroyed =
−10.41 − (−38.98) = **+28.57** (descriptive; from the
filed means −10.4149 and −38.9841). This is reported
pending its paired uncertainty and intervention
interpretation; it does not rescue the registered
STOCK result (G_ρ files MATERIAL_EXCLUDED and the
intact contrast remains unattributable to structural
reuse, since the destroyed-panel contrast is larger).

## Closure spend

Part C metered 15.88 CPU-s (cap 150); total closure
scripted compute 17.50 CPU-s including the Part B proof
run and benches, booked in the gross ledger
(`S2-closure-appendix` entry). **S2 post-closure total:
5,815.49 / 7,700. Program post-closure total:
12,763.68 / 15,000.** Census-registry infrastructure
ledger unchanged at 3,030.00, stated separately.

**SCALE-1 S2 is now closed subject to nothing further.**
No further S2 work is licensed by this appendix.
