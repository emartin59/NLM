# Learning Efficiency in Small Compositional Worlds: Verified Abstractions, Learned Ranking, and Causal Masking Under Dual-Cost Accounting

**Author:** Eric Martin (NLM research program)
**Status:** Draft for publication — Phase 3 publishable artifact, plan v4
**Date:** December 26, 2026
**Companion plan:** *Continual, Self-Improving AI Research Plan (v4 — Focused Execution Spec)*, December 26, 2026

---

## Abstract

This report collects a series of controlled component tests run in December 2026 in small, fully verifiable compositional worlds — Byte-World C, Byte-World C+, two ARC-AGI-3 games (`ft09-0d8bbf25` and `ls20-9607627b`), and a family of synthetic raw-grid masking suites. The governing question, stated in plan v4 as the *Learning Efficiency Objective*, is narrow: does a machine-native, zero-English-prior learner that accumulates verified abstractions or learned ranking representations solve structurally novel tasks with strictly lower **total** compute — held-out candidates/probes **plus** amortized training and proposer cost — than equally tuned fresh baselines, without forgetting, across model sizes?

The honest summary is mixed, and this report preserves that mix. A prefix library compounded under a full symmetry stack (Stage 49). A tabula-rasa recognition network beat tuned baselines at three sizes and transferred to unseen depth (Stages 2B–2C). A self-proposed curriculum did **not** beat a frozen baseline and was locked as `NO_ADVANTAGE` (Stage 2A). Destination-aware planning, not representation quality, was the binding constraint in Byte-World C+ (Stages 16B–17). A zero-hardcode learner recovered cosmetic state slots exactly, first in factored worlds (Stages 2D–2H) and then in anonymous raw buffers, where the arc that followed (v5–v8) successively isolated fee amortization, a death-guard artifact, a harness ordering artifact, a marginal-statistics floor, and finally an adversarial causal-clock trap that the final method did **not** beat (v8, verdict `CHECK`).

**What this report is not.** These are controlled component tests under dual-cost accounting, paired bootstrap confidence intervals, immutable verifiers, and pre-registered verdict rules. They are not a claim of emergent continual learning, of general intelligence, or of program-level compounding with scale. Where a result is a component win, it is reported as a component win. Where a run failed, was an artifact, or was stopped by a stop-loss rule, that is reported in the same detail.

---

## 1. Method and standing rules

All v4-era work was run under the seven non-negotiable rules of plan v4:

1. **Equal tuning budget** for plain baselines; unseen shifts held out and never tuned on.
2. **Dual-cost accounting:** held-out efficiency (`candidates_evaluated`, `probes_used`, total search cost) and total cost (proposer + training compute, amortized) are both reported.
3. **Immutable, read-only verifier** on isolated RNG streams.
4. **Prequential scoring** plus a joint/oracle upper bound and forgetting re-tests.
5. **Mandatory smoke gate** (`*_FAST=1`, target <30 s CPU) before any full run.
6. **Zero-Hardcode Rule:** no level-, seed-, or task-specific constants inside any agent counted toward a claim; diagnostic probes are tagged `DIAGNOSTIC_ONLY`.
7. **3-question hard stop-loss** pre-committed before opening any new interactive environment.

Costs below are paired total search costs unless stated otherwise; negative paired differences mean the first-named arm is cheaper. Confidence intervals are paired bootstrap 95% CIs (`n_boot=2000` in full runs unless stated). Earlier Byte-World C / C+ work (Stages 0–49, 2A–17, 18–25F) was run under the predecessor plans with the same dual-cost and paired-CI discipline; the Gemini-authored loop protocol (Gemini writes all code; the runner executes, relays whole verdicts, and reproduces claimed smokes before full runs) applied throughout.

---

## 2. Byte-World C: prefix-library compounding and the symmetry stack (Stages 44–49)

Byte-World C is a compositional information world: `L=4` registers, `input_dim=136`, `n_ops=13` (including `mux` and `and_mask`), 2,053,563 recognition-net parameters in the Stages 44–49 configuration. The question of the closing arc was whether a library of re-compositional **prefixes**, discovered from a stream, compounds — solves later, structurally transformed tasks more cheaply — once register permutation, constant abstraction, and multi-macro composition are all applied independently per macro.

### 2.1 Lead-up: Stages 44–48

- **Stage 44 — canonical discovery killed (cfg `b2e6561dd9`, 9,574.45 s, 12 worlds).** Storing *canonicalized* instead of concrete programs failed decisively. In the direct paired comparison, `prefix_canon_lib − prefix_lib` (both `four_phase_equiv`) gave, e.g., D6CC SR delta −0.090 [−0.292, +0.063] with candidate ratio 22.795 [0.732, 52.661]. The branch was killed; concrete prefix storage was retained. This followed Stage 43's canonical-discovery failure and closed that line.
- **Stage 45 — independent per-macro permutations passed (cfg `1f87d19dd3`, 3,174.51 s, 6 worlds).** Plan v4 records D6CCI +0.583 and D7CCI +0.125 for this stage's confirmation line. In the Stage 45 verdict table itself, `prefix_lib_indep` under `four_phase_equiv_indep` reached D6CCI 0.58 against 0.00 for `prefix_lib` under the non-independent routing on that slice, and the vs-`fresh` candidate ratio on D6CC was 0.184 [0.006, 0.516].
- **Stage 46 — constant-abstracted templates passed (cfg `7452f687f1`, 3,561.28 s, 6 worlds).** Plan v4 records D5MC +0.264 and D6MC +0.222. In the verdict table, `prefix_lib` under `four_phase_equiv_const` reached D5MC 0.42 / D6MC 0.24, against D5MC 0.15 / D6MC 0.01 under `four_phase_equiv_indep`.
- **Stage 47 — joint permutation + constant abstraction passed (cfg `78a21816cf`, 3,694.82 s, 6 worlds).** Plan v4 records D5MPC +0.264 and D6MPC +0.174. In the verdict table, `prefix_lib` under `four_phase_equiv_full` reached D5MPC 0.29 / D6MPC 0.17, against 0.03 / 0.00 under `four_phase_equiv_const`.
- **Stage 48 — independent per-macro full symmetry passed (cfg `a3a3cd2e0a`, 3,860.23 s, 6 worlds).** Plan v4 records D6CCIC +0.181 and an oracle slice of +0.125. In the verdict table, `prefix_lib` under `four_phase_equiv_indep_full` reached D6CCIC 0.21, against 0.03 under `four_phase_equiv_full`.

### 2.2 Stage 49 capstone — Full Confirm (cfg `7060d39439`)

Stage 49 was a cumulative confirmation, not a new mechanism: 12 worlds, 120 stream tasks, CPU, 9,644.79 s elapsed, zero algorithmic changes. The comparison that defines the capstone is `prefix_lib` with routing `four_phase_equiv_indep_full` minus the same library with routing `four_phase_hier3` (the Stage 40 hierarchical stack). On the symmetry slices the delta is positive throughout:

| Slice | SR delta (`indep_full − hier3`) | 95% CI |
|---|---:|---:|
| D5MP | +0.319 | [+0.174, +0.465] |
| D6MP | +0.236 | [+0.132, +0.354] |
| D7MP | +0.035 | [+0.000, +0.069] |
| D6CCP | +0.444 | [+0.277, +0.639] |
| D6CCI | +0.382 | [+0.229, +0.556] |
| D7CCI | +0.104 | [+0.056, +0.160] |
| D5MC | +0.250 | [+0.139, +0.361] |
| D6MC | +0.167 | [+0.069, +0.264] |
| D5MPC | +0.264 | [+0.146, +0.389] |
| D6MPC | +0.174 | [+0.083, +0.271] |
| D6CCIC | +0.139 | [+0.062, +0.229] |

The program's own summary records this as positive on all 10 symmetry slices with no significant regression; the table above lists every symmetry slice printed in the verdict file, including D7MP and D6CCIC. Scope matters: on the *non*-symmetry slices the same comparison is flat to slightly negative (D5M +0.000 [−0.021, +0.021]; D6M −0.069 [−0.174, +0.000]; D7M −0.021 [−0.062, +0.014]; D6CC −0.007; D7CC, D8CCC, D9CCC +0.000). The win is specifically a symmetry win.

Dual-cost honesty also matters. Under `indep_full`, `prefix_lib` success rates remain modest in absolute terms (e.g. D5MP 0.33, D6CCP 0.44, D6CCI 0.38 in the Stage 49 table, against `fresh` at 0.00), and the amortized break-even audit is long: with an upfront prefix cost of 711,817 candidates in the printed audit, break-even against `fresh` ranges from 260 tasks (D6CC) and 450 tasks (D9CCC) to 2,139 tasks (D6MP), 6,497 tasks on D6CCIC in the second printed audit block, and infinity on slices with zero per-task saving (D7CCI, D6MC, D6MPC). **Compounding is real on the symmetry slices and is not cheap to buy.** Byte-World C was locked as the capstone at Stage 49; there is no Stage 50.

---

## 3. ARC-AGI-3: `ft09` solved end-to-end; `ls20` archived at 5/7

Only two games were cached in the offline environment: `ft09-0d8bbf25` (click-coordinate actions, 6 levels) and `ls20-9607627b` (discrete movement, 7 levels). Both lines are structure-discovery work: probe the game, decode its algebra, then execute an exact solution. They are evidence about interactive structure discovery, not about a general learned agent — several intermediate stages were diagnostic probes, and the per-level solvers of the earlier ls20 line were later barred from counting toward breakthrough claims by the Zero-Hardcode Rule.

### 3.1 `ft09-0d8bbf25` — Stage 23AA capstone, 5/5 full wins

Stage 23AA (6.23 s total; 0.37–4.37 s per seed) cleared all 6 levels on all 5 seeds (seeds 0–4), `max_level=6`, `game_won=true` on every seed, with **identical** per-level solutions on every seed:

| Level | Algebra | Sites (n) | Rank | Group toggles (K) | Execution clicks |
|---|---|---:|---:|---:|---:|
| L1 | Z2 (`p=2`) | 13 | 13 | 0 | 7 |
| L2 | Z2 (`p=2`) | 23 | 23 | 0 | 14 |
| L3 | Z3 (`p=3`) | 18 | 18 | 0 | 16 |
| L4 | Z2 (`p=2`) | 30 | 30 | 3 | 21 |
| L5 | Z2 (`p=2`) | 22 | 22 | 13 | 13 |
| **Total** | | | | | **71 execution clicks / seed** |

The decisive design change was separating **model discovery from execution**: probe across multiple lives to build the toggle matrix over Z_p at zero extra execution cost, then reset to a fresh life and execute the solved vector directly. This also resolved the preceding capstone failure (Stage 23X): its failure was probe-drift corruption of the measurement, not the polarity mismatch hypothesized at the time. The cost accounting should be read exactly as printed: 71 is *execution* clicks per seed; probing cost a further 15 + 25 + 22 + 32 + 24 = 118 probe clicks per seed in the Stage 23AA record. Phase 7 (the ft09 line) was closed at 23AA.

### 3.2 `ls20-9607627b` — archived at 5/7 under the stop-loss

The Phase 8 line cleared L0–L4 by exact structure-discovery planning, with winning lengths:

| Level | L0 | L1 | L2 | L3 | L4 |
|---|---:|---:|---:|---:|---:|
| Winning length (steps) | 13 | 45 | 41 | 43 | 44 |

L5 was **diagnosed but not cleared**, and the diagnosis is the durable output. Stage 25F established that L5 is a **2-goal sequential** level: pad 1 at [56,37] (area 43, fg=8) did trigger at t=23; a second, equal-area pad at [55,51] (fg=9) remains unmatched, and the probe graph contained no walk node within distance 14 of it — the corridor past [56,40] toward y=49..55 was never explored. L5's operator pads move deterministically with period 8 (Stage 25B), which is why static plans arrived with the exact icon and still did not clear (Stages 25C–25D). L6 was never reached.

Per plan v4, ls20 is **archived at 5/7 (L0–L4) with L5 fully mapped**, and no further per-level scripts will be written. The six abstractions ls20 surfaced — (1) once-per-episode consumable refills, (2) non-local/one-way portals, (3) latent vs. cosmetic counters, (4) episode-budget-aware routing, (5) non-commuting/history-dependent operators, (6) time-periodic moving operator pads plus multi-goal sequential pads — were carried into Phase 2 as benchmark structure (Section 5), which is where their value now lives.

---

## 4. Plan v4 Phase 1: the Stage 2A gate and the recognition network (Stages 2A–2C)

### 4.1 Stage 2A — self-proposed curriculum: `NO_ADVANTAGE` (locked)

The Stage 2A CPU gate (n_worlds=16, n_rounds=8, c_max=600, seed=0; 8.97 s) tested whether a self-proposed, motif-pinned curriculum beats frozen search once proposer cost is charged. It did not:

| Arm | ID success rate | ID candidates |
|---|---:|---:|
| `frozen` | 0.8125 | 223.5 |
| `random_curriculum_tuned` | 0.789 | 259.7 |
| `self_proposed_unpinned` | 0.789 | 259.6 |
| `self_proposed_motif_pinned` | 0.789 | 259.6 |
| `oracle_joint` | 0.789 | 262.2 |

The two pre-registered contrasts (n=128) are exact: pinned vs. unpinned = **0.0 [0.0, 0.0]** (pinning changed nothing; the library stuck at 2.0 motifs), and pinned vs. frozen = **+36.1 [+25.2, +47.0]** — the pinned learner was *worse* than doing no learning at all. Frozen also led on ID success rate (0.8125 vs. 0.789). Under plan v4's hard exit rule the verdict was locked as **NO_ADVANTAGE** and the program advanced; the gate was not re-run with friendlier parameters. An earlier December 24 version of this experiment had shown the same shape — a self-proposed "Goldilocks" curriculum degrading monotonically — so 2A is a replication of a failure, not a surprise.

Process note, because it recurs in Section 8: the first delivered version of the 2A gate code claimed a passing local smoke. Independent measurement found a single BFS solve taking ~20 s and exhausting the 2,000,000-candidate cap unsolved on 5/5 sampled worlds — the generator sampled targets independently at random, and random targets are almost never within depth 5. That version was not run as a gate. The gate above used targets reachable by construction.

### 4.2 Stage 2B — recognition network: `ADVANTAGE` at all three sizes (Modal T4)

Stage 2B trained a tabula-rasa SDPA Transformer on bijective `float16[L,8]` probe pairs to predict operator/bigram rankings that reorder a depth-≤3 candidate pool (1,884 programs over a 12-operator byte vocabulary). Full run: Modal T4, 980.5 s internal elapsed, n_train=20,000, n_val=512, 30 epochs, seeds 0–4, fp16 + GradScaler, SDPA, checkpoint-resume. Evaluation was on the in-distribution depth-≤3 slice; the delivered script produced no `ood_d4`/`overlap_50` numbers (that gap is what Stage 2C closed).

| Size (actual params) | Neural dual-cost | Neural SR | `frozen_lex` dual / SR | `freq_prior_tuned` dual / SR | Oracle dual |
|---|---:|---:|---:|---:|---:|
| small (485,532) | **39.1 ± 2.1** | 0.982 | 141.5 / 0.867 | 117.6 / 0.912 | 1.0 |
| med (2,284,444) | **38.9 ± 2.7** | 0.977 | 141.5 / 0.867 | 117.6 / 0.912 | 1.0 |
| large (8,548,380) | **31.0 ± 2.3** | 0.981 | 141.5 / 0.867 | 117.6 / 0.912 | 1.0 |

Verdict at all three sizes: **ADVANTAGE** — roughly 3× to 4.5× lower dual cost than both tuned baselines. Two honest qualifications. First, the size labels (~250K / ~1M / ~4M) are nominal; the actual parameter counts are those in the table. Second, the scale gradient is weak between small and med (39.1 → 38.9) and appears mainly at large (→ 31.0); this is not a smooth scaling law. A data caveat also stands: the verified-traces file exported by Stage 2A stored operator names as strings in the 2A vocabulary, which Stage 2B's integer loader could not read, so 2B (and 2C) ran synthetic-only. The mismatch was reported, not silently patched.

A Kaggle GPU attempt at 2B sat queued and never produced the relayed record; the Modal result above is the record of the stage, per the standing Modal-fallback rule.

### 4.3 Stage 2C — cross-shift transfer: `ADVANTAGE` on d3 and d4; `overlap_50` weakest

Stage 2C (Modal T4, 348.65 s; 5 seeds) trained **only** on depth-≤3 programs over the 8 core operators and evaluated on three slices: in-distribution d3, true depth-4 `ood_d4`, and `overlap_50` (half core, half alternate operators). It used smaller models than 2B (239,868 / 954,716 / 3,991,708 parameters). Baselines: `frozen_lex` 144.1/0.695 (d3), 518.7/0.258 (d4), 134.2/0.770 (overlap); `freq_prior_tuned` 180.0/0.555, 530.7/0.242, 137.1/0.758; oracle 1.0/1.000 everywhere.

| Size | d3 cost / SR | d4 cost / SR | overlap_50 cost / SR | Break-even N* vs. lex (d3) |
|---|---:|---:|---:|---:|
| small | **74.9 / 0.893** | **451.7 / 0.423** | **125.0 / 0.777** | 16.5 |
| med | 80.1 / 0.890 | 460.9 / 0.384 | 125.8 / 0.792 | 23.1 |
| large | 79.7 / 0.867 | 452.6 / 0.412 | 122.8 / 0.784 | 35.9 |

On d3 and d4 the neural-minus-baseline CIs exclude zero against both baselines at all sizes (e.g. small, d4 vs. lex: −66.99 [−91.81, −42.09]). Transfer to unseen depth is real but partial: d4 success rates of 0.38–0.42 against a frozen 0.258 are a large relative gain and a low absolute solve rate. On `overlap_50`, the CIs against `freq_prior_tuned` exclude zero at all sizes, but against `frozen_lex` they cross zero at small ([−20.19, +1.76]) and med ([−19.34, +2.38]) and exclude zero only at large ([−22.7, −0.42]). **Overlap — half the operator basis swapped — is the weakest transfer slice**, and it stayed the named open weakness of the recognition line. Two further qualifications: there is **no scale gradient in 2C** (small is best or tied everywhere), in contrast to 2B; and the bigram head helps everywhere (unigram-only d3/d4 costs are uniformly higher, e.g. small 82.1/467.2 vs. 74.9/451.7).

---

## 5. Byte-World C+ (Phases 4.1–4.4 in brief)

Byte-World C+ moved the question from program ranking to learned spatial/heuristic guidance in grid rooms with portals, refills, and counter-gated doors. The arc's headline is a *negative-then-positive* result about where the bottleneck sat.

Through Stages 15B–15C the pattern was consistent: balanced replay repaired representation quality (validation BCE wins) while solve rates stayed flat — a planner bottleneck, not a representation bottleneck. Stage 15C showed the eventual gain came from route potential, and Stage 16A confirmed a routing peak at β=0.25.

**Stage 16B — destination-aware planning broke the bottleneck.** At the 42-life budget, `bal_c256_dest_r25` reached All 0.487 (342/702), against `only_pad_inv` 0.409 (287/702): paired delta **+0.078 [+0.051, +0.107]**. The channel-targeted variant `ch_r25` was statistically indistinguishable from `dest_r25` (All delta +0.010 [−0.016, +0.034] in dest's favour at 42L).

**Stage 16C — replication and factorization (Modal T4, cfg `2e0efb4261`, 1,206.91 s).** On a second seed, destination-aware planning replicated, and the 2×2 factorization isolated the mechanism: `dest_only_r25` (destination term only) reached All 0.465 (323/695) at 42L, statistically tied with full `dest_r25` 0.449 (312/695), while `door_only_r25` sat at 0.393 (273/695) and `sum_r25` at 0.374 (260/695). The destination term delivered virtually the entire gain on both seeds. The planner was frozen as **`dest_only_r25`**.

**Stage 17 — capstone and Pareto result (Modal T4, cfg `2694bbf731`, 1,408.35 s).** With the planner frozen, width was swept at c64 (160K params), c128 (631K), and c256 (2,507K):

| Width | 42L All | 42L zero-shot (U1+U2) | Mean Val BCE | Train wall-clock |
|---|---:|---:|---:|---:|
| c64 | 0.490 (344/702) | 0.489 | 0.067 | 252.7 s |
| **c128** | **0.513 (360/702)** | **0.519 (123/237)** | 0.054 | 278.3 s |
| c256 | 0.464 (326/702) | 0.456 | 0.053 | 372.0 s |
| `shuffled_ctrl_c256` | 0.419 (294/702) | 0.418 | 0.086 | — |
| `only_pad_inv` | 0.409 (287/702) | 0.388 | — | — |

**c128 is the Pareto champion:** c256 matches its representation quality (BCE 0.053 vs. 0.054) at roughly 4× the parameters and *loses* on solve (paired c256 − c128 on All at 42L: −0.048 [−0.077, −0.020]). Bigger was better at representing and worse at solving. Dual-cost break-evens against `only_pad_inv` at 42L were 36,240 rooms (c64), 27,829 rooms (c128), and 43,105 rooms (c256) — again, real gains with long payback horizons. Phase 4.1 closed at Stage 17.

**Phases 4.2–4.4 (ARC transfer probes, in brief).** On ls20, an auto-discovered HUD mask alone cleared L1 on 3/3 seeds, but tabular pixel-hash planning hit a combinatorial wall at L2 (Phase 4.2, Stages 18A–18P); on ft09, connected-component centroid clicking produced that phase's only L2 clear. Phase 4.3 (Stages 19A–19J) learned a zero-shot destination-colour model on ls20 with mean AUC **0.939 over 5/5 seeds**, while planning on top of it did not beat blind search and L2 was never cleared in that line. Phase 4.4 (Stages 20A–20E) found a frozen geometry ranker reaching **93.1% effective clicks** on ft09 where L1 was reached. These phases motivated the later exact-algebra approach of Section 3; they did not themselves produce a general transfer agent.

---

## 6. Plan v4 Phase 2: the structural bridge (Stages 2D–2H) and the Phase 3 artifact

Phase 2 encoded the six ls20 abstractions of Section 3.2 into a CPU benchmark (Byte-World C+) and asked whether a **zero-hardcode** learner — one that discovers which state channels are cosmetic from transition statistics alone, with no channel indices written into the agent — beats fresh search. Splits: `id_single`, `id_pair`, `ood_comp` (compositional OOD); 18 worlds/split, 8 rounds.

### 6.1 Stage 2D — learned mask, exact recovery: `ADVANTAGE`

The causal-abstraction learner recovered the ground-truth cosmetic byte exactly (learned mask **[7]**, ground truth **[7]**):

| Method | id_single | id_pair | ood_comp |
|---|---:|---:|---:|
| `frozen_bfs` | 834.1 / 0.833 | 1770.6 / 0.167 | 1894.9 / 0.056 |
| `full_state_novelty` | 834.1 / 0.833 | 1770.6 / 0.167 | 1894.9 / 0.056 |
| `causal_abstraction` | **165.2 / 1.000** | **375.3 / 1.000** | **596.7 / 0.889** |
| `oracle_minimal_state` | 162.0 / 1.000 | 368.7 / 1.000 | 628.6 / 0.889 |

Verdict (`ood_comp` vs. `frozen_bfs`): **ADVANTAGE**, paired delta −1298.2 [−1587.6, −984.2]. The decisive slice was the distractor abstraction (frozen 2000.0/0.000 vs. causal 163.7/1.000); the portal slice was the only one where causal cost slightly more (126.7 vs. 120.0, both SR 1.000). Two defects were named at the time and fixed next: `frozen_bfs` and `full_state_novelty` were numerically identical on every split (the two baselines collapsed into the same search as implemented), and the learner's tie-breaking bonus still read raw channels — a hardcode leak against the stage's own rule.

### 6.2 Stage 2E — strict zero-hardcode under permutation: `ADVANTAGE`

Stage 2E permuted the non-spatial channels randomly on every run (3 permutations) and replaced the leaky bonus with an online inverse-frequency rare-flip bonus. The strict learner recovered the cosmetic slot exactly **3/3** under permutation:

| Method | id_single | id_pair | ood_comp |
|---|---:|---:|---:|
| `frozen_bfs` | 847.5 / 0.889 | 1642.2 / 0.333 | 1989.1 / 0.056 |
| `spatial_novelty_unmasked` | 294.2 / 0.944 | 962.4 / 0.722 | 1422.6 / 0.389 |
| `masked_only_bfs` | 723.6 / 0.944 | 1060.3 / 0.778 | 1654.1 / 0.333 |
| `causal_strict_zero_hardcode` | **272.9 / 0.944** | **447.3 / 1.000** | **1141.7 / 0.778** |
| `oracle_minimal_state` | 293.3 / 0.944 | 500.7 / 1.000 | 1222.9 / 0.667 |

Verdict (`ood_comp`, strict vs. the true novelty baseline): **ADVANTAGE**, −280.8 [−368.2, −200.0]. The mask alone (`masked_only_bfs`) beat frozen everywhere but was far weaker than the full strict learner, isolating the components. One anomaly was flagged rather than celebrated: the strict learner *beat the ground-truth oracle* on id_pair (−53.3 [−86.2, −23.0]) and ood_comp (−81.2 [−111.4, −54.4]). Beating an oracle is a reason to audit, not to claim super-oracle performance. Stage 2F was that audit.

### 6.3 Stage 2F — attribution: the rare-flip bonus explains the oracle anomaly

The factorial decomposition (mask × rare-flip × action-order) resolved the anomaly completely. Adding the rare-flip bonus to the oracle (`oracle_plus_rare_flip`: 261.1/0.944, 436.4/1.000, 1134.1/0.778) brought it to parity with `strict_full` (272.9/0.944, 447.3/1.000, 1141.7/0.778); the remaining strict-minus-oracle differences (+11.8 / +10.9 / +7.6) are approximately the per-solve mask-update charge. Component deltas (full run): the mask itself is pure overhead on easy worlds (id_single +6.7 [+5.6, +7.6]) and decisively valuable on compositional ones (id_pair −453.7 [−600.7, −316.9]; ood −191.7 [−263.5, −121.7]); the rare-flip bonus helps throughout (−32.2 / −64.3 / −88.8); the action-order term is dead weight (+4.3 / +2.9 / −0.4) and was pruned in Stage 2G. **Lesson recorded verbatim in the arc: the "strict beats oracle" result was the bonus, not the learned mask beating the ground-truth key.**

### 6.4 Stage 2G — hard scale: `ADVANTAGE`; the binary blink is structurally missed

Stage 2G scaled to a 12-slot permuted observation, 9×8/10×9 grids, three simultaneous high-cardinality cosmetic counters (mod 29, 31, 37) plus one binary blink distractor, 5 permutations, c_max=3000. Mask precision 1.000; recall on the three high-cardinality counters 1.000; recall including the blink **0.750** — the blink was never masked, because a detection rule requiring `max_val > 12` structurally cannot catch a {0,1} channel.

| Method | stress_id | stress_ood |
|---|---:|---:|
| `spatial_novelty_unmasked` | 1357.3 / 0.611 | 2148.2 / 0.444 |
| `strict_clean` | **696.1 / 0.944** | **1797.9 / 0.556** |
| `oracle_plus_rare_flip` | 666.8 / 0.944 | 1782.7 / 0.556 |

Verdict (`stress_ood`, strict vs. unmasked): **ADVANTAGE**, −350.3 [−480.9, −230.3]. Strict tied the oracle on solve rate on both splits; its cost gap to the oracle (+29.2 ID, +15.2 OOD) grew because the mask charge is levied per solve call. Absolute OOD solve rates remained low for every arm (0.556) — budget-bound, a point Stage 2H confirmed.

### 6.5 Stage 2H — perfect blink detection, `NO_EXTRA_GAIN` on OOD

Stage 2H added a zero-hardcode unconditional binary-oscillator rule. Detection became perfect — `strict_v2_uncond`: precision 1.000, recall (all 4) **1.000**, causal false positives **0** — and it paid on `stress_id` (v2 674.4/0.944 vs. clean 696.1/0.944; v2−clean −21.7 [−35.6, −9.9]). On `stress_ood` it paid exactly nothing: v2 **2185.4/0.722** vs. clean **2185.4/0.722**, paired delta **+0.0 [+0.0, +0.0]**. Verdict: **NO_EXTRA_GAIN**. Raising c_max from 3000 to 4000 lifted *every* arm's OOD solve rate from 0.556 to 0.722, identifying the OOD bottleneck as search budget/depth, not distractor identity. **Detection quality and search payoff are different variables; this stage is the cleanest demonstration in the program.**

### 6.6 Phase 3 standalone artifact — `PASS_REPRODUCIBLE_WIN`

The v4 program closed with a single self-contained script (stdlib + NumPy, zero cross-file imports; FULL cfg `addb9f08dea4`, 6.05 s) re-implementing the Phase 2 benchmark and learner from scratch. Audit: precision **1.000**, recall (all 4) **1.000**, causal FPs **0**; verdict **PASS_REPRODUCIBLE_WIN**. Its paired results (strict_v2 674.4/0.944 ID, 2185.4/0.722 OOD; unmasked 1746.2/0.611, 2703.8/0.444; oracle_plus_rare_flip 666.8/0.944, 2170.2/0.722) reproduce Stage 2H's full-run numbers exactly on every shared arm, and its prequential curve shows all 4.00 mask slots locked by Round 0 and held through Round 7, with strict_v2 below unmasked in mean cost in all 8 rounds. An independently written implementation landing on identical paired outcomes is the strongest reproducibility evidence in this report.

---

## 7. The v5–v8 causal-masking arc: raw buffers, drift, boundaries, invariance, and adversarial traps

After v4 closed, the masking line was pushed through four short programs, each designed to break the previous one's assumptions. This section reports them as one arc, because their main value is the sequence of corrections.

### 7.1 v5 — unfactored raw-grid bridge and amortized locking

**Stage 1 (`PASS_RAW_GRID_WIN`, cfg `cbe6c64f3ca1`, 16.45 s).** The factored state tuple was removed: the learner saw a flat, randomly permuted **61-byte** anonymous buffer (grid cells + energy + 3 high-cardinality HUD bytes + 1 binary blink byte), with no slot labels. It recovered the cosmetic bytes with precision 1.000, recall 1.000, 0 causal FPs across 5 permutations. Amortized mask locking (lock after `lock_patience` stable checks) cut total mask overhead from 1400 to **240**:

| Method | raw_id | raw_ood |
|---|---:|---:|
| `unmasked` | 2232.3 / 0.278 | 2109.5 / 0.167 |
| `strict_unamort` | 874.1 / 0.833 | 1602.6 / 0.556 |
| `strict_amort` | **395.1 / 0.944** | **1256.8 / 0.833** |
| `oracle_plus_rare_flip` | 363.8 / 0.944 | 1254.1 / 0.833 |

The amortized learner statistically tied the oracle on both splits (raw_id +31.3 [−33.6, +105.1]; raw_ood +2.7 [−2.1, +7.7]) — the program's first oracle parity.

**Stage 2 (verdict `CHECK`) — the stability claim, and its refutation.** Stage 2 added a fee-free unamortized arm to separate *stability* from *fee*, plus a mid-run drift (a new cosmetic slot activating at Round 4). Two things happened. The frozen (locked) arm beat the fee-free arm (raw_id −122.2 [−174.6, −72.5]), which was read as evidence that locking helps search itself. And drift **unlocking failed destructively**: post-drift recall fell from 0.800 (frozen) to **0.200** (unlock), and unlock was significantly *worse* than frozen (+18.7 [+4.7, +36.2] ID; +18.5 [+3.2, +37.8] OOD) despite the unlock event firing on all 5 permutations.

**Stage 3 (verdict `CHECK`) — recovery works; the Stage 2 stability claim was an artifact.** Two fixes — a transition-rate death guard (a byte is protected only if deaths overwhelmingly land it on non-zero, replacing a raw count guard) and additive monotonic unlock (absorb new drift bytes without discarding verified slots) — restored post-drift recall from 0.800 to **1.000**, and unlock beat frozen decisively (−260.7 [−381.5, −154.0] ID; −207.5 [−281.0, −140.8] OOD). But the same guard fix also repaired the fee-free unamortized arm, which now **tied** the unlocking arm overall (481.1/0.944, 1256.3/0.833 vs. 482.9/0.944, 1257.7/0.833) and beat frozen — reversing the Stage 2 sign (frozen−nofee became +262.4 [+156.3, +384.8] ID). **Plainly: much of Stage 2's apparent "stability gain" was the broken death guard punishing the frequently-updating learner. It was a guard artifact, not a locking effect.** Stage 3's printed `CHECK` arose because its PASS condition required the Stage 2 premise (frozen < nofee) that Stage 3 itself refuted.

**Stage 4 (`PASS_V5_CLOSURE`, cfg `6826a78bb571`, 26.67 s).** With a fee-charged unamortized arm added, the fee effect isolated cleanly: total overhead 1400 (unamort_fee) vs. 280 (both locking arms), and online−unamort_fee was −5.8 [−6.5, −5.1] ID / −6.7 [−7.2, −6.0] OOD — approximately exactly the per-solve overhead difference. A mid-episode online unlock variant was an **exact null** (byte-identical to the inter-episode unlock arm on every paired outcome, +0.0 [+0.0, +0.0]), falsifying the detection-lag explanation of the remaining raw_id oracle gap (+123.3 [+31.0, +226.2] ID, vs. +4.7 [+0.6, +9.7] OOD). **v5's verified conclusion: locking's value is fee amortization plus safe monotonic drift protection — not search-quality stability.**

### 7.2 v6 — stochastic noise, delayed drift, and a learned masking head

**Stage 1 (`PASS_V6_NOISE_DRIFT`, cfg `9284e0c43342`, 25.42 s).** The buffer grew to 64 bytes and three of v5's assumptions were broken at once: a stochastic flicker byte jumping in [0..19] with p=0.62/step (below v5's rate gate), a delayed-onset binary blinker, and the delayed high-cardinality counter. v5's learner collapsed (recall 0.571; raw_ood SR 0.089). The v6 adaptive rules caught all three distractors on all 5 permutations (recall **1.000**, 0 FPs): v6 497.2/0.944 ID, 1664.5/0.722 OOD, against v5's 1592.4/0.633, 2382.7/0.089 (v6−v5: −1095.3 [−1255.9, −925.5] ID; −718.2 [−849.2, −593.1] OOD).

**Stage 2 (`PASS_LEARNED_MASK_HEAD`, cfg `e2c68b865cfa`, 20.11 s) — a learned head, and a mystery dissolved.** A tiny pure-NumPy MLP (5→12→1) over five per-byte features, trained once on disjoint synthetic feature regimes (never on evaluation worlds, permutations, or slot identities), replaced the rule stack inside the same lock/unlock loop. It was an **exact substitute**: mlp−rules +0.0 [+0.0, +0.0] on both splits, recall 1.000, 0 FPs. The same stage's per-round audit dissolved a cross-program mystery: the persistent ≈+123 raw_id oracle gap (present in v5 and v6) is concentrated in round 0 (+100.0) and the drift round 4 (+926.5), with ≈0 elsewhere and ≈0 on raw_ood in every round — because raw_id executes before raw_ood each round, the first-executed split pays the warmup and drift-absorption cost for both. **The gap is a harness ordering artifact, not a property of the split or a deficiency of the detector.**

**Stage 3 (`PASS_MLP_BOUNDARY_WIN`, cfg `f9a58dd87722`, 27.05 s).** With the MLP kept 100% unmodified, the regimes were moved just under the rule stack's thresholds (flicker p=0.40 vs. a 0.45 cutoff; binary drift p=0.78 vs. a 0.85 cutoff). The MLP caught everything 5/5 (recall 1.000, 0 FPs); the rules missed the binary drift entirely (0/5) and most flicker (3/5; recall 0.800). mlp−rules: −733.3 [−903.6, −569.1] ID; −536.5 [−661.8, −419.9] OOD. Graded learned boundaries beat hard threshold cliffs — on this suite, whose synthetic archetypes and evaluation regimes are, as noted at the time, cleanly separable in the 5-feature space.

**Stage 4 (`PASS_V6_CLOSURE`, cfg `d656fd9f3a93`, 47.57 s).** The 3-regime sweep (raw_ood only, 3 permutations/regime) mapped the full curve, with 0 MLP causal FPs in every regime:

| Regime (noise p / bin p) | Recall rules / MLP | raw_ood rules | raw_ood MLP | raw_ood oracle | mlp−rules |
|---|---:|---:|---:|---:|---:|
| clean (0.62/1.00) | 1.000 / 1.000 | 1665.0/0.722 | 1665.0/0.722 | 1649.4/0.722 | +0.0 [+0.0, +0.0] |
| boundary (0.40/0.78) | 0.810 / 1.000 | 2211.7/0.296 | 1664.9/0.722 | 1650.9/0.722 | −546.9 [−703.3, −391.8] |
| hard_boundary (0.35/0.72) | 0.714 / 0.905 | 2398.7/0.074 | 2342.2/0.111 | 1605.3/0.722 | −56.5 [−132.7, −3.3] |

At full scale the boundary-regime oracle gap returned to overhead level (mlp−oracle +14.0 [−0.0, +30.6]), correcting Stage 3's pooled +96.3 read. The hard_boundary regime is a genuine floor for this detector family: at p=0.35 the flicker byte's windowed marginal features overlap the causal archetypes, both detectors miss it (MLP caught it 1/3 permutations; rules 0/3), and solve rates collapse for both (0.111 / 0.074 vs. oracle 0.722; mlp−oracle +736.9 [+573.4, +909.7]). The binary drift at p=0.72 remained catchable by the MLP (3/3).

### 7.3 v7 — causal invariance breaks the marginal floor

**Stage 1 (`PASS_V7_FLOOR_BROKEN`, cfg `cc1c339e531d`, 29.13 s).** v7 augmented the unmodified MLP with a causal-invariance trigger computed from observed transitions: a byte is cosmetic if its changes are (near-)independent of the action taken (action-change mutual information below threshold), it keeps changing under the wait action, and its jumps are wrap-like rather than unit steps — with the transition-rate death guard retained. On the hard_boundary regime (raw_ood, 5 permutations):

| Method | raw_ood cost / SR |
|---|---:|
| `v6_learned_mlp` | 2360.8 / 0.100 |
| `v7_invariance` | **1667.0 / 0.722** |
| `oracle_plus_rare_flip` | 1651.4 / 0.722 |

The trigger caught the p=0.35 flicker on **5/5** permutations (the marginal MLP caught 1/5), recall 1.000, 0 causal FPs; v7−v6 = −693.8 [−821.6, −567.9]; v7−oracle collapsed from +736.9 to **+15.6 [+2.3, +30.6]**. Action-independence separates what marginal rates cannot, and the MI gate protected genuinely causal bytes (including the ±1 energy countdown) from false masking.

**Stage 2 (substantive `PASS_V7_CLOSURE`; printed verdict `CHECK`, cfg `cbb9bf4f0915`, 59.98 s).** The 4-regime sweep (raw_ood, 3 permutations/regime) confirmed no regression where the MLP was already at ceiling and extended the floor break downward:

| Regime | Recall v6 / v7 | raw_ood v6 | raw_ood v7 | raw_ood oracle | v7−v6 |
|---|---:|---:|---:|---:|---:|
| clean (0.62/1.00) | 1.000 / 1.000 | 1665.0/0.722 | 1665.0/0.722 | 1649.4/0.722 | +0.0 [+0.0, +0.0] |
| boundary (0.40/0.78) | 1.000 / 1.000 | 1664.9/0.722 | 1666.7/0.722 | 1650.6/0.722 | +1.8 [−2.9, +7.8] |
| hard_boundary (0.35/0.72) | 0.905 / 1.000 | 2342.2/0.111 | 1665.9/0.722 | 1651.2/0.722 | −676.2 [−848.7, −509.6] |
| ultra_low (0.22/0.60) | 0.857 / 1.000 | 2383.0/0.111 | 1663.9/0.722 | 1648.5/0.722 | −719.1 [−877.9, −552.9] |

v7 recall was 1.000 in all four regimes, total causal FPs **0** across all regimes, solve rate equal to the oracle's 0.722 in every regime, and v7−oracle between +14.7 and +16.0 (overhead level) in every regime — including ultra_low (0.22/0.60), which did **not** locate a new floor. The printed verdict was `CHECK` because the script's PASS condition required v7 to also *beat* v6 on the boundary regime, where v6 already ties the oracle and there is nothing left to win (v7−v6 +1.8, crossing zero by construction). The stage was adjudicated `PASS_V7_CLOSURE` on its substantive criteria, and the verdict-rule defect is recorded in Section 8 rather than silently redefined.

### 7.4 v8 — adversarial traps: the terminal record of the masking arc (verdict `CHECK`)

v8 Stage 1 (FULL_CPU, cfg `d0a00df8a895`, 403.30 s, 5 permutations) attacked v7's invariance trigger from both sides simultaneously in a 66-byte buffer (noise_p=0.35, drift_bin_p=0.72, act_corr_p=0.45):

- **False-negative trap — beaten.** A purely cosmetic byte that updates *only* on non-wait actions (rate 0.45), mimicking an action-driven state variable, so v7's MI gate refuses to mask it. v8's countermeasures (disjoint co-change veto, conditional-determinism trigger, solve-regression rollback) caught it **5/5**; v7 caught it **0/5**.
- **False-positive trap — NOT beaten.** A strictly causal clock byte that ticks +3 mod 11 every step regardless of action (including wait), governing the second pad's active phase window — a byte the invariance trigger is designed, by its own criteria, to mask. **Both arms masked it on 5/5 permutations** (clock_FP: v7 5, v8 5). The solve-regression rollback — unmask forever any slot whose masking prevents worlds from being solved — **never vetoed it** at full scale. Total causal FPs: v7 10, v8 5 (v8's five are exactly the clock).
- **A regression:** the delayed binary drift, caught reliably since v6, was caught **0/5 by both arms** in this suite.

| Method | raw_ood cost / SR |
|---|---:|
| `v7_invariance` | 2401.5 / 0.090 |
| `v8_causal_closure` | 2123.3 / 0.368 |
| `oracle_plus_rare_flip` | 1862.9 / 0.722 |

Post-drift recall (of 8): v7 0.750, v8 0.875. Paired CIs: v8−v7 = **−157.8 [−237.2, −83.7]** (v8 is genuinely better than v7 here); v8−oracle = **+368.2 [+298.2, +443.0]**. Printed verdict: **CHECK**. Per the governing plan decision, the masking arc is **hard-capped at v8 Stage 1**: this run is its terminal record, recorded honestly as a partial result — one trap beaten, one trap not beaten, one regression — and no further synthetic byte-masking stages will be written. The open problem v8 leaves is precise: a causal variable that is action-independent, wait-persistent, and wrap-jumping is indistinguishable from flicker by every signal this arc used, and the one mechanism intended to catch exactly that error (solve-regression rollback) did not fire. Any future attack needs a signal of a different kind — most plausibly whether masking a byte changes *downstream predictability of other bytes or of terminal events*, evaluated before the mask is allowed to lock.

---

## 8. Failure lessons

These recurred across independent lines, which is why they are collected separately from the per-stage results.

1. **Verdict rules keyed to refuted premises manufacture `CHECK`s.** v5 Stage 3 printed `CHECK` because its PASS condition required the Stage 2 premise (frozen beats fee-free) that Stage 3 itself refuted. v7 Stage 2 printed `CHECK` because its PASS condition required beating a baseline that was already at the oracle ceiling. A verdict gate is only as good as its premises; when a run refutes its own gate's premise, the honest output is the numbers plus an adjudication note — never a quiet redefinition of the gate after the fact.
2. **Claimed smokes do not always reproduce; measure before running.** The first Stage 2A gate delivery claimed a passing smoke while its generator produced unreachable targets (~20 s per solve, 2M-candidate cap exhausted on 5/5 worlds). The standing rule that followed — reproduce every claimed smoke, compare numbers, hold the run if they differ — caught further mismatches cheaply throughout the v4–v8 arc, where most smokes *did* reproduce exactly.
3. **Wrong-program returns are a recurring failure mode of code-generating collaborators.** Across the wider program, returned code repeatedly arrived as a different program, a stub, deltas against nonexistent helpers, or calls to invented APIs (Byte-World Stages 4, 37, 47, 49; ls20 Stage 21A's first draft; a v5 Stage 1 thread artifact that differed materially from the version supplied in chat). None were run. What works: treat a byte-exact downloaded artifact (or the user's own paste) as authoritative, verify it compiles with exactly one entry point, and send mismatches back as patch-only requests against the actual on-disk file.
4. **Harness artifacts masquerade as effects.** Three of the arc's most interesting "effects" were artifacts: Stage 2's locking "stability gain" was a death-guard bug punishing frequent updaters (v5); the +123 raw_id oracle gap was split-execution ordering (v6); Stage 2E/2F's "learner beats the oracle" was an unshared bonus term, not the learned component. Each was found by a control arm built specifically to isolate it (fee-free arm, per-round audit, factorial attribution). **Budget for the isolating control at design time; it is cheaper than the correction cycle.**
5. **Beating an oracle is an audit trigger, not a result.** Twice (2E, and implicitly wherever a learner matched oracle solve rates at lower cost) the correct response was a decomposition stage before any claim. In 2F the decomposition fully explained the anomaly; claims made before it would have been wrong.
6. **Detection ≠ payoff, and overhead accounting decides close calls.** Stage 2H detected a distractor perfectly and gained exactly +0.0 on the split that mattered, because the bottleneck was search budget. Conversely, v5 Stage 4 showed a real effect (locking) whose entire measurable value was a per-solve charge difference (−5.8/−6.7 ≈ the fee delta). Report the charge model with the result; without it, both kinds of result are uninterpretable.
7. **Long break-evens are the norm, not the exception.** Stage 49's prefix library needs 260–6,497 tasks to repay its upfront cost depending on slice (infinity on some); Stage 17's best width needs 27,829 rooms. Component wins under dual-cost accounting frequently do not pay back at benchmark scale. Any deployment claim must state its break-even, not just its per-task saving.
8. **Scale gradients are not automatic.** 2B showed a weak gradient appearing mainly at the largest size; 2C showed none (small best or tied); Stage 17 showed an inverted solve gradient (c128 > c256) despite a monotone representation gradient. "Across 3 sizes" is a measurement, not a rhetorical device — in this program it falsified the naive scaling story as often as it confirmed it.
9. **Environment resets and probe budgets corrupt measurements silently.** `env.reset()` after advancing a level reverts to L0 — it silently invalidated five ls20 stages (21A–21E) and reappeared in the ft09 line (23E); two probe passes exhausted ft09 L1's per-life click budget and corrupted a capstone attempt (23X/23Y) before the probe-across-lives design fixed it (23AA). Verify which level a frame actually is, and what a probe costs, before trusting a trace.
10. **Stop-loss rules are what make an arc publishable.** ls20 was archived at 5/7 with L5 mapped rather than ground indefinitely; the masking arc is capped at v8 Stage 1 with its losing trap recorded. In both cases the pre-committed stopping rule, not exhaustion, ended the line — and the terminal records (25F, v8) are among the most informative in this report.

---

## 9. What survives, and what did not

**Survived (with the scope stated):**

- `prefix_lib` compounding under the full independent symmetry stack (Stage 49), with long, slice-dependent break-evens.
- `ft09` solved end-to-end, 5/5 seeds, 71 execution clicks/seed (Stage 23AA), via probe-across-lives + fresh-life GF(p) execution.
- Recognition-net ranking advantage at three sizes (2B) and depth transfer (2C), with `overlap_50` the standing weakness and no scale gradient in 2C.
- Destination-aware planning as the C+ bottleneck-breaker, planner frozen as `dest_only_r25`; c128 as the Pareto width (Stage 17: 42L All 0.513, zero-shot 0.519).
- Zero-hardcode causal masking: exact cosmetic-slot recovery in factored (2D–2H), raw (v5), noisy (v6), and invariance-augmented (v7) settings, with 0 causal false positives in every v6–v7 regime tested, and a standalone reproduction (Phase 3 artifact) matching Stage 2H exactly.

**Did not survive:**

- Self-proposed curricula as an efficiency mechanism (Stage 2A `NO_ADVANTAGE`, replicating the December 24 Goldilocks failure).
- Canonicalized library storage (Stages 43–44, branch killed).
- The locking-as-stability hypothesis (v5 Stages 2–4: the value is fee amortization and drift protection).
- Marginal-statistics masking at and below p=0.35 flicker (v6 Stage 4 floor), and threshold-cliff rule stacks at regime boundaries (v6 Stage 3).
- The v8 defence against an action-independent causal clock (v8 Stage 1: trap not beaten; rollback never vetoed; arc capped).

**Not claimed:** emergent continual learning, program-level compounding with scale, or a general agent. The next GPU bet (looped vs. unlooped backbones with replay/anchoring, per plan v4 Section 3) and the reserved ARC-AGI-4 capacity are future work, not results.

---

## Provenance

Every number in this draft traces to a file in the program's on-disk record. Section-by-section:

- **Section 2 (Stages 44–49):** `~/workspace/gemini-loop/stage44/output/stage44_verdict_table.md`, `stage45/output/stage45_verdict_table.md`, `stage46/output/stage46_verdict_table.md`, `stage47/output/stage47_verdict_table.md`, `stage48/output/stage48_verdict_table.md`, `stage49/output/stage49_verdict_table.md` (cfg `7060d39439`, direct paired `indep_full − hier3` table and both amortized break-even audit blocks); stage-level confirmation deltas for Stages 45–48 as recorded in `~/workspace/user/files/continual_compounding_research_plan_v4.md` (Status section); arc summary in `~/memory/topics/byte-world-c-gemini-loop.md`.
- **Section 3.1 (ft09 / 23AA):** `~/workspace/gemini-loop/stage23aa/stage23aa_ft09_capstone.json` (per-seed, per-level `p`, `n`, `rank`, `K`, `probe_clicks`, `exec_clicks`, `game_won`, elapsed 6.23 s) and `~/workspace/gemini-loop/stage23aa/gemini_reply.md`.
- **Section 3.2 (ls20 / 25F):** `~/workspace/gemini-loop/stage25f/gemini_reply.md` and `~/workspace/gemini-loop/stage25f/stage25f_ls20_l5_xray.json`; level ledger (13/45/41/43/44) and archive status in `~/memory/topics/byte-world-c-gemini-loop.md` and plan v4 (Status section).
- **Section 4.1 (Stage 2A):** `~/workspace/gemini-loop/stage2a-v4/output/stage2a_gate_v4.json` (contrasts pinned_vs_unpinned 0.0 [0.0, 0.0], pinned_vs_frozen +36.0625 [25.17, 46.96], arm summaries, elapsed 8.97 s); claimed-smoke failure in `~/memory/topics/byte-world-c-gemini-loop.md`.
- **Section 4.2 (Stage 2B):** `~/workspace/gemini-loop/stage2b-v4/output/stage2b_summary.json` (per-size aggregates 39.11/38.94/30.95, baselines 141.48/117.57, actual parameter counts 485,532 / 2,284,444 / 8,548,380, elapsed 980.50 s).
- **Section 4.3 (Stage 2C):** `~/workspace/gemini-loop/stage2c-v4/output/stage2c_verdict_table.md` (all slice costs/SRs, unigram ablation, N*, and every paired CI quoted).
- **Section 5 (16B/16C/17; Phases 4.2–4.4):** `~/workspace/gemini-loop/stage16b/output/stage16b_verdict_table.md` (cfg `d43d87e626`), `stage16c/output/stage16c_verdict_table.md` (cfg `2e0efb4261`), `stage17/output/stage17_capstone_verdict_table.md` (cfg `2694bbf731`, width table and dual-cost break-evens); Phases 4.2–4.4 summary numbers (HUD-mask L1 3/3; dest_color AUC 0.939; 93.1% effective clicks) from `~/memory/topics/byte-world-c-gemini-loop.md` (Arc of results).
- **Section 6 (2D–2H, Phase 3 artifact):** `~/workspace/gemini-loop/stage2d-v4/output/phase2_byteworld_cplus_verdict.md`, `stage2e-v4/output/phase2_stage2e_strict_verdict.md`, `stage2f-v4/output/phase2_stage2f_attribution_verdict.md`, `stage2g-v4/output/phase2_stage2g_stress_verdict.md`, `stage2h-v4/output/phase2_stage2h_binary_verdict.md`, `phase3-v4/output/phase3_v4_artifact_report.md` (cfg `addb9f08dea4`), and `~/workspace/gemini-loop/phase3-v4/gemini_closing_summary.md`.
- **Section 7.1 (v5):** `~/workspace/gemini-loop/stage1-v5/output/run_full.log` (cfg `cbe6c64f3ca1`), `stage2-v5/output/run_full.log` (cfg `99de45b4856a`), `stage3-v5/output/run_full.log` (cfg `e57cfddbbe2a`), `stage4-v5/output/run_full.log` (cfg `6826a78bb571`), and `~/workspace/gemini-loop/stage4-v5/gemini_closing_summary.md`.
- **Section 7.2 (v6):** `~/workspace/gemini-loop/stage1-v6/output/run_full.log` (cfg `9284e0c43342`), `stage2-v6/output/run_full.log` (cfg `e2c68b865cfa`, per-round gap audit), `stage3-v6/output/run_full.log` (cfg `f9a58dd87722`), `stage4-v6/output/run_full.log` (cfg `d656fd9f3a93`), and `~/workspace/gemini-loop/stage4-v6/gemini_closing_summary.md`.
- **Section 7.3 (v7):** `~/workspace/gemini-loop/stage1-v7/output/run_full.log` (cfg `cc1c339e531d`), `stage2-v7/output/run_full.log` (cfg `cbb9bf4f0915`, printed verdict `CHECK`).
- **Section 7.4 (v8):** `~/workspace/gemini-loop/stage1-v8/output/run_full.log` and `~/workspace/gemini-loop/stage1-v8/output/v8_stage1_adversarial_report.md` (cfg `d0a00df8a895`, elapsed 403.30 s; trap audit clock_FP 5/5 both arms, act_corr_caught v8 5 / v7 0, drift_bin 0/5 both; v8−v7 −157.8 [−237.2, −83.7]; v8−oracle +368.2 [+298.2, +443.0]).
- **Sections 1 and 9 (framing):** `~/workspace/user/files/continual_compounding_research_plan_v4.md` (Learning Efficiency Objective; seven rules; Phase 3 open-source artifact specification).
- **Section 8 (failure lessons):** items 2–3 and 9 from `~/memory/topics/byte-world-c-gemini-loop.md` (How the loop runs; Traps that have bitten) and the stage files cited above; items 1, 4–8 from the v5/v6/v7 verdict files and the Stage 49 / Stage 17 break-even audits cited above.

*End of draft.*
