# Addendum — v11–v24 GPU Continual-Learning Track (2026-12-27)

Addendum to `results/2026-12-26-v9-v10-gpu-cl-addendum.md` (commit `ca65ccc`), which covers the first two stages (v9, v10) of this track. This file is an addition only; no previously published file has been modified.

## Context

This addendum continues the GPU continual-learning track opened in the v9–v10 addendum: controlled component tests on the Byte-World C primitive-op testbed (12 ops), run under the program's standing rules — equal tuning, dual-cost accounting, paired bootstrap 95% CIs across 5 seeds, FAST smoke gate on local CPU before every full GPU run. All full runs below are on one Modal T4 (fp16 autocast + GradScaler, SDPA attention) unless the report states otherwise.

The task family evolves across the arc. v11–v16 use the sequential 3-phase shift of v9/v10 (Phase A `in_dist_d3` → Phase B `overlap_50` → Phase C `ood_d4`) and measure ranking quality by `candidates_evaluated` — the number of candidate programs checked before the model's ordering finds the correct one (lower is better; speedups are vs. a frozen lexicographic order). v17 replaces whole-program ranking with a recursive state-stepping policy, and from v18 onward the metric is verified beam-search solve rate on held-out regimes of increasing depth: A `in_dist_d3` (pool 422), B `overlap_50` (422), C `ood_d4` (3,070), D `zs_shift_d4` (3,070), E `zs_core_d5` (22,334), F `zs_shift_d5` (22,334), G `zs_shift_d6` (162,478), I `zs_shift_d7` (1,182,014). Regimes D–I are zero-shot: never trained on.

These are evidence about specific continual-learning mechanisms on a synthetic byte-op testbed — not a claim of emergent continual learning or general intelligence.

## v11 — 3-size scale curve & dual-cost payback (`unlooped_replay_only`)

FULL_CUDA, cfg `76ceb73f6fe1`, elapsed 193.67s, 5 seeds, peak VRAM 204.9 MB.

| Size | Params | Forget A | ZS C | Final Rec@4 | Phase C cands | Speedup vs lex | Break-even N* |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S_250K` | 226,572 | +0.008 | 0.371 | 0.541 | 1060.5 | 1.50x | 18.9 |
| `M_1M` | 1,192,524 | −0.001 | 0.379 | 0.552 | 1037.2 | 1.51x | 23.4 |
| `L_4M` | 4,120,972 | +0.018 | 0.377 | 0.548 | 1014.4 | 1.55x | 31.1 |

Paired CIs: `M_1M − S_250K` (Final Rec@4) +0.0112 [+0.0003, +0.0215]; `L_4M − M_1M` −0.0042 [−0.0166, +0.0088]; `L_4M − S_250K` (Phase C cands) −46.0 [−128.7, +22.2]. A tuned frequency-prior baseline was *worse* than lexicographic order on Phase C (1572.1 cands vs 1548.8, 0.99x).

**Verdict: scale is essentially flat.** The smallest model (226K params) captures nearly the whole win and pays back fastest (break-even N* 18.9 tasks); forgetting is ≈ 0 at all sizes. Bigger is not better on this testbed.

## v12 — Ordered / autoregressive vs bag-of-ops ranking

FULL_CUDA, cfg `8988dcedbfa3`, elapsed 214.90s, 5 seeds, peak VRAM 50.0 MB.

| Arm | Params | Phase C cands | Mean speedup | N* (C) |
|---|---:|---:|---:|---:|
| `bag_of_ops` | 400,396 | 1156.6 | 1.38x | 37.3 |
| `pos_slot` | 405,040 | 1224.3 | 1.33x | 37.1 |
| `ar_decoder` | 501,132 | 693.9 | 2.34x | 20.2 |

Paired CIs on Phase C cands: `ar_decoder − bag_of_ops` −462.8 [−613.3, −223.4]; `pos_slot − bag_of_ops` +67.6 [−42.0, +177.3] (crosses zero).

**Verdict: win for conditional sequence structure.** A chain-rule autoregressive decoder breaks the ~1.5x ceiling (Phase C 693.9 vs 1156.6 cands). Per-position marginals (`pos_slot`) are a null — the active ingredient is conditioning on the prefix, not position information.

## v13 — Cross-attention / Transformer AR decoders

FULL_CUDA, cfg `9ce44f117357`, elapsed 382.58s, 5 seeds, peak VRAM 68.2 MB.

| Arm | Params | Phase C cands (spd) | ZS D cands (spd) | Mean ABC spd | Score ms/task |
|---|---:|---:|---:|---:|---:|
| `ar_gru_mean` | 501,132 | 753.5 (2.14x) | 1265.0 (1.20x) | 2.32x | 1.77 |
| `ar_gru_xattn` | 567,692 | 892.2 (1.76x) | 1307.2 (1.16x) | 2.05x | 2.49 |
| `ar_tf_xattn` | 800,908 | 964.9 (1.62x) | 1355.1 (1.12x) | 1.64x | 13.21 |

Paired CIs on Phase C cands: `ar_gru_xattn − ar_gru_mean` +138.6 [+45.0, +248.2]; `ar_tf_xattn − ar_gru_mean` +211.4 [+96.1, +341.3] — both significantly *worse* than the mean-pooled GRU anchor.

**Verdict: clean negative.** Cross-attention and full Transformer decoders lose to the simple mean-pooled GRU on ranking quality, and the Transformer arm is 7.5x slower to score. Retention and ranking quality decouple here (the Transformer arm had the best forgetting numbers and the worst ranking).

## v14 — Raw bit-vectors & multi-task AR

FULL_CUDA, cfg `2908987c3939`, elapsed 299.92s, 5 seeds, peak VRAM 50.5 MB.

| Arm | Phase C cands (spd) | ZS D cands (spd) | Mean ABC spd | Forget op0 A |
|---|---:|---:|---:|---:|
| `ar_gru_scalar` | 788.2 (2.00x) | 1285.2 (1.19x) | 2.26x | −0.017 |
| `ar_gru_bitvec` | 505.3 (3.24x) | 1342.9 (1.15x) | 4.45x | −0.138 |
| `ar_gru_bitvec_mtl` | 424.8 (3.80x) | 1414.4 (1.08x) | 4.74x | −0.119 |

Paired CIs on Phase C cands: `bitvec − scalar` −282.9 [−397.5, −200.6]; `bitvec_mtl − scalar` −363.4 [−446.4, −280.5]. On ZS D, `bitvec_mtl − scalar` is +129.2 [+36.4, +209.7] — significantly worse.

**Verdict: win with a real cost.** Bit-level observability is the biggest ranking jump since the AR head (Phase C 3.80x), and per-step accuracy rises at every position. But the bit-vector arms forget far more (op0 −0.138/−0.119 vs scalar −0.017), an auxiliary bag loss does not protect retention, and zero-shot D does not improve.

## v15 — Retention fix: balanced replay + KD vs L2 anchor

FULL_CUDA, cfg `6be987defa45`, elapsed 270.30s, 5 seeds, peak VRAM 60.8 MB.

| Arm | Forget op0/exact A | dCands A | Phase C cands (spd) | Mean ABC spd |
|---|---:|---:|---:|---:|
| `bitvec_mtl_base` | −0.115 / −0.089 | +24.9 | 505.1 (3.10x) | 4.20x |
| `bitvec_mtl_bal_l2` | −0.055 / −0.075 | +14.7 | 856.7 (1.82x) | 2.87x |
| `bitvec_mtl_bal_kd` | −0.008 / +0.002 | +0.2 | 629.4 (2.62x) | 4.92x |

Paired CIs: `bal_kd − base` on forget_op0_A +0.107 [+0.091, +0.121]; `bal_kd − base` on Phase C cands +124.3 [+8.9, +245.1] (a real but moderate tax); `bal_kd − bal_l2` on Phase C cands −227.3 [−370.1, −75.9].

**Verdict: function-space distillation is the retention mechanism.** Knowledge distillation on replayed distributions (T=2.0, λ=1.0, balanced replay 0.50) essentially eliminates Phase A forgetting (−0.008/+0.002) at a moderate Phase C cost. The L2 weight anchor repeats its v9/v10 failure pattern — retention bought by crippling plasticity (Phase C 856.7, 1.82x). Weight-space anchoring is now twice-refuted on this testbed.

## v16 — KD Pareto knee, bag-loss tax, basis-masked ZS D

FULL_CUDA, cfg `373aa3c949ec`, elapsed 278.00s, 5 seeds, peak VRAM 59.2 MB.

| Arm | Forget op0/exact A | dCands A | Phase C (spd) | ZS D raw (spd) | Mean ABC |
|---|---:|---:|---:|---:|---:|
| `bal_kd_100` | −0.024 / −0.008 | −3.1 | 558.3 (2.82x) | 1346.8 (1.13x) | 6.14x |
| `bal_kd_025` | −0.041 / −0.022 | +8.7 | 548.3 (2.88x) | 1393.0 (1.09x) | 4.78x |
| `bal_kd_025_nobag` | −0.068 / −0.034 | +7.3 | 607.7 (2.63x) | 1375.6 (1.11x) | 4.98x |

Paired CIs: `bal_kd_025 − bal_kd_100` on Phase C cands −10.0 [−103.6, +86.7] (no difference); on dCands A +11.8 [+1.4, +22.3] (λ=1.0 retains strictly better). Masking the ZS D softmax to the known op basis changes nothing: `bal_kd_100` ZS D mask − raw +9.6 [−2.8, +22.5].

**Verdict: no Pareto knee, and a hypothesis refuted.** λ_kd = 1.0 dominates 0.25 (equal on Phase C, better retention, best mean ABC 6.14x). Removing the bag loss is a null on ZS D. The basis-leak explanation of the ZS D failure is refuted — masking to the known basis does not help, so the composition failure is a genuine representation failure. Champion configuration after v16: bit-vector inputs + multi-task bag head + balanced replay 0.50 + KD λ=1.0.

## v17 — Recursive state-stepping policy vs static AR champion

FULL_CUDA, cfg `bc8f7b8199fe`, elapsed 315.25s, 5 seeds, peak VRAM 101.4 MB.

| Arm | Params | Phase C (spd) | ZS D (spd) | Mean ABCD | dCands A | N* (C) |
|---|---:|---:|---:|---:|---:|---:|
| `bal_kd_100` | 505,752 | 658.0 (2.37x) | 1460.3 (1.05x) | 4.36x | −4.3 | 22.2 |
| `step_exec_kd` | 403,468 | 27.2 (66.07x) | 167.2 (9.41x) | 39.80x | −2.9 | 7.6 |
| `step_exec_nokd` | 403,468 | 55.6 (29.42x) | 162.1 (10.20x) | 26.85x | −2.0 | 6.6 |

Paired CIs: `step_exec_kd − bal_kd_100` on ZS D −1293.1 [−1389.3, −1192.2]; on Phase C cands −630.9 [−675.1, −584.0]. `step_exec_nokd − step_exec_kd` on ZS D −5.1 [−55.7, +41.2] (a tie).

**Verdict: the composition wall breaks.** Instead of ranking whole programs, the step policy predicts the next op from the *current executed state*, decomposing every task into depth-1 subproblems. Phase C drops to 27.2 candidates (66.07x) and zero-shot D to 167.2 (9.41x, from 1.05x). The no-KD arm ties the KD arm on ZS D and retention — depth-invariant step sharing itself is doing the continual-learning work; KD only sharpens Phase C. Cost: scoring is slower per task (18.6 ms vs 1.7 ms), and exact unguided generation is still rare (0.045/0.012) — the win is ranking-guided search, not free generation.

## v18 — Zero-enumeration beam synthesis to depth 5

FULL_CUDA, cfg `2a13cbb628e5`, elapsed 264.35s, 5 seeds, peak VRAM 101.4 MB. The v17 `step_exec_kd` policy (403,468 params) drives beam search (B ∈ {8, 16, 32, 64}) with zero enumeration of the candidate pool; only beam survivors are verified.

Verified solve rates at B=64: A 100.0%, B 94.4%, C `ood_d4` 91.6%, D `zs_shift_d4` 75.2%, E `zs_core_d5` 56.7%, F `zs_shift_d5` 45.8% [40.9, 50.6]. On F the beam verifies ~37 of 22,334 programs per task (0.29% of the random budget, lift 159.8x). Wall time stays at 8.91–18.24 ms/task across all regimes, and solve rate scales smoothly with beam width with no saturation at B=64.

**Verdict: win — the system is now a synthesizer, not a ranker.** Beam search on the step policy solves a double zero-shot regime (unseen op set × unseen depth 5, F) at 45.8% while checking a tiny fraction of the pool, and the exponential scoring bottleneck of the ranking era is gone.

## v19 — Zero-label self-improvement loop

FULL_CUDA, cfg `8b8632a8fc5f`, elapsed 315.12s, 5 seeds, peak VRAM 101.4 MB, B=64. The policy harvests verified solutions from 512 unlabeled F tasks (no ground-truth labels) and trains on its own verified traces for two rounds.

Harvest: R1 45.3% (232.0/512 solved), R2 45.0% (230.6/512) — flat across rounds, no compounding. Held-out changes at R2 vs R0: F +3.3 pp [−0.6, +8.0] (crosses zero), G +2.5 [+0.0, +4.2], but C retention −5.6 pp [−6.7, −3.9] (significant) and D −3.0 pp.

**Verdict: negative as configured.** The loop works mechanically — it finds and verifies its own training data — but the trade is bad: small, partly non-significant gains on the harvested regime paid for with significant forgetting elsewhere. A narrow solved-only harvest distribution plus a drifting (self-updating) teacher are the diagnosed causes, tested in v20.

## v20 — Anchored symmetric self-play ablation

FULL_CUDA, cfg `a01b91fc4df3`, elapsed 944.45s, 5 seeds, peak VRAM 166.4 MB, B=64. Three arms start from identical R0 checkpoints: `narrow_f_drift` (the v19 recipe), `sym_anchored` (symmetric harvest across D/E/F, teacher fixed at R0, replay ratio 1.50, lr 2.5e-4, 2 epochs), and `sym_anchored_hard` (plus hard-winner rank weighting).

`sym_anchored` at R2 vs R0 improves or holds every regime: A +0.0, B +0.8, C +1.7, D +1.7, E +1.6, F +4.5 pp [+3.4, +5.3], G +2.0 [+0.5, +3.9]. `narrow_f_drift` reproduces the v19 failure in-run (C −3.6, F −0.2). Hard-winner weighting is a wash (`F_hard_vs_sym` −1.6 pp [−3.3, +0.3]) and was dropped.

**Verdict: win — the retention tax is eliminated.** Anchoring the teacher and harvesting symmetrically turns self-improvement from a negative trade into gains on every regime with no retention cost.

## v21 — 6-round trajectory & depth-6 frontier curriculum

FULL_CUDA, cfg `ac7fc3940dd3`, elapsed 913.75s, 5 seeds, peak VRAM 166.4 MB, B=64. The v20 anchored recipe runs 6 rounds, in two arms: harvest capped at depth 5 (`d5`) vs a depth-6 curriculum (`d6curr`).

Retention never breaks (A +0.0 and C +0.0 at R6 for the d5 arm), but gains saturate by rounds 2–4. At R6, d5 arm vs R0: F +2.8 pp [+0.0, +5.4], G +3.2 [+0.4, +6.8], I `zs_shift_d7` +3.4 [+1.6, +4.8] — depth-7 solve rises from 14.8% to ~19% even though the d5 arm never harvests deeper than depth 5. Harvest F solve rate keeps climbing (45.0% → 50.8%) while held-out gains flatten. The d6-curriculum arm beats the d5 arm only on I (+1.0 pp [+0.4, +1.6]) and is worse on F/G.

**Verdict: durability confirmed, returns saturate.** The anchored recipe is stable over 6 rounds, but more rounds of the same harvest stop buying held-out improvement — the first clear sign of the plateau that v22–v23 characterize.

## v22 — 3x harvest volume & gated teacher promotion

FULL_CUDA, cfg `90151a8d3f24`, elapsed 1353.75s, 5 seeds, peak VRAM 166.4 MB, B=64. Gate promotions fired in 2/5 seeds.

At R4, `anchor_3x` vs R0: F +4.8, E +4.6, D +3.6, G +2.8, I +6.2 pp (I: 16.2% → 22.4%); retention is perfect in all arms (A +0.0, C −0.0 to +0.8). But the two candidate explanations for the plateau both fail: 3x volume vs 1x on F is +1.4 pp [−0.6, +3.0] (crosses zero), and gated teacher promotion vs plain 3x is −1.2 pp [−3.2, +0.8] (a wash).

**Verdict: null on both levers.** Neither harvest volume nor a frozen teacher is the binding constraint on the plateau.

## v23 — Capacity scaling & B=192 distillation

FULL_CUDA, cfg `23b846862a00`, elapsed 852.95s, 5 seeds, peak VRAM 414.9 MB.

Capacity: a 4x larger step policy (403,468 → 2,120,460 params) is *worse* — F at R0 −4.6 pp [−8.6, −0.4] vs the small policy, and −5.8 pp [−8.8, −2.2] at R2; its harvest F solve rate slides 46.8% → 45.0%. Search width: harvesting at B=192 finds far more verified solutions (harvest F-SR 63.0% vs 48.1% at B=64), but distilling those traces into the B=64 policy transfers nothing — F −0.4 pp [−2.4, +1.6], G +0.8, I −1.0, all null. The plain small-policy arm reproduces the standard gains (F 49.2% → 52.2%, I 16.6% → 20.2%).

**Verdict: both levers fail — negative on capacity, null on search width.** The ~52% F plateau has now survived four independent attacks (harvest volume, teacher promotion, policy capacity, harvest search width). The constraint is representational: the wider beam finds solutions whose step patterns the blind policy cannot absorb.

## v24 — Rich bit-relations & Policy+Value lookahead

FULL_CUDA, cfg `038484a84c71`, elapsed 953.65s, 5 seeds, peak VRAM 165.8 MB, B=64. Three matched-scale arms (~403K params), each run through R0 + 2 rounds of anchored symmetric self-play with zero labels on D/E/F/G/I:

1. `base_policy` (403,468): the v23 blind step policy on the 32-dim `[x, y, x^y, y−x]` input.
2. `rich_rel_policy` (406,540): adds general algebraic / rotation-invariant relation channels (56-dim input; no hardcoded op IDs or masks).
3. `policy_value_lookahead` (403,597): the base 32-dim input plus a value head predicting expected remaining depth; beam candidates are ranked by `log P(op) − α·V(next state)` with exact 1-step lookahead.

Solve rates at R2 (B=64): on F, base 45.8%, rich 48.2%, lookahead 59.4%; on G, 29.0% / 28.4% / 39.0%; on I, 19.6% / 17.6% / 23.8%. Paired CIs at R2, lookahead − base: F +13.6 pp [+10.2, +17.0], G +10.0 [+6.0, +13.8], E +12.6 [+8.0, +17.0], C +9.2 [+6.6, +11.4], I +4.2 [+1.4, +6.6] — every regime's CI excludes zero. Rich relations − base: F +2.4 pp [−0.8, +5.8], G −0.6, I −2.0 — null. Harvest F-SR also separates: lookahead R1 59.8% / R2 55.5% vs base 45.8% / 46.9%.

**Verdict: the value head breaks the plateau; richer input features do not.** A learned estimate of remaining distance, used in 1-step lookahead, lifts every regime at once — the first lever in five stages to move F decisively. Hand-designed richer input relations are a null.

## Synthesis — the v9→v24 arc

Four findings carry the arc:

1. **Retention is a function-space problem.** Reservoir replay (v9/v10) and then knowledge distillation on replayed distributions (v15/v16) take forgetting to ≈ 0 and keep it there through every later stage, including 6 rounds of self-training (v21) and all v22–v24 arms. Weight-space anchoring (L2) failed twice, in two different architectures, both times by trading away plasticity.
2. **Representation and decomposition beat scale and attention.** Model size is flat from 250K to 4M params (v11) and actively harmful at 4x in the step-policy era (v23); cross-attention loses to mean pooling (v13). The two big jumps came from what the model can see and how the task is factored: bit-level inputs (v14) and, decisively, predicting the next op from the executed state (v17), which converted a ranker into a beam-search synthesizer with verified double zero-shot solves (v18).
3. **Self-improvement works, then plateaus representationally.** Anchored symmetric self-play (v20) produces real, retention-free gains from zero labels — but they saturate by rounds 2–4 (v21), and the ~52% F plateau survives 3x harvest volume, gated teacher promotion (v22), 4x capacity, and 3x harvest search width (v23). Wider search demonstrably *finds* the missing solutions (63.0% harvest reach); the policy cannot absorb them.
4. **A value signal breaks the plateau.** v24's Policy+Value lookahead — same policy, same input, plus a learned remaining-depth estimate used in search — gains +13.6 pp on F [+10.2, +17.0] and improves every regime simultaneously, while richer hand-designed input features gain nothing. The bottleneck was not what the policy sees, but that blind likelihood ranking has no notion of distance-to-goal.

## What is claimed / not claimed

Claimed: on this testbed, (a) replay + function-space distillation is an effective, mechanism-isolated defense against catastrophic forgetting across sequential task shifts and self-training rounds; (b) recursive state-stepping with beam search synthesizes verified solutions in zero-shot regimes (unseen op sets, unseen depths) at a small fraction of the enumeration budget; (c) anchored symmetric self-play yields retention-free self-improvement that saturates at a representational plateau; (d) a learned value head with 1-step lookahead breaks that plateau where capacity, data volume, teacher promotion, search width, and richer input features did not. Not claimed: emergent or general continual learning, or general intelligence; every result here is a controlled component measurement on a synthetic byte-op testbed with tuned baselines and dual-cost accounting, in line with the framing of the Phase 3 artifact and the v9–v10 addendum.

## Provenance

- v11: script `v11_gpu_scale_payback.py`, report cfg `76ceb73f6fe1` (Modal T4, 2026-12-27).
- v12: script `v12_gpu_seq_vs_bag.py`, report cfg `8988dcedbfa3` (Modal T4, 2026-12-27).
- v13: script `v13_gpu_ar_xattn.py`, report cfg `9ce44f117357` (Modal T4, 2026-12-27).
- v14: script `v14_gpu_bitvec_mtl.py`, report cfg `2908987c3939` (Modal T4, 2026-12-27).
- v15: script `v15_gpu_bitvec_retention.py`, report cfg `6be987defa45` (Modal T4, 2026-12-27).
- v16: script `v16_gpu_kd_pareto.py`, report cfg `373aa3c949ec` (Modal T4, 2026-12-27).
- v17: script `v17_gpu_step_exec.py`, report cfg `bc8f7b8199fe` (Modal T4, 2026-12-27).
- v18: script `v18_gpu_beam_d5.py`, report cfg `2a13cbb628e5` (Modal T4, 2026-12-27).
- v19: script `v19_gpu_self_improve_loop_d6.py`, report cfg `8b8632a8fc5f` (Modal T4, 2026-12-27).
- v20: script `v20_gpu_anchored_selfplay.py`, report cfg `a01b91fc4df3` (Modal T4, 2026-12-27).
- v21: script `v21_gpu_multirnd_selfplay.py`, report cfg `ac7fc3940dd3` (Modal T4, 2026-12-27).
- v22: script `v22_gpu_gated_anchor_vol.py`, report cfg `90151a8d3f24` (Modal T4, 2026-12-27).
- v23: script `v23_gpu_step_scale_and_b192_distill.py`, report cfg `23b846862a00` (Modal T4, 2026-12-27).
- v24: script `v24_gpu_rep_and_lookahead_d7.py`, report cfg `038484a84c71` (Modal T4, 2026-12-27).
- All runs: FAST smoke gate passed on local CPU before the full GPU run; 5 seeds; paired bootstrap CIs with n_boot=2000.
