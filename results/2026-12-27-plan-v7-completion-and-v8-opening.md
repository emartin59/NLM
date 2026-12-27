# Addendum — Plan v7 Completion (v25–v32) and Plan v8 Opening (v33) (2026-12-27)

Addendum to `results/2026-12-27-v11-v24-gpu-cl-addendum.md` (commit `39b804e`). This file is an addition only; no previously published file has been modified.

## Context

Plan v7 (`continual_compounding_research_plan_v7`) organized the GPU continual-learning track into gates G0–G5 on the Byte-World C primitive-op testbed. G0 closed with v24 (see the previous addendum): an explicit remaining-distance Policy+Value lookahead head broke the ~52% zero-shot plateau (F_zs_shift_d5 59.4% vs 45.8% base, +13.6 pp [+10.2, +17.0]). This addendum records the remaining gates, G1–G5 (v25–v32), the plan's completion, and the opening step of Plan v8 (v33).

Conventions as before: 5 seeds, paired bootstrap 95% CIs, FAST smoke gate on local CPU before every full run, all full runs on one Modal T4 (fp16 autocast + GradScaler, SDPA). Regimes: A `in_dist_d3`, C `ood_d4`, D `zs_shift_d4`, E `zs_core_d5`, F `zs_shift_d5`, G `zs_shift_d6`, H `zs_shift_d8`, I `zs_shift_d7`, J `zs_shift_d10`; D–J are zero-shot (never trained on) unless stated. Eval beam width varies by stage (B=48 for v25/v26, B=32 for v27–v33); within-run paired comparisons are the valid ones.

These are evidence about specific continual-learning mechanisms on a synthetic testbed — not a claim of emergent continual learning or general intelligence.

## v25 — G1.1 dynamic head PASSED; G1.2 greedy MDL macros FAILED (cfg `731af9992b9b`, 1385.31s, B=48)

Two matched ~436K arms: `fixed_vocab_pv` vs `mdl_macro_pv` (dynamic embedding-keyed action head + greedy MDL-gated macro invention; final library averaged 24.0 macros).

| Regime | fixed | macro | Δ (pp) |
|---|---:|---:|---:|
| C_ood_d4 | 94.2% | 56.6% | −37.6 |
| F_zs_shift_d5 | 51.2% | 35.2% | −16.0 [−20.2, −12.4] |
| G_zs_shift_d6 | 29.8% | 23.2% | −6.6 [−9.8, −3.4] |
| H_zs_shift_d8 | 18.6% | 14.6% | −4.0 [−7.2, −0.8] |
| J_zs_shift_d10 | 9.4% | 7.4% | −2.0 [−2.8, −1.2] |

Depth compression was real (macro solutions averaged 1.79–1.90× fewer steps), but training on longest-match compressed traces starved the atomic primitives and diluted the policy. **Verdict: the dynamic embedding-keyed head (G1.1) works and is kept; greedy MDL macro admission (G1.2) is closed.**

## v26 — G1.2 fallback (Wake-Sleep) FAILED the same way (cfg `a5cb45e19ffa`, 786.28s, B=48)

Per the plan's fallback, v26 replaced greedy admission with DreamCoder-style Wake-Sleep alternation, a tight macro cap (8.0 macros final), a 50/50 atomic-preservation training mix, and length-normalized macro scoring. The macro arm still lost everywhere: C −33.0 [−38.2, −27.8], F −17.0 [−21.6, −12.4], G −8.0, H −5.6, J −1.2 pp. **Verdict: mixing discrete macro tokens into a flat beam-search softmax dilutes atomic policy mass and poisons value calibration regardless of the admission scheme. The macro branch of G1 is closed as a dead end; G1.1 is kept as the open-vocabulary interface.**

## v27 — G2 learned world model: INVALID as a WM test (untrained-module bug); oracle headroom established (cfg `e8604c30df46`, 263.81s, B=32, 25% probe masking)

`learned_wm_po` collapsed (C 5.2% vs blind 63.0%). Post-run diagnosis, verified against the source: the GRU history cell was invoked only in the evaluation path and never during training, so it ran at random init at eval and scrambled the state representation. The run's valid result is the oracle comparison under identical masking: oracle lookahead beat the blind policy on every regime (C 80.8% vs 63.0%, +17.8; D +18.6; E +14.8; F +9.6; G +7.8 pp), establishing that partial observability leaves large headroom for a *working* learned model.

## v28 — G2 clean retest: learned WM non-destructive, small gains (cfg `d01ac81e2a3a`, 268.31s, B=32, mask 0.25)

With the bug removed (parameter-free EMA belief state instead of the untrained GRU; trained latent transition model T(z,a)→z′ + explicit distance head + ensemble uncertainty penalty + LaCT-style fast-weight adaptation), `learned_wm_ema` matched or beat the blind policy: D +2.8 [+1.2, +4.2], C +2.4 [−3.0, +7.8], E +1.8 [−2.2, +5.0], F −0.8, G −0.2 pp. Oracle remained well ahead (C 79.8%). **Verdict: G2 closed as a viable, non-destructive mechanism; latent rollout error bounds its deep-horizon gains.**

## v29 — G3 cross-domain generality PASSED, ceiling-limited (cfg `15195488bc5b`, 186.03s, B=16)

One universal learner (no domain-specific features; all worlds projected into a shared tensor format) trained sequentially W1 byte transforms → W2 2D gridworld (6×6, wall/wrap physics) → W3 graph/ring rewrites, with balanced replay + function-space KD. Final solve rates: W1 99.4%, W2 100.0%, W3 100.0%. Forgetting after W3: W1 +0.4 [−0.4, +1.2], W2 +0.0 pp. Before being trained on them, the learner already scored 64.2% on W2 and 40.0% on W3 zero-shot. Caveat: from-scratch baselines also reached 100%, so positive forward transfer was not measurable at this difficulty (depth 3). **Verdict: G3 passed on zero forgetting across three structurally unrelated worlds; the transfer question is ceiling-limited, not answered negatively.**

## v30 — G4 gated multi-agent communication PASSED (cfg `446cc7c90ede`, 387.27s, B=32)

Under an OpenSIR-style autonomous difficulty+diversity curriculum, two agents with split observations (each sees half the probes) could exchange a compact 16-dim learned message. `multi_agent_comm` vs matched `solo_half_obs`: C +11.0 [+7.0, +14.6] (83.6% vs full-observation reference 84.0%), E +7.2 [+4.8, +9.4], D +3.4 [+1.8, +4.8], F +2.4 [+0.2, +3.8], G +1.8 [−1.8, +5.4]. **Verdict: G4 passed — the gated communication channel is kept for partial-observability settings; it recovers nearly all of the missing half's information.**

## v31 — G5.1 clean scaling laws: saturation at 436K (cfg `6ae65ebf8416`, 706.99s, B=32)

Three scales of the fixed winning architecture (Policy+Value lookahead + dynamic head), matched data/replay/KD: S 78,337 / M 436,609 / L 2,252,289 params. S→M gave significant gains (C +4.2 [+2.0, +5.8], D +3.8 [+2.2, +5.6]); M→L was null-to-negative on every regime (C −1.8, D −0.6, E +1.4, F +0.6, G −3.2, I −0.4 pp). **Verdict: parameter scaling saturates at ~436K even with the representation fixed — consistent with v11 and v23. Scale_M is locked as the canonical backbone.**

## v32 — G5.2 zero-leakage OOD stress test PASSED — Plan v7 complete (cfg `6fcf7e838fd5`, 223.72s, B=32)

The full stack (437,121 params) vs a blind policy at matched compute, evaluated on four strictly unseen primitives (ops 12–15: xor 0xCC, add 91, rotl2, rotr2 — random, never-trained action embeddings) and deep zero-shot regimes:

| Regime | blind | full stack | Δ (pp) |
|---|---:|---:|---:|
| A_retention_d3 | 98.8% | 99.4% | +0.6 [+0.0, +1.4] |
| C_retention_d4 | 76.0% | 89.8% | +13.8 [+10.4, +17.2] |
| UNSEEN_ops_d4 | 15.0% | 30.6% | +15.6 [+12.6, +18.4] |
| UNSEEN_ops_d5 | 4.4% | 13.4% | +9.0 [+6.0, +11.8] |
| UNSEEN_ops_d6 | 3.0% | 6.4% | +3.4 [+1.6, +5.6] |
| G_zs_shift_d6 | 17.2% | 26.0% | +8.8 [+7.4, +10.2] |
| I_zs_shift_d7 | 8.8% | 15.0% | +6.2 [+4.6, +8.0] |

**Plan v7 final ledger:** G0 value head KEPT · G1.1 dynamic head KEPT · G1.2/G1.3 flat macro mixing CLOSED (dead end) · G2 latent world model KEPT (non-destructive) · G3 cross-domain PASSED (zero forgetting) · G4 communication PASSED · G5 scaling + zero-leakage OOD PASSED. **Plan v7 is complete.**

## v33 — Plan v8.1 opening: test-time primitive induction (cfg `077c743dbf83`, 220.82s, B=32)

Plan v8 attacks the gaps v32 exposed, starting with the unseen-primitive gap: the new ops' embeddings were random and never updated. v33 freezes the 437K backbone and, at test time, calibrates only the 4 new ops' embedding rows from 128 *unlabeled* single-step transitions per op (self-supervised inverse-dynamics / next-state consistency; zero task labels; 0.23s average adaptation time):

| Regime | zero-shot | TTT-induced | Δ (pp) |
|---|---:|---:|---:|
| UNSEEN_ops_d4 | 22.8% | 81.6% | +58.8 [+49.8, +67.8] |
| UNSEEN_ops_d5 | 11.6% | 52.4% | +40.8 [+33.0, +48.6] |
| UNSEEN_ops_d6 | 4.4% | 36.6% | +32.2 [+27.8, +37.2] |
| A_retention_d3 | 99.6% | 98.2% | −1.4 [−3.0, +0.0] |
| C_retention_d4 | 86.6% | 83.4% | −3.2 [−6.0, −0.6] |

The induction nearly closes the unseen-op gap at depth 4 (81.6% vs 83.4% known-op retention). The small retention tax is attributed to norm growth in the adapted embeddings crowding the shared softmax; v34 (Plan v8.2, in progress) tests norm-matched adaptation and an exploration-budget sweep (16/32/128 transitions per op).
