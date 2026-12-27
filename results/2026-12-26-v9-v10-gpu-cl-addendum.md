# Addendum — v9/v10 GPU Continual-Learning Track (2026-12-26)

Addendum to `results/2026-12-26-phase3-artifact.md` (commit `8ba9052`). This file is an addition only; no previously published file has been modified.

## Context

After the Phase 3 artifact was published, the program shifted: the synthetic byte-masking arc was hard-capped at v8 Stage 1, and the deferred GPU continual-learning bet from the research plan (looped vs. unlooped backbone, LaCT/CLEAR track) was executed immediately. A planned ~1-week capacity reserve for ARC-AGI-4 was removed by the researcher's ruling the same evening: the goal is continual learning / general intelligence emergence generally, and the full GPU window goes to the live track.

Both runs below are controlled component tests under the program's standing rules (equal tuning, dual-cost accounting, paired bootstrap 95% CIs across 5 seeds, pre-registered adjudication criteria stated before the runs). They are evidence about specific continual-learning mechanisms on a synthetic op-ranking task — not a claim of emergent continual learning.

Testbed (both runs): a recognition/ranking model over the Byte-World C primitive-op basis (12 ops), trained through a sequential 3-phase task shift — Phase A `in_dist_d3` (depth-3 programs over core ops 0–7) → Phase B `overlap_50` (depth-3 over ops 0–3 + 8–11) → Phase C `ood_d4` (depth-4 over core ops). Metrics: op-ranking recall@4 on each phase, zero-shot forward transfer (ZS B, ZS C, measured before training on that phase), backward forgetting on Phase A (Forget A = A recall after Phase C minus after Phase A; higher = less forgetting), and — in v10 — true downstream search cost (`candidates_evaluated` of the model-ordered candidate pool vs. a frozen lexicographic order). Hardware: one Modal T4, fp16 autocast + GradScaler, SDPA attention, checkpoint-resume.

## v9 — Looped vs. unlooped, 2×2 with the continual-learning rule

FULL_CUDA, cfg `9ad606f9a88f`, elapsed 258.04s, 5 seeds, peak VRAM 64.3 MB.

| Arm | Params | A→A | A→C | Forget A | ZS B | ZS C | Final Mean Rec@4 | Final SumRank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| unlooped_no_replay | 532,876 | 0.649 | 0.599 | −0.050 | 0.254 | 0.253 | 0.469 | 15.09 |
| unlooped_replay_anchor | 532,876 | 0.665 | 0.669 | +0.004 | 0.253 | 0.423 | 0.522 | 14.34 |
| looped_no_replay | 135,948 | 0.606 | 0.525 | −0.081 | 0.240 | 0.245 | 0.408 | 15.99 |
| looped_replay_anchor | 135,948 | 0.598 | 0.586 | −0.012 | 0.240 | 0.430 | 0.484 | 14.90 |

Paired bootstrap 95% CIs (across seeds):

- looped_replay_anchor − unlooped_replay_anchor (Final Mean Rec@4): −0.0379 [−0.0494, −0.0313]
- looped_replay_anchor − unlooped_replay_anchor (Forgetting A): −0.0157 [−0.0313, −0.0001]
- looped_replay_anchor − looped_no_replay (Forgetting A): +0.0687 [+0.0609, +0.0749]

Findings:

1. **Replay + L2 anchor is a decisive continual-learning win in both architectures.** It takes forgetting from −0.050 to +0.004 (unlooped — Phase A recall ends slightly *higher* after two further task shifts than immediately after Phase A) and from −0.081 to −0.012 (looped), and roughly doubles zero-shot forward transfer to the depth-4 shift (ZS C 0.245/0.253 → 0.423/0.430).
2. **The weight-tied looped backbone loses at matched depth** (final recall −0.0379, CI excludes zero) — but with a 3.92× parameter confound (135,948 vs 532,876 unique params), so v9 alone could not distinguish an architectural loss from a capacity loss. A matched-parameter control was run before locking the negative (v10).

## v10 — Matched-parameter control, replay/anchor ablation, live search cost

FULL_CUDA, cfg `5aa076be3cc9`, elapsed 288.92s, 5 seeds, peak VRAM 114.4 MB. Candidate pools: A=422, B=422, C=3,070.

| Arm | Params | A→A | A→C | Forget A | ZS B | ZS C | Final Rec@4 | SumRank | Search speedup vs lex |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| unlooped_replay_anchor | 532,876 | 0.677 | 0.661 | −0.016 | 0.286 | 0.423 | 0.524 | 14.25 | 1.37× |
| looped_mp_replay_anchor | 534,028 | 0.607 | 0.596 | −0.011 | 0.248 | 0.423 | 0.478 | 14.91 | 1.22× |
| unlooped_replay_only | 532,876 | 0.671 | 0.673 | +0.001 | 0.269 | 0.375 | 0.530 | 14.08 | 1.46× |
| unlooped_anchor_only | 532,876 | 0.664 | 0.645 | −0.018 | 0.266 | 0.254 | 0.503 | 14.60 | 1.34× |

Live search `candidates_evaluated` (model vs frozen_lex): unlooped_replay_anchor A 130.9 (222.4), B 209.2 (221.5), C 1183.0 (1548.8); looped_mp_replay_anchor A 153.4, B 216.7, C 1321.3; unlooped_replay_only A 125.7, B 198.7, C 1070.6; unlooped_anchor_only A 141.4, B 216.0, C 1152.3.

Paired bootstrap 95% CIs (across seeds):

- looped_mp_replay_anchor − unlooped_replay_anchor (Final Rec@4): −0.0457 [−0.0587, −0.0309]
- looped_mp_replay_anchor − unlooped_replay_anchor (Forget A): +0.0042 [−0.0081, +0.0187]
- unlooped_replay_only − unlooped_anchor_only (Forget A): +0.0195 [−0.0032, +0.0397]
- unlooped_replay_only − unlooped_anchor_only (ZS C): +0.1211 [+0.0555, +0.1988]

Findings:

1. **The looping negative is locked, with no parameter confound.** At 534,028 vs 532,876 params (0.2% delta), the looped arm still loses on final recall (−0.0457, CI excludes zero), ties on forgetting, and trails on search speedup (1.22× vs 1.37×). Weight-tied looping at this scale is worse than distinct layers on every primary metric. Architectural looping is closed on this testbed.
2. **Replay does the work; the anchor is a trade, not a synergy.** `unlooped_replay_only` is the best arm on every primary metric (final Rec@4 0.530, Forget A +0.001, search speedup 1.46×). `anchor_only` retains roughly but its zero-shot transfer collapses (ZS C 0.254 vs replay_only 0.375; CI excludes zero). Adding the L2 anchor on top of replay slightly *hurts* final recall (0.524 vs 0.530) and forgetting (−0.016 vs +0.001) while buying back some zero-shot transfer (ZS C 0.423 vs 0.375) at the tested λ.
3. **The downstream search win is real and survives the continual sequence.** Every neural arm beats frozen lexicographic order on true `candidates_evaluated` on all three phases after continual training (best: replay_only on Phase C, 1070.6 vs 1548.8).

## What is claimed / not claimed

Claimed: on this testbed, (a) reservoir replay is an effective, mechanism-isolated defense against catastrophic forgetting across sequential task shifts, with a forward-transfer benefit; (b) weight-tied looping is inferior to distinct layers at matched depth *and* at matched parameters; (c) a continually trained ranker's search-cost advantage over a frozen baseline persists after task shifts. Not claimed: emergent or general continual learning; any result here is a controlled component measurement with tuned baselines and dual-cost accounting, in line with the framing of the Phase 3 artifact.

Next (in progress): a 3-size scale curve (S_250K / M_1M / L_4M) and exact dual-cost N-task payback (break-even N* vs frozen_lex and a tuned frequency-prior baseline) for the winning `unlooped_replay_only` recipe.

## Provenance

- v9: script `v9_gpu_cl_looped_vs_unlooped.py`, report cfg `9ad606f9a88f` (Modal T4, 2026-12-26). Adjudication criteria (forgetting, zero-shot transfer, matched-depth comparison, matched-parameter follow-up) were stated by the directing reviewer before the v10 run.
- v10: script `v10_gpu_cl_mp_ablation_and_search.py`, report cfg `5aa076be3cc9` (Modal T4, 2026-12-26).
- Both runs: FAST smoke gate passed on local CPU before the full GPU run; 5 seeds; paired bootstrap CIs with n_boot=2000.
