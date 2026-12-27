# Plan v4 update — 2026-12-26 (evening)

A new-file summary of the Dec 26 direction change and the first four
gates run under it. It does not modify any previously published file or
reference. Framing, honestly: these are controlled component tests under
dual-cost accounting (search candidates plus amortized learning cost),
not a claim of emergent continual learning or compounding.

## Direction change

- **ls20 archived at 5/7 levels** (L0–L4 cleared in 13/45/41/43/44
  steps; L5 mapped as period-8 moving pads with two sequential goal
  pads, first pad triggered, second unexplored). No further per-level
  scripts — a stop-loss against hand-built solvers.
- **Plan v4 adopted:** Phase 1 component gates, Phase 2 a Byte-World C+
  structural bridge encoding six ls20 abstractions, Phase 3 a
  publishable release. Seven rules include equal tuning budgets,
  dual-cost accounting, an immutable verifier, prequential scoring, a
  <30s smoke gate, a Zero-Hardcode rule (no level/seed/task constants in
  any agent counted toward a claim), and a 3-question stop-loss.

## The four gates (all Dec 26)

- **Stage 2A — self-curriculum gate: NO_ADVANTAGE, locked.** Frozen BFS
  was best (id_cands 223.5, id_sr 0.8125). Pinned and unpinned
  self-proposed curriculum were numerically identical (259.6;
  pinned−unpinned 0.0 [0.0, 0.0]; pinned−frozen +36.1 [25.2, 47.0]) and
  the motif library never grew past 2. Per the plan's hard exit, the
  verdict was locked and the program advanced rather than tuning
  curriculum heuristics.
- **Stage 2B — recognition net: ADVANTAGE at all three sizes.** Neural
  dual-cost 39.1 / 38.9 / 31.0 (small/med/large, sr ≈ 0.98) vs
  frozen_lex 141.5 and freq_prior_tuned 117.6 — a monotonic scale gain.
  Caveat: the 2A verified-traces file used op-name strings that cannot
  map to 2B's integer op codes, so 2B ran synthetic-only.
- **Stage 2C — cross-shift transfer: holds, weakest under overlap.**
  Trained only on depth ≤3 core ops, evaluated on in-dist d3, true
  depth-4 OOD, and 50%-shifted overlap. In-dist ≈75–80 vs frozen 144.1;
  depth-4 OOD 452–461 vs 518.7 (CIs exclude zero vs both baselines);
  overlap_50 ≈123–126 vs 134.2, with the vs-lex CI including zero at
  the two smaller sizes. Same synthetic-only caveat as 2B.
- **Stage 2D — Phase 2 bridge, zero-hardcode abstraction: ADVANTAGE.**
  From random-policy transitions alone, the learner identified exactly
  the cosmetic byte (mask [7] = ground truth) and searched in the
  abstracted space: OOD-composition cost 596.7 (sr 0.889) vs frozen BFS
  1894.9 (sr 0.056), essentially matching the oracle minimal state
  (628.6). Per-abstraction, the distractor world went from unsolved by
  frozen (2000 cap, sr 0) to 163.7 / sr 1.0; the portal abstraction was
  the one place causal abstraction did not help (126.7 vs 120.0).

## What this does and does not show

Recognition and learned abstraction each beat their frozen baselines
under dual cost, and both transfer to unseen depths/compositions in
these controlled worlds. Self-proposed curriculum, as implemented, did
not. Nothing here yet tests compounding across tasks, retention over a
lifetime, or scale beyond these worlds — those remain the open program
questions.
