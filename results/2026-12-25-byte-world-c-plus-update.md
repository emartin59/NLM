# Byte-World C+ update — 2026-12-25

A new-file summary of the Dec 24–25 direction. It does not modify any
previously published file or reference.

## Biggest hits

- **Selective transfer works; naive transfer hurts.** Stage 5A's naive
  transfer was worse than a cold reset. Stage 5B's selective transfer
  solved 63/64 same-layout tasks vs 12/64 naive, and Stage 5C's ablation
  pinned the effect on invalidating stale pad knowledge while keeping the
  rest of the world model. It held at harder scale in Stage 6A
  (10×10, 3 portals, 3 channels): 0.722 mean solve vs 0.142 cold.
- **Destination-aware planning broke the representation→planner
  bottleneck.** Stage 16B reached 0.325 at 30 lives (+0.103 vs only_pad_inv)
  and 0.487 at 42 lives (+0.078). Stage 16C replicated it on a second seed
  and isolated the mechanism: door_only alone gave almost nothing, while
  dest_moves drove virtually the entire gain. The planner is frozen as
  `dest_only_r25`.
- **Phase 4.1 capstone (Stage 17).** Under the frozen planner,
  `bal_c128_dest_only_r25` was the Pareto champion: 0.352 (247/702) at
  30 lives and 0.513 (360/702) at 42 lives, ahead of c64, c256, the
  shuffled control, and only_pad_inv. c128 matched c256's validation BCE
  (0.054 vs 0.053) at a quarter of the parameters.
- **External transfer, first steps (Phase 4.2).** On ARC-AGI-3 ls20, an
  auto-discovered HUD mask alone took Level 1 clears from 0/3 to 3/3
  (Stage 18D; ~12.3× state compression). On ft09, a zero-prior
  connected-component centroid-click agent cleared Level 1 on all seeds
  and produced the phase's only Level 2 clear (Stages 18K–18P).

## Biggest misses / nulls

- **ls20 Level 2 resisted tabular planning.** Even at 120 lives
  (Stage 18I), neither count-novelty arm cleared Level 2; the Level 1
  state space grew past 400 states without a clear. Single-game tuning
  was stopped in favour of cross-game testing.
- **Faster clicking traded away depth.** Patch-affordance and patch-novelty
  agents reached ft09 Level 1 much faster but lost the Level 2 clear
  (Stages 18N–18P); the slower plain centroid agent kept it.
- **Stage 19A was a clean null.** A self-supervised transition model
  trained only on ls20 Level 0 exactly matched the majority-class
  baseline on held-out Level 0 and zero-shot Level 1
  (real = shuffled = majority; L1 zero-shot accuracy 0.834 for all three).

## Status at writing

Phase 4.1 is closed. Phase 4.2 is closed. Phase 4.3 opened with the
Stage 19A null above; its relay to the next stage was pending a
usage-limit reset at the time of writing, so no verdict beyond the
numbers above is claimed here.
