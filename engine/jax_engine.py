"""JAX port of the NLM proto-language ecology engine.

Mirrors the semantics of the canonical NumPy engine (notebook_next_1N.py)
for the two production worlds:

  * simple sparse world (64x64, 32 patches, small food only, pop 72,
    vocab4 single-token messages, comm radius 3 Manhattan, 48 steps)
  * fast-predator v2 world (same world + predator: speed 2 king-steps
    retargeting to nearest living agent, catch Chebyshev <= 1 after the
    full move, detection bit = Chebyshev <= 2), as EcoConfig.predator.
  * decoy world (1T addition, EcoConfig.decoy; requires predator):
    a second entity that pursues exactly like the predator (same
    movement, drawn immediately after the predator at lifetime start)
    but NEVER catches — it passes through agents harmlessly. Sensed
    via bit 9 (Chebyshev <= 2), the slot that is inert in the other
    worlds, mirroring NumPy 1L (DECOY_BIT=9, PREDATOR_BIT=10); the
    sensorium stays 2048 states, so genomes/banks are compatible.
    Eval gains joint-context counters (predator-only / decoy-only /
    both / neither emission) for per-stimulus specificity.

Same genome structure (base_action priors over 2048 sensory states,
encoder over 2048 states x 4 discovery buckets, inherited decoder
q[token, bearing_bin, action] with Gaussian mutation), same TD lifetime
learning (q_base table reset per lifetime; decoder working copy refined
in-lifetime, never written back), same fitness (0O's own_fitness_term),
same fitness-proportionate (roulette) selection with ~2% elites placed
in the first slots, offspring spawn at parent +/- 2, ~2% immigrants.

Vectorization: batch over cultures AND agents everywhere; lax.scan over
the 48 lifetime ticks; the generation loop is a Python loop over jitted
per-generation steps (compilation reuse, negligible host overhead).

NOT bit-identical to the NumPy engine (JAX PRNG streams differ, float32
throughout, fitness probabilities in float32 instead of float64).
Acceptance is STATISTICAL equivalence - see jax_validation.md.

Deviations / omissions vs the full NumPy harness (documented in
jax_validation.md): baseline manipulation only (no murder/sexual/prey/
coop/compete arms), no big food (disabled in both production worlds),
no dark world, no oracle, no trajectory probes / checkpoints / deep
dispersion-burstiness instrumentation. Metric hooks provided: paired
eval under on / scramble / silence / fresh_on / shifted_on /
shifted_silence (2 replicates), MI from the (obs, code) joint
histogram (identical estimator), small-food specificity, predator
(alarm) specificity, receiver-flight rates, receiver-count avoidance
ratio, token usage, protocol classification (exact 0Y/1B rule chain).

Spaghetti-probe worlds (2026-10-14, Suites 2K/2L/2M; every flag
defaults OFF and every added code path is guarded by its flag,
so production worlds keep identical graphs and RNG streams):
  * eavesdrop (EcoConfig.eavesdrop; requires predator): the
    predator homes on recent emissions — a living agent that
    emitted this tick or EAVESDROP_MEMORY ticks ago and is
    within EAVESDROP_RADIUS (Chebyshev) outranks every
    non-emitter as the pursuit target (nearest heard emitter
    wins); otherwise production pursuit. Lifetime counters
    record target choice vs the recent-emitter base rate and
    kills by victim recency (the suite's manipulation check).
  * larder (EcoConfig.larder): fertility food is replaced by
    LARDER_PATCHES ephemeral rich patches (world-patch disks,
    LARDER_WINDOW ticks each, then respawn at fresh random
    centers); food exists only inside live patches. Counters
    record spawn privacy (fraction of the living population
    within LARDER_SENSE_RADIUS of a spawning patch), patch
    turnover and the patch share of all harvests.
  * predator_b (EcoConfig.predator_b; requires predator +
    decoy): a second lethal predator species sensed on bit 11
    (PREDATOR_B_BIT), which widens the sensorium to 4096
    states (EcoConfig.sensory_states; default 2048 — every
    shape in the engine/harness derives from it). 2M genomes
    are therefore NOT byte-compatible with 2048-state banks;
    the 2M bank is its own rolling generation. Joint-context
    counters (A-only / B-only / decoy-only / none) support
    the differentiated-signaling screen.
  * graded alarm (EcoConfig.predator_slow; requires predator,
    forbids decoy / predator_b / eavesdrop): a second, SLOW
    predator (speed PREDATOR_SLOW_SPEED = 1) co-present with the
    production FAST predator (speed 2) in the same lifetime -
    one of each per culture, both lethal under the production
    catch rule. The sensorium stays 2,048 states: bit 10 =
    EITHER predator within detection radius (the production
    "predator detected" semantics, so the alarm screen is the
    same measurement as the plain world) and bit 9 (CLASS_BIT -
    the slot that is inert in the plain alarm world) = the
    FAST predator within radius, the class signal agents can
    grade their response on. Genomes/banks stay shape-
    compatible with the alarm line. Lifetime counters record
    per-class kills, emission propensities in the agent-
    visible context partition (fast-signalled / slow-only /
    neither), per-token emissions per class context, and
    receiver flight by class; lifetime_metrics derives the
    grading index and token-by-class differentiation from
    those counters.
  * one-bit memory (EcoConfig.memory; Suite 3W, substrate roadmap
    step 2): the policy table gains a 12th index bit that is NOT a
    sensor - a per-agent memory bit, written by a heritable genome
    array (mem_write: one entry per full state, values 0 = set 0,
    1 = set 1, 2 = hold) and read as part of the table index on the
    NEXT tick (full_state = sensory word + 2048 * bit, so tables are
    4096 rows; SENSORY_STATES stays 2048 and every diagnostic keeps
    reading the raw 11-bit word). The bit resets to 0 at each
    lifetime start; only the head and the tables are inherited.
    Memory genomes found bank generation memory-v1: their 4096-row
    tables are NOT compatible with 2048-state banks nor with
    predator_b's 4096-state banks (a different extra bit). Every
    memory path is guarded by the flag (default False) and
    EcoConfig.table_states() equals sensory_states whenever it is
    off, so every pre-existing world is untouched.
  * occluded graded alarm (EcoConfig.occlusion; requires
    predator_slow; Suite 3W v2): the graded world with the class
    bit (bit 9) PRESENTED only on the first tick of an encounter -
    the tick the threat bit (bit 10) rises for that agent. On
    every later tick of the encounter the class bit reads 0 in
    the word the POLICY sees, while the threat bit stays on: a
    reactive table cannot grade its response mid-encounter,
    because the sensory word no longer says which class is
    present; a one-bit memory (EcoConfig.memory) can latch the
    class at first sight. Occlusion is a table-space transform,
    in the _tab_obs / memory-bit discipline: it masks bit 9 of
    the word fed to the policy tables (current and TD-next),
    and every diagnostic keeps reading the RAW word (true class
    contexts, exactly as in 3V). With the flag off the visible
    word IS the raw word, so every pre-existing world is
    untouched by construction. Lifetime counters (occ_threat /
    occ_class / occ_show / occ_hide) record, per culture, the
    living agent-ticks by raw threat / raw class and by whether
    the class bit was shown (rising tick) or hidden (occluded).
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np

# ---------------------------------------------------------------- constants
SENSORY_STATES = 2048
DISCOVERY_BUCKETS = 4
ENCODER_STATES = SENSORY_STATES * DISCOVERY_BUCKETS  # 8192
N_BEARING_BINS = 4
N_ACTIONS = 5

INITIAL_ENERGY = 1.6
BASAL_COST = 0.025
FOOD_GAIN = 0.80
LEARNING_RATE = 0.22
EXPLORATION_RATE = 0.12
GENE_PRIOR_BIAS = 0.15
DISCOUNT_FACTOR = 0.80
MESSAGE_LEARNING_RATE = 0.16

BASE_REGROWTH = 0.0002
PATCH_REGROWTH = 0.035
INITIAL_FOOD_RATE = 0.015
PATCH_FOOD_BONUS = 0.08

DECODER_INIT_SCALE = 0.02
MUT_DECODER_SIGMA = 0.05
MUT_BASE_POISSON = 1.0
MUT_ENCODER_POISSON = 8.0
IMMIGRANT_FRACTION = 0.02
ELITE_FRACTION = 0.02
SPEAK_PROB = 0.40  # encoder init/mutation: 60% silence, else uniform token

PREDATOR_SPEED = 2
PREDATOR_DETECT_RADIUS = 2
PREDATOR_CATCH_CHEB = 1
PREDATOR_FLIGHT_RADIUS = 6
PREDATOR_BIT = 10
# BASE-1K oracle arm (2026-10-26): a detector's emission is
# overridden to this code - 1K's LENGTH_OFFSETS[1] + ORACLE_TOKEN(0)
# = code 1 (token 0). Used only when EcoConfig.oracle is set.
ORACLE_CODE = 1
DECOY_BIT = 9
DECOY_DETECT_RADIUS = PREDATOR_DETECT_RADIUS

# Graded-alarm world (Suite 3V): the SLOW predator class moves
# at 1 king-step per tick (the production FAST class keeps
# PREDATOR_SPEED = 2). CLASS_BIT reuses the bit-9 slot - inert
# in the plain alarm world, owned by the decoy in decoy worlds
# (the two flags are mutually exclusive; see EcoConfig).
PREDATOR_SLOW_SPEED = 1
CLASS_BIT = 9

# Spaghetti-probe worlds (2K/2L/2M; see module docstring).
PREDATOR_B_BIT = 11
PREDATOR_B_DETECT_RADIUS = PREDATOR_DETECT_RADIUS
EAVESDROP_RADIUS = 10      # Chebyshev hearing radius for emissions
EAVESDROP_MEMORY = 1       # emissions this tick or 1 tick ago count
LARDER_PATCHES = 6         # simultaneous ephemeral rich patches
LARDER_WINDOW = 12         # ticks each patch stays up
LARDER_SENSE_RADIUS = 4    # privacy accounting radius (Chebyshev)

COMM_RADIUS = 3
# CORES-0 (design_coresidence.md D4): the emission-counter
# sensory contexts - (predator bit, food-near, any-neighbour)
# classes of the RAW sensory word, the (context x token) profile
# basis for the co-residence reads.
CORES_CONTEXTS = 8

# BASE-NPRED (2026-10-26; design_npred.md + stage0 addendum):
# the 14-bit sensorium's new referents. Bit 12 = predator C
# (tier T4, detection radius 4 = its speed, the true 1:1 rung);
# bit 13 = the huntable H; bit 9 = small prey within Cheb <= 2
# (the inert decoy slot reused - the CLASS_BIT precedent; prey
# and the decoy never coexist, see EcoConfig).
PREDATOR_C_BIT = 12
PREDATOR_C_DETECT_RADIUS = 4
HUNTABLE_BIT = 13
HUNTABLE_DETECT_RADIUS = 2
HUNT_CHARGE_RADIUS = 6
HUNT_SPEED = 2
PREY_BIT = 9
PREY_N = 6
PREY_DETECT_RADIUS = 2
PREY_ENERGY = 1.5
PREY_RESPAWN_TICKS = 24
CARCASS_STOCK = 6.0
CARCASS_DECAY = 0.90
CARCASS_HARVEST_MAX = 1.0
TRUNC5_K = 4
# prey flee direction enumeration: king neighbours in row-major
# (dy, dx) order over {-1,0,1}^2 \ {(0,0)}; ties resolve to the
# lowest index (argmax first-max), per the stage0 addendum.
PREY_DIRS = jnp.array(
    [[dx, dy] for dy in (-1, 0, 1) for dx in (-1, 0, 1)
     if (dx, dy) != (0, 0)], dtype=jnp.int32)

# RICHWORLD W2 (2026-10-27; design_richworld.md S5 +
# design_w2_stage0_addendum.md SA): movable objects + river.
# Object kinds on the per-culture object grid (0 = empty);
# OBJ_ROCK is the heavy mass class (two simultaneous pushers),
# OBJ_STONE the light class (rolls when pushed). The river is
# a 2-column band (columns river_x, river_x + 1); a band cell
# holding an object is a ford (passable), a band cell without
# one is deep river (impassable to every entity). The band
# migrates 1 column per RIVER_MIGRATION_PERIOD ticks.
OBJ_NONE, OBJ_ROCK, OBJ_STONE = 0, 1, 2
RIVER_MIGRATION_PERIOD = 48
RIVER_FAR_WIDTH = 3

# RICHWORLD W3 (2026-10-27; design_w3_stage0.md SS2): the
# crafting chain. Two action indices are APPENDED to the
# standing action set (5=BREAK, 6=THROW); craft worlds run
# an action width of N_ACTIONS_CRAFT = 7, every other world
# keeps N_ACTIONS = 5 and traces bit-identically (all W3
# behavior keys on cfg.craft python branches). THROW's
# accuracy stream is fold_in(lifetime_key, W3_THROW_SALT
# + 1009 * t) per tick (salt assigned at build
# registration, design SS2.2).
ACTION_BREAK, ACTION_THROW = 5, 6
N_ACTIONS_CRAFT = 7
W3_THROW_SALT = 27703

# SOCIETY-0 (2026-10-27; design_coresidence.md SS8.2): the
# strike port. STRIKE is APPENDED to the standing action
# set (index 5) in strike worlds, which run an action
# width of N_ACTIONS_STRIKE = 6; every other world keeps
# its width and traces bit-identically (all strike
# behavior keys on cfg.strike python branches; movement
# clamps action 5 to stay, the BREAK/THROW precedent).
# Mass is a per-agent per-lifetime draw U[0.5, 1.5] from
# fold_in(lifetime_key, STRIKE_MASS_SALT) - not heritable,
# not sensed. The kill roll is one uniform per striker
# per tick from fold_in(lifetime_key, STRIKE_ROLL_SALT
# + 1009 * t) (the W3 throw stream form). SOC_SEG_TICKS
# is the Assembly Supply Census's life-segment width
# (design SS8.4 A10: first / middle / last windows).
ACTION_STRIKE = 5
N_ACTIONS_STRIKE = 6
STRIKE_MASS_SALT = 818181
STRIKE_ROLL_SALT = 818282
SOC_SEG_TICKS = 48


def _action_width(cfg):
    """The action width of a config: craft worlds 7,
    strike worlds 6, every other world N_ACTIONS. Returns
    exactly the pre-SOCIETY-0 expression's value for every
    pre-existing config."""
    if cfg.craft:
        return N_ACTIONS_CRAFT
    if cfg.strike:
        return N_ACTIONS_STRIKE
    return N_ACTIONS

# bearing_index table: index (sx+1) + 3*(sy+1) -> 9-bin bearing.
BEARING9_TABLE = jnp.array([7, 0, 1, 6, 8, 2, 5, 4, 3], dtype=jnp.int32)
# action deltas: 0=N(0,-1) 1=E(+1,0) 2=S(0,+1) 3=W(-1,0) 4=forage(0,0)
ACTION_DELTAS = jnp.array([[0, -1], [1, 0], [0, 1], [-1, 0], [0, 0]], dtype=jnp.int32)

MODE_ON, MODE_SCRAMBLE, MODE_SILENCE = 0, 1, 2
# ALARM-CERT II (2026-10-30; design_alarmcert2.md SS3): two further
# delivery modes for the certification battery, both driven by a
# donor emission stream passed to run_lifetime (emit_stream, the
# recorded ws_emit of a paired TRUE run; shape (c, steps, n)).
# MODE_STREAM_SCRAMBLE: each sender's emission is replaced by the
# donor stream verbatim (event-stream transplant - counts and
# per-sender rates statistically identical, referent destroyed).
# MODE_FALSE: the donor stream with each (culture, sender) column
# permuted over ticks inside the lifetime (per-sender counts exact,
# timing uniform-random - the startle/priming control).
MODE_STREAM_SCRAMBLE, MODE_FALSE = 3, 4

# Mutation slot caps (Poisson tails beyond these are ~0: P(Pois(1)>16),
# P(Pois(8)>48) are both < 1e-9). Loci are applied in slot order with
# .set, so duplicate loci resolve last-wins exactly as in the NumPy loop.
MUT_BASE_SLOTS = 16
MUT_ENCODER_SLOTS = 48

# One-bit memory substrate (Suite 3W; EcoConfig.memory). mem_write
# entries are in {0, 1, 2}: 0 = set the bit to 0, 1 = set it to 1,
# 2 = hold. Its mutation mirrors base_action's (Poisson loci,
# ordered slots, last-wins).
MEM_WRITE_HOLD = 2
MUT_MEM_POISSON = 1.0
MUT_MEM_SLOTS = 16


@dataclass(frozen=True)
class EcoConfig:
    grid: int = 64
    n_patches: int = 32
    pop: int = 72
    steps: int = 48
    alphabet: int = 4
    predator: bool = False
    decoy: bool = False
    eavesdrop: bool = False
    larder: bool = False
    predator_b: bool = False
    # BASE-2PRED (2026-10-26; design_base2pred.md S3 delta 1):
    # predator B's pursuit speed in king-steps per tick. Default
    # 2 = the historical shared-loop behavior (the B phase reused
    # PREDATOR_SPEED, so every 2M-form world ran B at speed 2 and
    # stays bit-identical at this default). BASE-2PRED sets 1.
    predator_b_speed: int = 2
    # BASE-NPRED (2026-10-26; design_npred.md §7.1): the 14-bit
    # world's threat/prey/selection deltas. Every field defaults
    # to the production behavior (flags off, presence 1.0,
    # roulette selection), and every behavior keys on the flags
    # only, so all pre-existing configs trace identical graphs.
    # predator_c = tier T4 (bit 12, detection radius 4, own speed
    # field); huntable = H (bit 13; solo adjacency death, mob
    # damage law, carcass); prey = the 6 mobile small-prey
    # entities (bit 9 reuse). presence_c / presence_h are the
    # per-lifetime presence probabilities of C / H (the presence
    # dial). selection_mode "trunc5" = the top-5% energy
    # truncation reproduction rule (study §4).
    predator_c: bool = False
    predator_c_speed: int = 4
    huntable: bool = False
    huntable_hp: int = 2
    prey: bool = False
    # RICHWORLD W2 (2026-10-27; design_richworld.md S5 +
    # addendum SA): movable objects (object grid; OBJ_ROCK =
    # heavy mass-2 class, OBJ_STONE = light rolling class)
    # and the river (2-column band; deposited objects are
    # fords). objects_dose = total objects placed per lifetime
    # on patch cells (heavy = dose // 2). river_x0 = the
    # band's west column at lifetime start; river_premium =
    # the far-strip patch fertility multiplier. Every behavior
    # keys on the flags only; defaults reproduce the pre-W2
    # engine exactly.
    objects: bool = False
    river: bool = False
    objects_dose: int = 24
    river_x0: int = 30
    river_premium: float = 2.0
    # RICHWORLD W3 (2026-10-27; design_w3_stage0.md SS2):
    # the crafting chain - BREAK (craft a hammer from a
    # stone in craft_k ticks; load stones as ammunition;
    # break rocks into break_yield stones in break_ticks)
    # and THROW (spend 1 ammo to deal 1 HP at Chebyshev
    # range throw_range with probability throw_phit;
    # conspecific hits wound wound energy). Inventory is
    # UNSENSED (no new sense bit; the word stays 14-bit).
    # The calibration fields carry their desk-preference
    # defaults; Stage-0 scans adopt cells per SS2.5. Every
    # behavior keys on craft only; defaults with craft off
    # reproduce the pre-W3 engine exactly.
    craft: bool = False
    craft_k: int = 2
    break_ticks: int = 2
    break_yield: int = 3
    ammo_max: int = 3
    throw_range: int = 3
    throw_phit: float = 0.5
    wound: float = 1.0
    # W3 SCREEN (2026-10-28; design_w3_screen.md): E5
    # (projectile) CLOSED at its Stage-0 premise, so the
    # screen runs the production chain with THROW inert:
    # throw_enabled=False makes the THROW action a plain
    # no-op (no targeting, no ammunition spend, no damage)
    # while BREAK (craft / load / break) stays live. The
    # default True reproduces the W3 Stage-0 world exactly
    # (discharged by exec control C2b); every behavior keys
    # on this flag only inside the craft block.
    throw_enabled: bool = True
    # DYNFACT-1 (2026-10-27; design_dynamic_entities.md SS4.3):
    # the generic entity X - the ONLY added referent in its
    # worlds, sensed on bit 10 (the production predator bit) at
    # Chebyshev <= dyn_detect_radius. Motion law (static / open
    # seeded stream / responsive pursuit-or-evasion) and payoff
    # law (none / hazard / resource) are independent config
    # axes, calibrated per arm at Stage 0 (dyn_n slots, hazard
    # dyn_kill_prob, resource dyn_resource_value /
    # dyn_respawn_ticks). The dyn_eval_* fields are EVAL-ONLY
    # controls (sensor mask / payoff lesion / frozen / yoked
    # motion) for the arm-pool control runner; they may be set
    # only together with dyn_entity. Every behavior keys on
    # dyn_entity only, so all pre-existing configs trace
    # identical graphs.
    dyn_entity: bool = False
    dyn_motion: str = "static"        # "static" | "open" | "responsive"
    dyn_payoff: str = "none"          # "none" | "hazard" | "resource"
    dyn_n: int = 1                    # X slots per lifetime (1..6)
    dyn_speed: int = 2                # king-steps per tick (fixed 2)
    dyn_detect_radius: int = 2        # fixed
    dyn_catch_cheb: int = 1           # fixed
    dyn_kill_prob: float = 1.0        # hazard only
    dyn_resource_value: float = 1.5   # resource only
    dyn_respawn_ticks: int = 24       # resource only
    # DYNFACT-2 deltas (2026-10-27; design_dynfact2.md SS5.2):
    # respawn placement mode and probabilistic flight. The
    # defaults ("away", 1.0) reproduce DYNFACT-1 physics
    # bit-identically; dyn_speed = 1 is admitted ONLY for the
    # responsive+resource handicap form.
    dyn_respawn_mode: str = "away"    # "away" | "uniform" | "disk"
    dyn_flee_prob: float = 1.0        # R-RES per-substep flight prob
    dyn_eval_sensor_mask: bool = False
    dyn_eval_payoff_off: bool = False
    dyn_eval_motion: str = "native"   # "native" | "frozen" | "yoked"
    # CORES-0P (2026-10-27): presence_a is the per-lifetime
    # presence probability of the MAIN predator (bit 10) -
    # the NPRED presence form (presence_c / presence_h)
    # applied to the production predator: Bernoulli draw,
    # absent = parked at (-1,-1) with pred_on False. The
    # default 1.0 is the historical always-present predator
    # and is bit-identical (see _lifetime_impl).
    presence_a: float = 1.0
    presence_c: float = 1.0
    presence_h: float = 1.0
    # SOCIETY-0R (2026-10-28): presence_b is the per-lifetime
    # presence probability of predator B (bit 11) - the
    # NPRED presence form (presence_c / presence_h) applied
    # to species B, which had no presence knob in the
    # SOCIETY-0 engine form: Bernoulli draw from a fold_in
    # stream no other consumer uses (555003), absent =
    # parked at (-1,-1) (the parked position is the
    # presence carrier - no state key is added, so the
    # flags-off final surface is unchanged). The default
    # 1.0 is the historical always-present B and is
    # bit-identical (see _lifetime_impl).
    presence_b: float = 1.0
    # SOCIETY-0 (2026-10-27; design_coresidence.md SS8):
    # the strike port (SS8.2) and the Assembly Supply
    # Census instrument (SS8.4). strike appends the STRIKE
    # action (width 6); its laws are the PA host's:
    # attempt cost strike_cost paid only when a target is
    # in range, p_kill = m_a / (m_a + m_v) on per-life
    # mass, kill cap strike_cap per life, carrion
    # strike_kappa x victim energy to the striker, and
    # the geometric interposition redirect (A7). soc is
    # the census instrument flag: per-agent opportunity
    # counters (detector / push / ford / mob / strike-
    # target / reception, with life-segment splits) that
    # never feed the policy; soc also licenses the D4
    # cores instrument on the assembled chassis (the
    # SS8 composition) - see __post_init__. river_period
    # is the river migration period in ticks (the W2
    # addendum's M); the default 48 IS the historical
    # RIVER_MIGRATION_PERIOD constant, and SOCIETY-0 sets
    # it to L (one cell per lifetime, design SS8.3).
    strike: bool = False
    strike_kappa: float = 0.5
    strike_cost: float = 0.15
    strike_cap: int = 3
    soc: bool = False
    river_period: int = 48
    selection_mode: str = "roulette"
    predator_slow: bool = False
    writing: bool = False
    # BASE-1K restoration (2026-10-26; design_base1k.md §3): the
    # 1K oracle audit arm and the silence-trained control, which
    # the JAX mirror never carried (see header deviations).
    # oracle: any agent whose predator bit is set has its emission
    # overridden to ORACLE_CODE before delivery and diagnostics
    # (1K run_lifetime's exact order); receivers untouched.
    # train_silence: training generations run in MODE_SILENCE
    # (1K's nocomm arm, ARM_TRAIN_MODE). Both default False; every
    # behavior keys on the flags only, so all pre-existing configs
    # trace identical graphs.
    oracle: bool = False
    train_silence: bool = False
    # ALARM-CERT II (2026-10-30; design_alarmcert2.md SS3 delta 2):
    # warned-slot instrumentation. Measurement-only per-agent
    # records in the lifetime state: ws_recv_tick (first tick a
    # receiver got a delivered non-silence token while its own
    # predator bit was unset), ws_kill_tick (predator-kill tick),
    # ws_death_tick (any-death tick), ws_pdist / ws_pos (per-tick
    # predator Chebyshev distance / agent positions at delivery),
    # ws_emit (per-tick emitted codes, post-override - the donor
    # stream for MODE_STREAM_SCRAMBLE / MODE_FALSE), ws_recv_count
    # (delivered-token events). Nothing in the policy, delivery
    # choice, or reproduction reads them; default False, so every
    # pre-existing configuration traces the identical graph.
    # ALARM-CERT II premise repair (2026-10-30;
    # design_alarmcert2_repair.md SS1.2): ws_pdist_b joins the
    # same guarded block - per-tick Chebyshev distance to
    # predator B at delivery (99 when B is absent or not
    # present), recorded only so the dose scan's P-1 census can
    # be applied per lethal species. Measurement-only, same
    # discipline: no dynamics read it.
    warned_slots: bool = False
    # ALARM-CERT RB (2026-10-30; design_alarmcert_rb.md SS2/SS10
    # delta 1): receiver-behavior trace. Three per-tick arrays in
    # the warned_slots measurement surface - ws_tok (delivered
    # token, verbatim `incoming`), ws_bin (delivered bearing bin,
    # verbatim `bin4`), ws_act (the action taken, recorded at the
    # selection point post-exploration) - per (culture, tick,
    # agent), surfaced in the final state. Measurement-only:
    # nothing in the policy, delivery choice, TD update, or
    # reproduction reads them; default False, and the assay form
    # sets warned_slots=True with it, so every pre-existing
    # configuration traces the identical graph.
    trace: bool = False
    # CORES-0 co-residence instrument (2026-10-27;
    # design_coresidence.md D4): measurement-only counters keyed
    # by SLOT BLOCK (lineage = slot * cores_k // pop, a suite-side
    # assembly fact). The counters accumulate contact ticks by
    # ordered block pair, emissions by block x sensory context x
    # token, and deliveries by receiver block x sender block x
    # token x bearing x receiver action, plus a per-agent
    # delivery-pair mask for distinct-sender counts. They are
    # read-only bookkeeping: nothing in the policy, the delivery
    # choice, or reproduction reads them, and every addition keys
    # on this flag only, so cores=False traces the identical
    # graph as before (the D4 permutation probe in the CORES-0
    # Stage 0 verifies outcomes are label-invariant bit-wise).
    cores: bool = False
    cores_k: int = 4
    # One-bit memory substrate (Suite 3W): the policy tables are
    # keyed on (sensory word, memory bit) = 4096 rows; the bit is
    # written by the genome's mem_write head and resets to 0 at
    # every lifetime start. sensory_states stays 2048 (the raw
    # sensory word is unchanged); table_states() gives the row
    # count every table-shaped quantity must use.
    memory: bool = False
    # Occluded graded worlds (Suite 3W v2): the class bit is
    # presented only on the first tick of an encounter (the tick
    # the threat bit rises for that agent); on later ticks of the
    # encounter it reads 0 in the policy-visible word. Requires
    # the graded configuration (predator_slow), whose own checks
    # pin predator / std layout / 2048 states. Only the table-
    # space word is masked - diagnostics read the raw word.
    occlusion: bool = False
    # sense2-v1 substrate (SENSE2-V1 fork certification; design
    # study design_study_stock_stateful_fork.md): the raw sensory
    # word widens to 13 bits (sensory_states = 8192): bit 11 =
    # STOCK-DEFICIENCY (a projection of trade-engine state; reads
    # 0 in worlds with no stocks - the production engine writes
    # only bit 12 here), bit 12 = RANGED OCCUPANT (any living
    # occupant at Chebyshev distance exactly 2), and the latch
    # rides as table bit 13 - the EcoConfig.memory mechanism
    # keyed by this flag instead (table_states() = 16384; the
    # two flags cannot coexist). sense2_policy_mask is a
    # table-index-space bitmask over bits {11, 12, 13}: those
    # bits are forced to 0 in the POLICY-VISIBLE word only
    # (diagnostics always read the raw word; the occlusion
    # precedent). sense2_def_noise replaces bit 11 of the
    # policy-visible word with a per-(agent, tick) Bernoulli(1/2)
    # draw (the dummy12 discipline) - the width control's noise
    # form. Every check and behavior keys on these flags only.
    sense2: bool = False
    sense2_policy_mask: int = 0
    sense2_def_noise: bool = False
    sensory_states: int = 2048
    # Sensorium layout (Suite 3R size probe): how the raw 11-bit
    # sensory word maps onto the policy-table index space.
    #   "std"     - identity; the production layout (2048 states,
    #               or 4096 in predator_b worlds where bit 11 is
    #               the real predator-B bit).
    #   "fold8"   - 256 states / 8 bits: bits 0-4 verbatim (food
    #               here + food N/E/S/W), bit 5 = occupant N|S,
    #               bit 6 = occupant E|W (directional occupant
    #               bits merged pairwise), bit 7 = predator (raw
    #               bit 10). Raw bit 9 (the decoy slot, inert in
    #               non-decoy worlds) is dropped.
    #   "dummy12" - 4096 states / 12 bits: raw bits 0-10 verbatim
    #               plus bit 11 = per-(agent, tick) Bernoulli(1/2)
    #               noise, independent of the world by
    #               construction (fold_in of the tick key).
    # Diagnostics (predator specificity etc.) always read the RAW
    # sensory word; only table indexing (base_action / q_base /
    # encoder estate / hist) sees the mapped word. "std" is the
    # identity, so every pre-3R world is bit-identical.
    sensory_layout: str = "std"
    generations: int = 120
    eval_replicates: int = 2

    def table_states(self) -> int:
        """Policy-table row count: sensory_states, doubled in
        memory worlds (the memory bit is table bit 11) and in
        sense2 worlds (the latch is table bit 13). Equals
        sensory_states in every pre-3W world."""
        return self.sensory_states * (
            2 if (self.memory or self.sense2) else 1)

    def __post_init__(self):
        if self.oracle and not self.predator:
            # The override keys on the predator bit; without the
            # predator there is nothing to override (1K's oracle
            # arm is a predator arm). Keys on the NEW flag only.
            raise ValueError("oracle requires predator=True")
        if self.cores:
            # CORES-0 (design_coresidence.md D4): slot blocks must
            # partition the population exactly; the instrument is
            # registered on the plain BASE chassis only. Keys on
            # the NEW flag only.
            if self.cores_k < 1 or self.pop % self.cores_k != 0:
                raise ValueError(
                    "cores requires cores_k >= 1 dividing pop")
            if (self.memory or self.sense2 or self.craft
                    or self.predator_b or self.predator_c
                    or self.huntable or self.objects) \
                    and not self.soc:
                raise ValueError(
                    "cores instrument is registered on the plain "
                    "BASE chassis only (no memory/sense2/craft/"
                    "predator_b/predator_c/huntable/objects); "
                    "the SOCIETY-0 assembly composition is "
                    "licensed by the soc flag (design SS8)")
        if self.predator_b_speed not in (1, 2):
            raise ValueError("predator_b_speed must be 1 or 2")
        if not (0.0 <= self.presence_a <= 1.0):
            # CORES-0P: presence_a is a probability. The check
            # is unconditional but trips no pre-existing
            # config (the field defaults to 1.0 and nothing
            # else sets it yet).
            raise ValueError("presence_a is a probability "
                             "in [0, 1]")
        if not (0.0 <= self.presence_b <= 1.0):
            # SOCIETY-0R: same unconditional probability
            # check as presence_a (the field defaults to
            # 1.0 and only SOCIETY-0R configs set it).
            raise ValueError("presence_b is a probability "
                             "in [0, 1]")
        if self.strike or self.soc:
            # SOCIETY-0 guards (design_coresidence.md SS8):
            # keyed only on the new flags, so no pre-existing
            # config can trip them. STRIKE at index 5 is the
            # width-6 form; craft's BREAK/THROW already own
            # indices 5/6 at width 7, so the two verb
            # extensions cannot compose in this port. The
            # census instrument reads the D4 delivery
            # counters, so soc requires cores.
            if self.strike and self.craft:
                raise ValueError(
                    "strike (width 6, STRIKE at index 5) cannot "
                    "compose with craft (width 7, BREAK/THROW "
                    "at indices 5/6) in this port")
            if not (0.0 <= self.strike_kappa <= 1.0):
                raise ValueError("strike_kappa must be in "
                                 "[0, 1]")
            if self.strike_cost < 0.0:
                raise ValueError("strike_cost must be >= 0")
            if self.strike_cap < 1:
                raise ValueError("strike_cap must be >= 1")
            if self.soc and not self.cores:
                raise ValueError(
                    "soc (the Assembly Supply Census instrument) "
                    "requires cores (it reads the D4 delivery "
                    "counters for its reception segments)")
            if self.river_period < 1:
                raise ValueError("river_period must be >= 1")
        if self.memory:
            # Memory worlds (Suite 3W): the memory bit is table
            # bit 11, so the raw word must be the standard 11-bit
            # one; predator_b (whose raw bit 11 is a sensor) is a
            # genuine conflict, and decoy / eavesdrop / larder /
            # writing are untested substrate combinations. These
            # checks key on the NEW flag only - no pre-existing
            # config can trip them.
            if self.sensory_layout != "std" or self.sensory_states != 2048:
                raise ValueError(
                    "memory worlds are 2048-state std-layout "
                    "worlds (the memory bit is table bit 11, "
                    "appended to the standard 11-bit sensory word)")
            if self.decoy or self.predator_b or self.eavesdrop \
                    or self.larder or self.writing:
                raise ValueError(
                    "memory is incompatible with decoy / predator_b "
                    "/ eavesdrop / larder / writing (untested "
                    "substrate combinations; predator_b's raw "
                    "bit 11 conflicts with the memory bit)")
        if self.sense2:
            # sense2-v1 (fork certification): the 13-bit word
            # needs the standard layout at 8192 states; the latch
            # sits at table bit 13 here, so `memory` (latch at
            # table bit 11) is a genuine conflict, as is
            # predator_b (its raw bit 11 is the predator-B
            # sensor, where bit 11 is stock-deficiency in this
            # generation); decoy / eavesdrop / larder / writing
            # are untested substrate combinations. The policy
            # mask may only name the three new bits. These checks
            # key on the NEW flag only - no pre-existing config
            # can trip them.
            if self.memory:
                raise ValueError(
                    "sense2 carries the latch at table bit 13; "
                    "memory (latch at table bit 11) cannot "
                    "coexist with it")
            if self.sensory_layout != "std" \
                    or self.sensory_states != 8192:
                raise ValueError(
                    "sense2 worlds are 8192-state std-layout "
                    "worlds (13-bit raw word)")
            if self.predator_b or self.decoy or self.eavesdrop \
                    or self.larder or self.writing:
                raise ValueError(
                    "sense2 is incompatible with predator_b "
                    "(raw bit 11 is the predator-B sensor there) "
                    "/ decoy / eavesdrop / larder / writing "
                    "(untested substrate combinations)")
            if self.sense2_policy_mask & ~0b11100000000000:
                raise ValueError(
                    "sense2_policy_mask may only mask bits "
                    "{11, 12, 13}")
        if self.occlusion:
            # Occlusion (Suite 3W v2) is defined only on the
            # graded configuration: the class bit it masks is
            # bit 9 of the graded world, and the encounter edge
            # is the graded threat bit's rising edge. The
            # predator_slow checks below then pin the rest
            # (predator on, std layout, 2048 states, no decoy /
            # predator_b / eavesdrop).
            if not self.predator_slow:
                raise ValueError(
                    "occlusion requires predator_slow (the "
                    "occluded class bit is the graded world's "
                    "bit 9)")
        if self.predator_slow:
            # Graded worlds (Suite 3V): bit 9 is the fast-class
            # bit there, so the decoy (bit 9's owner) and
            # predator_b cannot coexist with it; the class bit
            # lives inside the raw 11-bit word, so the layout
            # must be the standard 2,048-state one. These checks
            # key on the NEW flag only - no pre-existing config
            # can trip them.
            if not self.predator:
                raise ValueError("predator_slow requires predator=True")
            if self.decoy or self.predator_b or self.eavesdrop:
                raise ValueError(
                    "predator_slow is incompatible with decoy / "
                    "predator_b / eavesdrop (bit 9 is the "
                    "fast-class bit in graded worlds)")
            if self.sensory_layout != "std" or self.sensory_states \
                    != (8192 if self.sense2 else 2048):
                raise ValueError(
                    "predator_slow worlds are 2048-state "
                    "std-layout worlds (the class bit lives "
                    "inside the raw 11-bit word); sense2 graded "
                    "worlds are the 8192-state form")
        if self.predator_c or self.huntable or self.prey:
            # BASE-NPRED guards (design_npred.md §7.1): keyed
            # only on the new flags, so no pre-existing config
            # can trip them. C / H worlds are the 14-bit form
            # (std layout, 16384 states). Prey takes bit 9, so
            # it cannot coexist with the bit's other owners (the
            # decoy; the graded class bit via predator_slow).
            if self.predator_c_speed not in (1, 2, 4, 8):
                raise ValueError(
                    "predator_c_speed must be in {1, 2, 4, 8}")
            if not (0.0 <= self.presence_c <= 1.0) \
                    or not (0.0 <= self.presence_h <= 1.0):
                raise ValueError("presence_c / presence_h are "
                                 "probabilities in [0, 1]")
            if self.huntable_hp < 1:
                raise ValueError("huntable_hp must be >= 1")
            if (self.predator_c or self.huntable) and (
                    self.sensory_layout != "std"
                    or self.sensory_states != 16384):
                raise ValueError(
                    "predator_c / huntable worlds are the "
                    "16384-state std-layout form (14-bit word)")
            if self.prey and (self.decoy or self.predator_slow):
                raise ValueError(
                    "prey takes bit 9: incompatible with decoy "
                    "/ predator_slow (the bit's other owners)")
        if self.objects or self.river:
            # RICHWORLD W2 guards: keyed only on the new
            # flags, so no pre-existing config can trip them.
            # The object/river deltas ride the production
            # fertility/patch machinery, so the larder (which
            # replaces it) is a genuine conflict; memory /
            # sense2 / occlusion / eavesdrop combinations
            # with object sensing on the occupancy bits are
            # untested substrates.
            if self.larder or self.memory or self.sense2 \
                    or self.occlusion or self.eavesdrop:
                raise ValueError(
                    "objects / river are incompatible with "
                    "larder / memory / sense2 / occlusion / "
                    "eavesdrop (untested substrate combinations)")
            if not (0 <= self.objects_dose <= 256):
                raise ValueError("objects_dose must be in [0, 256]")
            if not (4 <= self.river_x0 <= self.grid - 6):
                raise ValueError(
                    "river_x0 must leave a far strip and an "
                    "east bank inside the grid")
            if self.river_premium < 1.0:
                raise ValueError("river_premium must be >= 1.0")
        if self.dyn_entity:
            # DYNFACT-1 guards (design_dynamic_entities.md
            # SS4.3): keyed only on the new flag, so no
            # pre-existing config can trip them. X is the only
            # added referent: every production entity flag
            # stays off, and the sensorium is the BASE 2048-
            # state std form (bit 10 is X's, bit 9 / bit 11
            # inert).
            if self.sensory_layout != "std" \
                    or self.sensory_states != 2048:
                raise ValueError(
                    "dyn_entity worlds are 2048-state std-layout "
                    "worlds (X rides the production bit 10)")
            if self.predator or self.decoy or self.predator_b \
                    or self.predator_c or self.predator_slow \
                    or self.huntable or self.prey or self.objects \
                    or self.river or self.larder or self.eavesdrop \
                    or self.writing or self.oracle \
                    or self.train_silence or self.memory \
                    or self.sense2 or self.occlusion:
                raise ValueError(
                    "dyn_entity is incompatible with predator / "
                    "decoy / predator_b / predator_c / "
                    "predator_slow / huntable / prey / objects / "
                    "river / larder / eavesdrop / writing / "
                    "oracle / train_silence / memory / sense2 / "
                    "occlusion (X is the only added referent)")
            if self.dyn_motion not in ("static", "open", "responsive"):
                raise ValueError(
                    f"unknown dyn_motion {self.dyn_motion!r}")
            if self.dyn_payoff not in ("none", "hazard", "resource"):
                raise ValueError(
                    f"unknown dyn_payoff {self.dyn_payoff!r}")
            if self.dyn_speed not in (1, 2) \
                    or (self.dyn_speed == 1 and not (
                        self.dyn_motion == "responsive"
                        and self.dyn_payoff == "resource")) \
                    or self.dyn_detect_radius != 2 \
                    or self.dyn_catch_cheb != 1:
                raise ValueError(
                    "dyn_speed is 2, or 1 ONLY for the "
                    "responsive+resource handicap form "
                    "(design_dynfact2.md SS5.2); dyn_detect_radius "
                    "/ dyn_catch_cheb are fixed at 2 / 1")
            if not (1 <= self.dyn_n <= 6):
                raise ValueError("dyn_n must be in [1, 6]")
            if self.dyn_kill_prob not in (0.0, 0.10, 0.25, 0.50,
                                          0.75, 1.0):
                raise ValueError(
                    "dyn_kill_prob must be in {0, .1, .25, .5, .75, 1}")
            if self.dyn_respawn_mode not in ("away", "uniform",
                                             "disk"):
                raise ValueError(
                    f"unknown dyn_respawn_mode "
                    f"{self.dyn_respawn_mode!r}")
            if not (0.0 <= self.dyn_flee_prob <= 1.0):
                raise ValueError("dyn_flee_prob must be in [0, 1]")
            if self.dyn_resource_value not in (0.75, 1.5, 3.0):
                raise ValueError(
                    "dyn_resource_value must be in {0.75, 1.5, 3.0}")
            if self.dyn_respawn_ticks not in (6, 12, 24, 48):
                raise ValueError(
                    "dyn_respawn_ticks must be in {6, 12, 24, 48}")
            if self.dyn_eval_motion not in ("native", "frozen", "yoked"):
                raise ValueError(
                    f"unknown dyn_eval_motion {self.dyn_eval_motion!r}")
        elif self.dyn_motion != "static" or self.dyn_payoff != "none" \
                or self.dyn_n != 1 or self.dyn_speed != 2 \
                or self.dyn_detect_radius != 2 \
                or self.dyn_catch_cheb != 1 \
                or self.dyn_kill_prob != 1.0 \
                or self.dyn_resource_value != 1.5 \
                or self.dyn_respawn_ticks != 24 \
                or self.dyn_respawn_mode != "away" \
                or self.dyn_flee_prob != 1.0 \
                or self.dyn_eval_sensor_mask \
                or self.dyn_eval_payoff_off \
                or self.dyn_eval_motion != "native":
            raise ValueError(
                "dyn_* fields may only be set with dyn_entity=True")
        if self.selection_mode not in ("roulette", "trunc5"):
            raise ValueError(
                f"unknown selection_mode {self.selection_mode!r}")
        lay = self.sensory_layout
        if lay == "std":
            if self.sensory_states not in (2048, 4096) and not (
                    self.sense2 and self.sensory_states == 8192) \
                    and not ((self.predator_c or self.huntable)
                             and self.sensory_states == 16384) \
                    and not (self.soc
                             and self.sensory_states == 16384):
                raise ValueError(
                    f"std layout needs sensory_states in (2048, 4096), "
                    f"got {self.sensory_states}")
        elif lay == "fold8":
            if self.sensory_states != 256:
                raise ValueError(
                    f"fold8 layout needs sensory_states == 256, "
                    f"got {self.sensory_states}")
        elif lay == "dummy12":
            if self.sensory_states != 4096 or self.predator_b:
                raise ValueError(
                    "dummy12 layout needs sensory_states == 4096 "
                    "and predator_b=False (bit 11 is the dummy bit; "
                    "in predator_b worlds bit 11 is predator B)")
        else:
            raise ValueError(f"unknown sensory_layout {lay!r}")


# ---------------------------------------------------------------- helpers
def _sample_codes(key, shape):
    """Encoder code distribution: 60% silence (0), else uniform token code."""
    k1, k2 = jax.random.split(key)
    u = jax.random.uniform(k1, shape)
    tok = jax.random.randint(k2, shape, 1, 5)  # codes 1..4 (alphabet=4, len 1)
    return jnp.where(u < SPEAK_PROB, tok, 0).astype(jnp.int32)


def _patch_food(centers, g, offsets):
    """Food field [C,G,G] int32 = union of the world-patch disks
    (dx^2+dy^2<=4) around patch centers [C,P,2] (2L larder)."""
    c, p = centers.shape[0], centers.shape[1]
    cidx = jnp.repeat(jnp.arange(c), p)
    food = jnp.zeros((c, g, g), dtype=jnp.int32)
    for ox, oy in offsets:
        xs = (centers[:, :, 0].ravel() + ox) % g
        ys = (centers[:, :, 1].ravel() + oy) % g
        food = food.at[cidx, ys, xs].set(1)
    return food


def _patch_food_masked(centers, mask, g, offsets):
    """Like _patch_food, but only centers with mask [C,P] True
    contribute (2L: freshly (re)spawned patches are set full)."""
    c, p = centers.shape[0], centers.shape[1]
    cidx = jnp.repeat(jnp.arange(c), p)
    vals = mask.ravel().astype(jnp.int32)
    food = jnp.zeros((c, g, g), dtype=jnp.int32)
    for ox, oy in offsets:
        xs = (centers[:, :, 0].ravel() + ox) % g
        ys = (centers[:, :, 1].ravel() + oy) % g
        food = food.at[cidx, ys, xs].max(vals)
    return food


def _patch_sense_counts(centers, pos, alive, g):
    """(living agents within Chebyshev <= LARDER_SENSE_RADIUS of
    a patch center, living agents x n_patches) summed over
    patches -> (num, den) [C] int32 (2L spawn-privacy premise)."""
    dx = jnp.abs(pos[:, :, None, 0] - centers[:, None, :, 0])
    dx = jnp.minimum(dx, g - dx)
    dy = jnp.abs(pos[:, :, None, 1] - centers[:, None, :, 1])
    dy = jnp.minimum(dy, g - dy)
    near = (jnp.maximum(dx, dy) <= LARDER_SENSE_RADIUS) & alive[:, :, None]
    num = near.sum(axis=(1, 2))
    den = alive.sum(axis=1) * centers.shape[1]
    return num.astype(jnp.int32), den.astype(jnp.int32)


def _fresh_genomes(key, c: int, n: int, sensory_states: int = SENSORY_STATES,
                   memory: bool = False, na: int = N_ACTIONS):
    """Fresh genomes. `sensory_states` is the TABLE row count
    (EcoConfig.table_states() at the call sites). In memory worlds
    the genome gains a mem_write head (values uniform over
    {0, 1, 2} = set 0 / set 1 / hold), drawn from a fold_in stream
    no other consumer uses, so the base/encoder/decoder draws are
    the standard ones for the given table size either way. `na`
    is the action width: N_ACTIONS everywhere except W3 craft
    worlds (N_ACTIONS_CRAFT; the two appended verb columns)."""
    k1, k2, k3 = jax.random.split(key, 3)
    base = jax.random.randint(k1, (c, n, sensory_states), 0, na).astype(jnp.uint8)
    enc = _sample_codes(k2, (c, n, sensory_states * DISCOVERY_BUCKETS))
    dec = (jax.random.normal(k3, (c, n, 4, N_BEARING_BINS, na))
           * DECODER_INIT_SCALE).astype(jnp.float32)
    out = {"base_action": base, "encoder": enc, "decoder": dec}
    if memory:
        km = jax.random.fold_in(key, 424243)
        out["mem_write"] = jax.random.randint(
            km, (c, n, sensory_states), 0, 3).astype(jnp.uint8)
    return out


def _wrap_delta(d, g):
    return (d + g // 2) % g - g // 2


def _discovery_bucket(visits, harvests):
    v = visits.astype(jnp.int32)
    h = harvests.astype(jnp.int32)
    ratio = h / jnp.maximum(v, 1)
    out = jnp.zeros(v.shape, dtype=jnp.int32)
    out = jnp.where((v > 0) & (h == 0), 1, out)
    some = (h > 0) & ((h < 2) | (ratio < 0.5))
    out = jnp.where(some, 2, out)
    rep = (h >= 2) & (ratio >= 0.5)
    out = jnp.where(rep, 3, out)
    return out


def _tab_obs(cfg: EcoConfig, obs, tkey, salt: int):
    """Map the raw 11-bit sensory word onto the arm's policy-table
    index space (EcoConfig.sensory_layout; see the EcoConfig field
    comment). "std" returns obs unchanged - the identity - so all
    pre-3R worlds are untouched. The dummy12 noise bit is drawn
    from fold_in(tkey, salt), a stream no other consumer uses, so
    enabling a layout never perturbs any existing key stream; the
    current and next observations use different salts so their
    dummy bits are independent draws."""
    lay = cfg.sensory_layout
    if lay == "std":
        return obs
    if lay == "fold8":
        occ_ns = ((obs >> 5) & 1) | ((obs >> 7) & 1)
        occ_ew = ((obs >> 6) & 1) | ((obs >> 8) & 1)
        pred = (obs >> PREDATOR_BIT) & 1
        return (obs & 0b11111) | (occ_ns << 5) | (occ_ew << 6) \
            | (pred << 7)
    # dummy12
    u = jax.random.uniform(jax.random.fold_in(tkey, salt), obs.shape)
    return obs | ((u < 0.5).astype(jnp.int32) << 11)


# sense2-v1 policy view (fork certification): bits named in
# cfg.sense2_policy_mask (table-index bits {11, 12, 13}) are
# forced to 0 in the word the POLICY sees; the latch bit (13)
# is applied as the obs_t offset elsewhere, so a masked latch
# is handled by never adding the offset (see the lifetime).
# cfg.sense2_def_noise replaces bit 11 with a per-(agent, tick)
# Bernoulli(1/2) draw from fold_in(tkey, salt) - the dummy12
# discipline; current and TD-next observations use different
# salts (40917 / 40918) so their noise draws are independent.
# With no mask and no noise the word is returned unchanged (the
# same array), and with sense2 off the helper is never called:
# every pre-existing world is bit-identical. Diagnostics never
# read through this view.
SENSE2_BIT_DEF = 11
SENSE2_BIT_RING = 12
SENSE2_BIT_LATCH = 13
SENSE2_MASK_ALL = (1 << 11) | (1 << 12) | (1 << 13)


def sense2_policy_view(cfg: EcoConfig, obs, tkey, salt: int):
    """Apply the sense2 policy mask / DEF noise to a raw word."""
    if not cfg.sense2:
        return obs
    word_mask = cfg.sense2_policy_mask & (
        (1 << SENSE2_BIT_DEF) | (1 << SENSE2_BIT_RING))
    out = obs & ~word_mask if word_mask else obs
    if cfg.sense2_def_noise:
        out = out & ~(1 << SENSE2_BIT_DEF)
        u = jax.random.uniform(jax.random.fold_in(tkey, salt),
                               obs.shape)
        out = out | ((u < 0.5).astype(jnp.int32)
                     << SENSE2_BIT_DEF)
    return out


def sense2_latch_live(cfg: EcoConfig) -> bool:
    """The latch contributes to the table index iff the world
    carries a latch head (memory or sense2) and bit 13 is not
    masked out of the policy view."""
    if not (cfg.memory or cfg.sense2):
        return False
    return not (cfg.sense2
                and (cfg.sense2_policy_mask >> SENSE2_BIT_LATCH) & 1)


def occluded_sensory_word(obs, prev_threat):
    """Occlusion transform (EcoConfig.occlusion; Suite 3W v2):
    the policy-visible sensory word. The class bit (CLASS_BIT)
    survives only on an encounter's first tick - the tick the
    threat bit (PREDATOR_BIT) is on while `prev_threat` (that
    agent's threat bit at the previous observation) is off. On
    every other tick the class bit is masked to 0; every other
    bit is passed through untouched. Pure and elementwise, so
    the suite's header battery can unit-probe it exactly.
    Returns (visible_word, threat): threat is this word's raw
    threat bit, the value the caller carries as the next
    prev_threat (for the TD next-state, the caller instead
    passes the CURRENT observation's threat, which is what
    the next tick's own observation will see as previous)."""
    threat = ((obs >> PREDATOR_BIT) & 1) == 1
    rising = threat & (~prev_threat)
    visible = jnp.where(rising, obs, obs & ~(1 << CLASS_BIT))
    return visible, threat


def _trunc5_parents(energy, n: int):
    """TRUNC5 parent indices (BASE-NPRED; design_npred.md §4):
    the top k = TRUNC5_K agents by FINAL ENERGY, ties to the
    lowest index (stable descending argsort keeps the original
    order among equals), each repeated n // k times in rank
    order -> [C, n] parent index per child slot. Module-level
    so S0-10 probes the exact production helper."""
    order = jnp.argsort(-energy, axis=1, stable=True)
    topk = order[:, :TRUNC5_K]
    return jnp.repeat(topk, n // TRUNC5_K, axis=1)


def _band_mask(river_x, g):
    """(c, g, g) bool river band cells: columns river_x and
    river_x + 1 (wrapped), every row. river_x is (c,) int32."""
    cols = jnp.arange(g)
    band = (cols[None, :] == river_x[:, None]) \
        | (cols[None, :] == (river_x[:, None] + 1) % g)
    return jnp.broadcast_to(band[:, None, :],
                            (river_x.shape[0], g, g))


def _w2_passable(obj, river_x, g):
    """(c, g, g) bool: cells an entity may END a move in, in a
    river world - land cells holding no object, plus ford
    cells (band cells holding an object). Deep river (band,
    no object) and object-occupied land are impassable."""
    band = _band_mask(river_x, g)
    return (~band & (obj == OBJ_NONE)) | (band & (obj != OBJ_NONE))


def _w2_step_mask(passable, new_pos, old_pos):
    """River gating for a single entity step (c, 2): a step
    whose destination is not passable reverts to the current
    cell. Applied per sub-step by multi-step movers."""
    ok = passable[jnp.arange(new_pos.shape[0]),
                  new_pos[:, 1], new_pos[:, 0]]
    return jnp.where(ok[:, None], new_pos, old_pos)


def _w2_nbr_count(occ):
    """(c, g, g) int32: per-cell count of occupied cells in
    the 8-neighbourhood (torus-wrapped rolls), center
    excluded. occ is (c, g, g) bool."""
    tot = jnp.zeros(occ.shape, jnp.int32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            tot = tot + jnp.roll(occ, (dy, dx),
                                 axis=(1, 2)).astype(jnp.int32)
    return tot


def _w2_grid_stats(obj):
    """Per-culture spatial statistics of an object grid
    (design_w2_screen.md S2 E3 / S5 V3): returns
    (adj_frac, nbr_mean, line_share), each (c,) float32.
    adj_frac = share of objects with >= 1 object in their
    8-neighbourhood; nbr_mean = mean 8-neighbourhood object
    count per object; line_share = the largest single
    row-or-column object count / total objects. Empty grids
    read 0.0."""
    occ = obj != OBJ_NONE
    tot = occ.sum(axis=(1, 2)).astype(jnp.float32)
    den = jnp.maximum(tot, 1.0)
    nbr = _w2_nbr_count(occ)
    adj = ((nbr > 0) & occ).sum(axis=(1, 2)).astype(jnp.float32)
    nsum = (nbr * occ).sum(axis=(1, 2)).astype(jnp.float32)
    line = jnp.maximum(occ.sum(axis=1).max(axis=1),
                       occ.sum(axis=2).max(axis=1)).astype(
                           jnp.float32)
    return adj / den, nsum / den, line / den


def _w2_density3(obj, xs, ys):
    """(c,) int32: object count in the 3x3 torus
    neighbourhood (center included) of the per-culture
    cells (xs, ys) - the kill-site / survivor-site density
    of design_w2_screen.md S2 E2 / S5 V5. obj is indexed
    [c, y, x]; xs / ys are (c,) int32."""
    c = obj.shape[0]
    g = obj.shape[1]
    cidx = jnp.arange(c)
    occ = (obj != OBJ_NONE).astype(jnp.int32)
    tot = jnp.zeros((c,), jnp.int32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            tot = tot + occ[cidx, (ys + dy) % g, (xs + dx) % g]
    return tot


def _roll_distances(blocked, gate):
    """(c, g, g) int32 travel distances for a stone rolling
    EAST (+x) from every cell, under the W2 roll law
    (addendum SA): travel = min(gap to the first blocker
    ahead - 1, distance to the first gate cell ahead,
    g - 1), computed on the doubled ring; strictly-ahead
    search, so a stone's own cell never counts as its
    blocker. blocked / gate are (c, g, g) bool."""
    g = blocked.shape[-1]
    idx = jnp.arange(2 * g)

    def _next(mask):
        m2 = jnp.concatenate([mask, mask], axis=-1)
        val = jnp.where(m2, idx, 2 * g)
        rev = jnp.minimum.accumulate(val[..., ::-1], axis=-1)[..., ::-1]
        nxt = jnp.concatenate(
            [rev[..., 1:],
             jnp.full(rev.shape[:-1] + (1,), 2 * g, jnp.int32)],
            axis=-1)
        return (nxt - idx)[..., :g]

    d_block = _next(blocked)
    d_gate = _next(gate)
    return jnp.minimum(jnp.minimum(d_block - 1, d_gate), g - 1)


def _w2_resolve_objects(obj, pos, alive, action, river_x, g):
    """One tick of W2 object resolution (addendum SA), from
    the pre-move grids. Returns (obj_new, events (c,) int32).

    Pushers of an object cell in direction d = living agents
    whose chosen destination is that cell via d. The object's
    chosen direction = argmax count (ties to the lowest
    direction index N=0, E=1, S=2, W=3). Light stones on land
    roll (>= 1 pusher); heavy rocks move 1 cell (>= 2
    pushers); deposited objects move 1 cell (kind thresholds
    preserved). Rolls resolve against the pre-move grids and
    never land on a pre-move object cell; single-step moves
    resolve after rolls and cancel on a duplicated
    destination, a roller's final cell, or an occupied
    destination. Two rollers collide only across lines; both
    stay (contested destination)."""
    c, n = pos.shape[0], pos.shape[1]
    cidx = jnp.broadcast_to(jnp.arange(c)[:, None], (c, n))
    occa = jnp.zeros((c, g, g), dtype=jnp.int32)
    occa = occa.at[cidx, pos[:, :, 1], pos[:, :, 0]].add(
        alive.astype(jnp.int32))
    dest = (pos + ACTION_DELTAS[action]) % g
    push = jnp.zeros((c, g, g, 4), dtype=jnp.int32)
    mv = alive & (action < 4)
    push = push.at[cidx, dest[:, :, 1], dest[:, :, 0],
                   jnp.clip(action, 0, 3)].add(mv.astype(jnp.int32))
    best_count = push.max(axis=3)
    best_dir = push.argmax(axis=3)
    if river_x is not None:
        band = _band_mask(river_x, g)
        gate = band & (obj == OBJ_NONE) & (occa == 0)
    else:
        band = jnp.zeros((c, g, g), dtype=bool)
        gate = jnp.zeros((c, g, g), dtype=bool)
    in_river = band & (obj != OBJ_NONE)
    thr = jnp.where(obj == OBJ_ROCK, 2, 1)
    mover = (obj != OBJ_NONE) & (best_count >= thr)
    roller = mover & (obj == OBJ_STONE) & (~in_river)
    stepper = mover & (~roller)
    # ---- rolls (four directions off one east machinery)
    blocked = (obj != OBJ_NONE) | (occa > 0)
    bt = blocked.transpose(0, 2, 1)
    gt = gate.transpose(0, 2, 1)
    trav_e = _roll_distances(blocked, gate)
    trav_w = _roll_distances(blocked[..., ::-1],
                             gate[..., ::-1])[..., ::-1]
    trav_s = _roll_distances(bt, gt).transpose(0, 2, 1)
    trav_n = _roll_distances(bt[..., ::-1],
                             gt[..., ::-1])[..., ::-1].transpose(0, 2, 1)
    travel4 = jnp.stack([trav_n, trav_e, trav_s, trav_w], axis=3)
    roll_travel = jnp.take_along_axis(
        travel4, best_dir[..., None], axis=3)[..., 0]
    roll_travel = jnp.where(roller, roll_travel, 0)
    xs = jnp.broadcast_to(jnp.arange(g)[None, None, :], (c, g, g))
    ys = jnp.broadcast_to(jnp.arange(g)[None, :, None], (c, g, g))
    dxs = ACTION_DELTAS[:4, 0]
    dys = ACTION_DELTAS[:4, 1]
    fx = (xs + roll_travel * dxs[best_dir]) % g
    fy = (ys + roll_travel * dys[best_dir]) % g
    roll_moves = roller & (roll_travel > 0)
    base = jnp.arange(c)[:, None, None] * (g * g)
    flat_f = base + fy * g + fx
    cnt = jnp.zeros((c * g * g,), dtype=jnp.int32)
    cnt = cnt.at[flat_f.ravel()].add(roll_moves.astype(jnp.int32).ravel())
    contested = cnt[flat_f] > 1
    roll_moves = roll_moves & (~contested)
    # Apply-scatters write through a dummy slot: ONLY movers
    # write, at their (mutually distinct) destination index;
    # every non-mover writes to the extra slot N and is
    # sliced away. Indexing every cell instead would race a
    # mover's destination write against a non-mover's
    # identity write at the same flat index and silently
    # drop objects (the C2a conservation failure this form
    # replaces).
    n_cells = c * g * g
    roller_final = jnp.zeros((n_cells + 1,), dtype=bool)
    roller_final = roller_final.at[
        jnp.where(roll_moves.ravel(), flat_f.ravel(),
                  n_cells)].set(roll_moves.ravel())
    roller_final = roller_final[:n_cells].reshape(c, g, g)
    # apply rolls: clear the origins, then set the finals
    # (finals are distinct after the contest cut and never
    # coincide with a pre-move object cell).
    obj_new = jnp.where(roll_moves, OBJ_NONE, obj)
    obj_flat = jnp.concatenate(
        [obj_new.reshape(n_cells),
         jnp.zeros((1,), obj_new.dtype)])
    widx = jnp.where(roll_moves.ravel(), flat_f.ravel(), n_cells)
    obj_flat = obj_flat.at[widx].set(
        jnp.where(roll_moves.ravel(), OBJ_STONE, obj_flat[widx]))
    obj_new = obj_flat[:n_cells].reshape(c, g, g)
    # ---- single-step movers (rocks anywhere, deposits)
    sx = (xs + dxs[best_dir]) % g
    sy = (ys + dys[best_dir]) % g
    flat_s = base + sy * g + sx
    # destination reads on the pre-move grids, per cell
    dest_obj = obj[jnp.arange(c)[:, None, None], sy, sx]
    dest_agt = occa[jnp.arange(c)[:, None, None], sy, sx]
    scnt = jnp.zeros((c * g * g,), dtype=jnp.int32)
    scnt = scnt.at[flat_s.ravel()].add(stepper.astype(jnp.int32).ravel())
    step_ok = stepper & (dest_obj == OBJ_NONE) & (dest_agt == 0) \
        & (scnt[flat_s] <= 1) \
        & (~roller_final[jnp.arange(c)[:, None, None], sy, sx])
    # apply steps: clear the origins, then set the dests to
    # the origin cells' kinds (preserved verbatim), through
    # the same dummy-slot scatter.
    obj_new = jnp.where(step_ok, OBJ_NONE, obj_new)
    obj_flat = jnp.concatenate(
        [obj_new.reshape(n_cells),
         jnp.zeros((1,), obj_new.dtype)])
    src_flat = (base + ys * g + xs).ravel()
    widx = jnp.where(step_ok.ravel(), flat_s.ravel(), n_cells)
    obj_flat = obj_flat.at[widx].set(
        jnp.where(step_ok.ravel(), obj.ravel()[src_flat],
                  obj_flat[widx]))
    obj_new = obj_flat[:n_cells].reshape(c, g, g)
    events = (roll_moves.sum(axis=(1, 2))
              + step_ok.sum(axis=(1, 2))).astype(jnp.int32)
    return obj_new, events


def _w3_place_one(obj, agent_cells, cand_x, cand_y, want,
                  agent_flat, cidx):
    """RICHWORLD W3 greedy stone placement: one stone per
    wanting agent, candidate cells tried in order (cand
    axis 2, up to 5). A cell is free when it holds no
    object, was not already claimed in this call, and -
    when agent_cells (an occupancy grid) is given - holds
    no living agent. Competing claims on a cell resolve to
    the lowest agent index. Returns (obj_new, placed (c, n)
    bool)."""
    c, n = want.shape
    g = obj.shape[1]
    placed = jnp.zeros((c, n), dtype=bool)
    claimed = jnp.zeros((c, g, g), dtype=jnp.int32)
    big = c * n + 1
    for k in range(cand_x.shape[2]):
        cx = cand_x[:, :, k]
        cy = cand_y[:, :, k]
        free = (obj[cidx, cy, cx] == OBJ_NONE) \
            & (claimed[cidx, cy, cx] == 0)
        if agent_cells is not None:
            free = free & (agent_cells[cidx, cy, cx] == 0)
        w = want & (~placed) & free
        cf = (cidx * g * g + cy * g + cx).ravel()
        win = jnp.full((c * g * g,), big, jnp.int32)
        win = win.at[cf].min(
            jnp.where(w, agent_flat, big).ravel())
        won = w & (win[cf].reshape(c, n) == agent_flat)
        n_cells = c * g * g
        obj_flat = jnp.concatenate(
            [obj.reshape(n_cells),
             jnp.zeros((1,), obj.dtype)])
        obj_flat = obj_flat.at[jnp.where(
            won.ravel(), cf, n_cells)].set(OBJ_STONE)
        obj = obj_flat[:n_cells].reshape(c, g, g)
        claimed = claimed.at[cidx, cy, cx].max(
            won.astype(jnp.int32))
        placed = placed | won
    return obj, placed


# ---------------------------------------------------------------- engine
class Engine:
    def __init__(self, cfg: EcoConfig):
        self.cfg = cfg
        g = cfg.grid
        # disk offsets for world patches: dx^2+dy^2 <= 4 (13 cells)
        self._offsets = [(dx, dy) for dx in range(-2, 3) for dy in range(-2, 3)
                         if dx * dx + dy * dy <= 4]
        self._lifetime = jax.jit(
            functools.partial(self._lifetime_impl, cfg=cfg),
            static_argnames=("mode", "zero_decoder", "collect"))
        self._step_gen = jax.jit(
            functools.partial(self._step_generation_impl, cfg=cfg))

    # ---------------- world / culture init ----------------
    def init_cultures(self, key, n_cultures: int) -> Dict:
        cfg = self.cfg
        g, n = cfg.grid, cfg.pop
        ks = jax.random.split(key, 6)
        # patches -> fertility / initial food
        centers = jax.random.randint(ks[0], (n_cultures, cfg.n_patches, 2), 0, g)
        cidx = jnp.repeat(jnp.arange(n_cultures), cfg.n_patches)
        patch = jnp.zeros((n_cultures, g, g), dtype=bool)
        for ox, oy in self._offsets:
            xs = (centers[:, :, 0].ravel() + ox) % g
            ys = (centers[:, :, 1].ravel() + oy) % g
            patch = patch.at[cidx, ys, xs].set(True)
        fertility = jnp.where(patch, PATCH_REGROWTH, BASE_REGROWTH).astype(jnp.float32)
        prob = jnp.clip(INITIAL_FOOD_RATE + PATCH_FOOD_BONUS * patch.astype(jnp.float32),
                        0.0, 0.8)
        food = (jax.random.uniform(ks[1], (n_cultures, g, g)) < prob).astype(jnp.int32)
        genomes = _fresh_genomes(ks[2], n_cultures, n, cfg.table_states(),
                                 memory=cfg.memory or cfg.sense2,
                                 na=_action_width(cfg))
        pos = jax.random.randint(ks[3], (n_cultures, n, 2), 0, g).astype(jnp.int32)
        return {"genomes": genomes, "food": food, "fertility": fertility, "pos": pos}

    # ---------------- sensory ----------------
    def _sensory(self, food, pos, alive, pred_pos, decoy_pos=None,
                 pred_b_pos=None, slow_pos=None,
                 pred_c_pos=None, pred_c_on=None,
                 hunt_pos=None, hunt_on=None,
                 prey_pos=None, prey_alive=None,
                 obj_grid=None, dyn_pos=None, dyn_active=None,
                 pred_on=None):
        """11-bit sensory state [C,N] int32. Bit 9 = decoy within
        Chebyshev <= 2 (decoy worlds only; inert 0 in every other
        world — it is the disabled big-food slot); bit 10 = predator
        within Chebyshev <= 2 (predator worlds only); bit 11 =
        predator species B within Chebyshev <= 2 (predator_b
        worlds only; the sensorium is 4096 states there). In
        predator_slow (graded) worlds slow_pos is the SLOW
        predator: bit 10 = EITHER predator within radius and
        bit 9 (CLASS_BIT) = the FAST predator within radius.
        BASE-NPRED (14-bit worlds, 16384 states): bit 12 =
        predator C within Chebyshev <= 4 (predator_c worlds;
        pred_c_on is the presence flag), bit 13 = the huntable H
        within Chebyshev <= 2 (huntable worlds; hunt_on is H's
        present-and-alive flag), and bit 9 is REUSED for small
        prey: any living prey within Chebyshev <= 2 (prey worlds;
        living prey also register as bodies on bits 5-8)."""
        cfg = self.cfg
        g, c, n = cfg.grid, food.shape[0], pos.shape[1]
        x, y = pos[:, :, 0], pos[:, :, 1]
        cidx = jnp.broadcast_to(jnp.arange(c)[:, None], (c, n))

        def fat(dy, dx):
            return food[cidx, (y + dy) % g, (x + dx) % g]

        obs = fat(0, 0)
        obs = obs | (fat(-1, 0) << 1) | (fat(0, 1) << 2) | (fat(1, 0) << 3) | (fat(0, -1) << 4)
        occ = jnp.zeros((c, g, g), dtype=jnp.int32)
        occ = occ.at[cidx, y, x].add(alive.astype(jnp.int32))
        if self.cfg.prey and prey_pos is not None:
            # BASE-NPRED: living prey register as bodies on the
            # same occupancy grid that feeds bits 5-8 (study §2).
            pcidx = jnp.broadcast_to(jnp.arange(c)[:, None],
                                     prey_pos.shape[:2])
            occ = occ.at[pcidx, prey_pos[:, :, 1],
                         prey_pos[:, :, 0]].add(
                             prey_alive.astype(jnp.int32))
        if self.cfg.objects and obj_grid is not None:
            # RICHWORLD W2: objects are bodies - they register
            # on the same occupancy grid that feeds bits 5-8
            # (the prey-body precedent; the W2 census form:
            # adjacency-sensed, no new sense bit).
            occ = occ + (obj_grid != OBJ_NONE).astype(jnp.int32)

        def oat(dy, dx):
            return occ[cidx, (y + dy) % g, (x + dx) % g] > 0

        obs = obs | (oat(-1, 0).astype(jnp.int32) << 5) | (oat(0, 1).astype(jnp.int32) << 6) \
            | (oat(1, 0).astype(jnp.int32) << 7) | (oat(0, -1).astype(jnp.int32) << 8)
        if cfg.sense2:
            # sense2-v1 bit 12 (RING): any living occupant at
            # Chebyshev distance EXACTLY 2 - the 16 ring cells of
            # the same occupancy grid (occupants at distance <= 1
            # are bits 5-8's business; dead agents never entered
            # the grid). Bit 11 stays 0 here: the production
            # engine holds no stocks (the trade engine writes
            # DEF). Keyed on the flag only.
            ring = jnp.zeros((c, n), dtype=bool)
            for dy in (-2, -1, 0, 1, 2):
                for dx in (-2, -1, 0, 1, 2):
                    if max(abs(dy), abs(dx)) == 2:
                        ring = ring | oat(dy, dx)
            obs = obs | (ring.astype(jnp.int32) << SENSE2_BIT_RING)
        if self.cfg.predator:
            dx = jnp.abs(x - pred_pos[:, 0:1])
            dx = jnp.minimum(dx, g - dx)
            dy = jnp.abs(y - pred_pos[:, 1:2])
            dy = jnp.minimum(dy, g - dy)
            near = jnp.maximum(dx, dy) <= PREDATOR_DETECT_RADIUS
            if pred_on is not None:
                # CORES-0P: an absent main predator (parked
                # at (-1,-1)) is sensed by nobody - the
                # pred_c_on mask form. In graded worlds this
                # masks the FAST predator's near only.
                near = near & pred_on[:, None]
            if self.cfg.predator_slow and slow_pos is not None:
                # 3V graded worlds: bit 10 = either predator
                # near (production detection semantics); bit 9
                # = the FAST predator near (the class signal).
                dxs = jnp.abs(x - slow_pos[:, 0:1])
                dxs = jnp.minimum(dxs, g - dxs)
                dys = jnp.abs(y - slow_pos[:, 1:2])
                dys = jnp.minimum(dys, g - dys)
                near_slow = jnp.maximum(dxs, dys) <= PREDATOR_DETECT_RADIUS
                obs = obs | ((near | near_slow).astype(jnp.int32)
                             << PREDATOR_BIT)
                obs = obs | (near.astype(jnp.int32) << CLASS_BIT)
            else:
                obs = obs | (near.astype(jnp.int32) << PREDATOR_BIT)
        if self.cfg.decoy and decoy_pos is not None:
            dx = jnp.abs(x - decoy_pos[:, 0:1])
            dx = jnp.minimum(dx, g - dx)
            dy = jnp.abs(y - decoy_pos[:, 1:2])
            dy = jnp.minimum(dy, g - dy)
            near = jnp.maximum(dx, dy) <= DECOY_DETECT_RADIUS
            obs = obs | (near.astype(jnp.int32) << DECOY_BIT)
        if self.cfg.predator_b and pred_b_pos is not None:
            dx = jnp.abs(x - pred_b_pos[:, 0:1])
            dx = jnp.minimum(dx, g - dx)
            dy = jnp.abs(y - pred_b_pos[:, 1:2])
            dy = jnp.minimum(dy, g - dy)
            near = jnp.maximum(dx, dy) <= PREDATOR_B_DETECT_RADIUS
            # SOCIETY-0R: an absent B is parked at (-1,-1)
            # and is sensed by nobody - the parked position
            # itself is the presence carrier (no state key
            # is added, so the flags-off final surface is
            # unchanged); without this mask the wrap
            # distance would put a parked B on the corner
            # agent's sensor.
            near = near & (pred_b_pos[:, 0:1] >= 0)
            obs = obs | (near.astype(jnp.int32) << PREDATOR_B_BIT)
        if self.cfg.predator_c and pred_c_pos is not None:
            dx = jnp.abs(x - pred_c_pos[:, 0:1])
            dx = jnp.minimum(dx, g - dx)
            dy = jnp.abs(y - pred_c_pos[:, 1:2])
            dy = jnp.minimum(dy, g - dy)
            near = jnp.maximum(dx, dy) <= PREDATOR_C_DETECT_RADIUS
            if pred_c_on is not None:
                near = near & pred_c_on[:, None]
            obs = obs | (near.astype(jnp.int32) << PREDATOR_C_BIT)
        if self.cfg.huntable and hunt_pos is not None:
            dx = jnp.abs(x - hunt_pos[:, 0:1])
            dx = jnp.minimum(dx, g - dx)
            dy = jnp.abs(y - hunt_pos[:, 1:2])
            dy = jnp.minimum(dy, g - dy)
            near = jnp.maximum(dx, dy) <= HUNTABLE_DETECT_RADIUS
            if hunt_on is not None:
                near = near & hunt_on[:, None]
            obs = obs | (near.astype(jnp.int32) << HUNTABLE_BIT)
        if self.cfg.prey and prey_pos is not None:
            dxp = jnp.abs(x[:, :, None] - prey_pos[:, None, :, 0])
            dxp = jnp.minimum(dxp, g - dxp)
            dyp = jnp.abs(y[:, :, None] - prey_pos[:, None, :, 1])
            dyp = jnp.minimum(dyp, g - dyp)
            near_p = (jnp.maximum(dxp, dyp) <= PREY_DETECT_RADIUS) \
                & prey_alive[:, None, :]
            obs = obs | (near_p.any(axis=2).astype(jnp.int32)
                         << PREY_BIT)
        if self.cfg.dyn_entity and dyn_pos is not None:
            # DYNFACT-1: bit 10 (the production predator bit) is
            # set iff at least one ACTIVE X slot is within
            # Chebyshev <= dyn_detect_radius of the agent. X
            # writes no occupancy bit and does not block
            # movement (design_dynamic_entities.md SS4.3).
            dxd = jnp.abs(x[:, :, None] - dyn_pos[:, None, :, 0])
            dxd = jnp.minimum(dxd, g - dxd)
            dyd = jnp.abs(y[:, :, None] - dyn_pos[:, None, :, 1])
            dyd = jnp.minimum(dyd, g - dyd)
            near_d = (jnp.maximum(dxd, dyd)
                      <= self.cfg.dyn_detect_radius) \
                & dyn_active[:, None, :]
            obs = obs | (near_d.any(axis=2).astype(jnp.int32)
                         << PREDATOR_BIT)
        return obs

    # ---------------- one lifetime (scan over ticks) ----------------
    def _lifetime_impl(self, key, genomes, food0, fertility, pos0,
                       mode: int, zero_decoder: bool, collect: bool,
                       pred_init, decoy_init=None, pred_b_init=None,
                       slow_init=None, pred_c_init=None, hunt_init=None,
                       prey_init=None, carcass_init=None,
                       obj_init=None, river_init=None,
                       dyn_init=None, craft_init=None,
                       emit_stream=None,
                       cfg: EcoConfig = None):  # cfg always bound by callers/partial
        g, n, steps = cfg.grid, cfg.pop, cfg.steps
        # RICHWORLD W3: the action width (7 in craft worlds,
        # 5 elsewhere - identical graphs when craft is off).
        na = _action_width(cfg)
        c = food0.shape[0]
        cidx = jnp.broadcast_to(jnp.arange(c)[:, None], (c, n))
        aidx = jnp.broadcast_to(jnp.arange(n)[None, :], (c, n))
        eye = jnp.eye(n, dtype=bool)[None, :, :]
        # DYNFACT-1: every dyn random stream (slot init, open-
        # loop steps, respawn candidates, hazard Bernoulli) is
        # registered against the LIFETIME key - the impl's key
        # argument - not the residual key after the entity-init
        # splits below (design_dynamic_entities.md SS4.3/SS4.5).
        life_key = key

        if pred_init is None:
            k_pred, key = jax.random.split(key)
            pred_pos = jax.random.randint(k_pred, (c, 2), 0, g).astype(jnp.int32)
        else:
            pred_pos = pred_init
        # CORES-0P: the main predator's presence draw - the
        # NPRED presence form verbatim (predator C, SS7.2): a
        # per-lifetime Bernoulli from a fold_in stream no
        # other consumer uses (555000; C uses 555001, H
        # 555002; fold_in does not consume the key, so no
        # other stream moves). An absent predator sits at
        # (-1,-1) with pred_on False (the production
        # absent-form); sensing, pursuit and the catch all
        # key on the flag. A planted pred_init is present by
        # construction (the pred_c_init precedent). At
        # presence_a = 1.0 the flag is all-True, pred_pos is
        # untouched, and every downstream value is
        # bit-identical to the pre-delta engine.
        if cfg.predator:
            if pred_init is not None:
                pred_on = jnp.ones((c,), dtype=bool)
            else:
                u_a = jax.random.uniform(
                    jax.random.fold_in(key, 555000), (c,))
                pred_on = u_a < cfg.presence_a
                pred_pos = jnp.where(pred_on[:, None], pred_pos, -1)
        else:
            pred_on = None
        # 1T: the decoy's initial cell is drawn IMMEDIATELY AFTER the
        # predator's (mirrors 1L), so paired conditions start both
        # entities from the same stream position.
        if cfg.decoy:
            if decoy_init is None:
                k_decoy, key = jax.random.split(key)
                decoy_pos = jax.random.randint(k_decoy, (c, 2), 0, g).astype(jnp.int32)
            else:
                decoy_pos = decoy_init
        else:
            decoy_pos = None
        # 2M: predator B's initial cell is drawn after the decoy's
        # (same stream convention); only in predator_b worlds, so
        # every other world's key stream is untouched.
        if cfg.predator_b:
            if pred_b_init is None:
                k_pb, key = jax.random.split(key)
                pred_b_pos = jax.random.randint(k_pb, (c, 2), 0, g).astype(jnp.int32)
            else:
                pred_b_pos = pred_b_init
            # SOCIETY-0R: B's presence draw - the NPRED
            # presence form verbatim (predator C, SS7.2): a
            # per-lifetime Bernoulli from a fold_in stream
            # no other consumer uses (555003; A uses 555000,
            # C 555001, H 555002; fold_in does not consume
            # the key, so no other stream moves). An absent
            # B sits at (-1,-1); sensing, pursuit and the
            # catch all key on the parked position (the
            # phase gate and the sensory mask read
            # pred_b_pos >= 0 - a present B is always
            # on-grid, so the carrier is exact, and no
            # state key is added). A planted pred_b_init
            # is present by construction (the pred_init
            # precedent). At presence_b = 1.0 the draw is
            # all-present, pred_b_pos is untouched, and
            # every downstream value is bit-identical to
            # the pre-delta engine.
            if pred_b_init is not None:
                pred_b_on = jnp.ones((c,), dtype=bool)
            else:
                u_b = jax.random.uniform(
                    jax.random.fold_in(key, 555003), (c,))
                pred_b_on = u_b < cfg.presence_b
                pred_b_pos = jnp.where(pred_b_on[:, None],
                                        pred_b_pos, -1)
        else:
            pred_b_pos = None
            pred_b_on = None
        # 3V: the SLOW predator's initial cell is drawn after
        # predator B's (same stream convention); only in
        # predator_slow worlds, so every other world's key
        # stream is untouched.
        if cfg.predator_slow:
            if slow_init is None:
                k_slow, key = jax.random.split(key)
                slow_pos = jax.random.randint(k_slow, (c, 2), 0, g).astype(jnp.int32)
            else:
                slow_pos = slow_init
        else:
            slow_pos = None
        # BASE-NPRED (design §7.2): predator C's cell is drawn
        # after the slow predator's (same stream convention);
        # only in predator_c worlds, so every other world's key
        # stream is untouched. Presence is a per-lifetime
        # Bernoulli draw from a fold_in stream no other consumer
        # uses; an absent C sits at (-1,-1) with its on-flag
        # False (the production absent-form). A planted
        # pred_c_init = (pos, on) overrides both (testability).
        if cfg.predator_c:
            if pred_c_init is not None:
                pred_c_pos, pred_c_on = pred_c_init
            else:
                k_pc, key = jax.random.split(key)
                pred_c_pos = jax.random.randint(
                    k_pc, (c, 2), 0, g).astype(jnp.int32)
                u_c = jax.random.uniform(
                    jax.random.fold_in(key, 555001), (c,))
                pred_c_on = u_c < cfg.presence_c
                pred_c_pos = jnp.where(pred_c_on[:, None],
                                        pred_c_pos, -1)
        else:
            pred_c_pos = None
            pred_c_on = None
        # BASE-NPRED: the huntable H, drawn after C. Presence
        # likewise; an absent H sits at (-1,-1), not alive.
        # hunt_init = (pos, damage, alive) plants a constructed
        # state (the S0-6 minis plant mid-damage / dead H).
        if cfg.huntable:
            if hunt_init is not None:
                hunt_pos, hunt_damage0, hunt_alive0 = hunt_init
            else:
                k_h, key = jax.random.split(key)
                hunt_pos = jax.random.randint(
                    k_h, (c, 2), 0, g).astype(jnp.int32)
                u_h = jax.random.uniform(
                    jax.random.fold_in(key, 555002), (c,))
                hunt_alive0 = u_h < cfg.presence_h
                hunt_pos = jnp.where(hunt_alive0[:, None],
                                     hunt_pos, -1)
                hunt_damage0 = jnp.zeros(c, jnp.int32)
        else:
            hunt_pos = None
            hunt_damage0 = None
            hunt_alive0 = None
        # BASE-NPRED: the small prey, drawn after H (uniform
        # cells; the >= Cheb 8 placement constraint is registered
        # for respawns only). prey_init plants positions.
        if cfg.prey:
            if prey_init is not None:
                prey_pos0 = prey_init
            else:
                k_py, key = jax.random.split(key)
                prey_pos0 = jax.random.randint(
                    k_py, (c, PREY_N, 2), 0, g).astype(jnp.int32)
        else:
            prey_pos0 = None
        # SOCIETY-0 strike port (design SS8.2): per-agent
        # per-lifetime mass m ~ U[0.5, 1.5], drawn from a
        # fold_in stream on the lifetime key (fold_in does
        # not consume the key, so no other stream moves).
        # Mass is not heritable and is never sensed - it is
        # strike physics only (the PA host's fmass form).
        if cfg.strike:
            soc_mass = 0.5 + jax.random.uniform(
                jax.random.fold_in(life_key, STRIKE_MASS_SALT),
                (c, n)).astype(jnp.float32)
        else:
            soc_mass = None
        # BASE-NPRED: the carcass stock grid (huntable worlds);
        # carcass_init plants a stock field (the S0-6 accounting
        # minis). dealer_mask marks agents whose SPAWN cell held
        # carcass stock - the m2 dealer construction's form.
        if cfg.huntable:
            carcass0 = carcass_init if carcass_init is not None \
                else jnp.zeros((c, g, g), jnp.float32)
            dealer_mask0 = carcass0[
                jnp.broadcast_to(jnp.arange(c)[:, None], (c, n)),
                pos0[:, :, 1], pos0[:, :, 0]] > 0
        else:
            carcass0 = None
            dealer_mask0 = None
        # RICHWORLD W2 (design_w2_stage0_addendum.md SA): the
        # river band state + the object grid. river_x is the
        # band's west column per culture; at init the band masks
        # food and the far strip's patch fertility takes the
        # registered premium for the lifetime (both rebind the
        # locals the tick loop closes over). Objects are placed
        # on patch cells (fertility == PATCH_REGROWTH), never in
        # the band, from a fold_in stream no other consumer
        # uses; ranks by uniform score: the first dose // 2 are
        # rocks, the rest stones. obj_init / river_init plant
        # constructed states (the W2 minis). Entity starts
        # inside the band relocate to the west-bank cell of
        # their row; absent entities (at -1) are untouched,
        # and agent spawns (pos0) are NOT relocated.
        if cfg.river:
            if river_init is not None:
                river_x = jnp.broadcast_to(
                    jnp.asarray(river_init, dtype=jnp.int32),
                    (c,)).astype(jnp.int32)
            else:
                river_x = jnp.full((c,), cfg.river_x0, jnp.int32)
            band0 = _band_mask(river_x, g)
            food0 = jnp.where(band0, 0, food0)
            far_cols = jnp.stack(
                [(river_x - k) % g
                 for k in range(1, RIVER_FAR_WIDTH + 1)], axis=1)
            far_mask = (jnp.arange(g)[None, :, None]
                        == far_cols[:, None, :]).any(axis=2)
            far_patch = jnp.broadcast_to(
                far_mask[:, None, :], (c, g, g)) \
                & (fertility > BASE_REGROWTH)
            fertility = jnp.where(
                far_patch, PATCH_REGROWTH * cfg.river_premium,
                fertility).astype(jnp.float32)

            def _out_of_band(p):
                inb = (p[:, 0] == river_x) \
                    | (p[:, 0] == (river_x + 1) % g)
                nx = jnp.where(inb, (river_x - 1) % g, p[:, 0])
                return jnp.stack([nx, p[:, 1]], axis=1)
            pred_pos = _out_of_band(pred_pos)
            if decoy_pos is not None:
                decoy_pos = _out_of_band(decoy_pos)
            if pred_b_pos is not None:
                pred_b_pos = _out_of_band(pred_b_pos)
            if slow_pos is not None:
                slow_pos = _out_of_band(slow_pos)
            if pred_c_pos is not None:
                pred_c_pos = _out_of_band(pred_c_pos)
            if hunt_pos is not None:
                hunt_pos = _out_of_band(hunt_pos)
            if prey_pos0 is not None:
                inb = (prey_pos0[:, :, 0] == river_x[:, None]) \
                    | (prey_pos0[:, :, 0]
                       == ((river_x + 1) % g)[:, None])
                prey_pos0 = jnp.stack(
                    [jnp.where(inb, (river_x - 1)[:, None] % g,
                               prey_pos0[:, :, 0]),
                     prey_pos0[:, :, 1]], axis=2)
        else:
            river_x = None
        if cfg.objects:
            if obj_init is not None:
                obj0 = obj_init
            else:
                cells = fertility > BASE_REGROWTH
                if cfg.river:
                    cells = cells & (~band0)
                score = jax.random.uniform(
                    jax.random.fold_in(key, 9186), (c, g * g))
                score = jnp.where(cells.reshape(c, g * g),
                                  score, -1.0)
                order = jnp.argsort(-score, axis=1)
                dose = cfg.objects_dose
                heavy = dose // 2
                obj_flat = jnp.zeros((c, g * g), jnp.int32)
                cidx0 = jnp.arange(c)
                for r in range(dose):
                    kind = OBJ_ROCK if r < heavy else OBJ_STONE
                    obj_flat = obj_flat.at[cidx0, order[:, r]].set(kind)
                obj0 = obj_flat.reshape(c, g, g)
        else:
            obj0 = None
        # 2L: larder worlds replace the fertility food field with
        # ephemeral rich patches. The lifetime's food IS the union
        # of the live patches' disks; food0/fertility do not drive
        # dynamics (fertility is still rolled by shifted eval
        # conditions, cosmetically). Spawn-privacy premise counts
        # are taken at this initial spawn.
        if cfg.larder:
            k_patch, key = jax.random.split(key)
            patch_pos = jax.random.randint(
                k_patch, (c, LARDER_PATCHES, 2), 0, g).astype(jnp.int32)
            patch_age = jnp.zeros((c, LARDER_PATCHES), jnp.int32)
            lar_sense_num0, lar_sense_den0 = _patch_sense_counts(
                patch_pos, pos0, jnp.ones((c, n), dtype=bool), g)
            food0 = _patch_food(patch_pos, g, self._offsets)
        else:
            patch_pos = None
            patch_age = None

        # DYNFACT-1: the generic entity X's slots. Slot j's
        # initial cell is drawn from fold_in(lifetime_key,
        # 44001 + 7919*j), uniform on the grid with no minimum-
        # distance constraint (the production predator spawn
        # form) - the stream is common across arms, so slot 0
        # starts at the same cell in every arm for the same
        # lifetime key. dyn_init plants positions (constructed
        # minis / paired evaluation starts). All slots start
        # active with timer 0.
        if cfg.dyn_entity:
            if dyn_init is not None:
                dyn_pos0 = dyn_init.astype(jnp.int32)
            else:
                dyn_pos0 = jnp.stack([
                    jax.random.randint(
                        jax.random.fold_in(life_key, 44001 + 7919 * j),
                        (c, 2), 0, g).astype(jnp.int32)
                    for j in range(cfg.dyn_n)], axis=1)
            dyn_active0 = jnp.ones((c, cfg.dyn_n), dtype=bool)
            dyn_timer0 = jnp.zeros((c, cfg.dyn_n), jnp.int32)
        else:
            dyn_pos0 = None
            dyn_active0 = None
            dyn_timer0 = None

        # RICHWORLD W2 SCREEN (design_w2_screen.md S2 E3):
        # the placement twin - the initial object grid's
        # spatial statistics, carried through the lifetime
        # untouched so lifetime_metrics can pair each final
        # grid with its own lifetime's shuffle draw.
        if cfg.objects:
            w2_init_adj, w2_init_nbr, w2_init_line = \
                _w2_grid_stats(obj0)
        else:
            w2_init_adj = w2_init_nbr = w2_init_line = None

        init = {
            "pos": pos0.astype(jnp.int32),
            "energy": jnp.full((c, n), INITIAL_ENERGY, jnp.float32),
            "alive": jnp.ones((c, n), dtype=bool),
            "eaten": jnp.zeros((c, n), dtype=jnp.int32),
            "food": food0.astype(jnp.int32),
            "visits": jnp.zeros((c, n, g, g), dtype=jnp.uint8),
            "harvests": jnp.zeros((c, n, g, g), dtype=jnp.uint8),
            "q_base": jnp.zeros((c, n, cfg.table_states(), na), jnp.float32),
            "q_dec": (jnp.zeros((c, n, cfg.alphabet, N_BEARING_BINS, na), jnp.float32)
                      if zero_decoder else genomes["decoder"].astype(jnp.float32)),
            "pred_pos": pred_pos,
            **({"pred_on": pred_on} if cfg.predator else {}),
            **({"emit_age": jnp.full((c, n), 10 ** 6, jnp.int32),
                "eav_tgt_recent": jnp.zeros(c, jnp.int32),
                "eav_tgt_total": jnp.zeros(c, jnp.int32),
                "eav_recent_frac": jnp.zeros(c, jnp.float32),
                "eav_kills_recent": jnp.zeros(c, jnp.int32),
                "eav_kills_total": jnp.zeros(c, jnp.int32),
                "eav_exp_recent": jnp.zeros(c, jnp.int32),
                "eav_exp_quiet": jnp.zeros(c, jnp.int32)} if cfg.eavesdrop else {}),
            **({"patch_pos": patch_pos, "patch_age": patch_age,
                "lar_sense_num": lar_sense_num0,
                "lar_sense_den": lar_sense_den0,
                "lar_events": jnp.full((c,), LARDER_PATCHES, jnp.int32),
                "lar_respawns": jnp.zeros(c, jnp.int32),
                "lar_patch_harv": jnp.zeros(c, jnp.int32),
                "lar_harv_total": jnp.zeros(c, jnp.int32)} if cfg.larder else {}),
            **({"pred_b_pos": pred_b_pos,
                "pred_b_kills": jnp.zeros(c, jnp.int32),
                "m2a_sig": jnp.zeros(c, jnp.int32), "m2a_opp": jnp.zeros(c, jnp.int32),
                "m2b_sig": jnp.zeros(c, jnp.int32), "m2b_opp": jnp.zeros(c, jnp.int32),
                "m2d_sig": jnp.zeros(c, jnp.int32), "m2d_opp": jnp.zeros(c, jnp.int32),
                "m2n_sig": jnp.zeros(c, jnp.int32), "m2n_opp": jnp.zeros(c, jnp.int32),
                "m2a_tok": jnp.zeros((c, cfg.alphabet), jnp.int32),
                "m2b_tok": jnp.zeros((c, cfg.alphabet), jnp.int32)} if cfg.predator_b else {}),
            **({"slow_pos": slow_pos,
                "fast_kills": jnp.zeros(c, jnp.int32),
                "slow_kills": jnp.zeros(c, jnp.int32),
                "gfast_sig": jnp.zeros(c, jnp.int32), "gfast_opp": jnp.zeros(c, jnp.int32),
                "gslow_sig": jnp.zeros(c, jnp.int32), "gslow_opp": jnp.zeros(c, jnp.int32),
                "gfast_tok": jnp.zeros((c, cfg.alphabet), jnp.int32),
                "gslow_tok": jnp.zeros((c, cfg.alphabet), jnp.int32),
                "gnone_sig": jnp.zeros(c, jnp.int32), "gnone_opp": jnp.zeros(c, jnp.int32),
                "sflee_tn": jnp.zeros(c, jnp.int32), "sflee_td": jnp.zeros(c, jnp.int32),
                "sflee_nn": jnp.zeros(c, jnp.int32), "sflee_nd": jnp.zeros(c, jnp.int32)} if cfg.predator_slow else {}),
            **({"pred_c_pos": pred_c_pos,
                "pred_c_on": pred_c_on,
                "pred_c_kills": jnp.zeros(c, jnp.int32)} if cfg.predator_c else {}),
            **({"hunt_pos": hunt_pos,
                "hunt_damage": hunt_damage0,
                "hunt_alive": hunt_alive0,
                "carcass": carcass0,
                "dealer_mask": dealer_mask0,
                "h_kills": jnp.zeros(c, jnp.int32),
                "mob_ticks": jnp.zeros(c, jnp.int32),
                "h_mobb_kills": jnp.zeros(c, jnp.int32),
                "carcass_harvested_total": jnp.zeros(c, jnp.float32),
                "carcass_harvested_by_dealers": jnp.zeros(c, jnp.float32),
                "rsp_h_app": jnp.zeros((c, cfg.alphabet + 1), jnp.int32),
                "rsp_h_flee": jnp.zeros((c, cfg.alphabet + 1), jnp.int32),
                "rsp_a_app": jnp.zeros((c, cfg.alphabet + 1), jnp.int32),
                "rsp_a_flee": jnp.zeros((c, cfg.alphabet + 1), jnp.int32)} if cfg.huntable else {}),
            **({"prey_pos": prey_pos0,
                "prey_alive": jnp.ones((c, PREY_N), dtype=bool),
                "prey_timer": jnp.zeros((c, PREY_N), jnp.int32),
                "prey_eaten": jnp.zeros(c, jnp.int32),
                "prey_opp": jnp.zeros(c, jnp.int32)} if cfg.prey else {}),
            **({"obj": obj0,
                "w2_push_opp": jnp.zeros(c, jnp.int32),
                "w2_push_events": jnp.zeros(c, jnp.int32),
                "w2_ford_ticks": jnp.zeros(c, jnp.int32),
                "w2_ford_cross": jnp.zeros(c, jnp.int32),
                "w2_side": jnp.zeros((c, n), jnp.int32),
                "w2_onford": jnp.zeros((c, n), dtype=bool),
                "w2_kill_dens_sum": jnp.zeros(c, jnp.float32),
                "w2_kill_dens_n": jnp.zeros(c, jnp.int32),
                "w2_init_adj_frac": w2_init_adj,
                "w2_init_nbr_mean": w2_init_nbr,
                "w2_init_line_share": w2_init_line}
               if cfg.objects else {}),
            **({"river_x": river_x,
                "w2_ford_opp": jnp.zeros(c, jnp.int32),
                "w2_far_opp": jnp.zeros(c, jnp.int32),
                "w2_ford_complete_tick": jnp.full((c,), -1, jnp.int32)}
               if cfg.river else {}),
            **({"npc_a_sig": jnp.zeros(c, jnp.int32), "npc_a_opp": jnp.zeros(c, jnp.int32),
                "npc_b_sig": jnp.zeros(c, jnp.int32), "npc_b_opp": jnp.zeros(c, jnp.int32),
                "npc_c_sig": jnp.zeros(c, jnp.int32), "npc_c_opp": jnp.zeros(c, jnp.int32),
                "npc_h_sig": jnp.zeros(c, jnp.int32), "npc_h_opp": jnp.zeros(c, jnp.int32),
                "npc_p_sig": jnp.zeros(c, jnp.int32), "npc_p_opp": jnp.zeros(c, jnp.int32),
                "npc_n_sig": jnp.zeros(c, jnp.int32), "npc_n_opp": jnp.zeros(c, jnp.int32),
                "npc_a_tok": jnp.zeros((c, cfg.alphabet), jnp.int32),
                "npc_b_tok": jnp.zeros((c, cfg.alphabet), jnp.int32),
                "npc_c_tok": jnp.zeros((c, cfg.alphabet), jnp.int32),
                "npc_h_tok": jnp.zeros((c, cfg.alphabet), jnp.int32),
                "npc_p_tok": jnp.zeros((c, cfg.alphabet), jnp.int32)}
               if (cfg.predator_c or cfg.huntable or cfg.prey) else {}),
            **({"decoy_pos": decoy_pos,
                "ctxp_sig": jnp.zeros(c, jnp.int32), "ctxp_opp": jnp.zeros(c, jnp.int32),
                "ctxd_sig": jnp.zeros(c, jnp.int32), "ctxd_opp": jnp.zeros(c, jnp.int32),
                "ctxb_sig": jnp.zeros(c, jnp.int32), "ctxb_opp": jnp.zeros(c, jnp.int32),
                "ctxn_sig": jnp.zeros(c, jnp.int32), "ctxn_opp": jnp.zeros(c, jnp.int32),
                "decoy_opp": jnp.zeros(c, jnp.int32),
                "decoy_kills": jnp.zeros(c, jnp.int32)} if cfg.decoy else {}),
            "sent": jnp.zeros((c, n), dtype=jnp.int32),
            "pred_sig": jnp.zeros(c, jnp.int32), "pred_opp": jnp.zeros(c, jnp.int32),
            "nopred_sig": jnp.zeros(c, jnp.int32), "nopred_opp": jnp.zeros(c, jnp.int32),
            "sf_sig": jnp.zeros(c, jnp.int32), "sf_opp": jnp.zeros(c, jnp.int32),
            "nosf_sig": jnp.zeros(c, jnp.int32), "nosf_opp": jnp.zeros(c, jnp.int32),
            "flee_tn": jnp.zeros(c, jnp.int32), "flee_td": jnp.zeros(c, jnp.int32),
            "flee_nn": jnp.zeros(c, jnp.int32), "flee_nd": jnp.zeros(c, jnp.int32),
            "pred_kills": jnp.zeros(c, jnp.int32),
            "early_food": jnp.zeros(c, jnp.int32), "late_food": jnp.zeros(c, jnp.int32),
            **({"mem": jnp.zeros((c, n), dtype=jnp.int32),
                "mem_opp": jnp.zeros((c, 2), dtype=jnp.int32),
                "mem_act": jnp.zeros((c, 2, N_ACTIONS), dtype=jnp.int32),
                "mem_trans": jnp.zeros(c, dtype=jnp.int32)}
               if (cfg.memory or cfg.sense2) else {}),
            **({"occ_prev": jnp.zeros((c, n), dtype=bool),
                "occ_threat": jnp.zeros(c, dtype=jnp.int32),
                "occ_class": jnp.zeros(c, dtype=jnp.int32),
                "occ_show": jnp.zeros(c, dtype=jnp.int32),
                "occ_hide": jnp.zeros(c, dtype=jnp.int32)} if cfg.occlusion else {}),
            **({"oracle_overrides": jnp.zeros(c, jnp.int32)}
               if cfg.oracle else {}),
            **({"ws_recv_tick": jnp.full((c, n), -1, jnp.int32),
                "ws_kill_tick": jnp.full((c, n), -1, jnp.int32),
                "ws_death_tick": jnp.full((c, n), -1, jnp.int32),
                "ws_recv_count": jnp.zeros((c, n), jnp.int32),
                "ws_pdist": jnp.full((c, steps, n), 99, jnp.int16),
                "ws_pdist_b": jnp.full((c, steps, n), 99, jnp.int16),
                "ws_pos": jnp.zeros((c, steps, n, 2), jnp.int16),
                "ws_emit": jnp.zeros((c, steps, n), jnp.int32)}
               if cfg.warned_slots else {}),
            **({"ws_tok": jnp.zeros((c, steps, n), jnp.int16),
                "ws_bin": jnp.zeros((c, steps, n), jnp.int16),
                "ws_act": jnp.zeros((c, steps, n), jnp.int16)}
               if cfg.trace else {}),
            **({"dyn_pos": dyn_pos0,
                "dyn_active": dyn_active0,
                "dyn_timer": dyn_timer0,
                "dyn_prev_bit": jnp.zeros((c, n), dtype=bool),
                "dyn_on_opp": jnp.zeros(c, jnp.int32),
                "dyn_on_sig": jnp.zeros(c, jnp.int32),
                "dyn_off_opp": jnp.zeros(c, jnp.int32),
                "dyn_off_sig": jnp.zeros(c, jnp.int32),
                "dyn_entries": jnp.zeros(c, jnp.int32),
                "dyn_contacts": jnp.zeros(c, jnp.int32),
                "dyn_kills": jnp.zeros(c, jnp.int32),
                "dyn_captures": jnp.zeros(c, jnp.int32),
                "dyn_energy": jnp.zeros(c, jnp.float32),
                "dyn_on_tok": jnp.zeros((c, cfg.alphabet), jnp.int32),
                "dyn_off_tok": jnp.zeros((c, cfg.alphabet), jnp.int32),
                "dyn_rsp_tok_app": jnp.zeros((c, cfg.alphabet), jnp.int32),
                "dyn_rsp_tok_flee": jnp.zeros((c, cfg.alphabet), jnp.int32),
                "dyn_rsp_tok_lat": jnp.zeros((c, cfg.alphabet), jnp.int32),
                "dyn_rsp_non_app": jnp.zeros(c, jnp.int32),
                "dyn_rsp_non_flee": jnp.zeros(c, jnp.int32),
                "dyn_rsp_non_lat": jnp.zeros(c, jnp.int32)}
               if cfg.dyn_entity else {}),
            **({"w3_has_hammer": (craft_init[0].astype(bool)
                                   if craft_init is not None
                                   else jnp.zeros((c, n), dtype=bool)),
                "w3_ammo": (craft_init[1].astype(jnp.int32)
                            if craft_init is not None
                            else jnp.zeros((c, n), jnp.int32)),
                "w3_craft_prog": jnp.zeros((c, n), jnp.int32),
                "w3_break_prog": jnp.zeros((c, n), jnp.int32),
                "w3_break_target": jnp.full((c, n, 2), -1, jnp.int32),
                "w3_break_opp": jnp.zeros(c, jnp.int32),
                "w3_craft_events": jnp.zeros(c, jnp.int32),
                "w3_break_events": jnp.zeros(c, jnp.int32),
                "w3_load_events": jnp.zeros(c, jnp.int32),
                "w3_throw_events": jnp.zeros(c, jnp.int32),
                "w3_throw_hits_h": jnp.zeros(c, jnp.int32),
                "w3_throw_hits_prey": jnp.zeros(c, jnp.int32),
                "w3_throw_hits_agent": jnp.zeros(c, jnp.int32),
                "w3_throw_miss": jnp.zeros(c, jnp.int32),
                "w3_throw_blocked": jnp.zeros(c, jnp.int32),
                "w3_stones_recycled": jnp.zeros(c, jnp.int32),
                "w3_yield_lost": jnp.zeros(c, jnp.int32),
                "w3_h_damage_ranged": jnp.zeros(c, jnp.int32),
                "w3_wounds_inflicted": jnp.zeros(c, jnp.int32),
                "w3_wound_energy": jnp.zeros(c, jnp.float32),
                "w3_deaths_by_wound": jnp.zeros(c, jnp.int32),
                "w3_throw_opp_h": jnp.zeros(c, jnp.int32),
                "w3_throw_opp_any": jnp.zeros(c, jnp.int32)}
               if cfg.craft else {}),
            **({"cores_contact": jnp.zeros(
                    (c, cfg.cores_k, cfg.cores_k), jnp.int32),
                "cores_emit": jnp.zeros(
                    (c, cfg.cores_k, CORES_CONTEXTS, cfg.alphabet),
                    jnp.int32),
                "cores_recv": jnp.zeros(
                    (c, cfg.cores_k, cfg.cores_k, cfg.alphabet,
                     N_BEARING_BINS, na), jnp.int32),
                "cores_recv_pair": jnp.zeros((c, n, n), dtype=bool),
                "cores_recv_agent": jnp.zeros((c, n, 2), jnp.int32)}
               if cfg.cores else {}),
            **({"soc_mass": soc_mass,
                "strike_kills": jnp.zeros((c, n), jnp.int32),
                "strike_attempts": jnp.zeros((c, n), jnp.int32),
                "strike_credited": jnp.zeros((c, n), jnp.int32),
                "strike_redirects": jnp.zeros((c, n), jnp.int32),
                "strike_deaths": jnp.zeros(c, jnp.int32),
                "carrion_income": jnp.zeros((c, n), jnp.float32),
                **({"strike_att_pair": jnp.zeros(
                    (c, cfg.cores_k, cfg.cores_k), jnp.int32),
                    "strike_kill_pair": jnp.zeros(
                        (c, cfg.cores_k, cfg.cores_k), jnp.int32)}
                   if cfg.cores else {})}
               if cfg.strike else {}),
            **({"soc_alive": jnp.zeros((c, n), jnp.int32),
                "soc_alive_seg": jnp.zeros((c, n, 3), jnp.int32),
                "soc_det": jnp.zeros((c, n, 5), jnp.int32),
                "soc_det_seg": jnp.zeros((c, n, 5, 3), jnp.int32),
                "soc_open": jnp.zeros((c, n), jnp.int32),
                "soc_push": jnp.zeros((c, n), jnp.int32),
                "soc_push_seg": jnp.zeros((c, n, 3), jnp.int32),
                "soc_ford_opp": jnp.zeros((c, n), jnp.int32),
                "soc_ford_seg": jnp.zeros((c, n, 3), jnp.int32),
                "soc_far": jnp.zeros((c, n), jnp.int32),
                "soc_ford_on": jnp.zeros((c, n), jnp.int32),
                "soc_carcass": jnp.zeros((c, n), jnp.int32),
                "soc_mob": jnp.zeros((c, n), jnp.int32),
                "soc_mob_seg": jnp.zeros((c, n, 3), jnp.int32),
                "soc_recv_seg": jnp.zeros((c, n, 3, 2), jnp.int32),
                "soc_strike_tgt": jnp.zeros((c, n), jnp.int32),
                "soc_strike_tgt_in": jnp.zeros((c, n), jnp.int32),
                "soc_strike_tgt_out": jnp.zeros((c, n), jnp.int32),
                "soc_strike_seg": jnp.zeros((c, n, 3), jnp.int32),
                "soc_interpose": jnp.zeros((c, n), jnp.int32)}
               if cfg.soc else {}),
            "hist": jnp.zeros((c, cfg.table_states() * (cfg.alphabet + 1)), dtype=jnp.int32),
            "recv": jnp.zeros((c, cfg.alphabet * N_BEARING_BINS * na), dtype=jnp.int32),
        }
        early_ticks = max(1, steps // 3)
        late_start = max(0, (2 * steps) // 3)

        def tick(st, xs):
            t, tkey = xs
            pos, energy, alive = st["pos"], st["energy"], st["alive"]
            food = st["food"]
            if cfg.predator_c:
                pred_c_pos, pred_c_on = st["pred_c_pos"], st["pred_c_on"]
            if cfg.huntable:
                hunt_pos, hunt_damage, hunt_alive = \
                    st["hunt_pos"], st["hunt_damage"], st["hunt_alive"]
                carcass = st["carcass"]
            if cfg.prey:
                prey_pos, prey_alive, prey_timer = \
                    st["prey_pos"], st["prey_alive"], st["prey_timer"]
            dyn_pos = st["dyn_pos"] if cfg.dyn_entity else None
            dyn_active = st["dyn_active"] if cfg.dyn_entity else None
            dyn_timer = st["dyn_timer"] if cfg.dyn_entity else None
            if cfg.craft:
                w3_hammer = st["w3_has_hammer"]
                w3_ammo = st["w3_ammo"]
                w3_cprog = st["w3_craft_prog"]
                w3_bprog = st["w3_break_prog"]
                w3_btgt = st["w3_break_target"]
            if cfg.dyn_entity and cfg.dyn_payoff == "resource":
                # DYNFACT-1 respawn resolution (design SS4.5
                # step 1, tick start, before sensory): an
                # inactive slot whose timer reads 1 respawns
                # now; inactive slots with timer > 1 count
                # down. A slot captured at tick t with respawn
                # R is therefore inactive for ticks t+1..t+R-1
                # and may respawn at tick t+R (the NPRED prey
                # timer discipline). Respawn cell: up to 16
                # candidates from the registered stream; the
                # first at Chebyshev >= 8 from every living
                # agent, else the max-min candidate (ties ->
                # lowest candidate index). Under the frozen
                # eval control the slot re-activates at its
                # capture cell (it never moved).
                due = (~dyn_active) & (dyn_timer == 1)
                dyn_timer = jnp.where(
                    (~dyn_active) & (dyn_timer > 1),
                    dyn_timer - 1, dyn_timer)
                if cfg.dyn_eval_motion == "frozen":
                    dyn_active = dyn_active | due
                    dyn_timer = jnp.where(due, 0, dyn_timer)
                else:
                    for j in range(cfg.dyn_n):
                        cand = jnp.stack([
                            jax.random.randint(
                                jax.random.fold_in(
                                    life_key, 44200 + 131 * t + 17 * j
                                    + cd),
                                (c, 2), 0, g).astype(jnp.int32)
                            for cd in range(16)], axis=1)
                        if cfg.dyn_respawn_mode == "uniform":
                            # DYNFACT-2 SS5.2: the stream's first
                            # candidate, unconstrained.
                            chosen = cand[:, 0]
                        elif cfg.dyn_respawn_mode == "disk":
                            # DYNFACT-2 SS5.2: the first candidate
                            # inside a food disk (a patch cell:
                            # fertility at the PATCH_REGROWTH
                            # level), else the last candidate.
                            on_disk = fertility[
                                cidx[:, 0][:, None], cand[:, :, 1],
                                cand[:, :, 0]] > 0.01
                            rpick = jnp.where(
                                on_disk.any(axis=1),
                                jnp.argmax(on_disk.astype(jnp.int32),
                                           axis=1),
                                cand.shape[1] - 1)
                            chosen = cand[cidx[:, 0], rpick]
                        else:
                            rdx = _wrap_delta(
                                cand[:, :, None, 0]
                                - pos[:, None, :, 0], g)
                            rdy = _wrap_delta(
                                cand[:, :, None, 1]
                                - pos[:, None, :, 1], g)
                            rcheb = jnp.maximum(jnp.abs(rdx),
                                                jnp.abs(rdy))
                            rcheb = jnp.where(alive[:, None, :],
                                              rcheb, 1 << 30)
                            rmin = rcheb.min(axis=2)
                            rok = rmin >= 8
                            rpick = jnp.where(
                                rok.any(axis=1),
                                jnp.argmax(rok.astype(jnp.int32),
                                           axis=1),
                                jnp.argmax(rmin, axis=1))
                            chosen = cand[cidx[:, 0], rpick]
                        dyn_pos = dyn_pos.at[:, j].set(jnp.where(
                            due[:, j][:, None], chosen, dyn_pos[:, j]))
                    dyn_active = dyn_active | due
                    dyn_timer = jnp.where(due, 0, dyn_timer)
            if cfg.objects:
                obj = st["obj"]
            if cfg.river:
                river_x = st["river_x"]
                # RICHWORLD W2 migration: the band shifts one
                # column east at ticks t > 0 with
                # t % RIVER_MIGRATION_PERIOD == 0 (addendum SA;
                # at M = 48 a 48-tick life never sees a shift -
                # S0-7 verifies the law on longer streams).
                river_x = jnp.where(
                    (t > 0) & (t % cfg.river_period == 0),
                    (river_x + 1) % g, river_x)
                band = _band_mask(river_x, g)
            ks = jax.random.split(tkey, 7)
            # 1. regrowth — larder worlds instead run ephemeral-
            # patch dynamics: patches age, expired patches respawn
            # at fresh random centers (spawn privacy accounted on
            # the respawned centers), a (re)spawning patch's disk
            # is set full, food outside every live patch is
            # cleared, surviving patches keep their remaining
            # stock (harvested cells stay empty within a window).
            if cfg.larder:
                page = st["patch_age"] + 1
                expired = page >= LARDER_WINDOW
                k_patch = jax.random.fold_in(tkey, 9182)
                newc = jax.random.randint(
                    k_patch, (c, LARDER_PATCHES, 2), 0, g).astype(jnp.int32)
                ppos = jnp.where(expired[:, :, None], newc, st["patch_pos"])
                page = jnp.where(expired, 0, page)
                dxs = jnp.abs(pos[:, :, None, 0] - newc[:, None, :, 0])
                dxs = jnp.minimum(dxs, g - dxs)
                dys = jnp.abs(pos[:, :, None, 1] - newc[:, None, :, 1])
                dys = jnp.minimum(dys, g - dys)
                near_new = (jnp.maximum(dxs, dys) <= LARDER_SENSE_RADIUS) \
                    & alive[:, :, None] & expired[:, None, :]
                st["lar_sense_num"] = st["lar_sense_num"] + near_new.sum(axis=(1, 2)).astype(jnp.int32)
                st["lar_sense_den"] = st["lar_sense_den"] + (alive.sum(axis=1) * expired.sum(axis=1)).astype(jnp.int32)
                st["lar_events"] = st["lar_events"] + expired.sum(axis=1).astype(jnp.int32)
                st["lar_respawns"] = st["lar_respawns"] + expired.sum(axis=1).astype(jnp.int32)
                live_food = _patch_food(ppos, g, self._offsets)
                spawn_food = _patch_food_masked(newc, expired, g, self._offsets)
                food = jnp.where(spawn_food > 0, 1, food)
                food = food * live_food
                st["patch_pos"] = ppos
                st["patch_age"] = page
                patch_mask = live_food
            else:
                food = jnp.where(jax.random.uniform(ks[0], food.shape) < fertility, 1, food)
                patch_mask = None
            # BASE-NPRED: carcass decay rides the regrowth step
            # (x0.90 per tick, before any harvest this tick).
            if cfg.huntable:
                carcass = carcass * CARCASS_DECAY
            # 2. observe
            obs = self._sensory(food, pos, alive, st["pred_pos"],
                                st.get("decoy_pos"), st.get("pred_b_pos"),
                                st.get("slow_pos"),
                                st.get("pred_c_pos"), st.get("pred_c_on"),
                                st.get("hunt_pos"), st.get("hunt_alive"),
                                st.get("prey_pos"), st.get("prey_alive"),
                                st.get("obj"),
                                dyn_pos=dyn_pos, dyn_active=dyn_active,
                                pred_on=st.get("pred_on"))
            # Occlusion (3W v2 graded worlds): the class bit is
            # masked out of the POLICY-VISIBLE word except on an
            # encounter's first tick (the threat bit's rising
            # edge, tracked per agent in st["occ_prev"]). Every
            # diagnostic below keeps reading the RAW obs, exactly
            # as in 3V - only the table-space word is occluded.
            # With the flag off obs_vis IS obs (the same array),
            # so the traced graph is unchanged.
            if cfg.occlusion:
                obs_vis, threat_now = occluded_sensory_word(
                    obs, st["occ_prev"])
                cls_now = ((obs >> CLASS_BIT) & 1) == 1
                shown = cls_now & threat_now & (~st["occ_prev"])
                liv = alive
                st["occ_threat"] = st["occ_threat"] + (
                    threat_now & liv).sum(axis=1).astype(jnp.int32)
                st["occ_class"] = st["occ_class"] + (
                    cls_now & liv).sum(axis=1).astype(jnp.int32)
                st["occ_show"] = st["occ_show"] + (
                    shown & liv).sum(axis=1).astype(jnp.int32)
                st["occ_hide"] = st["occ_hide"] + (
                    cls_now & (~shown) & liv).sum(axis=1).astype(jnp.int32)
            else:
                obs_vis = obs
            if cfg.dyn_entity and cfg.dyn_eval_sensor_mask:
                # DYNFACT-1 sensor lesion (eval-only control):
                # bit 10 is forced 0 in the POLICY-VISIBLE word
                # only; the raw obs every diagnostic below reads
                # is unchanged (D0-10 verifies exactly this).
                obs_vis = obs_vis & ~(1 << PREDATOR_BIT)
            # Table-space observation (3R sensorium layouts): the
            # policy tables index obs_t; every diagnostic below
            # keeps reading the RAW obs. Identity under "std".
            obs_t = _tab_obs(cfg, obs_vis, tkey, 40915)
            if cfg.sense2:
                # sense2-v1: the policy view applies the mask /
                # DEF noise to the word bits (11/12); a masked
                # latch (bit 13) simply never adds its offset
                # below. Diagnostics keep reading the RAW obs.
                obs_t = sense2_policy_view(cfg, obs_t, tkey, 40917)
            if cfg.memory or cfg.sense2:
                # 3W: the memory bit is table bit 11 - the table
                # index for this tick is the sensory word plus
                # 2048 * (bit written at the end of last tick).
                # sense2-v1: the latch is table bit 13 - the same
                # offset at 8192 * (bit in force), applied only
                # when the latch is live in the policy view.
                # Every diagnostic below keeps reading the RAW
                # obs; only table indexing sees the extended word.
                if sense2_latch_live(cfg):
                    obs_t = obs_t + cfg.sensory_states * st["mem"]
            x, y = pos[:, :, 0], pos[:, :, 1]
            if cfg.objects:
                # RICHWORLD W2 opportunity census (pre-move):
                # a living agent with an object in a cardinal-
                # neighbour cell whose first step beyond the
                # object is geometrically legal (the cell holds
                # no object and no living agent, or is a band
                # cell the object would enter as a deposit).
                occa = jnp.zeros((c, g, g), dtype=jnp.int32)
                occa = occa.at[cidx, y, x].add(
                    alive.astype(jnp.int32))
                push_opp_a = jnp.zeros((c, n), dtype=bool)
                for dy, dx in ((-1, 0), (0, 1), (1, 0), (0, -1)):
                    ocell = obj[cidx, (y + dy) % g, (x + dx) % g]
                    b_obj = obj[cidx, (y + 2 * dy) % g,
                                (x + 2 * dx) % g]
                    b_agt = occa[cidx, (y + 2 * dy) % g,
                                 (x + 2 * dx) % g]
                    if cfg.river:
                        b_riv = band[cidx, (y + 2 * dy) % g,
                                     (x + 2 * dx) % g]
                        legal = (b_obj == OBJ_NONE) \
                            & ((b_agt == 0) | b_riv)
                    else:
                        legal = (b_obj == OBJ_NONE) & (b_agt == 0)
                    push_opp_a = push_opp_a \
                        | ((ocell != OBJ_NONE) & legal)
                st["w2_push_opp"] = st["w2_push_opp"] + (
                    push_opp_a & alive).sum(axis=1).astype(jnp.int32)
            if cfg.craft:
                # RICHWORLD W3 opportunity census (observe
                # time, pre-move positions - the W2 push_opp
                # position in the tick): break_opp = a living
                # agent with a stone or rock in a cardinal
                # cell; throw_opp_any = a living agent with
                # at least one damageable entity (living H,
                # living prey, another living agent) within
                # Chebyshev throw_range; throw_opp_h = the
                # H form (living H only).
                bx, by = pos[:, :, 0], pos[:, :, 1]
                bopp = jnp.zeros((c, n), dtype=bool)
                for dy, dx in ((-1, 0), (0, 1), (1, 0), (0, -1)):
                    bopp = bopp | (
                        obj[cidx, (by + dy) % g, (bx + dx) % g]
                        != OBJ_NONE)
                st["w3_break_opp"] = st["w3_break_opp"] + (
                    bopp & alive).sum(axis=1).astype(jnp.int32)
                tdx = _wrap_delta(
                    pos[:, :, None, 0] - pos[:, None, :, 0], g)
                tdy = _wrap_delta(
                    pos[:, :, None, 1] - pos[:, None, :, 1], g)
                tch = jnp.maximum(jnp.abs(tdx), jnp.abs(tdy))
                tch = jnp.where(alive[:, None, :], tch, 1 << 30)
                tch = jnp.where(eye, 1 << 30, tch)
                any_in = (tch <= cfg.throw_range).any(axis=2)
                if cfg.huntable:
                    hdx = _wrap_delta(
                        pos[:, :, 0] - hunt_pos[:, 0:1], g)
                    hdy = _wrap_delta(
                        pos[:, :, 1] - hunt_pos[:, 1:2], g)
                    hch = jnp.maximum(jnp.abs(hdx), jnp.abs(hdy))
                    h_in = hunt_alive[:, None] \
                        & (hch <= cfg.throw_range)
                    any_in = any_in | h_in
                    st["w3_throw_opp_h"] = st["w3_throw_opp_h"] \
                        + (h_in & alive).sum(axis=1).astype(
                            jnp.int32)
                if cfg.prey:
                    pdx = _wrap_delta(
                        pos[:, :, None, 0] - prey_pos[:, None, :, 0],
                        g)
                    pdy = _wrap_delta(
                        pos[:, :, None, 1] - prey_pos[:, None, :, 1],
                        g)
                    pch = jnp.maximum(jnp.abs(pdx), jnp.abs(pdy))
                    pch = jnp.where(prey_alive[:, None, :], pch,
                                    1 << 30)
                    any_in = any_in \
                        | (pch <= cfg.throw_range).any(axis=2)
                st["w3_throw_opp_any"] = st["w3_throw_opp_any"] \
                    + (any_in & alive).sum(axis=1).astype(jnp.int32)
            if cfg.river:
                bank_adj = (x == (river_x[:, None] - 1) % g) \
                    | (x == (river_x[:, None] + 2) % g)
                far = jnp.zeros((c, n), dtype=bool)
                for k in range(1, RIVER_FAR_WIDTH + 1):
                    far = far | (x == (river_x[:, None] - k) % g)
                st["w2_ford_opp"] = st["w2_ford_opp"] + (
                    bank_adj & alive).sum(axis=1).astype(jnp.int32)
                st["w2_far_opp"] = st["w2_far_opp"] + (
                    far & alive).sum(axis=1).astype(jnp.int32)
            if cfg.soc:
                # SOCIETY-0 Assembly Supply Census counters
                # (design SS8.4; measurement only - nothing
                # here feeds the policy). Observe-time, pre-
                # move positions, the W2 census position.
                # Life segment: first / last SOC_SEG_TICKS
                # ticks vs the middle (A10).
                _sseg = jnp.where(
                    t < SOC_SEG_TICKS, 0, jnp.where(
                        t >= cfg.steps - SOC_SEG_TICKS, 2, 1))
                _sal = alive.astype(jnp.int32)
                st["soc_alive"] = st["soc_alive"] + _sal
                st["soc_alive_seg"] = st["soc_alive_seg"].at[
                    :, :, _sseg].add(_sal)
                _sdet = jnp.stack([
                    (((obs >> PREDATOR_BIT) & 1) == 1) & alive,
                    (((obs >> PREDATOR_B_BIT) & 1) == 1) & alive,
                    (((obs >> PREDATOR_C_BIT) & 1) == 1) & alive,
                    (((obs >> HUNTABLE_BIT) & 1) == 1) & alive,
                    (((obs >> PREY_BIT) & 1) == 1) & alive],
                    axis=2).astype(jnp.int32)
                st["soc_det"] = st["soc_det"] + _sdet
                st["soc_det_seg"] = st["soc_det_seg"].at[
                    :, :, :, _sseg].add(_sdet)
                _sdx = jnp.abs(pos[:, :, None, 0]
                               - pos[:, None, :, 0])
                _sdx = jnp.minimum(_sdx, g - _sdx)
                _sdy = jnp.abs(pos[:, :, None, 1]
                               - pos[:, None, :, 1])
                _sdy = jnp.minimum(_sdy, g - _sdy)
                _sprox = (((_sdx + _sdy) <= COMM_RADIUS)
                          & alive[:, :, None] & alive[:, None, :]
                          & (~eye))
                st["soc_open"] = st["soc_open"] + (
                    _sprox.any(axis=2) & alive).astype(jnp.int32)
                if cfg.objects:
                    _spu = (push_opp_a & alive).astype(jnp.int32)
                    st["soc_push"] = st["soc_push"] + _spu
                    st["soc_push_seg"] = st["soc_push_seg"].at[
                        :, :, _sseg].add(_spu)
                if cfg.river:
                    _sfo = (bank_adj & alive).astype(jnp.int32)
                    st["soc_ford_opp"] = st["soc_ford_opp"] + _sfo
                    st["soc_ford_seg"] = st["soc_ford_seg"].at[
                        :, :, _sseg].add(_sfo)
                    st["soc_far"] = st["soc_far"] + (
                        far & alive).astype(jnp.int32)
                    if cfg.objects:
                        _srx = st["river_x"]
                        _son = (((x == _srx[:, None])
                                 | (x == ((_srx + 1) % g)[:, None]))
                                & (st["obj"][cidx, y, x]
                                   != OBJ_NONE) & alive)
                        st["soc_ford_on"] = st["soc_ford_on"] \
                            + _son.astype(jnp.int32)
                if cfg.huntable:
                    st["soc_carcass"] = st["soc_carcass"] + (
                        (st["carcass"][cidx, y, x] > 0)
                        & alive).astype(jnp.int32)
            # 3. discovery bucket at current cell + emission
            vh = st["visits"][cidx, aidx, y, x]
            hh = st["harvests"][cidx, aidx, y, x]
            bucket = _discovery_bucket(vh, hh)
            estate = obs_t + cfg.table_states() * bucket
            emitted = genomes["encoder"][cidx, aidx, estate]
            emitted = jnp.where(alive, emitted, 0)
            if cfg.oracle:
                # 1K oracle audit (BASE-1K restoration): an agent
                # that senses the predator (bit 10 of the raw
                # sensory word) has its emission overridden to
                # ORACLE_CODE here - BEFORE delivery and BEFORE
                # every diagnostic below reads `emitted`, 1K's
                # exact order. Receivers are untouched. The
                # counter follows 1K: every detector agent-tick
                # counts, whether or not the genome already
                # emitted the oracle code.
                det = (((obs >> PREDATOR_BIT) & 1) == 1) & alive
                st["oracle_overrides"] = st["oracle_overrides"] + \
                    det.sum(axis=1).astype(jnp.int32)
                emitted = jnp.where(det, ORACLE_CODE, emitted)
            if emit_stream_eff is not None and \
                    mode in (MODE_STREAM_SCRAMBLE, MODE_FALSE):
                # ALARM-CERT II donor-stream override (SS3 delta
                # 1): the paired TRUE run's recorded emissions
                # replace this run's, tick by tick (MODE_FALSE's
                # per-sender tick permutation was applied to
                # emit_stream_eff before the scan). Dead senders
                # stay silent, exactly as in a native run.
                emitted = jnp.where(alive, emit_stream_eff[:, t, :], 0)
            if cfg.warned_slots:
                # post-override emission record (the donor stream
                # for paired battery arms; measurement only).
                st["ws_emit"] = st["ws_emit"].at[:, t, :].set(emitted)
            emit_nz = emitted > 0
            if cfg.cores:
                # CORES-0 D4 emission counter (measurement only;
                # counted at emission time off the RAW word, the
                # m2_tok discipline): sender block x context x
                # token. Context = (predator bit) * 4 + (food
                # near: raw bits 0-4 any) * 2 + (any neighbour:
                # raw bits 5-8 any).
                _cblk = (jnp.arange(n) * cfg.cores_k) // n
                _coh_blk = jax.nn.one_hot(
                    _cblk, cfg.cores_k).astype(jnp.int32)
                _cctx = ((((obs >> PREDATOR_BIT) & 1) * 4)
                         + (((obs & 0b011111) > 0).astype(jnp.int32)
                            * 2)
                         + (((obs >> 5) & 0b1111) > 0).astype(
                             jnp.int32))
                _coh_ctx = jax.nn.one_hot(
                    _cctx, CORES_CONTEXTS).astype(jnp.int32)
                _coh_tok = jax.nn.one_hot(
                    jnp.clip(emitted - 1, 0, cfg.alphabet - 1),
                    cfg.alphabet).astype(jnp.int32) \
                    * emit_nz[:, :, None].astype(jnp.int32)
                _cemit = (_coh_ctx[:, :, :, None]
                          * _coh_tok[:, :, None, :]).reshape(
                              c, n, CORES_CONTEXTS * cfg.alphabet)
                st["cores_emit"] = st["cores_emit"] + jnp.einsum(
                    "nb,cnx->cbx", _coh_blk, _cemit).reshape(
                        c, cfg.cores_k, CORES_CONTEXTS,
                        cfg.alphabet).astype(jnp.int32)
            if cfg.eavesdrop:
                # ticks since this agent last emitted (0 = this
                # tick); the eavesdropping predator phase reads it.
                st["emit_age"] = jnp.where(emit_nz, 0, st["emit_age"] + 1)
            # diagnostics: predator specificity (sensor-time position)
            if cfg.predator:
                pn = ((obs >> PREDATOR_BIT) & 1) == 1
                pm = pn & alive
                st["pred_opp"] = st["pred_opp"] + pm.sum(axis=1)
                st["pred_sig"] = st["pred_sig"] + (emit_nz & pm).sum(axis=1)
                nm = (~pn) & alive
                st["nopred_opp"] = st["nopred_opp"] + nm.sum(axis=1)
                st["nopred_sig"] = st["nopred_sig"] + (emit_nz & nm).sum(axis=1)
            if cfg.dyn_entity:
                # DYNFACT-1 diagnostics, counted at emission
                # time in the production predator-diagnostics
                # position, off the RAW bit 10: on/off
                # opportunities and signals, encounter ENTRIES
                # (rising edges of an agent's raw bit, living
                # agents), and per-token emission counts per
                # context (the m2_tok emission-time discipline).
                dn_ = ((obs >> PREDATOR_BIT) & 1) == 1
                on_ = dn_ & alive
                off_ = (~dn_) & alive
                st["dyn_on_opp"] = st["dyn_on_opp"] + on_.sum(axis=1)
                st["dyn_on_sig"] = st["dyn_on_sig"] \
                    + (emit_nz & on_).sum(axis=1)
                st["dyn_off_opp"] = st["dyn_off_opp"] + off_.sum(axis=1)
                st["dyn_off_sig"] = st["dyn_off_sig"] \
                    + (emit_nz & off_).sum(axis=1)
                st["dyn_entries"] = st["dyn_entries"] + (
                    on_ & (~st["dyn_prev_bit"])).sum(axis=1)
                st["dyn_prev_bit"] = jnp.where(
                    alive, dn_, st["dyn_prev_bit"])
                onehot_d = jax.nn.one_hot(
                    emitted, cfg.alphabet + 1)[:, :, 1:]
                st["dyn_on_tok"] = st["dyn_on_tok"] + (
                    onehot_d * on_[:, :, None]).sum(axis=1).astype(
                        jnp.int32)
                st["dyn_off_tok"] = st["dyn_off_tok"] + (
                    onehot_d * off_[:, :, None]).sum(axis=1).astype(
                        jnp.int32)
            # diagnostics: per-stimulus joint contexts (1T decoy worlds;
            # 1L's spec_pred / spec_decoy construction). Contexts are
            # read off the sensory bits themselves, so pn/dn here are
            # exactly what the agents could sense this tick.
            if cfg.decoy and not cfg.predator_b:
                pn2 = ((obs >> PREDATOR_BIT) & 1) == 1
                dn = ((obs >> DECOY_BIT) & 1) == 1
                cp = pn2 & (~dn) & alive
                cd = dn & (~pn2) & alive
                cb = pn2 & dn & alive
                cn = (~pn2) & (~dn) & alive
                st["ctxp_opp"] = st["ctxp_opp"] + cp.sum(axis=1)
                st["ctxp_sig"] = st["ctxp_sig"] + (emit_nz & cp).sum(axis=1)
                st["ctxd_opp"] = st["ctxd_opp"] + cd.sum(axis=1)
                st["ctxd_sig"] = st["ctxd_sig"] + (emit_nz & cd).sum(axis=1)
                st["ctxb_opp"] = st["ctxb_opp"] + cb.sum(axis=1)
                st["ctxb_sig"] = st["ctxb_sig"] + (emit_nz & cb).sum(axis=1)
                st["ctxn_opp"] = st["ctxn_opp"] + cn.sum(axis=1)
                st["ctxn_sig"] = st["ctxn_sig"] + (emit_nz & cn).sum(axis=1)
                st["decoy_opp"] = st["decoy_opp"] + (dn & alive).sum(axis=1)
            # diagnostics: 2M joint contexts over THREE stimuli
            # (A bit 10 / B bit 11 / decoy bit 9), mutually
            # exclusive — the differentiated-signaling screen.
            if cfg.predator_b:
                an = ((obs >> PREDATOR_BIT) & 1) == 1
                bn = ((obs >> PREDATOR_B_BIT) & 1) == 1
                dn2 = ((obs >> DECOY_BIT) & 1) == 1
                ca = an & (~bn) & (~dn2) & alive
                cb2 = bn & (~an) & (~dn2) & alive
                cd2 = dn2 & (~an) & (~bn) & alive
                cn2 = (~an) & (~bn) & (~dn2) & alive
                st["m2a_opp"] = st["m2a_opp"] + ca.sum(axis=1)
                st["m2a_sig"] = st["m2a_sig"] + (emit_nz & ca).sum(axis=1)
                st["m2b_opp"] = st["m2b_opp"] + cb2.sum(axis=1)
                st["m2b_sig"] = st["m2b_sig"] + (emit_nz & cb2).sum(axis=1)
                st["m2d_opp"] = st["m2d_opp"] + cd2.sum(axis=1)
                st["m2d_sig"] = st["m2d_sig"] + (emit_nz & cd2).sum(axis=1)
                st["m2n_opp"] = st["m2n_opp"] + cn2.sum(axis=1)
                st["m2n_sig"] = st["m2n_sig"] + (emit_nz & cn2).sum(axis=1)
                # BASE-2PRED delta 2: decoy_opp exists only in
                # decoy worlds (pre-BASE-2PRED every predator_b
                # world carried a decoy, so this guard is a no-op
                # there); BASE-2PRED runs predator_b WITHOUT one.
                if cfg.decoy:
                    st["decoy_opp"] = st["decoy_opp"] + (dn2 & alive).sum(axis=1)
                # BASE-2PRED delta 3: per-token emissions per
                # exclusive context, counted at emission time like
                # the sig counters (the end-of-tick histogram is
                # written with post-predation alive flags and
                # systematically loses predator-proximity ticks -
                # the 3V graded counters' documented reason).
                onehot_m2 = jax.nn.one_hot(emitted, cfg.alphabet + 1)[:, :, 1:]
                st["m2a_tok"] = st["m2a_tok"] + (
                    onehot_m2 * ca[:, :, None]).sum(axis=1).astype(jnp.int32)
                st["m2b_tok"] = st["m2b_tok"] + (
                    onehot_m2 * cb2[:, :, None]).sum(axis=1).astype(jnp.int32)
            # diagnostics: BASE-NPRED joint contexts over the
            # 14-bit word (the m2 block generalized): exclusive
            # single-threat-bit contexts for A (bit 10), B
            # (bit 11), C (bit 12), H (bit 13); prey-only = bit 9
            # with NO threat bit; neither = no threat bit and
            # bit 9 unset. Ticks with >= 2 threat bits set are
            # counted in NO context (the m2/1T discipline).
            # Per-context token counters ride along (a/b/c/h/p),
            # counted at emission time like the m2_tok counters.
            if cfg.predator_c or cfg.huntable or cfg.prey:
                nb9 = ((obs >> PREY_BIT) & 1) == 1
                nb10 = ((obs >> PREDATOR_BIT) & 1) == 1
                nb11 = ((obs >> PREDATOR_B_BIT) & 1) == 1
                nb12 = ((obs >> PREDATOR_C_BIT) & 1) == 1
                nb13 = ((obs >> HUNTABLE_BIT) & 1) == 1
                nthr = (nb10.astype(jnp.int32) + nb11.astype(jnp.int32)
                        + nb12.astype(jnp.int32)
                        + nb13.astype(jnp.int32))
                nca = (nthr == 1) & nb10 & alive
                ncb = (nthr == 1) & nb11 & alive
                ncc = (nthr == 1) & nb12 & alive
                nch = (nthr == 1) & nb13 & alive
                ncp = (nthr == 0) & nb9 & alive
                ncn = (nthr == 0) & (~nb9) & alive
                st["npc_a_opp"] = st["npc_a_opp"] + nca.sum(axis=1)
                st["npc_a_sig"] = st["npc_a_sig"] + (emit_nz & nca).sum(axis=1)
                st["npc_b_opp"] = st["npc_b_opp"] + ncb.sum(axis=1)
                st["npc_b_sig"] = st["npc_b_sig"] + (emit_nz & ncb).sum(axis=1)
                st["npc_c_opp"] = st["npc_c_opp"] + ncc.sum(axis=1)
                st["npc_c_sig"] = st["npc_c_sig"] + (emit_nz & ncc).sum(axis=1)
                st["npc_h_opp"] = st["npc_h_opp"] + nch.sum(axis=1)
                st["npc_h_sig"] = st["npc_h_sig"] + (emit_nz & nch).sum(axis=1)
                st["npc_p_opp"] = st["npc_p_opp"] + ncp.sum(axis=1)
                st["npc_p_sig"] = st["npc_p_sig"] + (emit_nz & ncp).sum(axis=1)
                st["npc_n_opp"] = st["npc_n_opp"] + ncn.sum(axis=1)
                st["npc_n_sig"] = st["npc_n_sig"] + (emit_nz & ncn).sum(axis=1)
                onehot_npc = jax.nn.one_hot(
                    emitted, cfg.alphabet + 1)[:, :, 1:]
                st["npc_a_tok"] = st["npc_a_tok"] + (
                    onehot_npc * nca[:, :, None]).sum(axis=1).astype(jnp.int32)
                st["npc_b_tok"] = st["npc_b_tok"] + (
                    onehot_npc * ncb[:, :, None]).sum(axis=1).astype(jnp.int32)
                st["npc_c_tok"] = st["npc_c_tok"] + (
                    onehot_npc * ncc[:, :, None]).sum(axis=1).astype(jnp.int32)
                st["npc_h_tok"] = st["npc_h_tok"] + (
                    onehot_npc * nch[:, :, None]).sum(axis=1).astype(jnp.int32)
                st["npc_p_tok"] = st["npc_p_tok"] + (
                    onehot_npc * ncp[:, :, None]).sum(axis=1).astype(jnp.int32)
            # diagnostics: 3V graded contexts — the agent-visible
            # bit partition, mutually exclusive: fast-signalled
            # (bit 9 set), slow-only (bit 10 without bit 9),
            # neither. Read off the sensory bits themselves,
            # exactly what agents could sense this tick.
            if cfg.predator_slow:
                fn = ((obs >> CLASS_BIT) & 1) == 1
                an = ((obs >> PREDATOR_BIT) & 1) == 1
                cf = fn & alive
                cs = an & (~fn) & alive
                cn = (~an) & alive
                st["gfast_opp"] = st["gfast_opp"] + cf.sum(axis=1)
                st["gfast_sig"] = st["gfast_sig"] + (emit_nz & cf).sum(axis=1)
                st["gslow_opp"] = st["gslow_opp"] + cs.sum(axis=1)
                st["gslow_sig"] = st["gslow_sig"] + (emit_nz & cs).sum(axis=1)
                st["gnone_opp"] = st["gnone_opp"] + cn.sum(axis=1)
                st["gnone_sig"] = st["gnone_sig"] + (emit_nz & cn).sum(axis=1)
                # per-token emissions per class context, counted
                # at emission time like the sig counters (the
                # end-of-tick (obs, code) histogram cannot serve
                # here: it is written with post-predation alive
                # flags, so it systematically loses exactly the
                # predator-proximity ticks - 247 vs 904 bit-10
                # ticks in the builder's audit lifetime).
                onehot = jax.nn.one_hot(emitted, cfg.alphabet + 1)[:, :, 1:]
                st["gfast_tok"] = st["gfast_tok"] + (
                    onehot * cf[:, :, None]).sum(axis=1).astype(jnp.int32)
                st["gslow_tok"] = st["gslow_tok"] + (
                    onehot * cs[:, :, None]).sum(axis=1).astype(jnp.int32)
            # diagnostics: small-food specificity (food within Chebyshev <= 1)
            sf = jnp.zeros((c, n), dtype=bool)
            for oy in (-1, 0, 1):
                for ox in (-1, 0, 1):
                    sf = sf | (food[cidx, (y + oy) % g, (x + ox) % g] > 0)
            sm = sf & alive
            st["sf_opp"] = st["sf_opp"] + sm.sum(axis=1)
            st["sf_sig"] = st["sf_sig"] + (emit_nz & sm).sum(axis=1)
            nsm = (~sf) & alive
            st["nosf_opp"] = st["nosf_opp"] + nsm.sum(axis=1)
            st["nosf_sig"] = st["nosf_sig"] + (emit_nz & nsm).sum(axis=1)
            # 4. delivery
            if mode == MODE_SILENCE:
                incoming = jnp.zeros((c, n), dtype=jnp.int32)
                bin4 = jnp.zeros((c, n), dtype=jnp.int32)
                use_msg = jnp.zeros((c, n), dtype=bool)
            else:
                dxm = jnp.abs(pos[:, :, None, 0] - pos[:, None, :, 0])
                dxm = jnp.minimum(dxm, g - dxm)
                dym = jnp.abs(pos[:, :, None, 1] - pos[:, None, :, 1])
                dym = jnp.minimum(dym, g - dym)
                near = (dxm + dym <= COMM_RADIUS) & alive[:, :, None] & alive[:, None, :] \
                    & (~eye) & (emitted > 0)[:, None, :]
                scores_r = jax.random.uniform(ks[1], (c, n, n))
                scores_r = jnp.where(near, scores_r, -1.0)
                chosen = jnp.argmax(scores_r, axis=2)
                has = near.any(axis=2) & alive
                incoming = jnp.where(has, emitted[cidx, chosen], 0)
                if mode == MODE_SCRAMBLE:
                    scr = jax.random.randint(ks[5], (c, n), 0, cfg.alphabet) + 1
                    incoming = jnp.where(incoming > 0, scr, 0)
                sx = jnp.sign(_wrap_delta(pos[cidx, chosen, 0] - x, g))
                sy = jnp.sign(_wrap_delta(pos[cidx, chosen, 1] - y, g))
                bin9 = BEARING9_TABLE[(sx + 1) + 3 * (sy + 1)]
                bin4 = jnp.minimum(bin9 // 2, 3)
                use_msg = (incoming > 0) & alive
            tok = jnp.clip(incoming - 1, 0, cfg.alphabet - 1)
            if cfg.warned_slots:
                # ALARM-CERT II warned-slot record (SS3 delta 2;
                # measurement only): positions and predator
                # distance at delivery (tick-start predator cell -
                # the predator moves later this tick), delivered-
                # token events, and the first receipt while the
                # receiver's own predator bit was unset.
                _pp = st["pred_pos"]
                _dxw = jnp.abs(pos[:, :, 0] - _pp[:, 0:1])
                _dxw = jnp.minimum(_dxw, g - _dxw)
                _dyw = jnp.abs(pos[:, :, 1] - _pp[:, 1:2])
                _dyw = jnp.minimum(_dyw, g - _dyw)
                _cheb = jnp.maximum(_dxw, _dyw)
                _cheb = jnp.where(cfg.predator, _cheb, 99)
                st["ws_pdist"] = st["ws_pdist"].at[:, t, :].set(
                    _cheb.astype(jnp.int16))
                # Premise-repair addition (same guarded block):
                # distance to predator B at delivery; the -1
                # absent marker and non-B worlds read 99.
                if cfg.predator_b:
                    _pb = st["pred_b_pos"]
                    _dxb = jnp.abs(pos[:, :, 0] - _pb[:, 0:1])
                    _dxb = jnp.minimum(_dxb, g - _dxb)
                    _dyb = jnp.abs(pos[:, :, 1] - _pb[:, 1:2])
                    _dyb = jnp.minimum(_dyb, g - _dyb)
                    _cheb_b = jnp.maximum(_dxb, _dyb)
                    _cheb_b = jnp.where(_pb[:, 0:1] >= 0,
                                        _cheb_b, 99)
                else:
                    _cheb_b = jnp.full((c, n), 99, jnp.int32)
                st["ws_pdist_b"] = st["ws_pdist_b"].at[:, t, :].set(
                    _cheb_b.astype(jnp.int16))
                st["ws_pos"] = st["ws_pos"].at[:, t, :, :].set(
                    pos.astype(jnp.int16))
                _recv = (incoming > 0) & alive
                st["ws_recv_count"] = st["ws_recv_count"] + \
                    _recv.astype(jnp.int32)
                _unwarned = (((obs >> PREDATOR_BIT) & 1) == 0)
                _first = _recv & _unwarned & (st["ws_recv_tick"] < 0)
                st["ws_recv_tick"] = jnp.where(
                    _first, t, st["ws_recv_tick"])
                if cfg.trace:
                    # ALARM-CERT RB trace (measurement only):
                    # the delivered token and its bearing bin,
                    # verbatim from this delivery phase (post
                    # code-shuffle for MODE_SCRAMBLE - the code
                    # the receiver actually acts on).
                    st["ws_tok"] = st["ws_tok"].at[:, t, :].set(
                        incoming.astype(jnp.int16))
                    st["ws_bin"] = st["ws_bin"].at[:, t, :].set(
                        bin4.astype(jnp.int16))
            # 5. action selection
            q_base = st["q_base"]
            base_sc = q_base[cidx, aidx, obs_t]
            gene = genomes["base_action"][cidx, aidx, obs_t].astype(jnp.int32)
            base_sc = base_sc + jax.nn.one_hot(gene, na) * GENE_PRIOR_BIAS
            comm = st["q_dec"][cidx, aidx, tok, bin4]
            scores = base_sc + jnp.where(use_msg[:, :, None], comm, 0.0)
            action = jnp.argmax(scores, axis=2).astype(jnp.int32)
            expl = (jax.random.uniform(ks[2], (c, n)) < EXPLORATION_RATE) & alive
            action = jnp.where(expl, jax.random.randint(ks[3], (c, n), 0, na), action)
            if cfg.trace:
                # ALARM-CERT RB trace (measurement only): the
                # action actually taken (post-exploration),
                # recorded at the selection point - the same
                # action the movement phases below execute and
                # the cores instrument keys on.
                st["ws_act"] = st["ws_act"].at[:, t, :].set(
                    action.astype(jnp.int16))
            active = alive
            if cfg.cores:
                # CORES-0 D4 contact + reception counters
                # (measurement only; tick-start positions, the
                # same geometry the delivery used). Contact =
                # ordered receiver-sender proximity pairs within
                # COMM_RADIUS (the delivery neighbourhood, without
                # the emission condition). Reception = the actual
                # delivery: sender block x receiver block x token
                # x bearing x receiver action, plus the per-agent
                # delivery-pair mask (distinct-sender counts).
                _cblk = (jnp.arange(n) * cfg.cores_k) // n
                _coh_blk = jax.nn.one_hot(
                    _cblk, cfg.cores_k).astype(jnp.int32)
                _cdx = jnp.abs(pos[:, :, None, 0]
                               - pos[:, None, :, 0])
                _cdx = jnp.minimum(_cdx, g - _cdx)
                _cdy = jnp.abs(pos[:, :, None, 1]
                               - pos[:, None, :, 1])
                _cdy = jnp.minimum(_cdy, g - _cdy)
                _cprox = ((_cdx + _cdy) <= COMM_RADIUS) \
                    & alive[:, :, None] & alive[:, None, :] & (~eye)
                st["cores_contact"] = st["cores_contact"] \
                    + jnp.einsum("ir,js,cij->crs", _coh_blk,
                                 _coh_blk,
                                 _cprox.astype(jnp.int32))
                if mode != MODE_SILENCE:
                    _cdel = has & alive
                    _csblk = _cblk[chosen]
                    _coh_s = jax.nn.one_hot(
                        _csblk, cfg.cores_k).astype(jnp.int32)
                    _crs = (_coh_blk[None, :, :, None]
                            * _coh_s[:, :, None, :]).reshape(
                                c, n, cfg.cores_k * cfg.cores_k)
                    _ctba = jax.nn.one_hot(
                        (tok * N_BEARING_BINS + bin4) * na + action,
                        cfg.alphabet * N_BEARING_BINS * na).astype(
                            jnp.int32) \
                        * _cdel[:, :, None].astype(jnp.int32)
                    st["cores_recv"] = st["cores_recv"] + jnp.einsum(
                        "cnr,cnt->crt", _crs, _ctba).reshape(
                            c, cfg.cores_k, cfg.cores_k, cfg.alphabet,
                            N_BEARING_BINS, na).astype(jnp.int32)
                    _cpair = _cdel[:, :, None] \
                        & (chosen[:, :, None]
                           == jnp.arange(n)[None, None, :])
                    st["cores_recv_pair"] = st["cores_recv_pair"] \
                        | _cpair
                    _cin = (_csblk == _cblk[None, :]) & _cdel
                    st["cores_recv_agent"] = st["cores_recv_agent"] \
                        + jnp.stack(
                            [_cin, _cdel & (~_cin)],
                            axis=2).astype(jnp.int32)
                    if cfg.soc:
                        # SOCIETY-0 census: the same per-agent
                        # reception increments, split by life
                        # segment (design SS8.4 A10).
                        _sseg = jnp.where(
                            t < SOC_SEG_TICKS, 0, jnp.where(
                                t >= cfg.steps - SOC_SEG_TICKS,
                                2, 1))
                        st["soc_recv_seg"] = st[
                            "soc_recv_seg"].at[:, :, _sseg, :].add(
                                jnp.stack(
                                    [_cin, _cdel & (~_cin)],
                                    axis=2).astype(jnp.int32))
            if cfg.memory or cfg.sense2:
                # 3W memory write: the head is indexed by the full
                # state the agent acted in (this tick's extended
                # obs_t); the resolved bit is what NEXT tick's
                # policy sees. Only living agents write. Counters
                # record exposure and actions by the bit value in
                # force at observation time, plus bit flips - the
                # suite's memory-use diagnostic reads them.
                mb = st["mem"]
                w = genomes["mem_write"][cidx, aidx, obs_t].astype(jnp.int32)
                resolved = jnp.where(w == MEM_WRITE_HOLD, mb, w)
                mem_next = jnp.where(alive, resolved, mb)
                oh = jax.nn.one_hot(mb, 2) * alive[:, :, None].astype(jnp.float32)
                st["mem_opp"] = st["mem_opp"] + oh.sum(axis=1).astype(jnp.int32)
                oha = jax.nn.one_hot(action, N_ACTIONS)[:, :, None, :] \
                    * oh[:, :, :, None]
                st["mem_act"] = st["mem_act"] + oha.sum(axis=1).astype(jnp.int32)
                st["mem_trans"] = st["mem_trans"] + (
                    (mem_next != mb) & alive).sum(axis=1).astype(jnp.int32)
            # receiver flight diagnostic (pre-move positions, as in NumPy)
            if cfg.predator:
                fdx = _wrap_delta(st["pred_pos"][:, 0:1] - x, g)
                fdy = _wrap_delta(st["pred_pos"][:, 1:2] - y, g)
                fcheb = jnp.maximum(jnp.abs(fdx), jnp.abs(fdy))
                fbin9 = BEARING9_TABLE[(jnp.sign(fdx) + 1) + 3 * (jnp.sign(fdy) + 1)]
                fbin4 = jnp.minimum(fbin9 // 2, 3)
                away = (fbin4 + 2) % 4
                risk = alive & (fcheb <= PREDATOR_FLIGHT_RADIUS)
                fled = (action == away) & (action < 4)
                tm = use_msg & risk
                st["flee_td"] = st["flee_td"] + tm.sum(axis=1)
                st["flee_tn"] = st["flee_tn"] + (tm & fled).sum(axis=1)
                nt = alive & (~use_msg) & risk
                st["flee_nd"] = st["flee_nd"] + nt.sum(axis=1)
                st["flee_nn"] = st["flee_nn"] + (nt & fled).sum(axis=1)
                if cfg.predator_slow:
                    # receiver grading: flight from the SLOW
                    # predator in slow-only risk contexts (within
                    # flight radius of the slow predator, NOT of
                    # the fast one — the exclusive partition the
                    # sender contexts use). "Away" is computed
                    # from the slow predator's bearing.
                    sdx = _wrap_delta(st["slow_pos"][:, 0:1] - x, g)
                    sdy = _wrap_delta(st["slow_pos"][:, 1:2] - y, g)
                    scheb = jnp.maximum(jnp.abs(sdx), jnp.abs(sdy))
                    sbin9 = BEARING9_TABLE[(jnp.sign(sdx) + 1) + 3 * (jnp.sign(sdy) + 1)]
                    sbin4 = jnp.minimum(sbin9 // 2, 3)
                    saway = (sbin4 + 2) % 4
                    srisk = alive & (scheb <= PREDATOR_FLIGHT_RADIUS) & (~risk)
                    sfled = (action == saway) & (action < 4)
                    stm = use_msg & srisk
                    st["sflee_td"] = st["sflee_td"] + stm.sum(axis=1)
                    st["sflee_tn"] = st["sflee_tn"] + (stm & sfled).sum(axis=1)
                    snt = alive & (~use_msg) & srisk
                    st["sflee_nd"] = st["sflee_nd"] + snt.sum(axis=1)
                    st["sflee_nn"] = st["sflee_nn"] + (snt & sfled).sum(axis=1)
            # BASE-NPRED approach/flee instrument (study §3c):
            # for agents in the H-only / A-only sensory context
            # (this tick's raw word), did the chosen action reduce
            # (approach) or increase (flee) the Cheb distance to
            # the threat? Read at action time from pre-move
            # positions, keyed by received token (slot alphabet =
            # no message) - the instrument must exist before any
            # screen reads approach in the H context.
            if cfg.huntable:
                rb10 = ((obs >> PREDATOR_BIT) & 1) == 1
                rb11 = ((obs >> PREDATOR_B_BIT) & 1) == 1
                rb12 = ((obs >> PREDATOR_C_BIT) & 1) == 1
                rb13 = ((obs >> HUNTABLE_BIT) & 1) == 1
                rnthr = (rb10.astype(jnp.int32)
                         + rb11.astype(jnp.int32)
                         + rb12.astype(jnp.int32)
                         + rb13.astype(jnp.int32))
                rctx_h = (rnthr == 1) & rb13 & alive
                rctx_a = (rnthr == 1) & rb10 & alive
                rslot = jnp.where(use_msg, tok, cfg.alphabet)
                roh = jax.nn.one_hot(
                    rslot, cfg.alphabet + 1).astype(jnp.int32)
                rdest = (pos + ACTION_DELTAS[action]) % g
                for _tp, _ctx, _ak, _fk in (
                        (hunt_pos, rctx_h, "rsp_h_app", "rsp_h_flee"),
                        (st["pred_pos"], rctx_a, "rsp_a_app",
                         "rsp_a_flee")):
                    tdx = _wrap_delta(pos[:, :, 0] - _tp[:, 0:1], g)
                    tdy = _wrap_delta(pos[:, :, 1] - _tp[:, 1:2], g)
                    d0 = jnp.maximum(jnp.abs(tdx), jnp.abs(tdy))
                    ndx = _wrap_delta(rdest[:, :, 0] - _tp[:, 0:1], g)
                    ndy = _wrap_delta(rdest[:, :, 1] - _tp[:, 1:2], g)
                    d1 = jnp.maximum(jnp.abs(ndx), jnp.abs(ndy))
                    app = _ctx & (d1 < d0)
                    fle = _ctx & (d1 > d0)
                    st[_ak] = st[_ak] + (
                        roh * app[:, :, None]).sum(axis=1).astype(jnp.int32)
                    st[_fk] = st[_fk] + (
                        roh * fle[:, :, None]).sum(axis=1).astype(jnp.int32)
            if cfg.dyn_entity:
                # DYNFACT-1 receiver-response instrument: for a
                # living agent in an on-context tick (raw bit 10
                # set at observation), classify its chosen action
                # by the change in Chebyshev distance to the
                # NEAREST ACTIVE X that the action's displacement
                # would cause before movement contention:
                # decrease = approach, increase = flee, equal =
                # lateral. Aggregated by received slot: the four
                # token slots for message receivers, the
                # no-message counters otherwise (the NPRED SS3c
                # instrument's form, keyed on X instead of a
                # threat position).
                on_r = (((obs >> PREDATOR_BIT) & 1) == 1) & alive
                rdx0 = _wrap_delta(
                    pos[:, :, None, 0] - dyn_pos[:, None, :, 0], g)
                rdy0 = _wrap_delta(
                    pos[:, :, None, 1] - dyn_pos[:, None, :, 1], g)
                rch0 = jnp.maximum(jnp.abs(rdx0), jnp.abs(rdy0))
                rch0 = jnp.where(dyn_active[:, None, :], rch0,
                                 1 << 30)
                d0_r = rch0.min(axis=2)
                rdest = (pos + ACTION_DELTAS[action]) % g
                rdx1 = _wrap_delta(
                    rdest[:, :, None, 0] - dyn_pos[:, None, :, 0], g)
                rdy1 = _wrap_delta(
                    rdest[:, :, None, 1] - dyn_pos[:, None, :, 1], g)
                rch1 = jnp.maximum(jnp.abs(rdx1), jnp.abs(rdy1))
                rch1 = jnp.where(dyn_active[:, None, :], rch1,
                                 1 << 30)
                d1_r = rch1.min(axis=2)
                app_r = on_r & (d1_r < d0_r)
                fle_r = on_r & (d1_r > d0_r)
                lat_r = on_r & (d1_r == d0_r)
                tok_oh = jax.nn.one_hot(
                    tok, cfg.alphabet).astype(jnp.int32)
                um_r = use_msg & on_r
                st["dyn_rsp_tok_app"] = st["dyn_rsp_tok_app"] + (
                    tok_oh * (app_r & um_r)[:, :, None]).sum(
                        axis=1).astype(jnp.int32)
                st["dyn_rsp_tok_flee"] = st["dyn_rsp_tok_flee"] + (
                    tok_oh * (fle_r & um_r)[:, :, None]).sum(
                        axis=1).astype(jnp.int32)
                st["dyn_rsp_tok_lat"] = st["dyn_rsp_tok_lat"] + (
                    tok_oh * (lat_r & um_r)[:, :, None]).sum(
                        axis=1).astype(jnp.int32)
                nm_r = on_r & (~use_msg)
                st["dyn_rsp_non_app"] = st["dyn_rsp_non_app"] \
                    + (app_r & nm_r).sum(axis=1)
                st["dyn_rsp_non_flee"] = st["dyn_rsp_non_flee"] \
                    + (fle_r & nm_r).sum(axis=1)
                st["dyn_rsp_non_lat"] = st["dyn_rsp_non_lat"] \
                    + (lat_r & nm_r).sum(axis=1)
            # 6. movement + harvest (winner = min random key per destination)
            if cfg.objects or cfg.river:
                # RICHWORLD W2 resolution (addendum SA):
                # objects resolve first, off the chosen actions
                # and the pre-move grids; the passability grid
                # the whole movement block then reads is the
                # POST-resolution one (a pushed object vacates
                # its cell for its pusher this same tick).
                if cfg.objects:
                    obj, w2_events = _w2_resolve_objects(
                        obj, pos, alive, action,
                        river_x if cfg.river else None, g)
                    st["w2_push_events"] = st["w2_push_events"] \
                        + w2_events
                    if cfg.river:
                        ox0 = jnp.take_along_axis(
                            obj, jnp.broadcast_to(
                                river_x[:, None, None], (c, g, 1)),
                            axis=2)[:, :, 0]
                        ox1 = jnp.take_along_axis(
                            obj, jnp.broadcast_to(
                                ((river_x + 1) % g)[:, None, None],
                                (c, g, 1)), axis=2)[:, :, 0]
                        ford_now = ((ox0 != OBJ_NONE)
                                    & (ox1 != OBJ_NONE)).any(axis=1)
                        st["w2_ford_complete_tick"] = jnp.where(
                            ford_now
                            & (st["w2_ford_complete_tick"] < 0),
                            t, st["w2_ford_complete_tick"])
                if cfg.river:
                    passable = _w2_passable(
                        obj if cfg.objects else jnp.zeros(
                            (c, g, g), jnp.int32), river_x, g)
                else:
                    passable = obj == OBJ_NONE
            if cfg.prey:
                # BASE-NPRED prey move: FIRST in the movement
                # block, on pre-move agent positions (study §2).
                # Respawn resolves here: a prey eaten at tick t
                # (timer set to PREY_RESPAWN_TICKS at capture) is
                # dead while its timer counts down at each block
                # and respawns in the block where the timer reads
                # 1 - it is back for tick t+24's movement phase.
                prey_pos_prev = prey_pos
                respawn_now = (~prey_alive) & (prey_timer == 1)
                prey_timer = jnp.where(
                    prey_alive, prey_timer,
                    jnp.maximum(prey_timer - 1, 0))
                kcand = jax.random.fold_in(tkey, 9184)
                rcand = jax.random.randint(
                    kcand, (c, PREY_N, 16, 2), 0, g).astype(jnp.int32)
                rdx = _wrap_delta(
                    rcand[:, :, :, None, 0] - pos[:, None, None, :, 0], g)
                rdy = _wrap_delta(
                    rcand[:, :, :, None, 1] - pos[:, None, None, :, 1], g)
                rcheb = jnp.maximum(jnp.abs(rdx), jnp.abs(rdy))
                rcheb = jnp.where(alive[:, None, None, :], rcheb,
                                  1 << 30)
                rmin = rcheb.min(axis=3)
                rok = rmin >= 8
                rpick = jnp.where(
                    rok.any(axis=2), jnp.argmax(rok.astype(jnp.int32),
                                                axis=2),
                    jnp.argmax(rmin, axis=2))
                pcidx2 = jnp.broadcast_to(
                    jnp.arange(c)[:, None], (c, PREY_N))
                ppidx = jnp.broadcast_to(
                    jnp.arange(PREY_N)[None, :], (c, PREY_N))
                prey_pos = jnp.where(
                    respawn_now[:, :, None],
                    rcand[pcidx2, ppidx, rpick], prey_pos)
                prey_alive = prey_alive | respawn_now
                # flee / wander for living prey
                adx = _wrap_delta(
                    prey_pos[:, :, None, 0] - pos[:, None, :, 0], g)
                ady = _wrap_delta(
                    prey_pos[:, :, None, 1] - pos[:, None, :, 1], g)
                acheb = jnp.maximum(jnp.abs(adx), jnp.abs(ady))
                acheb = jnp.where(alive[:, None, :], acheb, 1 << 30)
                threatened = prey_alive & (acheb.min(axis=2) <= 1)
                cand = (prey_pos[:, :, None, :]
                        + PREY_DIRS[None, None, :, :]) % g
                cdx = _wrap_delta(
                    cand[:, :, :, None, 0] - pos[:, None, None, :, 0], g)
                cdy = _wrap_delta(
                    cand[:, :, :, None, 1] - pos[:, None, None, :, 1], g)
                ccheb = jnp.maximum(jnp.abs(cdx), jnp.abs(cdy))
                ccheb = jnp.where(alive[:, None, None, :], ccheb,
                                  1 << 30)
                best_dir = jnp.argmax(ccheb.min(axis=3), axis=2)
                flee_pos = cand[pcidx2, ppidx, best_dir]
                wstep = jax.random.randint(
                    jax.random.fold_in(tkey, 9183), (c, PREY_N, 2),
                    -1, 2)
                wand_pos = (prey_pos + wstep) % g
                moved = jnp.where(threatened[:, :, None], flee_pos,
                                  wand_pos)
                prey_pos = jnp.where(prey_alive[:, :, None], moved,
                                     prey_pos)
                if cfg.river:
                    # RICHWORLD W2: prey never end a move in
                    # deep river (revert to the pre-block cell;
                    # ford cells are passable). A respawn
                    # candidate in the band is refused the same
                    # way - the prey re-enters at its death cell.
                    pp_ok = passable[pcidx2, prey_pos[:, :, 1],
                                     prey_pos[:, :, 0]]
                    prey_pos = jnp.where(pp_ok[:, :, None],
                                         prey_pos, prey_pos_prev)
            dest = (pos + ACTION_DELTAS[action]) % g
            if cfg.objects or cfg.river:
                # RICHWORLD W2: gate the destination on the
                # passability grid; a gated agent stays and
                # forages its own cell (dest := pos for every
                # downstream read). Staying is always legal.
                pd_ = passable[cidx, dest[:, :, 1], dest[:, :, 0]]
                stay_ = (dest == pos).all(axis=2)
                dest = jnp.where((pd_ | stay_)[:, :, None],
                                 dest, pos)
            dx_, dy_ = dest[:, :, 0], dest[:, :, 1]
            wkey = jax.random.uniform(ks[4], (c, n))
            flat_dest = (cidx * g + dy_) * g + dx_
            wmin = jnp.full((c * g * g,), jnp.inf, dtype=jnp.float32)
            wmin = wmin.at[flat_dest.ravel()].min(wkey.ravel())
            is_win = wkey == wmin[flat_dest]
            food_dest = food[cidx, dy_, dx_]
            harvest = is_win & alive & (food_dest > 0)
            if cfg.huntable:
                # BASE-NPRED carcass harvest: priority over patch
                # food (study §2). The destination cell's winner,
                # facing stock > 0, harvests min(1.0, stock) and
                # forfeits patch harvest this tick (one harvest
                # per tick); exactly one winner per cell makes the
                # stock subtraction exact. Carcass harvest pays
                # energy only - it does NOT increment `eaten` (the
                # study registers the payoff as energy; `eaten`
                # stays the patch-food counter fitness reads).
                stock_dest = carcass[cidx, dy_, dx_]
                charv = is_win & alive & (stock_dest > 0)
                cunits = jnp.where(
                    charv,
                    jnp.minimum(CARCASS_HARVEST_MAX, stock_dest),
                    0.0).astype(jnp.float32)
                carcass = carcass.reshape(c * g * g).at[
                    flat_dest.ravel()].add(
                        (-cunits).ravel()).reshape(carcass.shape)
                harvest = harvest & (~charv)
                st["carcass_harvested_total"] = \
                    st["carcass_harvested_total"] + cunits.sum(axis=1)
                st["carcass_harvested_by_dealers"] = \
                    st["carcass_harvested_by_dealers"] + (
                        cunits * st["dealer_mask"].astype(
                            jnp.float32)).sum(axis=1)
            cell_harv = jnp.zeros((c * g * g,), dtype=jnp.int32)
            cell_harv = cell_harv.at[flat_dest.ravel()].max(harvest.astype(jnp.int32).ravel())
            food = (food.ravel() * (1 - cell_harv)).reshape(food.shape)
            eaten = st["eaten"] + harvest.astype(jnp.int32)
            reward = FOOD_GAIN * harvest.astype(jnp.float32)
            if cfg.huntable:
                reward = reward + FOOD_GAIN * cunits
            action_reward = reward - BASAL_COST
            energy = energy + action_reward
            pos = jnp.where(alive[:, :, None], dest, pos)
            nx, ny = pos[:, :, 0], pos[:, :, 1]
            if cfg.objects and cfg.river:
                # RICHWORLD W2 SCREEN ford usage (design_
                # w2_screen.md S2 E1), read off the post-move
                # positions: agent-ticks ending on a ford
                # cell, and COMPLETED band crossings - a land
                # side flip against the stored side that
                # passed through a ford cell since that side
                # was set (w2_onford; the antipode seam flips
                # geometric side without a ford and can never
                # count). East = wrapped rel columns 2..g//2,
                # west = the rest; band rel is {0, 1}.
                rel = (nx - river_x[:, None]) % g
                in_band = (rel == 0) | (rel == 1)
                on_ford = in_band & (obj[cidx, ny, nx]
                                     != OBJ_NONE)
                st["w2_ford_ticks"] = st["w2_ford_ticks"] + (
                    on_ford & alive).sum(axis=1).astype(jnp.int32)
                land = alive & (~in_band)
                side_now = jnp.where(
                    (rel >= 2) & (rel <= g // 2), 1, -1)
                stored = st["w2_side"]
                onf = st["w2_onford"]
                flip = land & (stored != 0) \
                    & (side_now != stored) & onf
                st["w2_ford_cross"] = st["w2_ford_cross"] \
                    + flip.sum(axis=1).astype(jnp.int32)
                st["w2_side"] = jnp.where(land, side_now, stored)
                st["w2_onford"] = jnp.where(
                    on_ford & alive, True,
                    jnp.where(land, False, onf))
            st["visits"] = st["visits"].at[cidx, aidx, ny, nx].add(
                alive.astype(jnp.uint8))
            st["harvests"] = st["harvests"].at[cidx, aidx, ny, nx].add(
                harvest.astype(jnp.uint8))
            if cfg.prey:
                # BASE-NPRED prey capture: after agent movement, a
                # living prey sharing a cell with >= 1 living agent
                # is eaten by the lowest-index such agent (+1.5
                # energy, respawn timer set). Capture sits inside
                # the movement step, so agents that spent their
                # last energy moving still count (energy death is
                # step 7).
                on_cell = alive[:, None, :] \
                    & (pos[:, None, :, 0] == prey_pos[:, :, None, 0]) \
                    & (pos[:, None, :, 1] == prey_pos[:, :, None, 1])
                eaten_now = prey_alive & on_cell.any(axis=2)
                eater = jnp.argmax(on_cell.astype(jnp.int32), axis=2)
                pcidx3 = jnp.broadcast_to(
                    jnp.arange(c)[:, None], (c, PREY_N))
                energy = energy.at[pcidx3, eater].add(
                    jnp.where(eaten_now, PREY_ENERGY, 0.0).astype(
                        jnp.float32))
                prey_alive = prey_alive & (~eaten_now)
                prey_timer = jnp.where(
                    eaten_now, PREY_RESPAWN_TICKS, prey_timer)
                st["prey_eaten"] = st["prey_eaten"] + \
                    eaten_now.sum(axis=1).astype(jnp.int32)
            if cfg.dyn_entity and cfg.dyn_payoff == "resource":
                # DYNFACT-1 resource capture (design SS4.5 step
                # 4): in the energy block, before starvation
                # deaths (the NPRED prey-capture position).
                # dyn_contacts counts slot-ticks with at least
                # one living agent on the slot's cell, read
                # before capture resolution. Slots resolve in
                # ascending index order; the lowest-index living
                # agent on the cell captures: energy += value
                # before the starvation check, slot inactive,
                # timer = dyn_respawn_ticks. Under the payoff
                # lesion the contact count still reads but no
                # capture resolves.
                for j in range(cfg.dyn_n):
                    on_cell_j = alive \
                        & (pos[:, :, 0] == dyn_pos[:, j, 0][:, None]) \
                        & (pos[:, :, 1] == dyn_pos[:, j, 1][:, None])
                    st["dyn_contacts"] = st["dyn_contacts"] + (
                        dyn_active[:, j]
                        & on_cell_j.any(axis=1)).astype(jnp.int32)
                    if not cfg.dyn_eval_payoff_off:
                        cap_j = dyn_active[:, j] \
                            & on_cell_j.any(axis=1)
                        eater_j = jnp.argmax(
                            on_cell_j.astype(jnp.int32), axis=1)
                        energy = energy.at[cidx[:, 0], eater_j].add(
                            jnp.where(cap_j, cfg.dyn_resource_value,
                                      0.0).astype(jnp.float32))
                        st["dyn_captures"] = st["dyn_captures"] \
                            + cap_j.astype(jnp.int32)
                        st["dyn_energy"] = st["dyn_energy"] \
                            + jnp.where(cap_j,
                                        cfg.dyn_resource_value,
                                        0.0).astype(jnp.float32)
                        dyn_active = dyn_active.at[:, j].set(
                            dyn_active[:, j] & (~cap_j))
                        dyn_timer = dyn_timer.at[:, j].set(jnp.where(
                            cap_j, cfg.dyn_respawn_ticks,
                            dyn_timer[:, j]))
            if cfg.craft:
                # RICHWORLD W3 verbs (design_w3_stage0.md
                # SS2.2), resolved on the post-move state,
                # after prey/dyn capture and before energy
                # death (step 7) - the prey-capture position:
                # a thrower's prey credit lands before the
                # starvation check, and wound deaths register
                # at step 7 with the wound as the target's
                # last energy change. BREAK/THROW agents do
                # not move (ACTION_DELTAS clamps 5/6 to stay).
                px, py = pos[:, :, 0], pos[:, :, 1]
                occa3 = jnp.zeros((c, g, g), dtype=jnp.int32)
                occa3 = occa3.at[cidx, py, px].add(
                    alive.astype(jnp.int32))
                agent_flat = (cidx * n + aidx)
                # ---------- BREAK ----------
                is_break = alive & (action == ACTION_BREAK)
                _dx4 = (0, 1, 0, -1)
                _dy4 = (-1, 0, 1, 0)
                adj_kind = jnp.stack([
                    obj[cidx, (py + dy) % g, (px + dx) % g]
                    for dx, dy in zip(_dx4, _dy4)], axis=2)
                adj_x = jnp.stack([
                    (px + dx) % g for dx in _dx4], axis=2)
                adj_y = jnp.stack([
                    (py + dy) % g for dy in _dy4], axis=2)
                has_adj = adj_kind != OBJ_NONE
                any_adj = has_adj.any(axis=2)
                first_dir = jnp.argmax(
                    has_adj.astype(jnp.int32), axis=2)
                tgt_kind = jnp.take_along_axis(
                    adj_kind, first_dir[:, :, None], axis=2)[:, :, 0]
                tgt_x = jnp.take_along_axis(
                    adj_x, first_dir[:, :, None], axis=2)[:, :, 0]
                tgt_y = jnp.take_along_axis(
                    adj_y, first_dir[:, :, None], axis=2)[:, :, 0]
                tgt_flat = tgt_y * g + tgt_x
                # craft: no hammer + adjacent stone
                crafting = is_break & any_adj \
                    & (tgt_kind == OBJ_STONE) & (~w3_hammer)
                w3_cprog = jnp.where(
                    crafting, w3_cprog + 1, 0).astype(jnp.int32)
                craft_done = crafting \
                    & (w3_cprog >= cfg.craft_k)
                # load: hammer + adjacent stone + ammo room
                load_done = is_break & any_adj \
                    & (tgt_kind == OBJ_STONE) & w3_hammer \
                    & (w3_ammo < cfg.ammo_max)
                # break: hammer + adjacent rock, progress
                # keyed to the targeted rock cell (resets
                # whenever the agent is not continuing the
                # same rock - the registered reset form)
                breaking = is_break & any_adj \
                    & (tgt_kind == OBJ_ROCK) & w3_hammer
                same_tgt = (w3_btgt[:, :, 0] == tgt_x) \
                    & (w3_btgt[:, :, 1] == tgt_y)
                w3_bprog = jnp.where(
                    breaking,
                    jnp.where(same_tgt, w3_bprog + 1, 1),
                    0).astype(jnp.int32)
                w3_btgt = jnp.where(
                    breaking[:, :, None],
                    jnp.stack([tgt_x, tgt_y], axis=2),
                    jnp.full((c, n, 2), -1, jnp.int32))
                break_done = breaking \
                    & (w3_bprog >= cfg.break_ticks)
                # consumption claims: the lowest-index agent
                # completing on a cell wins it this tick
                consume = craft_done | load_done | break_done
                _big = c * n + 1
                _win = jnp.full((c * g * g,), _big, jnp.int32)
                _cf = (cidx * g * g + tgt_flat).ravel()
                _win = _win.at[_cf].min(
                    jnp.where(consume, agent_flat, _big).ravel())
                won_cell = consume & (
                    _win[_cf].reshape(c, n) == agent_flat)
                craft_won = craft_done & won_cell
                load_won = load_done & won_cell
                break_won = break_done & won_cell
                _nc = c * g * g
                _of = jnp.concatenate(
                    [obj.reshape(_nc),
                     jnp.zeros((1,), obj.dtype)])
                _of = _of.at[jnp.where(
                    won_cell.ravel(), _cf, _nc)].set(OBJ_NONE)
                obj = _of[:_nc].reshape(c, g, g)
                w3_hammer = w3_hammer | craft_won
                w3_ammo = w3_ammo + load_won.astype(jnp.int32)
                w3_cprog = jnp.where(craft_won, 0, w3_cprog)
                w3_bprog = jnp.where(break_won, 0, w3_bprog)
                st["w3_craft_events"] = st["w3_craft_events"] \
                    + craft_won.sum(axis=1).astype(jnp.int32)
                st["w3_load_events"] = st["w3_load_events"] \
                    + load_won.sum(axis=1).astype(jnp.int32)
                st["w3_break_events"] = st["w3_break_events"] \
                    + break_won.sum(axis=1).astype(jnp.int32)
                # break yield: Y stones per broken rock,
                # placed rock cell first, then N,E,S,W free
                # cells (no object, no living agent; band
                # cells legal). Greedy per-stone placement
                # with per-cell lowest-index claims.
                if cfg.break_yield > 0:
                    cand_x = jnp.stack(
                        [tgt_x] + [(tgt_x + dx) % g
                                   for dx in _dx4], axis=2)
                    cand_y = jnp.stack(
                        [tgt_y] + [(tgt_y + dy) % g
                                   for dy in _dy4], axis=2)
                    placed_n = jnp.zeros((c, n), jnp.int32)
                    for _s in range(cfg.break_yield):
                        want_s = break_won \
                            & (placed_n < cfg.break_yield) \
                            & (placed_n <= _s)
                        obj, got_s = _w3_place_one(
                            obj, occa3, cand_x, cand_y, want_s,
                            agent_flat, cidx)
                        placed_n = placed_n \
                            + got_s.astype(jnp.int32)
                    st["w3_yield_lost"] = st["w3_yield_lost"] \
                        + jnp.where(
                            break_won,
                            cfg.break_yield - placed_n,
                            0).sum(axis=1).astype(jnp.int32)
                # ---------- THROW ----------
                # candidate set per thrower: H (rank 0), prey
                # (rank 1), agents (rank 2, self excluded).
                # Ordering key = (cheb, class rank, bearing9,
                # slot) lexicographic (design SS2.2).
                chs, rks, brs, sls = [], [], [], []
                if cfg.huntable:
                    hdx = _wrap_delta(
                        hunt_pos[:, 0:1] - px, g)
                    hdy = _wrap_delta(
                        hunt_pos[:, 1:2] - py, g)
                    hch = jnp.maximum(jnp.abs(hdx), jnp.abs(hdy))
                    hch = jnp.where(hunt_alive[:, None], hch,
                                    999)
                    chs.append(hch[:, :, None])
                    rks.append(jnp.zeros((c, n, 1), jnp.int32))
                    brs.append(BEARING9_TABLE[
                        (jnp.sign(hdx) + 1)
                        + 3 * (jnp.sign(hdy) + 1)][:, :, None])
                    sls.append(jnp.zeros((c, n, 1), jnp.int32))
                if cfg.prey:
                    pdx = _wrap_delta(
                        prey_pos[:, None, :, 0] - px[:, :, None], g)
                    pdy = _wrap_delta(
                        prey_pos[:, None, :, 1] - py[:, :, None], g)
                    pch = jnp.maximum(jnp.abs(pdx), jnp.abs(pdy))
                    pch = jnp.where(prey_alive[:, None, :], pch,
                                    999)
                    chs.append(pch)
                    rks.append(jnp.ones((c, n, PREY_N), jnp.int32))
                    brs.append(BEARING9_TABLE[
                        (jnp.sign(pdx) + 1)
                        + 3 * (jnp.sign(pdy) + 1)])
                    sls.append(jnp.broadcast_to(
                        jnp.arange(PREY_N)[None, None, :],
                        (c, n, PREY_N)))
                adx = _wrap_delta(
                    pos[:, None, :, 0] - px[:, :, None], g)
                ady = _wrap_delta(
                    pos[:, None, :, 1] - py[:, :, None], g)
                ach = jnp.maximum(jnp.abs(adx), jnp.abs(ady))
                ach = jnp.where(alive[:, None, :], ach, 999)
                ach = jnp.where(eye, 999, ach)
                chs.append(ach)
                rks.append(jnp.full((c, n, n), 2, jnp.int32))
                brs.append(BEARING9_TABLE[
                    (jnp.sign(adx) + 1) + 3 * (jnp.sign(ady) + 1)])
                sls.append(jnp.broadcast_to(
                    jnp.arange(n)[None, None, :], (c, n, n)))
                cheb_all = jnp.concatenate(chs, axis=2)
                key_all = ((cheb_all * 3 + jnp.concatenate(
                    rks, axis=2)) * 9 + jnp.concatenate(
                        brs, axis=2)) * 128 + jnp.concatenate(
                            sls, axis=2)
                tgt_idx = jnp.argmin(key_all, axis=2)
                tgt_cheb = jnp.take_along_axis(
                    cheb_all, tgt_idx[:, :, None], axis=2)[:, :, 0]
                tgt_rank = jnp.take_along_axis(
                    jnp.concatenate(rks, axis=2),
                    tgt_idx[:, :, None], axis=2)[:, :, 0]
                tgt_slot = jnp.take_along_axis(
                    jnp.concatenate(sls, axis=2),
                    tgt_idx[:, :, None], axis=2)[:, :, 0]
                # target cell per class
                tx_h = jnp.broadcast_to(
                    hunt_pos[:, 0:1], (c, n)) if cfg.huntable \
                    else px
                ty_h = jnp.broadcast_to(
                    hunt_pos[:, 1:2], (c, n)) if cfg.huntable \
                    else py
                tx_p = prey_pos[cidx, tgt_slot, 0] \
                    if cfg.prey else px
                ty_p = prey_pos[cidx, tgt_slot, 1] \
                    if cfg.prey else py
                tx_a = pos[cidx, tgt_slot, 0]
                ty_a = pos[cidx, tgt_slot, 1]
                tgt_tx = jnp.where(
                    tgt_rank == 0, tx_h,
                    jnp.where(tgt_rank == 1, tx_p, tx_a))
                tgt_ty = jnp.where(
                    tgt_rank == 0, ty_h,
                    jnp.where(tgt_rank == 1, ty_p, ty_a))
                has_target = tgt_cheb <= cfg.throw_range
                # W3 SCREEN: throw_enabled=False (E5 closed
                # at Stage 0) makes THROW a plain no-op -
                # the mask is empty, so no ammunition is
                # spent, no hit/miss/blocked registers, and
                # recycling places nothing. Default True is
                # the Stage-0 form exactly.
                thrower = alive & (action == ACTION_THROW) \
                    & (w3_ammo >= 1) & has_target \
                    & cfg.throw_enabled
                # blocking: the cardinal ray toward the
                # target's bearing (dominant axis; ties to
                # the x axis). Cells strictly before the
                # target's plane on that axis holding an
                # object or a living entity absorb.
                wdx = _wrap_delta(tgt_tx - px, g)
                wdy = _wrap_delta(tgt_ty - py, g)
                axis_x = jnp.abs(wdx) >= jnp.abs(wdy)
                axis_dist = jnp.where(
                    axis_x, jnp.abs(wdx), jnp.abs(wdy))
                axis_sign = jnp.where(
                    axis_x, jnp.sign(wdx), jnp.sign(wdy))
                blocked = jnp.zeros((c, n), dtype=bool)
                abs_x = px.copy()
                abs_y = py.copy()
                abs_found = jnp.zeros((c, n), dtype=bool)
                for k in range(1, 4):
                    rx = (px + jnp.where(
                        axis_x, k * axis_sign, 0)) % g
                    ry = (py + jnp.where(
                        axis_x, 0, k * axis_sign)) % g
                    on_ray = (k < axis_dist) \
                        & (k <= cfg.throw_range)
                    cell_blk = (obj[cidx, ry, rx] != OBJ_NONE) \
                        | (occa3[cidx, ry, rx] > 0)
                    hit_blk = on_ray & cell_blk & (~abs_found)
                    abs_x = jnp.where(hit_blk, rx, abs_x)
                    abs_y = jnp.where(hit_blk, ry, abs_y)
                    abs_found = abs_found | hit_blk
                    blocked = blocked | (on_ray & cell_blk)
                blocked = blocked & thrower
                u_hit = jax.random.uniform(
                    jax.random.fold_in(
                        life_key, W3_THROW_SALT + 1009 * t),
                    (c, n))
                hit = thrower & (~blocked) \
                    & (u_hit < cfg.throw_phit)
                miss = thrower & (~blocked) & (~hit)
                w3_ammo = w3_ammo - thrower.astype(jnp.int32)
                st["w3_throw_events"] = st["w3_throw_events"] \
                    + thrower.sum(axis=1).astype(jnp.int32)
                st["w3_throw_blocked"] = st["w3_throw_blocked"] \
                    + blocked.sum(axis=1).astype(jnp.int32)
                st["w3_throw_miss"] = st["w3_throw_miss"] \
                    + miss.sum(axis=1).astype(jnp.int32)
                # ---- damage
                if cfg.huntable:
                    hit_h = hit & (tgt_rank == 0)
                    nh = hit_h.sum(axis=1).astype(jnp.int32)
                    st["w3_throw_hits_h"] = \
                        st["w3_throw_hits_h"] + nh
                    st["w3_h_damage_ranged"] = \
                        st["w3_h_damage_ranged"] + nh
                    hunt_damage = hunt_damage + nh
                    hdied_t = hunt_alive \
                        & (hunt_damage >= cfg.huntable_hp)
                    carcass = carcass.at[
                        cidx[:, 0], hunt_pos[:, 1],
                        hunt_pos[:, 0]].add(
                        jnp.where(hdied_t, CARCASS_STOCK,
                                  0.0).astype(jnp.float32))
                    hunt_alive = hunt_alive & (~hdied_t)
                if cfg.prey:
                    hit_p = hit & (tgt_rank == 1)
                    st["w3_throw_hits_prey"] = \
                        st["w3_throw_hits_prey"] \
                        + hit_p.sum(axis=1).astype(jnp.int32)
                    for j in range(PREY_N):
                        hj = hit_p & (tgt_slot == j)
                        dies = hj.any(axis=1) & prey_alive[:, j]
                        cred = jnp.argmax(
                            hj.astype(jnp.int32), axis=1)
                        energy = energy.at[cidx[:, 0], cred].add(
                            jnp.where(
                                dies, PREY_ENERGY, 0.0).astype(
                                    jnp.float32))
                        prey_alive = prey_alive.at[:, j].set(
                            prey_alive[:, j] & (~dies))
                        prey_timer = prey_timer.at[:, j].set(
                            jnp.where(dies, PREY_RESPAWN_TICKS,
                                      prey_timer[:, j]))
                hit_a = hit & (tgt_rank == 2)
                st["w3_throw_hits_agent"] = \
                    st["w3_throw_hits_agent"] \
                    + hit_a.sum(axis=1).astype(jnp.int32)
                st["w3_wounds_inflicted"] = \
                    st["w3_wounds_inflicted"] \
                    + hit_a.sum(axis=1).astype(jnp.int32)
                wound_flat = jnp.zeros((c * n,), jnp.float32)
                wound_flat = wound_flat.at[
                    (cidx * n + tgt_slot).ravel()].add(
                    jnp.where(hit_a, cfg.wound, 0.0).ravel())
                wound_amt = wound_flat.reshape(c, n)
                energy = energy - wound_amt
                st["w3_wound_energy"] = st["w3_wound_energy"] \
                    + wound_amt.sum(axis=1).astype(jnp.float32)
                st["w3_deaths_by_wound"] = \
                    st["w3_deaths_by_wound"] + (
                        alive & (wound_amt > 0)
                        & (energy <= 0)).sum(axis=1).astype(
                            jnp.int32)
                # ---- recycling (conservation): missed and
                # prey/agent-hit stones land on the target's
                # cell if object-free, else the first free
                # cardinal neighbour, else lost; H-hit stones
                # are consumed; blocked stones attempt the
                # absorber's cell (lost when it holds an
                # object). One stone per thrower, greedy
                # claims as in the yield placement.
                recyc = miss | (hit & (tgt_rank > 0))
                rc_x = jnp.stack(
                    [tgt_tx] + [(tgt_tx + dx) % g
                                for dx in _dx4], axis=2)
                rc_y = jnp.stack(
                    [tgt_ty] + [(tgt_ty + dy) % g
                                for dy in _dy4], axis=2)
                obj, got_r = _w3_place_one(
                    obj, None, rc_x, rc_y, recyc, agent_flat,
                    cidx)
                st["w3_stones_recycled"] = \
                    st["w3_stones_recycled"] \
                    + got_r.sum(axis=1).astype(jnp.int32)
                ab_x = jnp.broadcast_to(
                    abs_x[:, :, None], (c, n, 5))
                ab_y = jnp.broadcast_to(
                    abs_y[:, :, None], (c, n, 5))
                obj, got_b = _w3_place_one(
                    obj, None, ab_x, ab_y, blocked, agent_flat,
                    cidx)
                st["w3_stones_recycled"] = \
                    st["w3_stones_recycled"] \
                    + got_b.sum(axis=1).astype(jnp.int32)
            st["early_food"] = st["early_food"] + jnp.where(
                t < early_ticks, harvest.sum(axis=1), 0)
            st["late_food"] = st["late_food"] + jnp.where(
                t >= late_start, harvest.sum(axis=1), 0)
            if cfg.larder:
                st["lar_harv_total"] = st["lar_harv_total"] + harvest.sum(axis=1).astype(jnp.int32)
                st["lar_patch_harv"] = st["lar_patch_harv"] + (
                    harvest & (patch_mask[cidx, dy_, dx_] > 0)).sum(axis=1).astype(jnp.int32)
            # 7. energy death
            alive = alive & (energy > 0.0)
            if cfg.soc or cfg.strike:
                # SOCIETY-0 strike geometry (design SS8.2 /
                # SS8.4): pairwise Chebyshev distances on the
                # post-move positions. An agent's would-be
                # target is its nearest living conspecific
                # within Cheb <= 1, ties by slot order (the
                # score cheb * (n + 1) + slot). The
                # interposition geometry (A7): a living third
                # party within Cheb 1 of the target and
                # Cheb 2 of the striker, lowest slot order.
                _sdk = _wrap_delta(
                    pos[:, :, None, 0] - pos[:, None, :, 0], g)
                _sdy = _wrap_delta(
                    pos[:, :, None, 1] - pos[:, None, :, 1], g)
                _scheb = jnp.maximum(jnp.abs(_sdk),
                                     jnp.abs(_sdy))
                _sadj = ((_scheb <= 1) & alive[:, :, None]
                         & alive[:, None, :] & (~eye))
                _sscore = jnp.where(
                    _sadj, _scheb * (n + 1)
                    + jnp.arange(n)[None, None, :], 1 << 29)
                _stgt = jnp.argmin(_sscore, axis=2)
                _shas = _sadj.any(axis=2)
                _scheb_kv = _scheb[cidx, _stgt]
                _sguard_cond = (
                    alive[:, None, :]
                    & (~eye)
                    & (jnp.arange(n)[None, None, :]
                       != _stgt[:, :, None])
                    & (_scheb_kv <= 1) & (_scheb <= 2))
                _sguard = jnp.min(
                    jnp.where(_sguard_cond,
                              jnp.arange(n)[None, None, :], n),
                    axis=2)
                _sguard_ex = _sguard < n
                if cfg.soc:
                    _sblk = (jnp.arange(n) * cfg.cores_k) // n
                    _stgt_in = (_sblk[_stgt] == _sblk[None, :])
                    _stt = (_shas & alive).astype(jnp.int32)
                    st["soc_strike_tgt"] = st["soc_strike_tgt"] \
                        + _stt
                    st["soc_strike_tgt_in"] = st[
                        "soc_strike_tgt_in"] + (
                            _stt * _stgt_in.astype(jnp.int32))
                    st["soc_strike_tgt_out"] = st[
                        "soc_strike_tgt_out"] + (
                            _stt
                            * (~_stgt_in).astype(jnp.int32))
                    _sseg = jnp.where(
                        t < SOC_SEG_TICKS, 0, jnp.where(
                            t >= cfg.steps - SOC_SEG_TICKS, 2, 1))
                    st["soc_strike_seg"] = st[
                        "soc_strike_seg"].at[:, :, _sseg].add(_stt)
                    st["soc_interpose"] = st["soc_interpose"] \
                        + (_shas & _sguard_ex
                           & alive).astype(jnp.int32)
            if cfg.strike:
                # 7b. STRIKE phase (the PA host's relative
                # order: after movement, harvest and the
                # energy update, before the predator phases).
                # Resolution is simultaneous against the
                # phase-start alive mask with the registered
                # winner rule (the lowest-slot successful
                # striker on a victim is credited; the PA
                # host's sequential index order is the
                # staged-scene limit of this rule, pinned by
                # the Stage-0 seam mini). Every attempter
                # with a target in range pays strike_cost;
                # the credited striker receives strike_kappa
                # x the victim's phase-start energy; a
                # victim dies iff at least one strike lands.
                _smass = st["soc_mass"]
                _sattempt = (
                    alive & (action == ACTION_STRIKE) & _shas
                    & (st["strike_kills"] < cfg.strike_cap))
                _stgt_f = jnp.where(_sguard_ex, _sguard, _stgt)
                _su = jax.random.uniform(
                    jax.random.fold_in(
                        life_key, STRIKE_ROLL_SALT + 1009 * t),
                    (c, n))
                _sm_t = _smass[cidx, _stgt_f]
                _spk = _smass / (_smass + _sm_t)
                _ssucc = _sattempt & (_su < _spk)
                _scand = _ssucc[:, :, None] & (
                    _stgt_f[:, :, None]
                    == jnp.arange(n)[None, None, :])
                _swinner = jnp.min(
                    jnp.where(_scand,
                              jnp.arange(n)[None, :, None], n),
                    axis=1)
                _scredited = _ssucc & (
                    _swinner[cidx, _stgt_f]
                    == jnp.arange(n)[None, :])
                _sdied = _swinner < n
                _se_v = energy[cidx, _stgt_f]
                _scarr = jnp.where(
                    _scredited, cfg.strike_kappa * _se_v,
                    jnp.float32(0.0))
                energy = (energy
                          - cfg.strike_cost
                          * _sattempt.astype(jnp.float32)
                          + _scarr)
                energy = jnp.where(_sdied, jnp.float32(0.0),
                                   energy)
                alive = alive & (~_sdied)
                st["strike_attempts"] = st["strike_attempts"] \
                    + _sattempt.astype(jnp.int32)
                st["strike_credited"] = st["strike_credited"] \
                    + _scredited.astype(jnp.int32)
                st["strike_kills"] = st["strike_kills"] \
                    + _scredited.astype(jnp.int32)
                st["strike_redirects"] = st["strike_redirects"] \
                    + (_sattempt
                       & _sguard_ex).astype(jnp.int32)
                st["strike_deaths"] = st["strike_deaths"] \
                    + _sdied.sum(axis=1).astype(jnp.int32)
                st["carrion_income"] = st["carrion_income"] \
                    + _scarr
                if cfg.cores:
                    _sblk = (jnp.arange(n) * cfg.cores_k) // n
                    _soh = jax.nn.one_hot(
                        _sblk, cfg.cores_k).astype(jnp.int32)
                    _soh_t = _soh[_stgt_f]
                    st["strike_att_pair"] = st[
                        "strike_att_pair"] + jnp.einsum(
                            "cn,nk,cnl->ckl",
                            _sattempt.astype(jnp.int32), _soh,
                            _soh_t)
                    st["strike_kill_pair"] = st[
                        "strike_kill_pair"] + jnp.einsum(
                            "cn,nk,cnl->ckl",
                            _scredited.astype(jnp.int32), _soh,
                            _soh_t)
            # 8. predator phase
            pred_pos = st["pred_pos"]
            if cfg.predator:
                any_alive = alive.any(axis=1)
                # CORES-0P: an absent predator neither moves
                # nor catches (the any_alive_c form of the
                # predator C phase). any_alive itself is
                # unchanged for the eavesdrop accounting.
                pred_on = st["pred_on"]
                any_alive_a = any_alive & pred_on
                if cfg.eavesdrop:
                    # exposure accounting: who is a recent emitter
                    # (emitted this tick or EAVESDROP_MEMORY ticks
                    # ago) among the living, this tick.
                    recent = alive & (st["emit_age"] <= EAVESDROP_MEMORY)
                    n_alive_t = jnp.maximum(alive.sum(axis=1), 1)
                    st["eav_recent_frac"] = st["eav_recent_frac"] + \
                        recent.sum(axis=1).astype(jnp.float32) / n_alive_t
                    st["eav_exp_recent"] = st["eav_exp_recent"] + recent.sum(axis=1).astype(jnp.int32)
                    st["eav_exp_quiet"] = st["eav_exp_quiet"] + \
                        (alive & (~recent)).sum(axis=1).astype(jnp.int32)
                for _ in range(PREDATOR_SPEED):
                    ddx = _wrap_delta(pos[:, :, 0] - pred_pos[:, 0:1], g)
                    ddy = _wrap_delta(pos[:, :, 1] - pred_pos[:, 1:2], g)
                    cheb = jnp.maximum(jnp.abs(ddx), jnp.abs(ddy))
                    cheb = jnp.where(alive, cheb, 1 << 30)
                    if cfg.eavesdrop:
                        # eavesdropping: a recent emitter within
                        # hearing radius outranks every non-
                        # emitter, however near; among heard
                        # emitters the nearest is taken. No heard
                        # emitter = production pursuit (nearest
                        # living agent). Target choice is recorded
                        # on the first sub-step (manipulation check).
                        heard = recent & (cheb <= EAVESDROP_RADIUS)
                        score = jnp.where(heard, cheb - (EAVESDROP_RADIUS + 1), cheb)
                        score = jnp.where(alive, score, 1 << 30)
                        tgt = jnp.argmin(score, axis=1)
                        if _ == 0:
                            st["eav_tgt_total"] = st["eav_tgt_total"] + any_alive.astype(jnp.int32)
                            st["eav_tgt_recent"] = st["eav_tgt_recent"] + \
                                (any_alive & recent[cidx[:, 0], tgt]).astype(jnp.int32)
                    else:
                        tgt = jnp.argmin(cheb, axis=1)
                    stepx = jnp.sign(ddx[cidx[:, 0], tgt])
                    stepy = jnp.sign(ddy[cidx[:, 0], tgt])
                    move = jnp.stack([stepx, stepy], axis=1)
                    _mv = (pred_pos + move) % g
                    if cfg.river:
                        _mv = _w2_step_mask(passable, _mv, pred_pos)
                    pred_pos = jnp.where(any_alive_a[:, None],
                                         _mv, pred_pos)
                ddx = _wrap_delta(pos[:, :, 0] - pred_pos[:, 0:1], g)
                ddy = _wrap_delta(pos[:, :, 1] - pred_pos[:, 1:2], g)
                cheb = jnp.maximum(jnp.abs(ddx), jnp.abs(ddy))
                cheb = jnp.where(alive, cheb, 1 << 30)
                victim = jnp.argmin(cheb, axis=1)
                vcheb = cheb[cidx[:, 0], victim]
                kill = any_alive_a & (vcheb <= PREDATOR_CATCH_CHEB)
                energy = energy.at[cidx[:, 0], victim].set(
                    jnp.where(kill, 0.0, energy[cidx[:, 0], victim]))
                alive = alive.at[cidx[:, 0], victim].set(
                    jnp.where(kill, False, alive[cidx[:, 0], victim]))
                st["pred_kills"] = st["pred_kills"] + kill.astype(jnp.int32)
                if cfg.warned_slots:
                    # ALARM-CERT II: the victim's predator-kill
                    # tick (measurement only).
                    _kmask = jnp.zeros((c, n), dtype=bool).at[
                        cidx[:, 0], victim].set(kill)
                    st["ws_kill_tick"] = jnp.where(
                        _kmask & (st["ws_kill_tick"] < 0), t,
                        st["ws_kill_tick"])
                if cfg.predator_slow:
                    st["fast_kills"] = st["fast_kills"] + kill.astype(jnp.int32)
                if cfg.eavesdrop:
                    st["eav_kills_total"] = st["eav_kills_total"] + kill.astype(jnp.int32)
                    st["eav_kills_recent"] = st["eav_kills_recent"] + \
                        (kill & recent[cidx[:, 0], victim]).astype(jnp.int32)
                if cfg.objects:
                    # W2 SCREEN kill-site density (design_
                    # w2_screen.md S2 E2): a pure accumulator
                    # over this tick's post-resolution grid.
                    dens = _w2_density3(
                        obj, pos[cidx[:, 0], victim, 0],
                        pos[cidx[:, 0], victim, 1])
                    st["w2_kill_dens_sum"] = \
                        st["w2_kill_dens_sum"] + jnp.where(
                            kill, dens, 0).astype(jnp.float32)
                    st["w2_kill_dens_n"] = st["w2_kill_dens_n"] \
                        + kill.astype(jnp.int32)
            # 8b. decoy phase (decoy worlds only; 1L: after agents move
            # and the predator phase resolves). The movement below is
            # the predator's pursuit VERBATIM (2 king-steps retargeting
            # the nearest living agent) — duplicated on purpose so the
            # production predator path above stays untouched. What is
            # MISSING is the catch: the decoy never touches energy or
            # life; contact has no effect, ever (decoy_kills stays 0
            # by construction and is probe-verified by the suite).
            decoy_pos = st["decoy_pos"] if cfg.decoy else None
            if cfg.decoy:
                any_alive_d = alive.any(axis=1)
                for _ in range(PREDATOR_SPEED):
                    ddx = _wrap_delta(pos[:, :, 0] - decoy_pos[:, 0:1], g)
                    ddy = _wrap_delta(pos[:, :, 1] - decoy_pos[:, 1:2], g)
                    cheb = jnp.maximum(jnp.abs(ddx), jnp.abs(ddy))
                    cheb = jnp.where(alive, cheb, 1 << 30)
                    tgt = jnp.argmin(cheb, axis=1)
                    stepx = jnp.sign(ddx[cidx[:, 0], tgt])
                    stepy = jnp.sign(ddy[cidx[:, 0], tgt])
                    move = jnp.stack([stepx, stepy], axis=1)
                    _mv = (decoy_pos + move) % g
                    if cfg.river:
                        _mv = _w2_step_mask(passable, _mv, decoy_pos)
                    decoy_pos = jnp.where(any_alive_d[:, None],
                                          _mv, decoy_pos)
            # 8c. predator B phase (2M worlds only): the decoy
            # phase's pursuit duplicated WITH the catch — species
            # B is exactly as lethal as species A; only its sensor
            # bit (11) differs. Runs after A and the decoy, on the
            # post-A survivors.
            pred_b_pos = st["pred_b_pos"] if cfg.predator_b else None
            if cfg.predator_b:
                # SOCIETY-0R: an absent B (presence draw)
                # neither moves nor catches - the any_alive_a
                # form of the predator A phase, with presence
                # read off the parked position (an absent B
                # sits at (-1,-1); a present B is always
                # on-grid). At the default presence_b = 1.0
                # every B is on-grid and this is the
                # historical value.
                any_alive_b = alive.any(axis=1) \
                    & (pred_b_pos[:, 0] >= 0)
                # BASE-2PRED delta 1: B's speed is its own config
                # field (default 2 = the historical PREDATOR_SPEED
                # loop this replaces, bit-identical there).
                for _ in range(cfg.predator_b_speed):
                    ddx = _wrap_delta(pos[:, :, 0] - pred_b_pos[:, 0:1], g)
                    ddy = _wrap_delta(pos[:, :, 1] - pred_b_pos[:, 1:2], g)
                    cheb = jnp.maximum(jnp.abs(ddx), jnp.abs(ddy))
                    cheb = jnp.where(alive, cheb, 1 << 30)
                    tgt = jnp.argmin(cheb, axis=1)
                    stepx = jnp.sign(ddx[cidx[:, 0], tgt])
                    stepy = jnp.sign(ddy[cidx[:, 0], tgt])
                    move = jnp.stack([stepx, stepy], axis=1)
                    _mv = (pred_b_pos + move) % g
                    if cfg.river:
                        _mv = _w2_step_mask(passable, _mv, pred_b_pos)
                    pred_b_pos = jnp.where(any_alive_b[:, None],
                                           _mv, pred_b_pos)
                ddx = _wrap_delta(pos[:, :, 0] - pred_b_pos[:, 0:1], g)
                ddy = _wrap_delta(pos[:, :, 1] - pred_b_pos[:, 1:2], g)
                cheb = jnp.maximum(jnp.abs(ddx), jnp.abs(ddy))
                cheb = jnp.where(alive, cheb, 1 << 30)
                victim = jnp.argmin(cheb, axis=1)
                vcheb = cheb[cidx[:, 0], victim]
                kill_b = any_alive_b & (vcheb <= PREDATOR_CATCH_CHEB)
                energy = energy.at[cidx[:, 0], victim].set(
                    jnp.where(kill_b, 0.0, energy[cidx[:, 0], victim]))
                alive = alive.at[cidx[:, 0], victim].set(
                    jnp.where(kill_b, False, alive[cidx[:, 0], victim]))
                st["pred_b_kills"] = st["pred_b_kills"] + kill_b.astype(jnp.int32)
                if cfg.objects:
                    dens = _w2_density3(
                        obj, pos[cidx[:, 0], victim, 0],
                        pos[cidx[:, 0], victim, 1])
                    st["w2_kill_dens_sum"] = \
                        st["w2_kill_dens_sum"] + jnp.where(
                            kill_b, dens, 0).astype(jnp.float32)
                    st["w2_kill_dens_n"] = st["w2_kill_dens_n"] \
                        + kill_b.astype(jnp.int32)
            # 8e. SLOW predator phase (3V graded worlds only):
            # the production pursuit duplicated at speed
            # PREDATOR_SLOW_SPEED = 1 WITH the catch — the slow
            # class is exactly as lethal per contact as the fast
            # class; only its speed differs. Runs after the fast
            # phase (and the decoy / predator-B phases, which
            # graded worlds never combine with), on the
            # survivors.
            slow_pos = st["slow_pos"] if cfg.predator_slow else None
            if cfg.predator_slow:
                any_alive_s = alive.any(axis=1)
                for _ in range(PREDATOR_SLOW_SPEED):
                    ddx = _wrap_delta(pos[:, :, 0] - slow_pos[:, 0:1], g)
                    ddy = _wrap_delta(pos[:, :, 1] - slow_pos[:, 1:2], g)
                    cheb = jnp.maximum(jnp.abs(ddx), jnp.abs(ddy))
                    cheb = jnp.where(alive, cheb, 1 << 30)
                    tgt = jnp.argmin(cheb, axis=1)
                    stepx = jnp.sign(ddx[cidx[:, 0], tgt])
                    stepy = jnp.sign(ddy[cidx[:, 0], tgt])
                    move = jnp.stack([stepx, stepy], axis=1)
                    _mv = (slow_pos + move) % g
                    if cfg.river:
                        _mv = _w2_step_mask(passable, _mv, slow_pos)
                    slow_pos = jnp.where(any_alive_s[:, None],
                                         _mv, slow_pos)
                ddx = _wrap_delta(pos[:, :, 0] - slow_pos[:, 0:1], g)
                ddy = _wrap_delta(pos[:, :, 1] - slow_pos[:, 1:2], g)
                cheb = jnp.maximum(jnp.abs(ddx), jnp.abs(ddy))
                cheb = jnp.where(alive, cheb, 1 << 30)
                victim = jnp.argmin(cheb, axis=1)
                vcheb = cheb[cidx[:, 0], victim]
                kill_s = any_alive_s & (vcheb <= PREDATOR_CATCH_CHEB)
                energy = energy.at[cidx[:, 0], victim].set(
                    jnp.where(kill_s, 0.0, energy[cidx[:, 0], victim]))
                alive = alive.at[cidx[:, 0], victim].set(
                    jnp.where(kill_s, False, alive[cidx[:, 0], victim]))
                st["pred_kills"] = st["pred_kills"] + kill_s.astype(jnp.int32)
                st["slow_kills"] = st["slow_kills"] + kill_s.astype(jnp.int32)
            # 8f. predator C phase (BASE-NPRED only): the predator
            # B phase's pursuit duplicated at cfg.predator_c_speed
            # WITH the catch — tier T4 is exactly as lethal per
            # contact as A / B; only its speed (and detection
            # radius, bit 12) differs. Runs after B (and after the
            # slow phase, which NPRED worlds never combine with),
            # on the survivors. An absent C (presence draw)
            # neither moves nor catches.
            if cfg.predator_c:
                any_alive_c = alive.any(axis=1) & pred_c_on
                for _ in range(cfg.predator_c_speed):
                    ddx = _wrap_delta(pos[:, :, 0] - pred_c_pos[:, 0:1], g)
                    ddy = _wrap_delta(pos[:, :, 1] - pred_c_pos[:, 1:2], g)
                    cheb = jnp.maximum(jnp.abs(ddx), jnp.abs(ddy))
                    cheb = jnp.where(alive, cheb, 1 << 30)
                    tgt = jnp.argmin(cheb, axis=1)
                    stepx = jnp.sign(ddx[cidx[:, 0], tgt])
                    stepy = jnp.sign(ddy[cidx[:, 0], tgt])
                    move = jnp.stack([stepx, stepy], axis=1)
                    _mv = (pred_c_pos + move) % g
                    if cfg.river:
                        _mv = _w2_step_mask(passable, _mv,
                                            pred_c_pos)
                    pred_c_pos = jnp.where(any_alive_c[:, None],
                                           _mv, pred_c_pos)
                ddx = _wrap_delta(pos[:, :, 0] - pred_c_pos[:, 0:1], g)
                ddy = _wrap_delta(pos[:, :, 1] - pred_c_pos[:, 1:2], g)
                cheb = jnp.maximum(jnp.abs(ddx), jnp.abs(ddy))
                cheb = jnp.where(alive, cheb, 1 << 30)
                victim = jnp.argmin(cheb, axis=1)
                vcheb = cheb[cidx[:, 0], victim]
                kill_c = any_alive_c & (vcheb <= PREDATOR_CATCH_CHEB)
                energy = energy.at[cidx[:, 0], victim].set(
                    jnp.where(kill_c, 0.0, energy[cidx[:, 0], victim]))
                alive = alive.at[cidx[:, 0], victim].set(
                    jnp.where(kill_c, False, alive[cidx[:, 0], victim]))
                st["pred_c_kills"] = st["pred_c_kills"] + kill_c.astype(jnp.int32)
                if cfg.objects:
                    dens = _w2_density3(
                        obj, pos[cidx[:, 0], victim, 0],
                        pos[cidx[:, 0], victim, 1])
                    st["w2_kill_dens_sum"] = \
                        st["w2_kill_dens_sum"] + jnp.where(
                            kill_c, dens, 0).astype(jnp.float32)
                    st["w2_kill_dens_n"] = st["w2_kill_dens_n"] \
                        + kill_c.astype(jnp.int32)
            # 8g. huntable H phase (BASE-NPRED only; design §2):
            # movement = the A pursuit law at HUNT_SPEED with the
            # target re-chosen at each sub-step, gated on a living
            # agent within HUNT_CHARGE_RADIUS at the phase start;
            # with no agent in radius H wanders exactly one seeded
            # king-step. Resolution on the post-move state:
            # exactly ONE living agent within Cheb <= 1 dies
            # (solo law, deterministic); >= 2 -> no catch, H takes
            # 1 damage this tick (mob law; cumulative within the
            # lifetime), and at damage == huntable_hp H dies at
            # tick end, dropping the carcass on its final cell.
            if cfg.huntable:
                hdx = _wrap_delta(pos[:, :, 0] - hunt_pos[:, 0:1], g)
                hdy = _wrap_delta(pos[:, :, 1] - hunt_pos[:, 1:2], g)
                hcheb = jnp.maximum(jnp.abs(hdx), jnp.abs(hdy))
                hcheb = jnp.where(alive, hcheb, 1 << 30)
                charge = hunt_alive & (hcheb.min(axis=1)
                                       <= HUNT_CHARGE_RADIUS)
                for _ in range(HUNT_SPEED):
                    ddx = _wrap_delta(pos[:, :, 0] - hunt_pos[:, 0:1], g)
                    ddy = _wrap_delta(pos[:, :, 1] - hunt_pos[:, 1:2], g)
                    cheb = jnp.maximum(jnp.abs(ddx), jnp.abs(ddy))
                    cheb = jnp.where(alive, cheb, 1 << 30)
                    tgt = jnp.argmin(cheb, axis=1)
                    stepx = jnp.sign(ddx[cidx[:, 0], tgt])
                    stepy = jnp.sign(ddy[cidx[:, 0], tgt])
                    move = jnp.stack([stepx, stepy], axis=1)
                    _mv = (hunt_pos + move) % g
                    if cfg.river:
                        _mv = _w2_step_mask(passable, _mv, hunt_pos)
                    hunt_pos = jnp.where(charge[:, None],
                                         _mv, hunt_pos)
                wstep = jax.random.randint(
                    jax.random.fold_in(tkey, 9185), (c, 2), -1, 2)
                _wv = (hunt_pos + wstep) % g
                if cfg.river:
                    _wv = _w2_step_mask(passable, _wv, hunt_pos)
                hunt_pos = jnp.where(
                    (hunt_alive & (~charge))[:, None],
                    _wv, hunt_pos)
                rdx = _wrap_delta(pos[:, :, 0] - hunt_pos[:, 0:1], g)
                rdy = _wrap_delta(pos[:, :, 1] - hunt_pos[:, 1:2], g)
                rcheb = jnp.maximum(jnp.abs(rdx), jnp.abs(rdy))
                adj = alive & (rcheb <= PREDATOR_CATCH_CHEB) \
                    & hunt_alive[:, None]
                nadj = adj.sum(axis=1)
                solo = hunt_alive & (nadj == 1)
                victim_h = jnp.argmax(adj.astype(jnp.int32), axis=1)
                energy = energy.at[cidx[:, 0], victim_h].set(
                    jnp.where(solo, 0.0, energy[cidx[:, 0], victim_h]))
                alive = alive.at[cidx[:, 0], victim_h].set(
                    jnp.where(solo, False, alive[cidx[:, 0], victim_h]))
                st["h_kills"] = st["h_kills"] + solo.astype(jnp.int32)
                mob = hunt_alive & (nadj >= 2)
                st["mob_ticks"] = st["mob_ticks"] + mob.astype(jnp.int32)
                if cfg.soc:
                    # SOCIETY-0 census: per-agent mob-position
                    # ticks (agents in Cheb <= 1 of a living H
                    # while >= 2 agents hold that position -
                    # the A4 opportunity read), by life
                    # segment.
                    _smob = (adj & (nadj >= 2)[:, None]).astype(
                        jnp.int32)
                    st["soc_mob"] = st["soc_mob"] + _smob
                    _sseg = jnp.where(
                        t < SOC_SEG_TICKS, 0, jnp.where(
                            t >= cfg.steps - SOC_SEG_TICKS, 2, 1))
                    st["soc_mob_seg"] = st["soc_mob_seg"].at[
                        :, :, _sseg].add(_smob)
                hunt_damage = hunt_damage + mob.astype(jnp.int32)
                hdied = mob & (hunt_damage >= cfg.huntable_hp)
                st["h_mobb_kills"] = st["h_mobb_kills"] + \
                    hdied.astype(jnp.int32)
                carcass = carcass.at[cidx[:, 0], hunt_pos[:, 1],
                                     hunt_pos[:, 0]].add(
                    jnp.where(hdied, CARCASS_STOCK, 0.0).astype(
                        jnp.float32))
                hunt_alive = hunt_alive & (~hdied)
            if cfg.dyn_entity:
                # DYNFACT-1 X phase (design SS4.5 steps 5-6): X
                # movement at the production predator-phase
                # position (after agent movement, energy death),
                # then the hazard contact law. Inactive slots
                # never move. Eval controls: frozen = no slot
                # moves; yoked = every mobile slot follows the
                # open-loop stream (static arms stay static).
                any_alive_x = alive.any(axis=1)
                eff_motion = cfg.dyn_motion
                if cfg.dyn_eval_motion == "frozen":
                    eff_motion = "frozen"
                elif cfg.dyn_eval_motion == "yoked" \
                        and eff_motion != "static":
                    eff_motion = "open"
                if eff_motion == "open":
                    for j in range(cfg.dyn_n):
                        xp = dyn_pos[:, j]
                        for s in range(cfg.dyn_speed):
                            u = jax.random.randint(
                                jax.random.fold_in(
                                    life_key, 44100 + 1009 * t + 101 * j
                                    + s),
                                (c,), 0, 8)
                            xp = (xp + PREY_DIRS[u]) % g
                        dyn_pos = dyn_pos.at[:, j].set(jnp.where(
                            dyn_active[:, j][:, None], xp,
                            dyn_pos[:, j]))
                elif eff_motion == "responsive" \
                        and cfg.dyn_payoff == "resource":
                    # R-RES evasion (SS4.4): each substep takes
                    # the PREY_DIRS neighbour (engine order)
                    # maximizing the minimum Chebyshev distance
                    # to all living agents after the step; ties
                    # -> lowest direction index (argmax first-
                    # max). No living agent -> the open-loop
                    # step for that substep.
                    for j in range(cfg.dyn_n):
                        xp = dyn_pos[:, j]
                        for s in range(cfg.dyn_speed):
                            cand = (xp[:, None, :]
                                    + PREY_DIRS[None, :, :]) % g
                            cdx = _wrap_delta(
                                cand[:, :, None, 0]
                                - pos[:, None, :, 0], g)
                            cdy = _wrap_delta(
                                cand[:, :, None, 1]
                                - pos[:, None, :, 1], g)
                            cch = jnp.maximum(jnp.abs(cdx),
                                              jnp.abs(cdy))
                            cch = jnp.where(alive[:, None, :], cch,
                                            1 << 30)
                            best = jnp.argmax(cch.min(axis=2), axis=1)
                            ev = cand[cidx[:, 0], best]
                            u = jax.random.randint(
                                jax.random.fold_in(
                                    life_key, 44100 + 1009 * t + 101 * j
                                    + s),
                                (c,), 0, 8)
                            ol = (xp + PREY_DIRS[u]) % g
                            # DYNFACT-2 SS5.2 probabilistic
                            # flight: per-substep coin from the
                            # lifetime key (salt family 44400,
                            # disjoint from the open / kill /
                            # respawn / init families); flee =
                            # 1.0 reproduces the v1 law exactly
                            # (u < 1.0 always), 0.0 the
                            # open-loop step exactly.
                            u_flee = jax.random.uniform(
                                jax.random.fold_in(
                                    life_key,
                                    44400 + 1009 * t + 101 * j + s),
                                (c,))
                            take_ev = any_alive_x \
                                & (u_flee < cfg.dyn_flee_prob)
                            xp = jnp.where(take_ev[:, None], ev, ol)
                        dyn_pos = dyn_pos.at[:, j].set(jnp.where(
                            dyn_active[:, j][:, None], xp,
                            dyn_pos[:, j]))
                elif eff_motion == "responsive":
                    # pursuit: the production predator movement
                    # law per slot (2 king-steps, retargeting
                    # the nearest living agent - ties -> lowest
                    # agent index - between substeps).
                    for j in range(cfg.dyn_n):
                        xp = dyn_pos[:, j]
                        for s in range(cfg.dyn_speed):
                            ddx = _wrap_delta(
                                pos[:, :, 0] - xp[:, 0:1], g)
                            ddy = _wrap_delta(
                                pos[:, :, 1] - xp[:, 1:2], g)
                            cheb = jnp.maximum(jnp.abs(ddx),
                                               jnp.abs(ddy))
                            cheb = jnp.where(alive, cheb, 1 << 30)
                            tgt = jnp.argmin(cheb, axis=1)
                            stepx = jnp.sign(ddx[cidx[:, 0], tgt])
                            stepy = jnp.sign(ddy[cidx[:, 0], tgt])
                            move = jnp.stack([stepx, stepy], axis=1)
                            xp = jnp.where(
                                any_alive_x[:, None],
                                (xp + move) % g, xp)
                        dyn_pos = dyn_pos.at[:, j].set(jnp.where(
                            dyn_active[:, j][:, None], xp,
                            dyn_pos[:, j]))
                if cfg.dyn_payoff in ("hazard", "none"):
                    # contact opportunities: active slots with
                    # at least one living agent within
                    # dyn_catch_cheb after X movement, counted
                    # BEFORE the global cap is applied (neutral
                    # arms record the same counter, no effect).
                    hdx = _wrap_delta(
                        pos[:, :, None, 0] - dyn_pos[:, None, :, 0],
                        g)
                    hdy = _wrap_delta(
                        pos[:, :, None, 1] - dyn_pos[:, None, :, 1],
                        g)
                    hcheb = jnp.maximum(jnp.abs(hdx), jnp.abs(hdy))
                    hcheb = jnp.where(alive[:, :, None], hcheb,
                                      1 << 30)
                    elig = dyn_active \
                        & (hcheb.min(axis=1) <= cfg.dyn_catch_cheb)
                    st["dyn_contacts"] = st["dyn_contacts"] \
                        + elig.sum(axis=1).astype(jnp.int32)
                    if cfg.dyn_payoff == "hazard" \
                            and not cfg.dyn_eval_payoff_off:
                        # hazard law (SS4.5 step 6): the
                        # lowest-index eligible slot strikes its
                        # nearest living agent (ties -> lowest
                        # agent index); one Bernoulli(q) draw;
                        # at most ONE X kill per culture-tick
                        # across all slots (the global cap).
                        slot_pick = jnp.argmax(
                            elig.astype(jnp.int32), axis=1)
                        has_slot = elig.any(axis=1)
                        cheb_pick = hcheb[
                            jnp.arange(c), :, slot_pick]
                        victim = jnp.argmin(cheb_pick, axis=1)
                        u_kill = jax.random.uniform(
                            jax.random.fold_in(life_key, 44300 + 1009 * t),
                            (c,))
                        kill_x = has_slot & any_alive_x \
                            & (u_kill < cfg.dyn_kill_prob)
                        energy = energy.at[cidx[:, 0], victim].set(
                            jnp.where(kill_x, 0.0,
                                      energy[cidx[:, 0], victim]))
                        alive = alive.at[cidx[:, 0], victim].set(
                            jnp.where(kill_x, False,
                                      alive[cidx[:, 0], victim]))
                        st["dyn_kills"] = st["dyn_kills"] \
                            + kill_x.astype(jnp.int32)
            # 9. TD updates (targets from post-action state; per-agent tables)
            next_obs = self._sensory(food, pos, alive, pred_pos, decoy_pos,
                                     pred_b_pos, slow_pos,
                                     pred_c_pos if cfg.predator_c else None,
                                     pred_c_on if cfg.predator_c else None,
                                     hunt_pos if cfg.huntable else None,
                                     hunt_alive if cfg.huntable else None,
                                     prey_pos if cfg.prey else None,
                                     prey_alive if cfg.prey else None,
                                     obj if cfg.objects else None,
                                     dyn_pos=dyn_pos, dyn_active=dyn_active,
                                     pred_on=pred_on
                                     if cfg.predator else None)
            if cfg.dyn_entity and cfg.dyn_eval_sensor_mask:
                # the TD target's next word is the word the
                # agent will actually act on: sensor-lesioned
                # under the eval control, like obs_vis above.
                next_obs = next_obs & ~(1 << PREDATOR_BIT)
            if cfg.occlusion:
                # the TD target's next state is the word the
                # agent will actually act on next tick: class
                # masked unless the encounter starts there -
                # i.e. its threat bit rises against THIS tick's
                # observation-time threat (threat_now; the next
                # tick's own prev_threat, since predator and
                # agent positions at its observe step are these
                # post-phase positions).
                next_vis, _ = occluded_sensory_word(next_obs,
                                                    threat_now)
                next_t = _tab_obs(cfg, next_vis, tkey, 40916)
            else:
                next_t = _tab_obs(cfg, next_obs, tkey, 40916)
            if cfg.sense2:
                # the TD target row is the row the agent will
                # actually index next tick: same policy view.
                next_t = sense2_policy_view(cfg, next_t, tkey,
                                            40918)
            if cfg.memory or cfg.sense2:
                # the TD target's next state carries the bit
                # being written this tick (mem_next, computed at
                # action time above) - only when the latch is
                # live in the policy view.
                if sense2_latch_live(cfg):
                    next_t = next_t + cfg.sensory_states * mem_next
            oldq = q_base[cidx, aidx, obs_t, action]
            nbest = jnp.max(q_base[cidx, aidx, next_t], axis=2)
            target = action_reward + DISCOUNT_FACTOR * nbest * alive.astype(jnp.float32)
            td = target - oldq
            q_base = q_base.at[cidx, aidx, obs_t, action].add(
                jnp.where(active, LEARNING_RATE * td, 0.0).astype(jnp.float32))
            q_dec = st["q_dec"]
            cur = q_dec[cidx, aidx, tok, bin4, action]
            newv = cur + MESSAGE_LEARNING_RATE * (td - cur)
            q_dec = q_dec.at[cidx, aidx, tok, bin4, action].set(
                jnp.where(use_msg, newv, cur))
            # bookkeeping
            if mode != MODE_SILENCE:
                st["sent"] = st["sent"] + emit_nz.astype(jnp.int32)
            if collect:
                flat_h = (cidx * cfg.table_states() * (cfg.alphabet + 1)
                          + obs_t * (cfg.alphabet + 1) + emitted)
                st["hist"] = st["hist"].ravel().at[flat_h.ravel()].add(
                    alive.astype(jnp.int32).ravel()).reshape(st["hist"].shape)
            ridx = (tok * N_BEARING_BINS + bin4) * na + action
            flat_r = cidx * (cfg.alphabet * N_BEARING_BINS * na) + ridx
            st["recv"] = st["recv"].ravel().at[flat_r.ravel()].add(
                use_msg.astype(jnp.int32).ravel()).reshape(st["recv"].shape)
            st.update({"pos": pos, "energy": energy, "alive": alive,
                       "eaten": eaten, "food": food, "q_base": q_base,
                       "q_dec": q_dec, "pred_pos": pred_pos})
            if cfg.warned_slots:
                # ALARM-CERT II: first tick at whose end the agent
                # is dead (any cause; measurement only).
                _newly = (st["ws_death_tick"] < 0) & (~alive)
                st["ws_death_tick"] = jnp.where(
                    _newly, t, st["ws_death_tick"])
            if cfg.memory or cfg.sense2:
                st["mem"] = mem_next
            if cfg.occlusion:
                st["occ_prev"] = threat_now
            if cfg.decoy:
                st["decoy_pos"] = decoy_pos
            if cfg.predator_b:
                st["pred_b_pos"] = pred_b_pos
            if cfg.predator_slow:
                st["slow_pos"] = slow_pos
            if cfg.predator_c:
                st["pred_c_pos"] = pred_c_pos
            if cfg.huntable:
                st["hunt_pos"] = hunt_pos
                st["hunt_damage"] = hunt_damage
                st["hunt_alive"] = hunt_alive
                st["carcass"] = carcass
            if cfg.prey:
                st["prey_pos"] = prey_pos
                st["prey_alive"] = prey_alive
                st["prey_timer"] = prey_timer
                st["prey_opp"] = st["prey_opp"] + \
                    prey_alive.sum(axis=1).astype(jnp.int32)
            if cfg.dyn_entity:
                st["dyn_pos"] = dyn_pos
                st["dyn_active"] = dyn_active
                st["dyn_timer"] = dyn_timer
            if cfg.objects:
                st["obj"] = obj
            if cfg.river:
                st["river_x"] = river_x
            if cfg.craft:
                st["w3_has_hammer"] = w3_hammer
                st["w3_ammo"] = w3_ammo
                st["w3_craft_prog"] = w3_cprog
                st["w3_break_prog"] = w3_bprog
                st["w3_break_target"] = w3_btgt
            return st, None

        # ALARM-CERT II: the effective donor stream for the two
        # stream modes. MODE_FALSE permutes each (culture, sender)
        # column over ticks with a stream keyed off the lifetime
        # key (registered salt 777_001) - per-sender emitted counts
        # are preserved exactly, timing is uniform-random.
        emit_stream_eff = emit_stream
        if emit_stream is not None and mode == MODE_FALSE:
            _kscores = jax.random.uniform(
                jax.random.fold_in(life_key, 777_001),
                emit_stream.shape)
            _korder = jnp.argsort(_kscores, axis=1)
            emit_stream_eff = jnp.take_along_axis(
                emit_stream, _korder, axis=1)
        ticks = jnp.arange(steps)
        tkeys = jax.random.split(key, steps)
        final, _ = jax.lax.scan(tick, init, (ticks, tkeys))
        fitness = (0.05 + jnp.maximum(final["energy"], 0.0)
                   + 0.12 * final["eaten"].astype(jnp.float32)) \
            * jnp.where(final["alive"], 1.0, 0.02)
        return final, fitness

    # ---------------- reproduction ----------------
    def _reproduce(self, key, genomes, fitness, final_pos, cfg: EcoConfig,
                   final_energy=None):
        g, n = cfg.grid, cfg.pop
        c = fitness.shape[0]
        ks = jax.random.split(key, 10)
        trunc5 = cfg.selection_mode == "trunc5"
        if trunc5:
            # BASE-NPRED TRUNC5 (design_npred.md §4): parents =
            # the top TRUNC5_K by FINAL ENERGY (the production
            # helper _trunc5_parents), each siring an equal share
            # of ALL slots; no elites, no immigrants, and every
            # child mutated. The mutation machinery below is the
            # production one verbatim - only the parents, n_par,
            # mutable and the immigrant tail differ. A
            # reproduction rule, not a reward signal.
            if final_energy is None:
                raise ValueError(
                    "trunc5 reproduction needs final_energy")
            n_par = n
            parents = _trunc5_parents(final_energy, n)
            mutable = jnp.ones(n_par, dtype=bool)
        else:
            n_imm = max(1, int(round(n * IMMIGRANT_FRACTION)))
            n_par = n - n_imm
            fit = jnp.maximum(fitness.astype(jnp.float32), 1e-4)
            probs = fit / fit.sum(axis=1, keepdims=True)
            # roulette via Gumbel-max (statistically identical to categorical)
            u = jax.random.uniform(ks[0], (c, n_par, n))
            parents = jnp.argmax(jnp.log(probs)[:, None, :] - jnp.log(-jnp.log(u)), axis=2)
            elite = jnp.argmax(fit, axis=1)
            parents = parents.at[:, 0].set(elite)
            mutable = (jnp.arange(n_par) > 0)  # slot 0 = elite, unmutated
        cidx = jnp.broadcast_to(jnp.arange(c)[:, None], (c, n_par))
        child = {k: v[cidx, parents] for k, v in genomes.items()}
        # decoder Gaussian noise (non-elite children)
        noise = jax.random.normal(ks[1], child["decoder"].shape) * MUT_DECODER_SIGMA
        child["decoder"] = child["decoder"] + jnp.where(
            mutable[None, :, None, None, None], noise, 0.0)
        # sense2-v1 mutation scaling (registered in the fork
        # certification run report): DENSITY-PRESERVING - at 8x
        # table rows the per-birth Poisson means and slot caps
        # scale x8, so per-row exploration density is unchanged.
        # Keyed on cfg.sense2 only; every pre-existing world
        # reproduces with the original constants bit-identically.
        _ms = 8 if cfg.sense2 else 1
        _base_slots = MUT_BASE_SLOTS * _ms
        _enc_slots = MUT_ENCODER_SLOTS * _ms
        _mem_slots = MUT_MEM_SLOTS * _ms
        # base_action point mutations (ordered slots, last-wins)
        cnt_b = jax.random.poisson(ks[2], MUT_BASE_POISSON * _ms, (c, n_par))
        loc_b = jax.random.randint(ks[3], (_base_slots, c, n_par), 0, cfg.table_states())
        val_b = jax.random.randint(ks[4], (_base_slots, c, n_par), 0,
                                   _action_width(cfg))
        # encoder point mutations (ordered slots, last-wins)
        cnt_e = jax.random.poisson(ks[5], MUT_ENCODER_POISSON * _ms, (c, n_par))
        loc_e = jax.random.randint(ks[6], (_enc_slots, c, n_par), 0, cfg.table_states() * DISCOVERY_BUCKETS)
        val_e = _sample_codes(ks[7], (_enc_slots, c, n_par))
        sidx = jnp.broadcast_to(jnp.arange(n_par)[None, :], (c, n_par))
        mut = mutable[None, :]
        # Single scan over max slots; each array's loci are applied in slot
        # order (guarded by its own slot cap and Poisson count), so duplicate
        # loci resolve last-wins exactly as in the NumPy per-child loop.
        max_slots = max(_base_slots, _enc_slots)

        def mut_scan2(carry, k):
            base, enc = carry
            act_b = (k < _base_slots) & (k < cnt_b) & mut
            lk = jnp.minimum(k, _base_slots - 1)
            idx = (cidx, sidx, loc_b[lk])
            base = base.at[idx].set(jnp.where(act_b, val_b[lk].astype(jnp.uint8),
                                              base[cidx, sidx, loc_b[lk]]))
            act_e = (k < _enc_slots) & (k < cnt_e) & mut
            ek = jnp.minimum(k, _enc_slots - 1)
            idxe = (cidx, sidx, loc_e[ek])
            enc = enc.at[idxe].set(jnp.where(act_e, val_e[ek],
                                             enc[cidx, sidx, loc_e[ek]]))
            return (base, enc), None

        (new_base, new_enc), _ = jax.lax.scan(
            mut_scan2, (child["base_action"], child["encoder"]),
            jnp.arange(max_slots))
        child["base_action"], child["encoder"] = new_base, new_enc
        if cfg.memory or cfg.sense2:
            # mem_write point mutations (ordered slots, last-wins,
            # mirroring base_action), drawn from a fold_in stream
            # used only in latch worlds so flag-off reproduction
            # streams are untouched.
            km = jax.random.split(jax.random.fold_in(key, 777001), 3)
            cnt_m = jax.random.poisson(km[0], MUT_MEM_POISSON * _ms, (c, n_par))
            loc_m = jax.random.randint(km[1], (_mem_slots, c, n_par),
                                       0, cfg.table_states())
            val_m = jax.random.randint(km[2], (_mem_slots, c, n_par), 0, 3)

            def mut_scan_mem(memw, k):
                act_m = (k < cnt_m) & mut
                lk = jnp.minimum(k, _mem_slots - 1)
                idxm = (cidx, sidx, loc_m[lk])
                return memw.at[idxm].set(jnp.where(
                    act_m, val_m[lk].astype(jnp.uint8),
                    memw[cidx, sidx, loc_m[lk]])), None

            child["mem_write"], _ = jax.lax.scan(
                mut_scan_mem, child["mem_write"],
                jnp.arange(_mem_slots))
        kpos = jax.random.split(ks[9], 2)
        offs = jax.random.randint(kpos[0], (c, n_par, 2), -2, 3)
        cpos = (final_pos[cidx, parents] + offs) % g
        if trunc5:
            # no immigrants: the child block IS the next
            # generation, spawned at parent +- 2 as in production.
            return child, cpos.astype(jnp.int32)
        # immigrants
        imm = _fresh_genomes(ks[8], c, n_imm, cfg.table_states(),
                             memory=cfg.memory or cfg.sense2,
                             na=_action_width(cfg))
        out = {k: jnp.concatenate([child[k], imm[k]], axis=1) for k in child}
        ipos = jax.random.randint(kpos[1], (c, n_imm, 2), 0, g)
        pos = jnp.concatenate([cpos, ipos], axis=1).astype(jnp.int32)
        return out, pos

    # ---------------- one generation ----------------
    def _step_generation_impl(self, state, key, cfg: EcoConfig):
        k1, k2 = jax.random.split(key)
        final, fitness = self._lifetime_impl(
            k1, state["genomes"], state["food"], state["fertility"], state["pos"],
            mode=(MODE_SILENCE if cfg.train_silence else MODE_ON),
            zero_decoder=False, collect=False, pred_init=None, cfg=cfg)
        genomes, pos = self._reproduce(k2, state["genomes"], fitness,
                                       final["pos"], cfg,
                                       final_energy=final["energy"])
        stats = {
            "mean_final_energy": final["energy"].mean(axis=1),
            "survival": final["alive"].mean(axis=1),
            "pred_death_rate": (final["pred_kills"]
                                + (final["pred_b_kills"] if cfg.predator_b else 0)
                                + (final["pred_c_kills"] if cfg.predator_c else 0)
                                + (final["h_kills"] if cfg.huntable else 0)).astype(jnp.float32) / cfg.pop,
            "mean_eaten": final["eaten"].mean(axis=1),
        }
        new_state = {"genomes": genomes, "food": final["food"],
                     "fertility": state["fertility"], "pos": pos}
        return new_state, stats

    # ---------------- public drivers ----------------
    def train(self, key, n_cultures: int, generations: int):
        """Train a batch of cultures. Returns (state, per-gen stats dict of
        [n_cultures, generations] numpy arrays)."""
        state = self.init_cultures(key, n_cultures)
        keys = jax.random.split(jax.random.fold_in(key, 777_000), generations)
        hist = []
        for gi in range(generations):
            state, stats = self._step_gen(state, keys[gi])
            hist.append({k: np.asarray(v) for k, v in stats.items()})
        stats = {k: np.stack([h[k] for h in hist], axis=1) for k in hist[0]}
        return state, stats

    def run_lifetime(self, key, state, mode=MODE_ON, zero_decoder=False,
                     food=None, pos=None, pred_init=None, decoy_init=None,
                     pred_b_init=None, slow_init=None, pred_c_init=None,
                     hunt_init=None, prey_init=None, carcass_init=None,
                     obj_init=None, river_init=None, dyn_init=None,
                     craft_init=None, emit_stream=None,
                     collect=True):
        """Single (batched) lifetime on a frozen state; returns (final, fitness)."""
        final, fitness = self._lifetime(
            key, state["genomes"], state["food"] if food is None else food,
            state["fertility"], state["pos"] if pos is None else pos,
            mode=mode, zero_decoder=zero_decoder, collect=collect,
            pred_init=pred_init, decoy_init=decoy_init,
            pred_b_init=pred_b_init, slow_init=slow_init,
            pred_c_init=pred_c_init, hunt_init=hunt_init,
            prey_init=prey_init, carcass_init=carcass_init,
            obj_init=obj_init, river_init=river_init,
            dyn_init=dyn_init, craft_init=craft_init,
            emit_stream=emit_stream)
        return final, fitness

    def evaluate(self, key, state):
        """Paired evaluation of the final generation (2 reps x 6 conditions),
        mirroring evaluate_arm: conditions share genomes/positions/food and
        (per rep) the predator start; shifted conditions roll food+fertility.
        Returns per-culture metrics as numpy arrays."""
        cfg = self.cfg
        g = cfg.grid
        c = state["food"].shape[0]
        conds = [  # (name, mode, zero_decoder, shifted)
            ("on", MODE_ON, False, False),
            ("scramble", MODE_SCRAMBLE, False, False),
            ("silence", MODE_SILENCE, False, False),
            ("fresh_on", MODE_ON, True, False),
            ("shifted_on", MODE_ON, False, True),
            ("shifted_silence", MODE_SILENCE, False, True),
        ]
        out: Dict[str, list] = {}
        recv_on_rep0 = None
        for rep in range(cfg.eval_replicates):
            rk = jax.random.fold_in(key, 500_000 + rep)
            k_pred, k_shift, k_life = jax.random.split(rk, 3)
            pred_init = jax.random.randint(k_pred, (c, 2), 0, g).astype(jnp.int32) \
                if cfg.predator else None
            decoy_init = jax.random.randint(
                jax.random.fold_in(rk, 987_654), (c, 2), 0, g).astype(jnp.int32) \
                if cfg.decoy else None
            pred_b_init = jax.random.randint(
                jax.random.fold_in(rk, 987_655), (c, 2), 0, g).astype(jnp.int32) \
                if cfg.predator_b else None
            slow_init = jax.random.randint(
                jax.random.fold_in(rk, 987_656), (c, 2), 0, g).astype(jnp.int32) \
                if cfg.predator_slow else None
            # BASE-NPRED paired starts (the pred_init convention):
            # C / H / prey starts are drawn once per rep and shared
            # by every condition. A planted hunt_init pins H
            # present in all cultures - evaluate reads at full
            # presence by the paired-start convention.
            pred_c_init = (jax.random.randint(
                jax.random.fold_in(rk, 987_657), (c, 2), 0, g).astype(jnp.int32),
                jnp.ones(c, dtype=bool)) if cfg.predator_c else None
            hunt_init = (jax.random.randint(
                jax.random.fold_in(rk, 987_659), (c, 2), 0, g).astype(jnp.int32),
                jnp.zeros(c, jnp.int32),
                jnp.ones(c, dtype=bool)) if cfg.huntable else None
            prey_init = jax.random.randint(
                jax.random.fold_in(rk, 987_660), (c, PREY_N, 2), 0, g).astype(jnp.int32) \
                if cfg.prey else None
            # DYNFACT-1 paired X starts (the pred_init
            # convention): drawn once per rep, shared by every
            # condition.
            dyn_init = jax.random.randint(
                jax.random.fold_in(rk, 987_661), (c, cfg.dyn_n, 2), 0, g).astype(jnp.int32) \
                if cfg.dyn_entity else None
            dx = jax.random.randint(k_shift, (c,), g // 4, max(2, 3 * g // 4))
            dy = jax.random.randint(k_shift, (c,), g // 4, max(2, 3 * g // 4))
            sfood = jnp.stack([jnp.roll(state["food"][i], shift=(int(dy[i]), int(dx[i])),
                                        axis=(0, 1)) for i in range(c)])
            sfert = jnp.stack([jnp.roll(state["fertility"][i], shift=(int(dy[i]), int(dx[i])),
                                        axis=(0, 1)) for i in range(c)])
            for ci, (name, mode, zd, shifted) in enumerate(conds):
                lk = jax.random.fold_in(k_life, ci)
                st = dict(state)
                if shifted:
                    st = dict(state, food=sfood, fertility=sfert)
                final, _ = self._lifetime(
                    lk, st["genomes"], st["food"], st["fertility"], st["pos"],
                    mode=mode, zero_decoder=zd, collect=True,
                    pred_init=pred_init, decoy_init=decoy_init,
                    pred_b_init=pred_b_init, slow_init=slow_init,
                    pred_c_init=pred_c_init, hunt_init=hunt_init,
                    prey_init=prey_init, dyn_init=dyn_init)
                m = lifetime_metrics(final, cfg)
                for k, v in m.items():
                    out.setdefault(f"{name}:{k}", []).append(v)
                if name == "on" and rep == 0:
                    recv_on_rep0 = np.asarray(final["recv"])
        metrics = {k: np.mean(np.stack(v, axis=0), axis=0) for k, v in out.items()}
        metrics["recv_on_rep0"] = recv_on_rep0
        return metrics


# ---------------------------------------------------------------- metrics
def _ratio(num, den):
    return np.where(den > 0, num / np.maximum(den, 1), 0.0)


def lifetime_metrics(final, cfg: EcoConfig) -> Dict[str, np.ndarray]:
    """Per-culture scalar metrics from a finished (batched) lifetime."""
    n = cfg.pop
    e = np.asarray(final["energy"])
    alive = np.asarray(final["alive"])
    eaten = np.asarray(final["eaten"])
    hist = np.asarray(final["hist"]).reshape(len(e), cfg.table_states(), cfg.alphabet + 1)
    total = hist.sum(axis=(1, 2))
    # MI(obs ; emitted code) in bits from the joint histogram
    pxy = hist / np.maximum(total, 1)[:, None, None]
    px = pxy.sum(axis=2, keepdims=True)
    py = pxy.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(pxy > 0, pxy * np.log2(pxy / np.maximum(px * py, 1e-300)), 0.0)
    mi = terms.sum(axis=(1, 2))
    code_tot = hist.sum(axis=1)  # [C, codes]
    m = {
        "mean_final_energy": e.mean(axis=1),
        "survival": alive.mean(axis=1),
        "mean_eaten": eaten.mean(axis=1),
        "mi_obs_bits": mi,
        "silence_rate": _ratio(code_tot[:, 0], total),
        "specificity_small": _ratio(np.asarray(final["sf_sig"]), np.asarray(final["sf_opp"]))
        - _ratio(np.asarray(final["nosf_sig"]), np.asarray(final["nosf_opp"])),
        "alarm_specificity": _ratio(np.asarray(final["pred_sig"]), np.asarray(final["pred_opp"]))
        - _ratio(np.asarray(final["nopred_sig"]), np.asarray(final["nopred_opp"])),
        "predator_death_rate": np.asarray(final["pred_kills"]) / float(n),
        "p_flee_token": _ratio(np.asarray(final["flee_tn"]), np.asarray(final["flee_td"])),
        "p_flee_notoken": _ratio(np.asarray(final["flee_nn"]), np.asarray(final["flee_nd"])),
        "mean_messages_sent": np.asarray(final["sent"]).mean(axis=1),
        "token_share_silence": _ratio(code_tot[:, 0], total),
    }
    for t in range(cfg.alphabet):
        m[f"token_share_t{t}"] = _ratio(code_tot[:, t + 1], total)
    if "oracle_overrides" in final:
        # BASE-1K: overridden detector agent-ticks per lifetime
        # (the oracle arm's manipulation evidence).
        m["oracle_overrides"] = np.asarray(
            final["oracle_overrides"]).astype(np.float64)
    if "ws_recv_tick" in final:
        # ALARM-CERT II warned-slot records (raw per-agent arrays;
        # the battery's pairing statistics live in the suite).
        for _wk in ("ws_recv_tick", "ws_kill_tick", "ws_death_tick",
                    "ws_recv_count", "ws_pdist", "ws_pos", "ws_emit") \
                + (("ws_tok", "ws_bin", "ws_act")
                   if "ws_tok" in final else ()):
            m[_wk] = np.asarray(final[_wk])
    if "ctxp_opp" in final and not cfg.predator_b:
        # 1T decoy worlds: 1L's per-stimulus specificity from joint
        # contexts, plus the raw context/encounter counts the suite's
        # manipulation checks consume.
        p_neither = _ratio(np.asarray(final["ctxn_sig"]),
                           np.asarray(final["ctxn_opp"]))
        spec_pred = _ratio(np.asarray(final["ctxp_sig"]),
                           np.asarray(final["ctxp_opp"])) - p_neither
        spec_decoy = _ratio(np.asarray(final["ctxd_sig"]),
                            np.asarray(final["ctxd_opp"])) - p_neither
        m["spec_pred_ctx"] = spec_pred
        m["spec_decoy_ctx"] = spec_decoy
        m["selectivity"] = spec_pred - spec_decoy
        m["ctx_pred_opp"] = np.asarray(final["ctxp_opp"]).astype(np.float64)
        m["ctx_decoy_opp"] = np.asarray(final["ctxd_opp"]).astype(np.float64)
        m["ctx_both_opp"] = np.asarray(final["ctxb_opp"]).astype(np.float64)
        m["ctx_none_opp"] = np.asarray(final["ctxn_opp"]).astype(np.float64)
        m["decoy_near_opp"] = np.asarray(final["decoy_opp"]).astype(np.float64)
        m["pred_near_opp"] = np.asarray(final["pred_opp"]).astype(np.float64)
        m["decoy_kills"] = np.asarray(final["decoy_kills"]).astype(np.float64)
    if "eav_tgt_total" in final:
        # 2K manipulation metrics: how often the predator's
        # chosen target was a recent emitter vs the recent-
        # emitter share of the living (the no-eavesdropping
        # null), and kill rates per exposure tick by recency.
        tgt_rate = _ratio(np.asarray(final["eav_tgt_recent"]),
                          np.asarray(final["eav_tgt_total"]))
        base_recent = np.asarray(final["eav_recent_frac"]) / float(cfg.steps)
        m["eav_target_recent_rate"] = tgt_rate
        m["eav_recent_base_rate"] = base_recent
        m["eav_approach_bias"] = tgt_rate - base_recent
        m["eav_kill_rate_recent"] = _ratio(
            np.asarray(final["eav_kills_recent"]),
            np.asarray(final["eav_exp_recent"]))
        m["eav_kill_rate_quiet"] = _ratio(
            np.asarray(final["eav_kills_total"]) - np.asarray(final["eav_kills_recent"]),
            np.asarray(final["eav_exp_quiet"]))
        m["eav_kills_total"] = np.asarray(final["eav_kills_total"]).astype(np.float64)
    if "lar_events" in final:
        # 2L premise metrics: spawn privacy (pooled fraction of
        # the living population within sense radius of a
        # spawning patch), patch turnover, patch harvest share.
        m["larder_sense_frac"] = _ratio(np.asarray(final["lar_sense_num"]),
                                        np.asarray(final["lar_sense_den"]))
        m["larder_patch_harvest_share"] = _ratio(
            np.asarray(final["lar_patch_harv"]),
            np.asarray(final["lar_harv_total"]))
        m["larder_events"] = np.asarray(final["lar_events"]).astype(np.float64)
        m["larder_respawns"] = np.asarray(final["lar_respawns"]).astype(np.float64)
        m["larder_harvest_total"] = np.asarray(final["lar_harv_total"]).astype(np.float64)
    if "m2a_opp" in final:
        # 2M differentiated-signaling metrics: emission
        # propensity per exclusive stimulus context; the
        # standard selectivity screen (A vs decoy) is defined
        # here on the three-stimulus contexts, and
        # predator_death_rate becomes total (A + B) predation
        # with per-species rates kept alongside.
        p_a = _ratio(np.asarray(final["m2a_sig"]), np.asarray(final["m2a_opp"]))
        p_b = _ratio(np.asarray(final["m2b_sig"]), np.asarray(final["m2b_opp"]))
        p_d = _ratio(np.asarray(final["m2d_sig"]), np.asarray(final["m2d_opp"]))
        p_n = _ratio(np.asarray(final["m2n_sig"]), np.asarray(final["m2n_opp"]))
        m["p_emit_a_only"] = p_a
        m["p_emit_b_only"] = p_b
        m["p_emit_d_only"] = p_d
        m["p_emit_none"] = p_n
        m["spec_pred_ctx"] = p_a - p_n
        m["spec_predB_ctx"] = p_b - p_n
        m["spec_decoy_ctx"] = p_d - p_n
        m["selectivity"] = (p_a - p_n) - (p_d - p_n)
        m["differentiation_ab"] = np.abs(p_a - p_b)
        m["ctx_a_opp"] = np.asarray(final["m2a_opp"]).astype(np.float64)
        m["ctx_b_opp"] = np.asarray(final["m2b_opp"]).astype(np.float64)
        m["ctx_d_opp"] = np.asarray(final["m2d_opp"]).astype(np.float64)
        m["ctx_n_opp"] = np.asarray(final["m2n_opp"]).astype(np.float64)
        m["predator_a_death_rate"] = np.asarray(final["pred_kills"]) / float(n)
        m["predator_b_death_rate"] = np.asarray(final["pred_b_kills"]) / float(n)
        m["predator_death_rate"] = m["predator_a_death_rate"] + m["predator_b_death_rate"]
        # BASE-2PRED delta 2 (metrics side): decoy_kills exists
        # only in decoy worlds; predator_b without a decoy reads
        # as 0.0 (its true value - there is no decoy to kill).
        m["decoy_kills"] = (np.asarray(final["decoy_kills"]).astype(np.float64)
                            if "decoy_kills" in final
                            else np.zeros(int(final["energy"].shape[0]),
                                          dtype=np.float64))
        # BASE-2PRED delta 3 (metrics side): dominant emitted
        # token per exclusive context from the emission-time
        # counters; dom = argmax code + 1, 0 = no emissions in
        # the context (the 3V graded metrics' convention).
        ta = np.asarray(final["m2a_tok"]).astype(np.float64)
        tb = np.asarray(final["m2b_tok"]).astype(np.float64)
        na_tok = ta.sum(axis=1)
        nb_tok = tb.sum(axis=1)
        for t in range(ta.shape[1]):
            m[f"m2_tok_a_share_t{t}"] = _ratio(ta[:, t], na_tok)
            m[f"m2_tok_b_share_t{t}"] = _ratio(tb[:, t], nb_tok)
        m["m2_dom_token_a"] = np.where(
            na_tok > 0, ta.argmax(axis=1) + 1, 0).astype(np.float64)
        m["m2_dom_token_b"] = np.where(
            nb_tok > 0, tb.argmax(axis=1) + 1, 0).astype(np.float64)
        m["m2a_emit"] = na_tok
        m["m2b_emit"] = nb_tok
    if "npc_a_opp" in final:
        # BASE-NPRED metrics: per-context emission propensities
        # and specificities from the NPC counters (exclusive
        # single-threat-bit contexts; prey-only and neither
        # beside them), dominant tokens per context, per-threat
        # kill attribution, the hunt/carcass/prey reads, and the
        # §3c approach/flee instrument (token vs no-message).
        # Keys are assigned through explicit dict literals (the
        # audit's producer-key census reads dict literals).
        p_a = _ratio(np.asarray(final["npc_a_sig"]),
                     np.asarray(final["npc_a_opp"]))
        p_b = _ratio(np.asarray(final["npc_b_sig"]),
                     np.asarray(final["npc_b_opp"]))
        p_c = _ratio(np.asarray(final["npc_c_sig"]),
                     np.asarray(final["npc_c_opp"]))
        p_h = _ratio(np.asarray(final["npc_h_sig"]),
                     np.asarray(final["npc_h_opp"]))
        p_p = _ratio(np.asarray(final["npc_p_sig"]),
                     np.asarray(final["npc_p_opp"]))
        p_n = _ratio(np.asarray(final["npc_n_sig"]),
                     np.asarray(final["npc_n_opp"]))
        ta = np.asarray(final["npc_a_tok"]).astype(np.float64)
        tb = np.asarray(final["npc_b_tok"]).astype(np.float64)
        tc = np.asarray(final["npc_c_tok"]).astype(np.float64)
        th = np.asarray(final["npc_h_tok"]).astype(np.float64)
        tp = np.asarray(final["npc_p_tok"]).astype(np.float64)

        def _dom(tok):
            return np.where(tok.sum(axis=1) > 0,
                            tok.argmax(axis=1) + 1,
                            0).astype(np.float64)

        m.update({
            "p_emit_npc_a": p_a, "p_emit_npc_b": p_b,
            "p_emit_npc_c": p_c, "p_emit_npc_h": p_h,
            "p_emit_npc_p": p_p, "p_emit_npc_n": p_n,
            "ctx_npc_a_opp": np.asarray(
                final["npc_a_opp"]).astype(np.float64),
            "ctx_npc_b_opp": np.asarray(
                final["npc_b_opp"]).astype(np.float64),
            "ctx_npc_c_opp": np.asarray(
                final["npc_c_opp"]).astype(np.float64),
            "ctx_npc_h_opp": np.asarray(
                final["npc_h_opp"]).astype(np.float64),
            "ctx_npc_p_opp": np.asarray(
                final["npc_p_opp"]).astype(np.float64),
            "ctx_npc_n_opp": np.asarray(
                final["npc_n_opp"]).astype(np.float64),
            "spec_npc_a": p_a - p_n, "spec_npc_b": p_b - p_n,
            "spec_npc_c": p_c - p_n, "spec_npc_h": p_h - p_n,
            "spec_npc_p": p_p - p_n,
            "npc_dom_token_a": _dom(ta), "npc_dom_token_b": _dom(tb),
            "npc_dom_token_c": _dom(tc), "npc_dom_token_h": _dom(th),
            "npc_dom_token_p": _dom(tp),
            "npc_emit_a": ta.sum(axis=1), "npc_emit_b": tb.sum(axis=1),
            "npc_emit_c": tc.sum(axis=1), "npc_emit_h": th.sum(axis=1),
            "npc_emit_p": tp.sum(axis=1),
        })
        tot_kills = np.asarray(final["pred_kills"]).astype(np.float64)
        if "pred_b_kills" in final:
            tot_kills = tot_kills + np.asarray(
                final["pred_b_kills"]).astype(np.float64)
            m.update({"predator_b_death_rate_npc": np.asarray(
                final["pred_b_kills"]) / float(n)})
        if "pred_c_kills" in final:
            tot_kills = tot_kills + np.asarray(
                final["pred_c_kills"]).astype(np.float64)
            m.update({"predator_c_death_rate": np.asarray(
                final["pred_c_kills"]) / float(n)})
        if "h_kills" in final:
            tot_kills = tot_kills + np.asarray(
                final["h_kills"]).astype(np.float64)
            app_h = np.asarray(final["rsp_h_app"]).astype(np.float64)
            fle_h = np.asarray(final["rsp_h_flee"]).astype(np.float64)
            app_a = np.asarray(final["rsp_a_app"]).astype(np.float64)
            fle_a = np.asarray(final["rsp_a_flee"]).astype(np.float64)
            m.update({
                "hunt_death_rate": np.asarray(
                    final["h_kills"]) / float(n),
                "mob_ticks": np.asarray(
                    final["mob_ticks"]).astype(np.float64),
                "hunt_damage": np.asarray(
                    final["hunt_damage"]).astype(np.float64),
                "h_mobb_kills": np.asarray(
                    final["h_mobb_kills"]).astype(np.float64),
                "carcass_harvested_total": np.asarray(
                    final["carcass_harvested_total"]).astype(np.float64),
                "carcass_harvested_by_dealers": np.asarray(
                    final["carcass_harvested_by_dealers"]).astype(
                        np.float64),
                "p_approach_h_token": _ratio(
                    app_h[:, :cfg.alphabet].sum(axis=1),
                    (app_h + fle_h)[:, :cfg.alphabet].sum(axis=1)),
                "p_approach_h_none": _ratio(
                    app_h[:, cfg.alphabet],
                    (app_h + fle_h)[:, cfg.alphabet]),
                "p_flee_h_token": _ratio(
                    fle_h[:, :cfg.alphabet].sum(axis=1),
                    (app_h + fle_h)[:, :cfg.alphabet].sum(axis=1)),
                "p_flee_h_none": _ratio(
                    fle_h[:, cfg.alphabet],
                    (app_h + fle_h)[:, cfg.alphabet]),
                "rsp_h_moves": (app_h + fle_h).sum(axis=1),
                "p_approach_a_token": _ratio(
                    app_a[:, :cfg.alphabet].sum(axis=1),
                    (app_a + fle_a)[:, :cfg.alphabet].sum(axis=1)),
                "p_approach_a_none": _ratio(
                    app_a[:, cfg.alphabet],
                    (app_a + fle_a)[:, cfg.alphabet]),
                "p_flee_a_token": _ratio(
                    fle_a[:, :cfg.alphabet].sum(axis=1),
                    (app_a + fle_a)[:, :cfg.alphabet].sum(axis=1)),
                "p_flee_a_none": _ratio(
                    fle_a[:, cfg.alphabet],
                    (app_a + fle_a)[:, cfg.alphabet]),
                "rsp_a_moves": (app_a + fle_a).sum(axis=1),
            })
            # BASE-NPRED screen delta (addendum D1): the raw
            # per-slot approach/flee counts behind the token
            # aggregates above, so the SS3c inversion form can
            # read valence per received token (slot alphabet =
            # no message). Additive keys, final-state only;
            # assigned as explicit literals (the audit's
            # producer-key census reads dict literals).
            m.update({
                "rsp_h_app_s0": app_h[:, 0],
                "rsp_h_app_s1": app_h[:, 1],
                "rsp_h_app_s2": app_h[:, 2],
                "rsp_h_app_s3": app_h[:, 3],
                "rsp_h_app_s4": app_h[:, 4],
                "rsp_h_fle_s0": fle_h[:, 0],
                "rsp_h_fle_s1": fle_h[:, 1],
                "rsp_h_fle_s2": fle_h[:, 2],
                "rsp_h_fle_s3": fle_h[:, 3],
                "rsp_h_fle_s4": fle_h[:, 4],
                "rsp_a_app_s0": app_a[:, 0],
                "rsp_a_app_s1": app_a[:, 1],
                "rsp_a_app_s2": app_a[:, 2],
                "rsp_a_app_s3": app_a[:, 3],
                "rsp_a_app_s4": app_a[:, 4],
                "rsp_a_fle_s0": fle_a[:, 0],
                "rsp_a_fle_s1": fle_a[:, 1],
                "rsp_a_fle_s2": fle_a[:, 2],
                "rsp_a_fle_s3": fle_a[:, 3],
                "rsp_a_fle_s4": fle_a[:, 4],
            })
        m.update({"predator_total_death_rate": tot_kills / float(n)})
        if "prey_eaten" in final:
            m.update({
                "prey_eaten_total": np.asarray(
                    final["prey_eaten"]).astype(np.float64),
                "prey_alive_final": np.asarray(
                    final["prey_alive"]).sum(axis=1).astype(np.float64),
                "prey_opp_total": np.asarray(
                    final["prey_opp"]).astype(np.float64),
            })
    if "gfast_opp" in final:
        # 3V graded-alarm metrics: per-class emission
        # propensities from the tick counters (contexts are
        # the agent-visible bit partition: fast-signalled =
        # bit 9 set, slow-only = bit 10 without bit 9,
        # neither), the grading index (the graded analogue of
        # 2M's differentiation index), per-class death rates,
        # receiver flight by class, and token differentiation
        # from the emission-time per-context token counters.
        p_f = _ratio(np.asarray(final["gfast_sig"]),
                     np.asarray(final["gfast_opp"]))
        p_s = _ratio(np.asarray(final["gslow_sig"]),
                     np.asarray(final["gslow_opp"]))
        p_n = _ratio(np.asarray(final["gnone_sig"]),
                     np.asarray(final["gnone_opp"]))
        m["p_emit_fast"] = p_f
        m["p_emit_slow"] = p_s
        m["p_emit_none_graded"] = p_n
        m["grading_index"] = p_f - p_s
        m["ctx_fast_opp"] = np.asarray(final["gfast_opp"]).astype(np.float64)
        m["ctx_slow_opp"] = np.asarray(final["gslow_opp"]).astype(np.float64)
        m["ctx_none_opp_graded"] = np.asarray(final["gnone_opp"]).astype(np.float64)
        m["predator_fast_death_rate"] = np.asarray(final["fast_kills"]) / float(n)
        m["predator_slow_death_rate"] = np.asarray(final["slow_kills"]) / float(n)
        m["p_flee_slow_token"] = _ratio(np.asarray(final["sflee_tn"]),
                                        np.asarray(final["sflee_td"]))
        m["p_flee_slow_notoken"] = _ratio(np.asarray(final["sflee_nn"]),
                                          np.asarray(final["sflee_nd"]))
        # token differentiation from the emission-time
        # per-context token counters (NOT the end-of-tick
        # histogram - see the counter comment in the tick).
        ftok = np.asarray(final["gfast_tok"]).astype(np.float64)
        stok = np.asarray(final["gslow_tok"]).astype(np.float64)
        share_f = _ratio(ftok, np.maximum(ftok.sum(axis=1, keepdims=True), 1))
        share_s = _ratio(stok, np.maximum(stok.sum(axis=1, keepdims=True), 1))
        for t in range(cfg.alphabet):
            m[f"grad_tok_fast_t{t}"] = share_f[:, t]
            m[f"grad_tok_slow_t{t}"] = share_s[:, t]
        m["grad_token_diff"] = 0.5 * np.abs(share_f - share_s).sum(axis=1)
        dom_f = np.where(ftok.sum(axis=1) > 0, ftok.argmax(axis=1) + 1, 0)
        dom_s = np.where(stok.sum(axis=1) > 0, stok.argmax(axis=1) + 1, 0)
        m["grad_dom_token_fast"] = dom_f.astype(np.float64)
        m["grad_dom_token_slow"] = dom_s.astype(np.float64)
        # detection marginals from the context counters
        # (observe-time, unbiased): bit 10 rate = fast + slow
        # context share of all living agent-ticks; bit 9 rate
        # = fast context share.
        gf = np.asarray(final["gfast_opp"]).astype(np.float64)
        gs = np.asarray(final["gslow_opp"]).astype(np.float64)
        gn = np.asarray(final["gnone_opp"]).astype(np.float64)
        tot_o = np.maximum(gf + gs + gn, 1)
        m["grad_pred_bit_rate"] = (gf + gs) / tot_o
        m["grad_class_bit_rate"] = gf / tot_o
    if "mem_opp" in final:
        # 3W memory metrics: exposure and action counts by the
        # memory bit in force at observation time (counters are
        # per culture, summed over agents and ticks). The TV
        # distance between the culture's action distributions
        # under bit 0 vs bit 1 is the memory-use dependence
        # measure the suite's verdict reads.
        opp = np.asarray(final["mem_opp"]).astype(np.float64)
        act = np.asarray(final["mem_act"]).astype(np.float64)
        p0 = _ratio(act[:, 0, :],
                    act[:, 0, :].sum(axis=1, keepdims=True))
        p1 = _ratio(act[:, 1, :],
                    act[:, 1, :].sum(axis=1, keepdims=True))
        m["mem_opp0"] = opp[:, 0]
        m["mem_opp1"] = opp[:, 1]
        m["mem_bit1_frac"] = _ratio(opp[:, 1], opp.sum(axis=1))
        m["mem_tv"] = 0.5 * np.abs(p0 - p1).sum(axis=1)
        m["mem_transitions"] = np.asarray(
            final["mem_trans"]).astype(np.float64)
    if "w2_push_events" in final:
        # RICHWORLD W2 SCREEN metrics (design_w2_screen.md
        # S2 E4): the Stage-0 counters surfaced per culture,
        # the ford-usage + kill-density accumulators, the
        # placement twins, and the final-grid spatial
        # statistics (the numpy mirror of _w2_grid_stats,
        # same definitions). Host-side only; additive keys
        # assigned as explicit dict literals.
        obj = np.asarray(final["obj"])
        occ = obj != OBJ_NONE
        tot = occ.sum(axis=(1, 2)).astype(np.float64)
        den = np.maximum(tot, 1.0)
        nbr = np.zeros(obj.shape, dtype=np.int64)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                nbr = nbr + np.roll(occ, (dy, dx), axis=(1, 2))
        pos_f = np.asarray(final["pos"])
        alv = np.asarray(final["alive"])
        ci = np.arange(obj.shape[0])[:, None]
        dens_ag = np.zeros(pos_f.shape[:2], dtype=np.int64)
        occ_i = occ.astype(np.int64)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                dens_ag = dens_ag + occ_i[
                    ci, (pos_f[:, :, 1] + dy) % cfg.grid,
                    (pos_f[:, :, 0] + dx) % cfg.grid]
        n_surv = alv.sum(axis=1)
        surv_dens = np.where(
            n_surv > 0,
            (dens_ag * alv).sum(axis=1)
            / np.maximum(n_surv, 1), 0.0)
        m.update({
            "w2_push_events": np.asarray(
                final["w2_push_events"]).astype(np.float64),
            "w2_push_opp": np.asarray(
                final["w2_push_opp"]).astype(np.float64),
            "w2_ford_ticks": np.asarray(
                final["w2_ford_ticks"]).astype(np.float64),
            "w2_ford_cross": np.asarray(
                final["w2_ford_cross"]).astype(np.float64),
            "w2_kill_dens_sum": np.asarray(
                final["w2_kill_dens_sum"]).astype(np.float64),
            "w2_kill_dens_n": np.asarray(
                final["w2_kill_dens_n"]).astype(np.float64),
            "w2_kill_dens_mean": _ratio(
                np.asarray(final["w2_kill_dens_sum"]),
                np.asarray(final["w2_kill_dens_n"])),
            "w2_init_adj_frac": np.asarray(
                final["w2_init_adj_frac"]).astype(np.float64),
            "w2_init_nbr_mean": np.asarray(
                final["w2_init_nbr_mean"]).astype(np.float64),
            "w2_init_line_share": np.asarray(
                final["w2_init_line_share"]).astype(np.float64),
            "w2_obj_n": tot,
            "w2_obj_adj_frac": ((nbr > 0) & occ).sum(
                axis=(1, 2)) / den,
            "w2_obj_nbr_mean": (nbr * occ).sum(axis=(1, 2))
            / den,
            "w2_obj_line_share": np.maximum(
                occ.sum(axis=1).max(axis=1),
                occ.sum(axis=2).max(axis=1)) / den,
            "w2_surv_dens": surv_dens.astype(np.float64),
        })
        if "w2_ford_opp" in final:
            rx = np.asarray(final["river_x"])
            xs = np.arange(cfg.grid)[None, :]
            band_c = (xs == rx[:, None]) \
                | (xs == ((rx + 1) % cfg.grid)[:, None])
            bank_c = (xs == ((rx - 1) % cfg.grid)[:, None]) \
                | (xs == ((rx + 2) % cfg.grid)[:, None])
            m.update({
                "w2_ford_opp": np.asarray(
                    final["w2_ford_opp"]).astype(np.float64),
                "w2_far_opp": np.asarray(
                    final["w2_far_opp"]).astype(np.float64),
                "w2_ford_complete": (
                    np.asarray(final["w2_ford_complete_tick"])
                    >= 0).astype(np.float64),
                "w2_obj_ford_share": (
                    occ & band_c[:, None, :]).sum(axis=(1, 2))
                / den,
                "w2_obj_bank_share": (
                    occ & bank_c[:, None, :]).sum(axis=(1, 2))
                / den,
            })
    if "w3_craft_events" in final:
        # RICHWORLD W3 metrics (design_w3_stage0.md SS3.4;
        # screen form design_w3_screen.md): the W3 counters
        # surfaced per culture, host-side only, additive keys
        # assigned as explicit dict literals. hammer_holders
        # and ammo_end use the Stage-0 read semantics
        # (stage0_w3.py): holders = (has_hammer & alive)
        # summed over agents; ammo_end = ammo summed over
        # all agents.
        m.update({
            "w3_break_opp": np.asarray(
                final["w3_break_opp"]).astype(np.float64),
            "w3_craft_events": np.asarray(
                final["w3_craft_events"]).astype(np.float64),
            "w3_break_events": np.asarray(
                final["w3_break_events"]).astype(np.float64),
            "w3_load_events": np.asarray(
                final["w3_load_events"]).astype(np.float64),
            "w3_throw_events": np.asarray(
                final["w3_throw_events"]).astype(np.float64),
            "w3_throw_hits_h": np.asarray(
                final["w3_throw_hits_h"]).astype(np.float64),
            "w3_throw_hits_prey": np.asarray(
                final["w3_throw_hits_prey"]).astype(np.float64),
            "w3_throw_hits_agent": np.asarray(
                final["w3_throw_hits_agent"]).astype(np.float64),
            "w3_throw_miss": np.asarray(
                final["w3_throw_miss"]).astype(np.float64),
            "w3_throw_blocked": np.asarray(
                final["w3_throw_blocked"]).astype(np.float64),
            "w3_stones_recycled": np.asarray(
                final["w3_stones_recycled"]).astype(np.float64),
            "w3_yield_lost": np.asarray(
                final["w3_yield_lost"]).astype(np.float64),
            "w3_h_damage_ranged": np.asarray(
                final["w3_h_damage_ranged"]).astype(np.float64),
            "w3_wounds_inflicted": np.asarray(
                final["w3_wounds_inflicted"]).astype(np.float64),
            "w3_wound_energy": np.asarray(
                final["w3_wound_energy"]).astype(np.float64),
            "w3_deaths_by_wound": np.asarray(
                final["w3_deaths_by_wound"]).astype(np.float64),
            "w3_throw_opp_h": np.asarray(
                final["w3_throw_opp_h"]).astype(np.float64),
            "w3_throw_opp_any": np.asarray(
                final["w3_throw_opp_any"]).astype(np.float64),
            "w3_hammer_holders": (
                np.asarray(final["w3_has_hammer"])
                & np.asarray(final["alive"])).sum(
                    axis=1).astype(np.float64),
            "w3_ammo_end": np.asarray(
                final["w3_ammo"]).sum(axis=1).astype(
                    np.float64),
        })
    if "dyn_on_opp" in final:
        # DYNFACT-1 metrics (design_dynamic_entities.md SS4.3):
        # the generic entity's specificity and outcome reads.
        # Keys are assigned through explicit dict literals (the
        # audit's producer-key census reads dict literals).
        # Ratios use the engine's zero-denominator convention;
        # a culture with dyn_on_opp == 0 carries dyn_spec = 0
        # and dyn_unexposed = 1 - it is never dropped from an
        # arm rate.
        on_opp = np.asarray(final["dyn_on_opp"]).astype(np.float64)
        off_opp = np.asarray(final["dyn_off_opp"]).astype(np.float64)
        on_tok = np.asarray(final["dyn_on_tok"]).astype(np.float64)
        off_tok = np.asarray(final["dyn_off_tok"]).astype(np.float64)
        p_on = _ratio(np.asarray(final["dyn_on_sig"]), on_opp)
        p_off = _ratio(np.asarray(final["dyn_off_sig"]), off_opp)

        def _dom(tok):
            return np.where(tok.sum(axis=1) > 0,
                            tok.argmax(axis=1) + 1,
                            0).astype(np.float64)

        dom_on = _dom(on_tok)
        dom_off = _dom(off_tok)
        rsp_ta = np.asarray(final["dyn_rsp_tok_app"]).astype(np.float64)
        rsp_tf = np.asarray(final["dyn_rsp_tok_flee"]).astype(np.float64)
        rsp_tl = np.asarray(final["dyn_rsp_tok_lat"]).astype(np.float64)
        rows_i = np.arange(len(on_opp))
        idx_i = np.maximum(dom_on - 1, 0).astype(np.int64)
        has_dom = dom_on > 0
        m.update({
            "dyn_spec": p_on - p_off,
            "dyn_on_opp": on_opp,
            "dyn_off_opp": off_opp,
            "dyn_opp_per_agent_life": on_opp / float(n),
            "dyn_entries_per_agent_life": np.asarray(
                final["dyn_entries"]).astype(np.float64) / float(n),
            "dyn_entries": np.asarray(
                final["dyn_entries"]).astype(np.float64),
            "dyn_death_rate": np.asarray(
                final["dyn_kills"]).astype(np.float64) / float(n),
            "dyn_kills": np.asarray(
                final["dyn_kills"]).astype(np.float64),
            "dyn_captures_per_agent_life": np.asarray(
                final["dyn_captures"]).astype(np.float64)
            / float(n),
            "dyn_captures": np.asarray(
                final["dyn_captures"]).astype(np.float64),
            "dyn_energy_per_agent_life": np.asarray(
                final["dyn_energy"]).astype(np.float64) / float(n),
            "dyn_contacts_per_agent_life": np.asarray(
                final["dyn_contacts"]).astype(np.float64)
            / float(n),
            "dyn_contacts": np.asarray(
                final["dyn_contacts"]).astype(np.float64),
            "p_emit_on": p_on,
            "p_emit_off": p_off,
            "dom_token_on": dom_on,
            "dom_token_off": dom_off,
            "dyn_unexposed": (on_opp == 0).astype(np.float64),
            "dyn_rsp_tok_app": np.where(
                has_dom, rsp_ta[rows_i, idx_i], 0.0),
            "dyn_rsp_tok_flee": np.where(
                has_dom, rsp_tf[rows_i, idx_i], 0.0),
            "dyn_rsp_tok_lat": np.where(
                has_dom, rsp_tl[rows_i, idx_i], 0.0),
            "dyn_rsp_non_app": np.asarray(
                final["dyn_rsp_non_app"]).astype(np.float64),
            "dyn_rsp_non_flee": np.asarray(
                final["dyn_rsp_non_flee"]).astype(np.float64),
            "dyn_rsp_non_lat": np.asarray(
                final["dyn_rsp_non_lat"]).astype(np.float64),
        })
        for t in range(cfg.alphabet):
            m[f"dyn_on_tok_t{t}"] = on_tok[:, t]
            m[f"dyn_off_tok_t{t}"] = off_tok[:, t]
            m[f"dyn_rsp_tok_app_t{t}"] = rsp_ta[:, t]
            m[f"dyn_rsp_tok_flee_t{t}"] = rsp_tf[:, t]
            m[f"dyn_rsp_tok_lat_t{t}"] = rsp_tl[:, t]
    return m


def avoidance_ratio_from_recv(recv_counts: np.ndarray, alphabet: int = 4) -> np.ndarray:
    """Empirical P(away)/P(toward) from receiver counts
    [C, alphabet * N_BEARING_BINS * n_actions], the same
    weighting as the NumPy avoidance_ratio(). The action
    width is derived from the array (W3 repair 2026-10-28:
    craft worlds accumulate 7-wide receiver counts; the
    toward/away sums read only the movement actions 0-3,
    so non-movement actions are excluded from both sides
    and 5-wide worlds are bit-identical to the original
    N_ACTIONS reshape)."""
    n_act = recv_counts.shape[1] // (alphabet * N_BEARING_BINS)
    r = recv_counts.reshape(len(recv_counts), alphabet, N_BEARING_BINS, n_act)
    toward_idx = [0, 1, 2, 3]
    away_idx = [2, 3, 0, 1]
    t = sum(r[:, :, b, toward_idx[b]].sum(axis=1) for b in range(4))
    a = sum(r[:, :, b, away_idx[b]].sum(axis=1) for b in range(4))
    return np.where(t > 0, a / np.maximum(t, 1e-12), np.nan)


def classify_cultures(metrics: Dict[str, np.ndarray], cfg: EcoConfig) -> Dict:
    """Exact 0Y/1B rule chain: hit = on-sil > 0.20 AND on-scram > 0."""
    ons = metrics["on:mean_final_energy"] - metrics["silence:mean_final_energy"]
    onscr = metrics["on:mean_final_energy"] - metrics["scramble:mean_final_energy"]
    spec = metrics["on:specificity_small"]
    mi = metrics["on:mi_obs_bits"]
    alarm = metrics["on:alarm_specificity"]
    ar = avoidance_ratio_from_recv(metrics["recv_on_rep0"], cfg.alphabet)
    c = len(ons)
    protocols, hits = [], []
    for i in range(c):
        is_hit = bool(ons[i] > 0.20 and onscr[i] > 0)
        hits.append(is_hit)
        label = "NONHIT"
        if is_hit:
            s, a, m = spec[i], ar[i], mi[i]
            if s is not None and a is not None and not np.isnan(a):
                if s < 0 and a > 1.5:
                    label = "TERRIT"
                elif s > 0 and a > 1.5:
                    label = "DEFENSE"
                elif s > 0 and a < 1.0:
                    label = "RECRUIT"
                elif m > 0.3:
                    label = "NOVEL"
                else:
                    label = "OTHER"
            elif m > 0.3:
                label = "NOVEL"
            else:
                label = "OTHER"
        protocols.append(label)
    return {
        "on_minus_silence": ons, "on_minus_scramble": onscr,
        "specificity_small": spec, "mi_obs_bits": mi,
        "alarm_specificity": alarm, "avoidance_ratio": ar,
        "is_hit": np.array(hits), "protocol": np.array(protocols),
    }


def summarize(cls: Dict, metrics: Dict[str, np.ndarray], cfg: EcoConfig) -> Dict:
    hits = cls["is_hit"]
    nh = int(hits.sum())
    c = len(hits)
    from collections import Counter
    mix = Counter(cls["protocol"][hits].tolist()) if nh else Counter()
    return {
        "n_cultures": c,
        "n_hits": nh,
        "hit_rate": float(nh / c) if c else 0.0,
        "mean_on_minus_silence_hits": float(cls["on_minus_silence"][hits].mean()) if nh else None,
        "mean_on_minus_silence_all": float(cls["on_minus_silence"].mean()) if c else None,
        "mean_mi_on_all": float(cls["mi_obs_bits"].mean()) if c else None,
        "mean_mi_on_hits": float(cls["mi_obs_bits"][hits].mean()) if nh else None,
        "protocol_mix_hits": dict(mix),
        "alarm_cultures": int((hits & (cls["alarm_specificity"] > 0.25)).sum()),
        "alarm_rate_all": float((cls["alarm_specificity"] > 0.25).mean()) if c else 0.0,
        "predator_death_rate_on": float(metrics["on:predator_death_rate"].mean()) if cfg.predator else None,
    }
