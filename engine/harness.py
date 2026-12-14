"""Parameterized suite harness for the NLM JAX ecology engine.

Extracted from suite_1O.py / suite_1P.py (Eric's speed-plan item 3):
the machinery both suites share lives here ONCE — condition-batched
evaluation, premise probes, genome banking + bank loading/verification,
novel characterization — plus a config-driven runner. A suite is a
small module defining a CONFIG dict literal (arms, worlds, counts,
seeding, thresholds) and four hooks (header_lines / summary_config /
readings / extra / results_block / report); the engine itself
(jax_engine.py) is untouched and imported, never copied.

CONFIG schema (all plain data; hooks referenced by name from the
suite module's HOOKS dict):
  suite_id, suite_name, title: strings for logs/markers/summary.
  params: suite defaults dict (seed, generations, max_eval_rows,
          plus suite-specific knobs); CLI flags in "cli" override.
  naive_death_band, alarm_spec_threshold, output_cap_bytes.
  probe_mode: "global" (1P/1Q: one predator-engine probe set before
          all arms; bank seeds verified before probes; failure aborts
          the suite WASTED_RUN) or "per_arm" (1O: probes gate each arm
          individually; a failed arm is skipped, others still run).
  banks: {key: {"npz": filename, "manifest": filename-or-None,
          "default_dir": workspace-relative dir}} — seed sources.
  arms: [{name, predator, key_offset, decoy (optional bool; 1T —
          engine gains the harmless decoy entity + joint-context
          selectivity metrics; CONFIG "probe_decoy": true makes the
          global premise probes run on the decoy engine too),
          seed: {"type": "fresh", "n": int|"param:X", labels...}
              | {"type": "bank", "bank": key, "per": int|"param:X",
                 "ids": [..]|"param:X"|None, "select": {matcher},
                 labels...}}]
        Label specs live in the seed dict: "family": "L{id}" or
        "control", "source": "{id}"|-1 (-> source_culture column),
        any other key is an extra manifest column whose value is a
        template: "{id}" formatting, "manifest:<field>" lookup into
        the seed's source-manifest row, or a constant.
  bank_out: {"mode": "combined", "file": "bank_<suite>.npz",
             "generation": int} | {"mode": "per_arm"}.
  manifest_columns: ordered CSV columns for bank_manifest.csv
        (row values are pulled from the assembled row dict).
  culture_index: "global" (1P/1Q) | "per_arm" (1O).
Hooks (suite module functions, all take (ctx, data); readings/extra
also return data — see run_suite):
  header_lines(ctx) -> [str]     logged after the devices line
  summary_config(ctx) -> dict    the summary.json "config" section
  preflight(ctx) -> None         optional; after seed verification,
                                 before probes (may ctx.abort)
  readings(ctx, data) -> dict    merged into summary top level;
                                 "_arm_extras" subdict is popped into
                                 the per-arm summary sections
  extra(ctx, data) -> dict|None  optional; {"summary_key", "value",
                                 "csvs": {fname: (fields, rows)}}
  results_block(ctx, data, rd)   logs the lean stdout block lines
  report(ctx, data, rd) -> str   run_report.md contents
Arm dicts may also carry "eavesdrop" / "larder" / "predator_b"
  bools (spaghetti probes 2K/2L/2M, 2026-10-14): engine_for passes
  them into EcoConfig (predator_b also sets sensory_states=4096).
  All default False; existing arms construct identical engines.
  Arm dicts may also carry "predator_b_speed" (BASE-2PRED,
  2026-10-26): engine_for passes it into
  EcoConfig.predator_b_speed (default 2 = the historical B-phase
  speed; existing arms construct identical engines).
  Arm dicts may also carry "writing" (Suite 3O, 2026-10-15):
  engine_for passes it into EcoConfig.writing (default False);
  only WritingEngine (suite_3O) acts on it.
  Arm dicts may also carry "oracle" / "train_silence" (BASE-1K,
  2026-10-26): engine_for passes them into EcoConfig.oracle /
  EcoConfig.train_silence (both default False) - the 1K oracle
  audit arm and the silence-trained nocomm control.
  Arm dicts may also carry the DYNFACT-1 generic-entity keys
  (2026-10-27): "dyn_entity" / "dyn_motion" / "dyn_payoff" /
  "dyn_n" / "dyn_kill_prob" / "dyn_resource_value" /
  "dyn_respawn_ticks"; engine_for passes them into EcoConfig
  (all default to the production/off values; existing arms
  construct identical engines). evaluate_batched draws paired
  X starts per rep (salt 987_661) in dyn worlds.
No human language in the agent loop (inherited from the engine).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

import jax
import jax.numpy as jnp
import numpy as np

from jax_engine import (
    DISCOVERY_BUCKETS, ENCODER_STATES, MODE_ON, MODE_SCRAMBLE,
    MODE_SILENCE, N_ACTIONS, PREY_N,
    N_BEARING_BINS, SENSORY_STATES, EcoConfig, Engine, classify_cultures,
    lifetime_metrics, summarize, _action_width,
)

WORKSPACE_DIR = Path(__file__).resolve().parent


# ==================================================================
# Machinery lifted VERBATIM from suite_1P.py (identical in 1O
# except train_state, which is 1P's lineage addition).
# ==================================================================
def _roll_batch(arr, dx, dy):
    """Vectorized per-culture roll (as in 1O's SuiteEngine)."""
    g = arr.shape[-1]
    c = arr.shape[0]
    ys = (jnp.arange(g)[None, :, None] - jnp.asarray(dy)[:, None, None]) % g
    xs = (jnp.arange(g)[None, None, :] - jnp.asarray(dx)[:, None, None]) % g
    cc = jnp.arange(c)[:, None, None]
    return arr[cc, ys, xs]


class SuiteEngine(Engine):
    """1O's condition-batched evaluation + train-from-state (lineage)."""

    def train_state(self, key, state, generations: int):
        """Mirror of Engine.train but starting from a GIVEN state
        (the re-seeded bank populations) instead of init_cultures.
        Same per-generation key derivation (fold_in(key, 777000))."""
        keys = jax.random.split(jax.random.fold_in(key, 777_000), generations)
        hist = []
        for gi in range(generations):
            state, stats = self._step_gen(state, keys[gi])
            hist.append({k: np.asarray(v) for k, v in stats.items()})
        stats = {k: np.stack([h[k] for h in hist], axis=1) for k in hist[0]}
        return state, stats

    def evaluate_batched(self, key, state, max_rows=384):
        cfg = self.cfg
        g = cfg.grid
        c = int(state["food"].shape[0])
        conds = [  # (name, mode, zero_decoder, shifted) — same set as Engine.evaluate
            ("on", MODE_ON, False, False),
            ("scramble", MODE_SCRAMBLE, False, False),
            ("silence", MODE_SILENCE, False, False),
            ("fresh_on", MODE_ON, True, False),
            ("shifted_on", MODE_ON, False, True),
            ("shifted_silence", MODE_SILENCE, False, True),
        ]
        per_cond: Dict[str, list] = {}
        recv_on_rep0 = None
        n_calls = 0
        for rep in range(cfg.eval_replicates):
            rk = jax.random.fold_in(key, 500_000 + rep)
            k_pred, k_shift, k_life = jax.random.split(rk, 3)
            pred_init = (jax.random.randint(k_pred, (c, 2), 0, g).astype(jnp.int32)
                         if cfg.predator else None)
            decoy_init = (jax.random.randint(
                jax.random.fold_in(rk, 987_654), (c, 2), 0, g).astype(jnp.int32)
                if cfg.decoy else None)
            predb_init = (jax.random.randint(
                jax.random.fold_in(rk, 987_655), (c, 2), 0, g).astype(jnp.int32)
                if cfg.predator_b else None)
            # 3V graded worlds: the SLOW predator start, paired
            # across conditions exactly like the fast one (same
            # salt as Engine.evaluate).
            slow_init = (jax.random.randint(
                jax.random.fold_in(rk, 987_656), (c, 2), 0, g).astype(jnp.int32)
                if cfg.predator_slow else None)
            # BASE-NPRED paired starts (Engine.evaluate's salts):
            # C / H / prey drawn once per rep, shared by every
            # condition; a planted hunt start pins H present in
            # all cultures (the paired-start convention).
            predc_init = (jax.random.randint(
                jax.random.fold_in(rk, 987_657), (c, 2), 0, g).astype(jnp.int32)
                if cfg.predator_c else None)
            hunt_pos0 = (jax.random.randint(
                jax.random.fold_in(rk, 987_659), (c, 2), 0, g).astype(jnp.int32)
                if cfg.huntable else None)
            prey_init = (jax.random.randint(
                jax.random.fold_in(rk, 987_660), (c, PREY_N, 2), 0, g).astype(jnp.int32)
                if cfg.prey else None)
            # DYNFACT-1 paired X starts (Engine.evaluate's salt):
            # drawn once per rep, shared by every condition.
            dyn_init = (jax.random.randint(
                jax.random.fold_in(rk, 987_661), (c, cfg.dyn_n, 2), 0, g).astype(jnp.int32)
                if cfg.dyn_entity else None)
            dx = jax.random.randint(k_shift, (c,), g // 4, max(2, 3 * g // 4))
            dy = jax.random.randint(k_shift, (c,), g // 4, max(2, 3 * g // 4))
            sfood = _roll_batch(state["food"], dx, dy)
            sfert = _roll_batch(state["fertility"], dx, dy)
            slices = [(name, mode, zd,
                       sfood if shifted else state["food"],
                       sfert if shifted else state["fertility"])
                      for (name, mode, zd, shifted) in conds]
            groups: Dict[Tuple[int, bool], list] = {}
            for s in slices:
                groups.setdefault((s[1], s[2]), []).append(s)
            for gi, ((mode, zd), gslices) in enumerate(groups.items()):
                per_chunk = max(1, max_rows // c)
                for ci0 in range(0, len(gslices), per_chunk):
                    chunk = gslices[ci0:ci0 + per_chunk]
                    k = len(chunk)
                    genomes = {kk: jnp.concatenate([state["genomes"][kk]] * k, axis=0)
                               for kk in state["genomes"]}
                    food = jnp.concatenate([s[3] for s in chunk], axis=0)
                    fert = jnp.concatenate([s[4] for s in chunk], axis=0)
                    pos = jnp.concatenate([state["pos"]] * k, axis=0)
                    pred = (jnp.concatenate([pred_init] * k, axis=0)
                            if pred_init is not None else None)
                    decoy = (jnp.concatenate([decoy_init] * k, axis=0)
                             if decoy_init is not None else None)
                    predb = (jnp.concatenate([predb_init] * k, axis=0)
                             if predb_init is not None else None)
                    slow = (jnp.concatenate([slow_init] * k, axis=0)
                            if slow_init is not None else None)
                    predc = ((jnp.concatenate([predc_init] * k, axis=0),
                              jnp.ones(k * c, dtype=bool))
                             if predc_init is not None else None)
                    hunt = ((jnp.concatenate([hunt_pos0] * k, axis=0),
                             jnp.zeros(k * c, jnp.int32),
                             jnp.ones(k * c, dtype=bool))
                            if hunt_pos0 is not None else None)
                    prey = (jnp.concatenate([prey_init] * k, axis=0)
                            if prey_init is not None else None)
                    dyn = (jnp.concatenate([dyn_init] * k, axis=0)
                           if dyn_init is not None else None)
                    lk = jax.random.fold_in(k_life, 1000 * gi + ci0)
                    final, _ = self._lifetime(lk, genomes, food, fert, pos,
                                              mode=mode, zero_decoder=zd,
                                              collect=True, pred_init=pred,
                                              decoy_init=decoy,
                                              pred_b_init=predb,
                                              slow_init=slow,
                                              pred_c_init=predc,
                                              hunt_init=hunt,
                                              prey_init=prey,
                                              dyn_init=dyn)
                    n_calls += 1
                    for j, s in enumerate(chunk):
                        sub = {kk: vv[j * c:(j + 1) * c] for kk, vv in final.items()}
                        per_cond.setdefault(s[0], []).append(
                            lifetime_metrics(sub, cfg))
                        if s[0] == "on" and rep == 0:
                            recv_on_rep0 = np.asarray(sub["recv"])
        metrics: Dict[str, np.ndarray] = {}
        for name, ms in per_cond.items():
            for kk in ms[0].keys():
                metrics[f"{name}:{kk}"] = np.mean(
                    np.stack([m[kk] for m in ms], axis=0), axis=0)
        metrics["recv_on_rep0"] = recv_on_rep0
        return metrics, {"eval_jit_calls": n_calls}



# ------------------------------------------------------------------ probes
def probe_emission_support(eng: Engine, key, n: int = 32) -> Dict:
    """Fresh gene pool must contain silence + all 4 token codes, and a
    probe lifetime must realize nonzero emissions (1O probe, verbatim)."""
    st = eng.init_cultures(key, n)
    codes = set(int(x) for x in np.unique(np.asarray(st["genomes"]["encoder"])))
    support_ok = {0, 1, 2, 3, 4}.issubset(codes)
    final, _ = eng.run_lifetime(jax.random.fold_in(key, 777), st,
                                mode=MODE_ON, collect=True)
    m = lifetime_metrics(final, eng.cfg)
    return {
        "gene_pool_codes": sorted(codes),
        "support_ok": bool(support_ok),
        "probe_mean_messages_sent": float(m["mean_messages_sent"].mean()),
        "probe_silence_rate": float(m["token_share_silence"].mean()),
        "probe_mean_final_energy": float(m["mean_final_energy"].mean()),
        "probe_survival": float(m["survival"].mean()),
    }


def probe_naive_death(eng: Engine, key, n: int = 32) -> float:
    """Predator premise probe: death rate of FRESH (untrained) genomes
    must land in NAIVE_DEATH_BAND or the run is WASTED_RUN (1O probe)."""
    st = eng.init_cultures(jax.random.fold_in(key, 31337), n)
    final, _ = eng.run_lifetime(jax.random.fold_in(key, 31338), st,
                                mode=MODE_ON, collect=True)
    m = lifetime_metrics(final, eng.cfg)
    return float(m["predator_death_rate"].mean())


# ------------------------------------------------------------------ banking
def save_bank(path: Path, state) -> int:
    """Save the full final state (genomes + world) of every culture as
    one compressed npz — the re-seedable seed bank (1O, verbatim)."""
    g = state["genomes"]
    enc = np.asarray(g["encoder"])
    assert int(enc.max()) <= 4 and int(enc.min()) >= 0
    np.savez_compressed(
        path,
        base_action=np.asarray(g["base_action"], dtype=np.uint8),
        encoder=enc.astype(np.uint8),
        decoder=np.asarray(g["decoder"], dtype=np.float32),
        food=np.asarray(state["food"]).astype(np.uint8),
        fertility=np.asarray(state["fertility"], dtype=np.float32),
        pos=np.asarray(state["pos"], dtype=np.int32),
    )
    return path.stat().st_size



def verify_champion(bank: Dict[str, np.ndarray], idx: int, cfg: EcoConfig) -> list:
    """Shape/dtype/range verification of one champion's banked state.
    Returns a list of problems ([] = loads clean). A champion whose
    state fails here must NEVER be silently replaced by random genomes."""
    n, g = cfg.pop, cfg.grid
    # W3 repair 2026-10-28: the expected decoder width and
    # the base_action range bound are the CONFIG's action
    # width (craft 7 / strike 6 / standard N_ACTIONS);
    # hardcoding N_ACTIONS failed every craft-world bank
    # verification. Standard worlds are unchanged.
    na = _action_width(cfg)
    probs = []
    exp = {
        "base_action": ((n, cfg.sensory_states), np.uint8),
        "encoder": ((n, cfg.sensory_states * DISCOVERY_BUCKETS), np.uint8),
        "decoder": ((n, cfg.alphabet, N_BEARING_BINS, na), np.float32),
        "food": ((g, g), None),
        "fertility": ((g, g), np.float32),
        "pos": ((n, 2), None),
    }
    for k, (shape, dt) in exp.items():
        if k not in bank:
            probs.append(f"{k}: missing from bank")
            continue
        a = bank[k][idx]
        if a.shape != shape:
            probs.append(f"{k}: shape {a.shape} != {shape}")
            continue
        if dt is not None and a.dtype != dt:
            probs.append(f"{k}: dtype {a.dtype} != {dt}")
    if probs:
        return probs
    ba, enc = bank["base_action"][idx], bank["encoder"][idx]
    if int(ba.min()) < 0 or int(ba.max()) >= na:
        probs.append(f"base_action range [{ba.min()},{ba.max()}] outside [0,{na})")
    if int(enc.min()) < 0 or int(enc.max()) > cfg.alphabet:
        probs.append(f"encoder range [{enc.min()},{enc.max()}] outside [0,{cfg.alphabet}]")
    dec = bank["decoder"][idx].astype(np.float64)
    if not np.isfinite(dec).all():
        probs.append("decoder contains non-finite values")
    fert = bank["fertility"][idx].astype(np.float64)
    if not np.isfinite(fert).all() or float(fert.min()) < 0.0:
        probs.append("fertility non-finite or negative")
    food = bank["food"][idx]
    if not set(int(x) for x in np.unique(food)).issubset({0, 1}):
        probs.append("food not binary")
    pos = bank["pos"][idx]
    if int(pos.min()) < 0 or int(pos.max()) >= g:
        probs.append(f"pos range [{pos.min()},{pos.max()}] outside [0,{g})")
    return probs


def slice_state(bank: Dict[str, np.ndarray], idxs) -> Dict:
    """Build an engine state batch from bank rows (idxs may repeat —
    tiling a champion's row is exactly the lineage seeding)."""
    idxs = list(idxs)
    return {
        "genomes": {
            "base_action": jnp.asarray(bank["base_action"][idxs]),
            "encoder": jnp.asarray(bank["encoder"][idxs]).astype(jnp.int32),
            "decoder": jnp.asarray(bank["decoder"][idxs]).astype(jnp.float32),
        },
        "food": jnp.asarray(bank["food"][idxs]).astype(jnp.int32),
        "fertility": jnp.asarray(bank["fertility"][idxs]).astype(jnp.float32),
        "pos": jnp.asarray(bank["pos"][idxs]).astype(jnp.int32),
    }


def concat_states(states) -> Dict:
    """Concatenate engine states along the culture axis (for banking)."""
    out = {"genomes": {}, "food": None, "fertility": None, "pos": None}
    for k in ("base_action", "encoder", "decoder"):
        out["genomes"][k] = jnp.concatenate(
            [s["genomes"][k] for s in states], axis=0)
    for k in ("food", "fertility", "pos"):
        out[k] = jnp.concatenate([s[k] for s in states], axis=0)
    return out



# ------------------------------------------------- novel characterization
# Observation-bit context tables over the 2048 sensory states:
#   bits 0-4: food at own cell + N/E/S/W neighbours ("food near")
#   bits 5-8: neighbour-agent occupancy N/E/S/W ("neighbour density")
_OBS = np.arange(SENSORY_STATES)
_FOOD_NEAR = ((_OBS & 0b011111) > 0).astype(np.float64)
_NEIGH_DENS = np.array([bin((int(o) >> 5) & 0b1111).count("1") for o in _OBS],
                       dtype=np.float64)


def profile_novels(eng: SuiteEngine, key, state, reps: int):
    """Eval-only extended-rep profiling of banked NOVEL cultures.
    Per rep, the same key drives on/scramble/silence lifetimes on the
    frozen banked state (paired as the engine allows); 'on' lifetimes
    also accumulate the (obs, code) emission histogram and the receiver
    (token, bearing, action) counts across ALL reps. Returns
    (per-culture metric dict, hist_sum, recv_sum)."""
    cfg = eng.cfg
    mets = {"on": [], "scramble": [], "silence": []}
    hist_sum, recv_sum = None, None
    for rep in range(reps):
        rk = jax.random.fold_in(key, 900_000 + rep)
        for name, mode in (("on", MODE_ON), ("scramble", MODE_SCRAMBLE),
                           ("silence", MODE_SILENCE)):
            final, _ = eng.run_lifetime(rk, state, mode=mode, collect=True)
            mets[name].append(lifetime_metrics(final, cfg))
            if mode == MODE_ON:
                h = np.asarray(final["hist"]).astype(np.int64)
                r = np.asarray(final["recv"]).astype(np.int64)
                hist_sum = h if hist_sum is None else hist_sum + h
                recv_sum = r if recv_sum is None else recv_sum + r
    c = int(state["food"].shape[0])
    per = []
    for i in range(c):
        d = {}
        for name, ms in mets.items():
            for k in ms[0]:
                d[f"{name}:{k}"] = float(np.mean([m[k][i] for m in ms]))
        d["char_on_sil"] = d["on:mean_final_energy"] - d["silence:mean_final_energy"]
        d["char_on_scram"] = d["on:mean_final_energy"] - d["scramble:mean_final_energy"]
        per.append(d)
    return per, hist_sum, recv_sum


def token_profiles(hist_sum, recv_sum, alphabet: int = 4):
    """Per (culture, token-code) profiles from accumulated counts.
    hist_sum: [C, 2048*(A+1)] (obs x emitted code; code 0 = silence,
    codes 1..A = tokens). recv_sum: [C, A*4*5] receiver counts indexed
    by (received token 0..A-1 = code-1, bearing bin, action)."""
    c = hist_sum.shape[0]
    s_states = hist_sum.shape[1] // (alphabet + 1)
    hist = hist_sum.reshape(c, s_states, alphabet + 1).astype(np.float64)
    obs_idx = np.arange(s_states)
    food_near_t = ((obs_idx & 0b011111) > 0).astype(np.float64)
    neigh_dens_t = np.array([bin((int(o) >> 5) & 0b1111).count("1")
                             for o in obs_idx], dtype=np.float64)
    recv = recv_sum.reshape(c, alphabet, N_BEARING_BINS, N_ACTIONS).astype(np.float64)
    out = []
    for i in range(c):
        code_tot = hist[i].sum(axis=0)  # [A+1]
        nonsil = max(code_tot[1:].sum(), 1.0)
        base_food = float((hist[i][:, 1:] * food_near_t[:, None]).sum() / nonsil)
        base_neigh = float((hist[i][:, 1:] * neigh_dens_t[:, None]).sum() / nonsil)
        rows = []
        for code in range(1, alphabet + 1):
            cnt = code_tot[code]
            share = float(cnt / nonsil) if cnt > 0 else 0.0
            fn = float((hist[i][:, code] * food_near_t).sum() / cnt) if cnt > 0 else 0.0
            nd = float((hist[i][:, code] * neigh_dens_t).sum() / cnt) if cnt > 0 else 0.0
            rc = recv[i, code - 1]  # [bearing, action]
            tot_r = rc.sum()
            toward = away = lateral = forage = 0.0
            for b in range(N_BEARING_BINS):
                toward += rc[b, b]
                away += rc[b, (b + 2) % 4]
                forage += rc[b, 4]
                lateral += sum(rc[b, a] for a in range(4)
                               if a not in (b, (b + 2) % 4))
            if tot_r > 0:
                p = {"p_toward": float(toward / tot_r),
                     "p_away": float(away / tot_r),
                     "p_lateral": float(lateral / tot_r),
                     "p_forage": float(forage / tot_r)}
            else:
                p = {"p_toward": 0.0, "p_away": 0.0, "p_lateral": 0.0,
                     "p_forage": 0.0}
            rows.append({
                "token": code, "emit_share": share, "emit_count": int(cnt),
                "recv_count": int(tot_r),
                "food_near_rate": fn, "neighbor_density": nd,
                "avoidance_ratio_tok": (float(away / toward) if toward > 0
                                        else None),
                **p})
        dom = max(rows, key=lambda r: r["emit_share"]) if rows else None
        strongest = None
        if dom is not None and dom["emit_count"] > 0:
            scores = {
                "sender_food_context": dom["food_near_rate"] - base_food,
                "sender_neighbor_density": (dom["neighbor_density"] - base_neigh) / 4.0,
                "receiver_away_bias": dom["p_away"] - dom["p_toward"],
            }
            label = max(scores, key=lambda k: abs(scores[k]))
            strongest = {"label": label, "scores": scores,
                         "token": dom["token"]}
        out.append({"rows": rows, "dominant": dom, "strongest": strongest,
                    "base_food_near": base_food, "base_neighbor_density": base_neigh,
                    "silence_rate": float(code_tot[0] / max(code_tot.sum(), 1.0))})
    return out




# =====================================================================
# Config-driven runner (new in the harness; the suites' main() flow
# generalized). Everything suite-specific arrives via CONFIG + hooks.
# =====================================================================

class HarnessAbort(Exception):
    """Suite-level WASTED_RUN abort (1P semantics): no evolution is
    burned on a broken premise; outputs still written."""


def resolve_bank_dir(cli_dir, sentinel_npz: str, default_rel: str) -> Path:
    """--bank-dir > $PL_BANK_DIR > <workspace>/<default_rel> > recursive
    search of /kaggle/input (dataset mount). Generalizes 1P's resolver."""
    cand = []
    if cli_dir:
        cand.append(Path(cli_dir))
    if os.environ.get("PL_BANK_DIR"):
        cand.append(Path(os.environ["PL_BANK_DIR"]))
    cand.append(WORKSPACE_DIR / default_rel)
    for c in cand:
        if (c / sentinel_npz).is_file():
            return c
    ki = Path("/kaggle/input")
    if ki.is_dir():
        for p in sorted(ki.rglob(sentinel_npz)):
            return p.parent
    return cand[0]


def _match_row(row: Dict, select: Dict) -> bool:
    """Manifest-row matcher for seed selection/requirement checks.
    Keys: arm, protocol (exact), hit, alarm_champion ("True"/"False"
    vs bool), alarmSpec_gt / on_sil_gt (float >)."""
    for k, v in select.items():
        if k.endswith("_gt"):
            if not float(row[k[:-3]]) > float(v):
                return False
        elif isinstance(v, bool):
            if (row[k] == "True") != v:
                return False
        elif row.get(k) != v:
            return False
    return True


class Ctx:
    """Run context handed to every hook: logging, failures, params,
    config, lazily-loaded bank sources, scratch space."""

    def __init__(self, config: Dict, hooks: Dict, params: Dict, outdir: Path):
        self.config = config
        self.hooks = hooks
        self.params = params
        self.outdir = outdir
        self.failures: list = []
        self.waste_flags: list = []
        self.scratch: Dict = {}
        self._sources: Dict = {}
        self.log_path = outdir / "run.log"
        if self.log_path.exists():
            self.log_path.unlink()
        self.write_failures()  # failures.json exists from the start

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a") as fh:
            fh.write(line + "\n")

    def write_failures(self) -> None:
        (self.outdir / "failures.json").write_text(json.dumps(
            {"failures": self.failures, "waste_flags": self.waste_flags,
             "wasted_run": any(w.get("wasted_run") for w in self.waste_flags)},
            indent=1))

    def add_waste(self, arm: str, wasted_run: bool, reason: str) -> None:
        self.waste_flags.append({"arm": arm, "wasted_run": wasted_run,
                                 "reason": reason})
        self.write_failures()

    def abort(self, reason: str):
        raise HarnessAbort(reason)

    @property
    def wasted_any(self) -> bool:
        return any(w.get("wasted_run") for w in self.waste_flags)

    def source(self, key: str) -> Dict:
        """Load (once) a CONFIG['banks'] source: npz arrays + manifest
        rows indexed by (arm, culture). Aborts if files are missing."""
        if key in self._sources:
            return self._sources[key]
        spec = self.config["banks"][key]
        bdir = resolve_bank_dir(self.params.get("bank_dir"), spec["npz"],
                                spec.get("default_dir", ""))
        npz_path = bdir / spec["npz"]
        if not npz_path.is_file():
            self.abort(f"bank source '{key}': {npz_path} missing")
        with np.load(npz_path) as z:
            bank = {k: z[k] for k in z.files}
        man_index: Dict = {}
        man_rows: list = []
        if spec.get("manifest"):
            man_path = bdir / spec["manifest"]
            if not man_path.is_file():
                self.abort(f"bank source '{key}': manifest {man_path} missing")
            with open(man_path, newline="") as fh:
                man_rows = list(csv.DictReader(fh))
            man_index = {(r["arm"], int(r["culture"])): r for r in man_rows}
        src = {"dir": bdir, "npz_path": npz_path, "bank": bank,
               "manifest_index": man_index, "manifest_rows": man_rows,
               "spec": spec}
        self._sources[key] = src
        return src


def _resolve(value, params: Dict):
    if isinstance(value, str) and value.startswith("param:"):
        return params[value[len("param:"):]]
    return value


def resolve_seed_ids(ctx: Ctx, arm: Dict) -> List[int]:
    """Resolution order: generic --seed-ids param override (smoke
    knob) > explicit ids (list or param) > manifest 'select'."""
    if ctx.params.get("seed_ids"):
        return [int(i) for i in ctx.params["seed_ids"]]
    seed = arm["seed"]
    if seed.get("ids") is not None:
        return [int(i) for i in _resolve(seed["ids"], ctx.params)]
    src = ctx.source(seed["bank"])
    ids = sorted(int(r["culture"]) for r in src["manifest_rows"]
                 if _match_row(r, seed["select"]))
    return ids


def verify_seed_ids(ctx: Ctx, arm: Dict, ids: List[int], cfg: EcoConfig) -> Dict:
    """Manifest requirement check + full state verification for every
    seed culture (1P's champion verification, generalized). Any
    failure aborts the suite — never a silent substitution. Returns
    {id: source-manifest row} for the survivors."""
    seed = arm["seed"]
    src = ctx.source(seed["bank"])
    select = seed.get("select") or seed.get("require")
    originals: Dict[int, Dict] = {}
    bank = src["bank"]
    if int(bank["base_action"].shape[0]) <= max(ids):
        ctx.abort(f"arm {arm['name']}: bank {src['npz_path'].name} has "
                  f"fewer cultures than seed ids {ids}")
    for cid in ids:
        row = src["manifest_index"].get((seed.get("manifest_arm"), cid)) \
            if seed.get("manifest_arm") else None
        if row is None:  # fall back: any-arm lookup by culture id
            cands = [r for (a, c), r in src["manifest_index"].items() if c == cid]
            row = cands[0] if len(cands) == 1 else None
        if select is not None:
            if row is None:
                ctx.abort(f"arm {arm['name']}: seed culture {cid} absent "
                          f"from source manifest")
            if not _match_row(row, select):
                ctx.abort(f"arm {arm['name']}: seed culture {cid} fails "
                          f"the seed requirement {select} (manifest row: "
                          f"hit={row.get('hit')}, alarmSpec="
                          f"{row.get('alarmSpec')}, alarm_champion="
                          f"{row.get('alarm_champion')})")
        probs = verify_champion(bank, cid, cfg)
        if probs:
            ctx.abort(f"arm {arm['name']}: seed culture {cid} load "
                      f"verification failed: {probs}")
        originals[cid] = row
    return originals


def build_labels(ctx: Ctx, arm: Dict, ids: List[int],
                 originals: Dict) -> List[Dict]:
    """Per-culture manifest labels from the seed dict's label specs:
    keys 'family' (-> family), 'source' (-> source_culture) and any
    extra column key; values are templates ('{id}' format,
    'manifest:<field>' lookup, or constants)."""
    seed = arm["seed"]
    skip = {"type", "bank", "ids", "per", "n", "select", "require",
            "manifest_arm"}
    specs = {k: v for k, v in seed.items() if k not in skip}
    per = int(_resolve(seed.get("per", 1), ctx.params))
    labels: List[Dict] = []

    def val(spec_v, cid):
        if isinstance(spec_v, str) and spec_v.startswith("manifest:"):
            row = originals.get(cid) or {}
            return row.get(spec_v[len("manifest:"):])
        if isinstance(spec_v, str) and "{id}" in spec_v:
            if spec_v == "{id}":
                return int(cid)
            return spec_v.format(id=cid)
        return spec_v

    if seed["type"] == "bank":
        for cid in ids:
            for _ in range(per):
                lab = {}
                for k, v in specs.items():
                    col = "source_culture" if k == "source" else k
                    lab[col] = val(v, cid)
                labels.append(lab)
    else:
        n = int(_resolve(seed["n"], ctx.params))
        for _ in range(n):
            lab = {}
            for k, v in specs.items():
                col = "source_culture" if k == "source" else k
                lab[col] = v
            labels.append(lab)
    return labels


def run_arm(ctx: Ctx, eng: SuiteEngine, arm: Dict, master,
            preverified: Dict = None) -> Dict:
    """Train (fresh or bank-seeded) + batched-eval one arm; classify,
    summarize, post-hoc predator sanity flags. In per_arm bank mode the
    arm's bank file is written here (1O semantics)."""
    cfg = eng.cfg
    name = arm["name"]
    seed = arm["seed"]
    gens = int(ctx.params["generations"])
    key = jax.random.fold_in(master, int(arm.get("key_offset", 1000)))
    data: Dict = {"name": name, "spec": arm, "wasted": False}

    if ctx.config.get("probe_mode") == "per_arm":
        probes: Dict = {}
        sup = probe_emission_support(eng, jax.random.fold_in(key, 555))
        probes["emission_support"] = sup
        if not sup["support_ok"]:
            ctx.add_waste(name, True,
                          f"emission support incomplete: {sup['gene_pool_codes']}")
        if cfg.predator:
            nd = probe_naive_death(eng, key)
            probes["naive_death_rate"] = nd
            ctx.log(f"probe {name}: naive_death={nd:.3f} (band "
                    f"{ctx.config['naive_death_band']}); "
                    f"emission_support_ok={sup['support_ok']} "
                    f"probe_survival={sup['probe_survival']:.3f}")
            lo, hi = ctx.config["naive_death_band"]
            if not (lo <= nd <= hi):
                ctx.add_waste(name, True,
                              f"naive death rate {nd:.3f} outside {(lo, hi)}")
        else:
            ctx.log(f"probe {name}: emission_support_ok={sup['support_ok']} "
                    f"probe_survival={sup['probe_survival']:.3f} "
                    f"probe_mean_energy={sup['probe_mean_final_energy']:.3f}")
            if sup["probe_survival"] < 0.35:
                ctx.add_waste(name, False,
                              f"fresh-genome survival low: {sup['probe_survival']:.3f}")
        data["probes"] = probes
        if any(w["arm"] == name and w["wasted_run"] for w in ctx.waste_flags):
            ctx.log(f"arm {name}: WASTED_RUN gate fired — arm skipped, "
                    "no evolution burned")
            data["wasted"] = True
            return data

    t0 = time.time()
    if seed["type"] == "bank":
        src = ctx.source(seed["bank"])
        ids = preverified["ids"] if preverified else resolve_seed_ids(ctx, arm)
        originals = preverified["originals"] if preverified else \
            verify_seed_ids(ctx, arm, ids, cfg)
        per = int(_resolve(seed.get("per", 1), ctx.params))
        idxs: List[int] = []
        for cid in ids:
            idxs += [cid] * per
        state0 = slice_state(src["bank"], idxs)
        state, stats = eng.train_state(key, state0, gens)
        labels = build_labels(ctx, arm, ids, originals)
        data["seed_ids"] = ids
        data["seed_originals"] = originals
    else:
        n = int(_resolve(seed["n"], ctx.params))
        state, stats = eng.train(key, n, gens)
        labels = build_labels(ctx, arm, [], {})
        data["seed_ids"] = None
        data["seed_originals"] = {}
    t_train = time.time() - t0
    t0 = time.time()
    metrics, eval_info = eng.evaluate_batched(
        jax.random.fold_in(key, 424242), state,
        max_rows=int(ctx.params["max_eval_rows"]))
    t_eval = time.time() - t0
    cls = classify_cultures(metrics, cfg)
    summ = summarize(cls, metrics, cfg)

    if cfg.predator:
        kills = int(round(float(stats["pred_death_rate"].sum()) * cfg.pop))
        d_last10 = float(stats["pred_death_rate"][:, -10:].mean())
        if kills == 0:
            ctx.add_waste(name, True, "zero predator kills across training")
        if not (0.10 <= d_last10 <= 0.65):
            ctx.add_waste(name, False,
                          f"train death last10 out of sanity band: {d_last10:.3f}")
        data["death_first10"] = float(stats["pred_death_rate"][:, :10].mean())
        data["death_last10"] = d_last10
        data["total_pred_kills"] = kills
    data.update({"state": state, "stats": stats, "metrics": metrics,
                 "cls": cls, "summ": summ, "labels": labels,
                 "n": len(labels), "train_wall_s": t_train,
                 "eval_wall_s": t_eval,
                 "eval_jit_calls": eval_info["eval_jit_calls"],
                 "survival_last10": float(stats["survival"][:, -10:].mean())})
    if ctx.config.get("bank_out", {}).get("mode") == "per_arm":
        bank_path = ctx.outdir / f"bank_{name}.npz"
        data["bank_file"] = bank_path.name
        data["bank_bytes"] = save_bank(bank_path, state)
    return data


def emit_rows(ctx: Ctx, arm_data: Dict, global_counter: int):
    """Manifest + per-culture rows for one arm (1O/1P common shape)."""
    thr = float(ctx.config["alarm_spec_threshold"])
    cls, metrics, stats = arm_data["cls"], arm_data["metrics"], arm_data["stats"]
    predator = arm_data["spec"]["predator"]
    rows, cultures = [], []
    for i in range(arm_data["n"]):
        culture_idx = (global_counter + i
                       if ctx.config.get("culture_index") == "global" else i)
        row = {"arm": arm_data["name"], "culture": culture_idx,
               **arm_data["labels"][i],
               "hit": bool(cls["is_hit"][i]),
               "protocol": str(cls["protocol"][i]),
               "on_sil": float(cls["on_minus_silence"][i]),
               "on_scram": float(cls["on_minus_scramble"][i]),
               "MI": float(cls["mi_obs_bits"][i]),
               "spec": float(cls["specificity_small"][i]),
               "alarmSpec": float(cls["alarm_specificity"][i]),
               "alarm_champion": bool(cls["is_hit"][i]
                                      and cls["alarm_specificity"][i] > thr)}
        rows.append(row)
        cultures.append({
            **row,
            "avoidance_ratio": (None if np.isnan(cls["avoidance_ratio"][i])
                                else float(cls["avoidance_ratio"][i])),
            "on_energy": float(metrics["on:mean_final_energy"][i]),
            "silence_energy": float(metrics["silence:mean_final_energy"][i]),
            "scramble_energy": float(metrics["scramble:mean_final_energy"][i]),
            "fresh_on_energy": float(metrics["fresh_on:mean_final_energy"][i]),
            "shifted_on_energy": float(metrics["shifted_on:mean_final_energy"][i]),
            "eval_death_rate_on": (float(metrics["on:predator_death_rate"][i])
                                   if predator else None),
            "p_flee_token": (float(metrics["on:p_flee_token"][i])
                             if predator else None),
            "p_flee_notoken": (float(metrics["on:p_flee_notoken"][i])
                               if predator else None),
            "train_death_last10": (float(stats["pred_death_rate"][i, -10:].mean())
                                   if predator else None),
            "train_survival_last10": float(stats["survival"][i, -10:].mean()),
            "silence_rate_on": float(metrics["on:silence_rate"][i]),
        })
    return rows, cultures


def arm_summary_section(ctx: Ctx, arm_data: Dict) -> Dict:
    thr = float(ctx.config["alarm_spec_threshold"])
    cls = arm_data["cls"]
    alarm = cls["is_hit"] & (cls["alarm_specificity"] > thr)
    sec = {**arm_data["summ"],
           "train_wall_s": arm_data["train_wall_s"],
           "eval_wall_s": arm_data["eval_wall_s"],
           "eval_jit_calls": arm_data["eval_jit_calls"],
           "cultures_per_s_train": arm_data["n"] / max(arm_data["train_wall_s"], 1e-9),
           "alarm_cultures": int(alarm.sum()),
           "alarm_rate": float(alarm.mean()) if arm_data["n"] else 0.0,
           "alarm_culture_ids": [int(i) for i in np.where(alarm)[0]],
           "alarmspec_gt_rate_all": float((cls["alarm_specificity"] > thr).mean()),
           "survival_last10": arm_data["survival_last10"]}
    if arm_data["spec"]["predator"]:
        sec.update({"death_first10": arm_data["death_first10"],
                    "death_last10": arm_data["death_last10"],
                    "total_pred_kills": arm_data["total_pred_kills"]})
    if "probes" in arm_data:
        sec = {"wasted": arm_data["wasted"], "probes": arm_data["probes"], **sec} \
            if not arm_data["wasted"] else {"wasted": True, "probes": arm_data["probes"]}
    if "bank_file" in arm_data:
        sec.update({"bank_file": arm_data["bank_file"],
                    "bank_bytes": arm_data["bank_bytes"]})
    return sec


def run_suite(config: Dict, hooks: Dict, params: Dict) -> int:
    outdir = Path(params["outdir"]) if params.get("outdir") else (
        Path("/kaggle/working") if Path("/kaggle/working").is_dir()
        else Path.cwd() / f"suite_{config['suite_id']}_out")
    outdir.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(config, hooks, params, outdir)
    t_suite0 = time.time()
    devices = [str(d) for d in jax.devices()]
    data: Dict = {"arms": {}, "devices": devices, "params": params}
    try:
        ctx.log(config["title"])
        ctx.log(f"devices={devices} backend={jax.default_backend()}")
        for line in hooks["header_lines"](ctx):
            ctx.log(line)
        master = jax.random.PRNGKey(int(params["seed"]))
        gens = int(params["generations"])
        engines: Dict[Tuple[bool, bool], SuiteEngine] = {}

        def engine_for(predator: bool, decoy: bool = False,
                       eavesdrop: bool = False, larder: bool = False,
                       predator_b: bool = False,
                       writing: bool = False,
                       oracle: bool = False,
                       train_silence: bool = False,
                       predator_b_speed: int = 2,
                       predator_c: bool = False,
                       predator_c_speed: int = 4,
                       huntable: bool = False,
                       huntable_hp: int = 2,
                       prey: bool = False,
                       presence_c: float = 1.0,
                       presence_h: float = 1.0,
                       selection_mode: str = "roulette",
                       objects: bool = False,
                       river: bool = False,
                       objects_dose: int = 24,
                       river_x0: int = 30,
                       river_premium: float = 2.0,
                       dyn_entity: bool = False,
                       dyn_motion: str = "static",
                       dyn_payoff: str = "none",
                       dyn_n: int = 1,
                       dyn_kill_prob: float = 1.0,
                       dyn_resource_value: float = 1.5,
                       dyn_respawn_ticks: int = 24,
                       dyn_speed: int = 2,
                       dyn_respawn_mode: str = "away",
                       dyn_flee_prob: float = 1.0,
                       craft: bool = False,
                       craft_k: int = 2,
                       break_ticks: int = 2,
                       break_yield: int = 3,
                       ammo_max: int = 3,
                       throw_enabled: bool = True) -> SuiteEngine:
            kk = (predator, decoy, eavesdrop, larder, predator_b, writing,
                  oracle, train_silence, predator_b_speed,
                  predator_c, predator_c_speed, huntable, huntable_hp,
                  prey, presence_c, presence_h, selection_mode,
                  objects, river, objects_dose, river_x0, river_premium,
                  dyn_entity, dyn_motion, dyn_payoff, dyn_n,
                  dyn_kill_prob, dyn_resource_value, dyn_respawn_ticks,
                  dyn_speed, dyn_respawn_mode, dyn_flee_prob,
                  craft, craft_k, break_ticks, break_yield,
                  ammo_max, throw_enabled)
            if kk not in engines:
                engines[kk] = SuiteEngine(
                    EcoConfig(predator=predator, decoy=decoy,
                              eavesdrop=eavesdrop, larder=larder,
                              predator_b=predator_b, writing=writing,
                              oracle=oracle, train_silence=train_silence,
                              predator_b_speed=predator_b_speed,
                              predator_c=predator_c,
                              predator_c_speed=predator_c_speed,
                              huntable=huntable, huntable_hp=huntable_hp,
                              prey=prey,
                              presence_c=presence_c,
                              presence_h=presence_h,
                              selection_mode=selection_mode,
                              objects=objects, river=river,
                              objects_dose=objects_dose,
                              river_x0=river_x0,
                              river_premium=river_premium,
                              dyn_entity=dyn_entity,
                              dyn_motion=dyn_motion,
                              dyn_payoff=dyn_payoff, dyn_n=dyn_n,
                              dyn_kill_prob=dyn_kill_prob,
                              dyn_resource_value=dyn_resource_value,
                              dyn_respawn_ticks=dyn_respawn_ticks,
                              dyn_speed=dyn_speed,
                              dyn_respawn_mode=dyn_respawn_mode,
                              dyn_flee_prob=dyn_flee_prob,
                              craft=craft,
                              craft_k=craft_k,
                              break_ticks=break_ticks,
                              break_yield=break_yield,
                              ammo_max=ammo_max,
                              throw_enabled=throw_enabled,
                              sensory_states=(16384 if (predator_c or huntable)
                                              else 4096 if predator_b
                                              else 2048),
                              generations=gens))
            return engines[kk]

        def arm_engine(arm: Dict) -> SuiteEngine:
            return engine_for(arm["predator"], arm.get("decoy", False),
                              arm.get("eavesdrop", False),
                              arm.get("larder", False),
                              arm.get("predator_b", False),
                              arm.get("writing", False),
                              arm.get("oracle", False),
                              arm.get("train_silence", False),
                              arm.get("predator_b_speed", 2),
                              arm.get("predator_c", False),
                              arm.get("predator_c_speed", 4),
                              arm.get("huntable", False),
                              arm.get("huntable_hp", 2),
                              arm.get("prey", False),
                              arm.get("presence_c", 1.0),
                              arm.get("presence_h", 1.0),
                              arm.get("selection_mode", "roulette"),
                              arm.get("objects", False),
                              arm.get("river", False),
                              arm.get("objects_dose", 24),
                              arm.get("river_x0", 30),
                              arm.get("river_premium", 2.0),
                              arm.get("dyn_entity", False),
                              arm.get("dyn_motion", "static"),
                              arm.get("dyn_payoff", "none"),
                              arm.get("dyn_n", 1),
                              arm.get("dyn_kill_prob", 1.0),
                              arm.get("dyn_resource_value", 1.5),
                              arm.get("dyn_respawn_ticks", 24),
                              arm.get("dyn_speed", 2),
                              arm.get("dyn_respawn_mode", "away"),
                              arm.get("dyn_flee_prob", 1.0),
                              arm.get("craft", False),
                              arm.get("craft_k", 2),
                              arm.get("break_ticks", 2),
                              arm.get("break_yield", 3),
                              arm.get("ammo_max", 3),
                              arm.get("throw_enabled", True))

        # ---- bank seed verification BEFORE probes/evolution (1P rule)
        preverified: Dict[str, Dict] = {}
        if config.get("probe_mode") == "global":
            n_ok = n_tot = 0
            for arm in config["arms"]:
                if arm["seed"]["type"] == "bank":
                    ids = resolve_seed_ids(ctx, arm)
                    originals = verify_seed_ids(
                        ctx, arm, ids,
                        arm_engine(arm).cfg)
                    preverified[arm["name"]] = {"ids": ids,
                                                "originals": originals}
                    n_ok += len(ids)
                    n_tot += len(ids)
            if n_tot:
                ctx.log(f"seed load verification: {n_ok}/{n_tot} banked "
                        "seed cultures loaded clean (shapes/dtypes/ranges "
                        "verified; no substitutions)")
            if "preflight" in hooks:
                hooks["preflight"](ctx, data)

            # ---- global premise probes (1P semantics) ----
            peng = engine_for(True, bool(config.get("probe_decoy", False)))
            probe_key = jax.random.fold_in(
                master, int(config.get("probe_key_offset", 1000)))
            sup = probe_emission_support(
                peng, jax.random.fold_in(probe_key, 555))
            nd = probe_naive_death(peng, probe_key)
            lo, hi = config["naive_death_band"]
            ctx.log(f"probe: naive_death={nd:.3f} (band [{lo}, {hi}]); "
                    f"emission_support_ok={sup['support_ok']} "
                    f"probe_survival={sup['probe_survival']:.3f}")
            if not sup["support_ok"]:
                ctx.abort(f"emission support incomplete: {sup['gene_pool_codes']}")
            if not (lo <= nd <= hi):
                ctx.abort(f"naive death rate {nd:.3f} outside {(lo, hi)}")
            data["probes"] = {"emission_support": sup, "naive_death_rate": nd}

        # ---- arms ----
        for arm in config["arms"]:
            ad = run_arm(ctx,
                         arm_engine(arm),
                         arm, master, preverified.get(arm["name"]))
            data["arms"][arm["name"]] = ad

        # ---- suite readings + optional extra stage ----
        rd = hooks["readings"](ctx, data) or {}
        extra_out = None
        t_extra = 0.0
        if "extra" in hooks:
            t0 = time.time()
            extra_out = hooks["extra"](ctx, data)
            t_extra = time.time() - t0

        # ---- banking (combined mode; per-arm happened in run_arm) ----
        banking_sec = None
        bank_out = config.get("bank_out", {})
        if bank_out.get("mode") == "combined":
            states = [data["arms"][a["name"]]["state"]
                      for a in config["arms"]
                      if not data["arms"][a["name"]]["wasted"]]
            bank_path = outdir / bank_out["file"]
            bank_bytes = save_bank(bank_path, concat_states(states))
            banking_sec = {"bank_file": bank_path.name,
                           "bank_bytes": bank_bytes,
                           "bank_generation": bank_out.get("generation"),
                           "n_banked": int(sum(s["food"].shape[0]
                                               for s in states))}

        # ---- rows + outputs ----
        manifest_rows: list = []
        culture_rows: list = []
        counter = 0
        for arm in config["arms"]:
            ad = data["arms"][arm["name"]]
            if ad["wasted"]:
                continue
            r, c = emit_rows(ctx, ad, counter)
            manifest_rows += r
            culture_rows += c
            counter += ad["n"]
        arm_extras = rd.pop("_arm_extras", {}) if isinstance(rd, dict) else {}
        summary = {"suite": config["suite_name"], "engine": "jax",
                   "devices": devices, "backend": jax.default_backend(),
                   "config": hooks["summary_config"](ctx, data)}
        if "probes" in data:
            summary["probes"] = data["probes"]
        for arm in config["arms"]:
            ad = data["arms"][arm["name"]]
            if ad["wasted"] and config.get("probe_mode") == "per_arm":
                summary[arm["name"]] = {"wasted": True,
                                        "probes": ad.get("probes")}
                continue
            sec = arm_summary_section(ctx, ad)
            sec.update(arm_extras.get(arm["name"], {}))
            summary[arm["name"]] = sec
        if isinstance(rd, dict):
            summary.update(rd)
        if extra_out:
            summary[extra_out["summary_key"]] = extra_out["value"]
        if banking_sec is not None:
            summary["banking"] = banking_sec
        t_train_tot = sum(ad["train_wall_s"] for ad in data["arms"].values()
                          if not ad["wasted"])
        t_eval_tot = sum(ad["eval_wall_s"] for ad in data["arms"].values()
                         if not ad["wasted"])
        summary["timing"] = {"total_wall_s": time.time() - t_suite0,
                             "train_wall_s": t_train_tot,
                             "eval_wall_s": t_eval_tot,
                             "eval_share": t_eval_tot / max(t_train_tot + t_eval_tot, 1e-9)}
        if "extra" in hooks:
            summary["timing"][config.get("extra_timing_key", "extra_wall_s")] = t_extra
        summary["wasted_run"] = bool(ctx.wasted_any)
        (outdir / "summary.json").write_text(json.dumps(summary, indent=1))
        data["summary"] = summary
        with open(outdir / "bank_manifest.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=config["manifest_columns"],
                               extrasaction="ignore")
            w.writeheader()
            for r in manifest_rows:
                w.writerow(r)
        with open(outdir / "per_culture.csv", "w", newline="") as fh:
            if culture_rows:
                w = csv.DictWriter(fh, fieldnames=list(culture_rows[0].keys()))
                w.writeheader()
                for r in culture_rows:
                    w.writerow(r)
        if extra_out:
            for fname, (fields, rows) in extra_out.get("csvs", {}).items():
                with open(outdir / fname, "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=fields)
                    w.writeheader()
                    for r in rows:
                        w.writerow(r)
        total_bytes = sum(p.stat().st_size for p in outdir.iterdir() if p.is_file())
        summary["output_bytes_total"] = total_bytes
        (outdir / "summary.json").write_text(json.dumps(summary, indent=1))
        if total_bytes > int(config["output_cap_bytes"]):
            ctx.add_waste("suite", False,
                          f"output size {total_bytes} exceeds cap "
                          f"{config['output_cap_bytes']}")

        # ---- lean results block + report ----
        ctx.log(f"========== BEGIN {config['suite_id']} RESULTS TO PASTE "
                "INTO CHAT ==========")
        hooks["results_block"](ctx, data, rd)
        ctx.log(f"========== END {config['suite_id']} RESULTS TO PASTE "
                "INTO CHAT ==========")
        (outdir / "run_report.md").write_text(hooks["report"](ctx, data, rd))
        ctx.write_failures()
        files = sorted(p.name for p in outdir.iterdir() if p.is_file())
        ctx.log(f"outputs in {outdir}: {' '.join(files)} "
                f"(total {total_bytes / 1e6:.1f} MB)")
        return 0
    except HarnessAbort as e:
        reason = str(e)
        ctx.add_waste("suite", True, reason)
        (outdir / "summary.json").write_text(json.dumps(
            {"suite": config["suite_name"], "wasted_run": True,
             "reason": reason, "failures": ctx.failures,
             "waste_flags": ctx.waste_flags}, indent=1))
        ctx.log(f"WASTED_RUN: {reason}")
        ctx.log(f"========== BEGIN {config['suite_id']} RESULTS TO PASTE "
                "INTO CHAT ==========")
        ctx.log(f"Suite: {config['suite_name']}; WASTED_RUN: {reason}")
        ctx.log(f"========== END {config['suite_id']} RESULTS TO PASTE "
                "INTO CHAT ==========")
        return 0


def run_cli(config: Dict, hooks: Dict) -> int:
    """Generic CLI: suite params come from CONFIG['params'], each
    CONFIG['cli'] entry declares one override flag."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=str, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--generations", type=int, default=None)
    ap.add_argument("--max-eval-rows", type=int, default=None)
    ap.add_argument("--bank-dir", type=str, default=None)
    for entry in config.get("cli", []):
        kw = {"default": None}
        if entry["type"] == "int_list":
            kw.update({"type": int, "nargs": "+"})
        elif entry["type"] == "int":
            kw["type"] = int
        elif entry["type"] == "float":
            kw["type"] = float
        else:
            kw["type"] = str
        ap.add_argument(entry["flag"], **kw)
    args = ap.parse_args()
    params = dict(config["params"])
    for k in ("outdir", "seed", "generations", "max_eval_rows", "bank_dir"):
        v = getattr(args, k.replace("-", "_"), None)
        if v is not None:
            params[k.replace("-", "_")] = v
    for entry in config.get("cli", []):
        v = getattr(args, entry["dest"], None)
        if v is not None:
            params[entry["dest"]] = v
    return run_suite(config, hooks, params)


def load_suite_module(path: str):
    """Import a suite config module (CONFIG + HOOKS) by file path."""
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
