# NLM — Intelligence Grown From Scratch

**Can continual learning and general intelligence *emerge* — not be built in?**

NLM is an open research program growing intelligence from the smallest possible
starting point: byte-sized agents in byte/ASCII worlds, with **no human
language, no pretrained knowledge, no reward functions, and no hand-designed
learning rules**. Agents live, spend energy, reproduce, and die. Whatever
learning exists in the system must be *discovered by evolution* from local
rules — because nothing else is provided.

> **The one invariant is the goal:** continually improving general
> intelligence / true continual learning, at the smallest scale that can
> show it. The method is a free variable — a single agent improving over its
> own lifetime, generations improving over turnover, a community accumulating
> knowledge, or any hybrid. Within-lifetime and generational learning are
> both the real thing.

## Why this might be interesting to you

Most AI research starts from human data, human language, and a
human-specified objective, then scales. NLM asks the opposite question:

- What is the *smallest* system in which learning itself can appear?
- Can a **learning rule** — not just learned behavior — evolve?
- Can knowledge **accumulate across generations** of agents that never
  overlap, through a shared world alone?
- Does any of it **compound with scale**?

Everything here runs at deliberately tiny scale (CPU-class compute, mostly
[Kaggle](https://www.kaggle.com) batch kernels) so that every claim can be
afforded, replicated, and — most importantly — *falsified cheaply*.

## The rules of the game (non-negotiable)

These are what make a positive result mean something:

1. **Zero reward signaling.** There is no fitness bonus for "learning well,"
   no shaping, no curriculum reward. Energy, survival, and death are physics,
   not objectives. Selection is the only arbiter.
2. **No smuggled answers.** Any mechanism that works must work under causal
   gates: pre-registered premise batteries, lesion/scramble controls,
   founder-null baselines, and frozen verdict thresholds fixed *before* the
   run. Thresholds never move after the fact.
3. **Supplied vs. emerged is always accounted.** If we hand the system a
   learning rule, a result shows learning *by* the system — never that the
   rule itself emerged. Those are separate claims with separate evidence.
4. **Failures are filed, not buried.** Every study in this repo — including
   the nulls, the premise misses, and the instrument failures — ships with
   its full filing: design, gates, numbers, and verdict. See
   [`results/`](results/).

## What has worked so far

Three results have passed the full verdict pipeline (pre-registered gates,
independent verification, external review):

### 1. Evolved plasticity — evolution discovered a learning rule
Selection evolved a plasticity rule whose advantage runs on the *live
content* of the agent's memory register: freezing that content at test time
removes the advantage; resetting it does not create one.
Slope gain **+0.114κ** [0.095, 0.133] against a +0.05 bar; selection beat
drift by **+0.115κ**. → [`results/evolved-plasticity/`](results/evolved-plasticity/)

### 2. Eavesdropping — agents exploit others' signals
Agents evolved to use information leaked by contemporaries' behavior.
Index **0.3615** [0.317, 0.406] against a +0.08 floor; scrambling the
signal cost **0.623κ**; selection beat drift by **+0.313**.
→ [`results/eavesdropping/`](results/eavesdropping/)

### 3. Turnover transfer — newcomers inherit competence
New agents entering a world previously occupied by others performed better
because of what the earlier cohort's evolution produced — even though
fitness only ever priced the first occupants. Newcomer index **0.2338**
[0.195, 0.272]; transfer leg **+0.0416κ** [0.028, 0.055].
→ [`results/turnover-transfer/`](results/turnover-transfer/)

Earlier milestones: a certified habitat study (**HAB-1**), a certified
social transmission study (**SOC-1**), and an eight-step arc (NW-1) mapping
acquisition and re-acquisition of behavior under selection, drifting bias,
and register pressure — including its honest nulls.

## What has failed (and what it taught us)

The graveyard is the curriculum. Highlights — full filings in
[`results/failed-and-null/`](results/failed-and-null/):

- **Imitation, teaching, and bottleneck-protocol lines** — closed after
  premise batteries showed the base behaviors either weren't there or
  weren't doing the claimed work.
- **Dose–response reversal (nw1s10)** — a manipulation that helped at low
  dose actively hurt at higher dose; filed as a *reversed* result, not
  quietly dropped.
- **Established null (nw1s9, n=470)** — a clean, powered null that closed a
  line of inquiry instead of lingering as "promising."
- **Sizing-incomplete studies (R1, R3, CHAIN v2, XFERTRANSFER, …)** — real
  effects whose scatter was understated by desk estimates; the fix (pilot
  runs on real streams, widened replication bounds) is now doctrine.
- **Instrument misses (COMP1, LIFE1, COHORTDOSE, …)** — witnesses and
  ceilings that failed before the science question was even reached; each
  one sharpened the audit battery every new study must pass.

## Where it's going

The current direction — adopted after independent review by two frontier
LLM reviewers who converged on the same plan — is three coupled tracks:

- **Track A — Individual continual learning:** retention, interference, and
  transfer in single long-lived agents, built on the evolved-plasticity
  engine.
- **Track B — Cumulative external knowledge:** persistent records and
  archives that later agents can read, with writer/reader incentive checks
  so archives evolve toward what's valuable to *read*.
- **Track C — Evolution of better learners:** searching over learning-rule
  variations, scored on held-out worlds — coupled with Track A as one
  inner/outer loop.
- **Integration:** an early learner × archive factorial, plus a *permanent
  held-out generalization battery* every claim must face.

The originating plan document is in
[`ROADMAP-source-plan.md`](ROADMAP-source-plan.md); the track structure
above is the revised form adopted after review.

## Repository layout

```
engine/    The simulation engine and experiment harness (JAX + NumPy)
results/   Verdict filings — successes, failures, and nulls, with numbers
ROADMAP-source-plan.md  The plan document the adopted direction grew from
```

## Running it

The engine is a single-file JAX implementation designed to be dropped into
a notebook or batch kernel:

```bash
pip install jax numpy
python -c "import engine.jax_engine"   # smoke import
```

Studies are run as self-contained kernels (historically on Kaggle CPU
batch sessions, 4 cores each); every filing in `results/` names the exact
configuration, seed streams, and gates its verdict rests on, so any result
here can be re-run and challenged.

## Get involved

This program is deliberately small, cheap, and falsifiable — which makes
it a good place to contribute:

- **Replicate a filing.** Pick any result in `results/`, re-run it, and
  open an issue with what you find — especially if it doesn't replicate.
- **Attack a gate.** The audit batteries and premise checks are code.
  Finding a leak in one is a real contribution.
- **Propose a study.** Open an issue with the claim, the causal gates you'd
  register *before* running, and the founder-null you'd have to beat.
- **Try a new route.** The goal is the invariant; the method is open.

## License

MIT — see [`LICENSE`](LICENSE). Use it, fork it, prove it wrong.

---

*NLM is an independent research program by Eric Martin. Results are
reported exactly as filed, including the nulls.*
