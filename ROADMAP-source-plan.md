# Cumulative intelligence in a small artificial civilization

**Research handoff for Meta Muse and collaborating agents · December 2026**

## The assignment

Can a population discover knowledge, record it in a language of its own invention, and use those records to accomplish something beyond an isolated individual's lifetime discovery budget? Can successive populations then learn increasingly unfamiliar problems faster, retain old capabilities, and improve how they investigate new ones?

**Start with a controlled experiment in which the authors are gone before the reader arrives.** Give two successive authors different opportunities to investigate the same hidden world. Let each leave a short arbitrary inscription. Give a new reader a problem chosen only after both authors have gone. Compare identical readers with authentic, missing and plausible but wrong records. Then ask whether later generations improve the records themselves.

This is the cheapest way I see to separate several explanations that would otherwise look identical in a thriving simulated civilization. A population can inherit answers, learn a communication convention, accumulate reusable discoveries, or improve its capacity to learn. Each deserves a separate test.

The final ambition is continuing intellectual development in a persistent, inexpensive world. We have no evidence that scaling this design alone would yield AGI. Treat the proposals below as falsifiable engineering choices. Change them when a cheaper or more diagnostic test becomes available.

## Constraints and continuity

- Five CPU instances are available for sustained use. Their core counts, memory, throughput and ability to exchange files are unknown. Treat each as an independent worker. Two Tesla T4s are available together on Kaggle for roughly 30 accelerator notebook hours per week. Confirm accounting in the actual session. Spending less is a success when it answers the question.
- Prefer a single self-contained Python file per suite, runnable in one Kaggle cell. Include a CPU mode, deterministic shard IDs, a short smoke mode, local checkpoints, an automatic finish and one compact pasteable report. No required continuation, review ZIP or frequent logs. Target 15–60 minutes for screens and independent chunks of at most 2–3 hours for confirmations. CPU campaigns can repeat indefinitely in bounded chunks.
- No human text, pretrained world knowledge, supplied meanings, correct-answer labels for the agents, or authored sequence of technological milestones. Muse may design and analyze experiments. Keep it outside the simulated agents' decision loop.
- Preserve the existing C8 registration and its untouched evaluation. This is a separate branch. Earlier Byte-World work reported strong performance on familiar combinations. Proto-language work explored reward-based acquisition of foreign conventions. Neither establishes durable written knowledge. Reuse verified infrastructure if available. Do not assume that earlier runs passed unpublished endpoints.
- Carry forward the C8 habit of testing what a record means under controlled interventions. Count behavioral successes separately from causally verified successes. Test the scorer using deliberately misleading agents before training.

## What the literature changes

Read the first four before designing a large run. These are original sources. Results are specific to their experimental settings.

| Evidence | Consequence for this project |
|---|---|
| [Cook et al., Artificial Generational Intelligence, NeurIPS 2024](https://arxiv.org/abs/2406.00392) found that balancing social and independent learning could yield accumulation across generations and beat single-lifetime agents with the same total experience. They studied both in-context and in-weights transmission. | Include a continuous learner with equal total experience. Make room for original investigation as well as copying. Their result leaves open whether independently invented persistent records can carry the gain. |
| [Derex & Boyd, PNAS 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4801235/) found that 58.3% of partially connected human groups reached both advanced prerequisite discoveries, versus 0% of fully connected groups. Their task rewarded joining two paths. | Test intermittent exchange against isolation and full sharing. Also test worlds where a single path suffices. The advantage could reverse. |
| [Kinetix, ICLR 2025](https://arxiv.org/abs/2410.23208), especially §4 and appendices, reports no gain over domain randomization for PLR and ACCEL in preliminary tests. Sampling for Learnability improved over random sampling in their ablations. | Compare random worlds with inexpensive selection before evolving teachers. Include the cost of discarded worlds. A 50% success rate can reflect noise or mixed agent abilities. Estimate success for repeated attempts by a fixed learner on a fixed world. |
| [OpenAI hide-and-seek](https://openai.com/index/emergent-tool-use/) produced up to six strategies and counterstrategies, yet improvements on separate transfer tests were modest and uneven. [AlphaStar](https://deepmind.google/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/) addressed competitive forgetting with a league and specialist opponents. | Let rivals spread or counter shortcuts. Retain historical opponents and measure independent transfer. A chain of wins can cycle. |
| [AdA, ICML 2023](https://arxiv.org/abs/2301.07608) demonstrated rapid adaptation to unfamiliar dynamics through meta-RL, memory and automatic curriculum. [DeepMind cultural transmission](https://arxiv.org/abs/2203.00715) demonstrated social acquisition of behavior without human data. | Measure rapid adaptation, retained individual improvement and collective inheritance separately. A fixed policy can adapt using working memory. |
| [Emergence of Writing Systems](https://arxiv.org/abs/1910.00741) demonstrated learned visual signaling. [Neural iterated learning](https://arxiv.org/abs/2002.01365) encouraged compositional structure under repeated transmission. | A successful signal is an early milestone. Test whether readers can learn the convention, recover older writing, and interpret novel combinations. |
| [Voyager](https://arxiv.org/abs/2305.16291) reused executable skills in new Minecraft worlds with GPT-4. [Research on inefficient cultural transmission](https://pubmed.ncbi.nlm.nih.gov/42869929/) shows that written advice can perpetuate ineffective practices. | Separate facts, procedures and executable code. Introduce outdated records and measure selective verification. A supplied interpreter is substantial scaffolding. |
| [Enhanced POET](https://proceedings.mlr.press/v119/wang20l.html), [PAIRED](https://arxiv.org/abs/2012.02096) and [ACCEL](https://accelagent.github.io/) generated productive challenges through coevolution, adversarial generation or mutation. | The number of levels is a poor proxy for intellectual breadth. Invest in an adaptive teacher only after measuring transfer across causal families. |

## First experiment — Can two absent authors help one new reader?

### A tiny world with a calculable limit

A cheap information problem lets us catch leaks before introducing physics, evolution or complex neural training. This is an instrument for testing transmission. Its imposed roles and composition rule are temporary scaffolding.

1. Sample two independent random tables F and G for each world. Each has four inputs and four outputs. Sample entries independently with replacement. Present values as arbitrary categorical observations. An agent can operate either device on an input and observe its output. No direct access to tables or seeds.
2. In the first screen, author A can inspect F four times, then leave four symbols from an alphabet of four. Remove A and all private state. Author B can similarly inspect G and leave four symbols. Initially B cannot read A. The two pages have fixed order and length. Each has exactly eight bits, the information content of its table. Start with automatic coverage in a fixed order if necessary. Then allow agents to choose probes.
3. Only after committing both pages, sample a uniform query x. A fresh reader must choose the output of passing x through F then G. Pay one unit for success. During training only, a common delayed payoff can update writers and reader. No direct target outputs or hidden tables enter their observations or learning losses. The role and device interfaces are supplied. No symbol meanings are supplied.
4. Give the reader zero probes for the first transmission test. Test all four possible queries on independent reset copies of each reader after the same pages have been written. Never feed one test outcome into another. Independently simulate the devices to compute the evaluator's answer.

**Useful exact checks.** With no information, expected success is 25%. With F alone it remains 25%. With G alone, the best reader can guess the most frequent output of G, often beating chance. Compute its exact conditional ceiling as the largest output count divided by four. Two truthful tables allow 100%. Verify these with exhaustive checks over the 256 possible G tables. Include a hand-coded codec solely as a diagnostic positive control and exclude it from discovery claims.

**Give the isolated competitor a fair chance.** A solitary reader with two probes after seeing x can solve the entire task. Include this control and report it prominently. With one probe after x, success is at most 7/16 under these assumptions. Querying G at one input then guessing that observed value succeeds with probability 1/4 + (3/4)(1/4). Querying F leaves G unknown. The zero-probe result establishes transmission only. Never claim that this little task requires civilization.

### Implementation sequence

- First implement a simple scalar reference, a vectorized version and scripted positive, random, stale-page and cheating policies. Compare complete trajectories on identical draws. Lock the evaluator before learning.
- Start with two values and two inputs for debugging. A tiny population of discrete encoders and readers can be searched or evolved on CPU. For the four-value version try small independently parameterized categorical policies with shared terminal reward and a variance-reducing baseline. Use recurrent state only where needed. Train across many independently redrawn worlds, then freeze all parameters at evaluation. No gradients through discrete messages, shared private state or cross-agent access to hidden variables.
- If delayed credit stalls, test one device and one writer. A diagnostic transparent writer isolates reader difficulty. Reverse the intervention to isolate writer difficulty. Remove these aids before confirmation. Report every imposed aid, including fixed page positions, ordered probes, common payoff and role specialization.
- For the primary comparison, clone the identical frozen reader. Replace each page in turn with a valid page from another independently sampled world using the same convention. Also test blank pages, both replaced, swapped order and a fixed random symbol substitution. Wrong valid pages are especially informative because blank pages may be unfamiliar.
- Create paired worlds differing in one table entry. For queries whose correct answer changes, transplant the corresponding authentic page and test whether the reader switches to the new answer. Test unchanged queries for stability. Balance changed and unchanged cases, vary each device separately, and report the weakest device. In a later free-form language, test whole records before assuming particular symbols have fixed meanings.
- Randomize all irrelevant identifiers. Remove communication through position, action traces, timing, page length, reward history, random-number streams, global normalization, checkpoints and worker ordering. Keep a deliberately leaky policy that wins ordinary evaluation and must fail the audit. Include an agent that ignores one page.

**Primary measure.** For each independently trained lineage calculate intact accuracy minus the higher accuracy of the two single-page replacement conditions. Average paired differences over lineages. This conservative comparison asks whether even the less useful page adds value. Also report each replacement separately, all control accuracies, counterfactual switch accuracy and unchanged-case stability.

**Advance when** both pages contribute reproducibly, counterfactual responses follow the correct world changes, and all integrity controls pass. A practical provisional screen is a 10 percentage point gain over the stronger replacement and at least 80% correct on both changed and unchanged cases for each device. Freeze thresholds after pilots and before fresh confirmation. A codebook for four symbols can solve this. Call the result learned persistent communication.

## Second experiment — Establish an individual discovery limit

Move to a persistent world with K independent hidden binary properties drawn uniformly afresh for each history. Each probe reveals one chosen bit. No other observation reveals information about these bits. Each individual gets B distinct probes at most. After probing, evaluate predictions for all K properties with no intermediate feedback. Use mean bit accuracy. Start with K = 32 and B = 4.

An isolated agent's expected ceiling is **1/2 + B/(2K) = 56.25%**. Observed bits can be answered perfectly and each remaining independent bit is still a fair coin. This bound assumes no shared state, no leaked correlations and no earlier exposure to this world's draw. It applies to expected accuracy, and an individual can exceed it by luck.

Let eight successive agents read and edit a fixed public memory, with four probes apiece. Use 32 cells with four possible symbols each for the pilot. Give them a common addressing interface, no designated meanings, and no automatic mapping between property and cell. Reset private state and physical traces at each replacement. Freeze the learned policies for the whole evaluation history. A final ninth reader receives zero probes in the strict record-only test. Also give a matched reader four probes and count those probes in the comparison budgets.

Run the following controls on the same hidden worlds.

| Control | What it resolves |
|---|---|
| No records, shuffled histories, latest author alone and intact history | Whether records carry world-specific information beyond a single contributor |
| Continuous agent with the same total probes and memory allowance | Whether generational replacement adds value beyond pooling experience |
| Scripted direct logging and a readable table | Whether the channel is large enough and how far the system is from efficient bookkeeping |
| Intact versus deleted early contributions, using replay from an earlier checkpoint | Whether later success depends on discoveries made before current agents existed |
| Fixed random probing versus chosen probing | Whether readers use records to target unknown properties |

Track coverage, redundant probes, retention by record age and accuracy after 1, 2, 4 and 8 authors. Compare equal-capacity archives at every age. Fix the final reader across checkpoints. Give it no generation number. A newer archive may be more useful simply because it contains more observations. That is legitimate collective memory. It is still possible to achieve it with simple bookkeeping.

**Advance when** the lower uncertainty bound for the record-only reader exceeds the single-lifetime ceiling across independent lineages, early discoveries remain useful, and destroying the relevant information removes the advantage. Report failure to beat the matched continuous learner honestly. A civilization can exceed individual lifetimes without making generations intrinsically superior.

## Third experiment — Can later agents build on discoveries?

Replace independent bits with small programs generated from a common set of categorical transformations, conditional switches and delays. Expose only local observations, interventions and outcomes. Generate dependency graphs and resource costs independently of the agents. Reject trivial or impossible cases with a separate small-world solver. The solver never supplies actions, demonstrations or hidden state. Publish the generator biases.

- Use parallel discovery paths, single-path controls and tasks requiring selective combination. Vary surface identifiers independently of underlying rules. Reserve entire graph structures, including a different generator implementation, for confirmation. Use attainable tasks with enough observations to infer the new rules.
- Remove fixed author roles, ordered visits, assigned pages and automatic coverage one at a time. Let identical agents choose whether to investigate, retrieve, test, write or act. Hold read/write budgets and elapsed time fixed across controls. Begin with a shared payoff, then test local individual incentives, relatedness and competition. If writing vanishes, diagnose who pays and who benefits.
- Compare groups producing archives A and B independently. Give otherwise identical readers neither, A, B or both. Match total bytes and reading time with plausible filler. Start with a common prehistory to support mutual readability. Later separate convention learning from content transfer using a fixed small contact budget.
- Select new problems after the archives close. Change the goal, reverse a formerly reliable relationship or remove a resource. Test whether records improve decisions on combinations never solved by the authors. For scoring, record both the advantage of A+B over the best single archive and the interaction score S(AB) − S(A) − S(B) + S(empty). Inspect ceiling effects. Use targeted deletions to verify dependence on both discoveries.
- Give each generation a fixed-capacity archive. Compare an editable archive with equally sized recent-only, random-retention and raw-experience buffers. Introduce obsolete advice. Reward actual environmental success only. Look for selective verification, correction and increasingly useful information per byte.

**Key distinction.** A frozen reader carrying an inherited language can show that records contain knowledge. A newly initialized agent may be unable to decipher that language. Separately measure the cost of learning to read from a small community, from paired experience, and from records alone. A total replacement test should specify which conventions, weights, physical artifacts and records survived. No grounded decoder can be assumed for arbitrary symbols.

## Fourth experiment — Does prior experience improve learning itself?

Every important checkpoint should face a common set of unfamiliar problems. Clone before each evaluation so diagnostic experience cannot leak back. Use a factorial comparison.

| Learner | Archive | Interpretation |
|---|---|---|
| Early | Early | Starting point |
| Early | Late | Value accessible through improved records |
| Late | Early | Change in the learner, including possible language drift |
| Late | Late | Combined system performance |

Include blank archives, same-age foreign archives and a stable reference reader. For a clean test of individual continual learning, follow the same individual through a long sequence with no replacement or outer-loop updates. Reset episodic working state between tasks while preserving a precisely declared bounded long-term state. Compare against clones reset to their initial long-term state, clones with an equal amount of unrelated experience, and an agent trained directly on the new task. Hold model capacity and computation per decision fixed.

**Primary outcome** is cumulative errors over the first fixed number of opportunities on fresh tasks. Report zero-shot performance separately. To isolate adaptation, introduce fresh hidden rule assignments after prior experience so that old answers cannot predict the correct action before any evidence. Include no-feedback and shuffled-feedback clones and compare improvement after informative observations. Track time to criterion with unsolved tasks retained as censored or charged the full budget. Revisit older tasks after unpredictable delays and measure retained performance and relearning speed.

A credible result needs gains across independent task families, preservation of old capabilities, no hidden growth in storage or computation, and replication on unseen generators. An improving archive, a stronger inherited learner, and a continuously improving individual are three distinct results. Evidence for one does not imply the others.

## Fifth experiment — Competition, exchange and self-directed curricula

Only integrate mechanisms once the cheaper tests can diagnose failures. Keep the first integrated ecology small. A persistent 2D grid with local observations, scarce renewable resources, delayed transformations, overlapping generations and writable sites is sufficient. No high-fidelity physics or English. Keep automatic monitoring of survival, births, resource concentration and extinction. Report extinct histories, including failures before a reporting checkpoint.

1. **Connectivity.** Compare isolated, intermittently connected and fully connected groups with equal population, total experience and communication allowance. Vary who can exchange records independently of how much can be sent. Include single-path and combination-heavy worlds. Measure independent discovery diversity before contact, uptake after contact and loss of minority solutions.
2. **Competition.** Compare solitary learning, cooperation, contemporary opponents and a mixed league containing archived opponents. Evaluate on independent opponents and a cross-generation match matrix. Preserve useful shortcuts. Repair simulator bugs. A winning strategy that disappears under harmless relabeling is evidence of specialization. Check whether rivals suppress writing or create incentives to deceive.
3. **Curriculum.** Begin with uniform random generation. Compare periodically selecting worlds with high p(1−p) to random selection at equal total cost. Exclude intrinsically random trials in a diagnostic arm. Require evidence that additional experience can improve performance. Try more complex methods only if selection matters.
4. **Teacher objective.** Fork identical learners. Give one a candidate experience and the other an equal-cost random experience. Estimate the reduction in subsequent learning errors on fresh development families, subtracting forgetting and computational costs. Use occasional paired evaluations to rank batches of worlds. Keep a separate final test that never trains the teacher. Ultimately let agents choose their own experiments and measure whether those choices beat random investigation.
5. **Learning machinery.** In parallel only when affordable, compare a fixed recurrent learner against an evolvable bounded memory-update rule. Hold state, observations, training exposures and compute comparable. Transplant the update rule into agents with blank task memory and fresh archives. Retain it if gains transfer. Delay unrestricted program search, internal computational economies and executable records until a smaller experiment identifies the need.

## Execution plan for five CPU instances and two T4s

Recent CPU use alone tells us little about whether the experiments are too small. Small branching simulators, short discrete searches and exact evaluators are good candidates for CPU execution. Large uniform batches of parallel worlds, dense neural policies and repeated counterfactual evaluation may favor GPUs. Measure end-to-end learning throughput before resizing anything.

### First dispatch

| Worker | First job | Once the simulator passes |
|---|---|---|
| CPU 1 | Scalar simulator, exact limits and scripted controls | Independent reference evaluation and fault injection |
| CPU 2 | Vectorized simulator and differential tests | Discrete search and one-device diagnostic |
| CPU 3 | Small recurrent or categorical learner on two values | Four-value transmission development |
| CPU 4 | Archive interventions and leak tests | Independent replication with different training seeds |
| CPU 5 | Independent-bit world and analytic benchmark | Second-stage pilots or additional confirmation lineages |

These are compute assignments, not a requirement to build five implementations. Share one versioned suite with independent modes. Do not assume a shared filesystem. Each worker emits a compact manifest and per-lineage table with unique IDs. Merge by configuration hash, code version, generator version and seed. Detect duplicate or missing histories. Keep final confirmation seeds separate from development.

### Decide where the T4s help

- Log visible cores, thread limits, RAM, devices, warmup and compilation. Benchmark the actual simulator, learner, archive operations and evaluation separately, then time the entire pipeline including transfers. Synchronize accelerators for timing. Report world transitions, completed histories and independent useful comparisons per minute.
- Try several batch sizes on CPU and one T4, then both T4s. Use independent per-device workers, each with whole paired histories and its own seeds. Keep tensors resident on-device, batch interventions, avoid Python loops over agents and avoid synchronizing every tick. Confirm both GPUs complete assigned histories. Compare deterministic reference trajectories and stochastic outcome distributions before trusting a speedup.
- Low GPU utilization can reflect small batches, repeated launches, host-side work, synchronization or memory access. Profile before changing the world. Increase parallel histories before increasing world complexity. Compare both T4s against the aggregate five-CPU rate, and consider whether the accelerator cuts time to a decision enough to spend the limited allowance.
- Start with one 15–30 minute calibration if a GPU-suitable workload is ready. If worthwhile, provision up to 4 hours for learner comparisons, 8 for the first promising confirmation, 8 for transfer or archive ablations and keep at least 9 hours uncommitted. These are ceilings within the approximate weekly budget. Skip any allocation that does not answer a live question.

### Evidence and stopping rules

- Pilot on 4–8 independent training lineages per approach. Use pilots for timing, variance, implementation choices and setting the smallest worthwhile effect. Do not pool pilot outcomes into confirmation.
- Before confirmation, freeze code, generator splits, primary contrast, minimum effect, exclusions, horizon and analysis. Start planning around 20 paired independent training histories, then size the run from pilot variance and available throughput. Repeated worlds within a lineage improve precision but do not count as independent trained agents. For interacting populations the whole independent population is the unit.
- Report paired mean differences and 95% intervals from resampling independent matched histories, plus median, wins/ties/losses, worst family and raw denominators. Show absolute rates. A positive finding should clear the preregistered practical threshold with uncertainty accounted for. Mark ambiguous evidence inconclusive. Use fresh confirmation after any change inspired by held-out results.
- If the positive control fails, fix the harness. If oracle records work but learned writing fails, isolate encoder, reader and delayed credit. If transmission works but accumulation fails, inspect overwriting, redundant investigation and language drift. If accumulation works but transfer fails, test novel goals and reusable structure before adding more competitors. If competition improves wins alone, stop scaling self-play.
- Preserve comparable benchmarks and archived policies across suites. Retire exposed final tests into development. Keep an independent reserve. Report observations separately from interpretations.

### What Muse should deliver first

One runnable Python suite for the two-device transmission experiment, the exact controls, timing and the paired record interventions. Include the independent-bit benchmark as a cheap scripted check if feasible. End each run with the following compact table and one recommended next decision.

| Report item | Required content |
|---|---|
| Identity | Version, configuration hash, worker, independent seed range, pilot or confirmation |
| Integrity | Reference parity, fault injections caught, expected and completed histories, exceptions |
| Cost | Elapsed time, CPU and per-GPU work, throughput, memory and estimated remaining cost |
| Evidence | Intact, each replacement, blank and oracle rates, paired effect and interval, weakest intervention, stability |
| Decision | Advance, diagnose, replicate or stop, with the narrowest justified claim |

The first milestone worth celebrating is a reader that benefits causally from discoveries made by absent authors. The stronger milestone is a succession of readers that preserves, checks and recombines those discoveries under a fixed budget. The ultimate test is whether that history enables faster learning on problems nobody in the civilization has encountered before.
