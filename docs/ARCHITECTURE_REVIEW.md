# Discovery architecture review

Research and analysis only. Nothing here is implemented, no thresholds changed, no experiment launched, no PPO trained, no skill written for production.
Evidence tags: **[published]** stated by the paper or its repository (read in this review), **[recalled]** my knowledge of the paper, not re-read, **[ours]** measured in this repository, **[proposal]** an adaptation for SkillForge, not a published result.

## 1. What our runs show

| observation | source |
|---|---|
| Qwen 2.5 Coder 7B, fixed flee objective, 3 bundles: 21 candidates, 17 byte-identical duplicates, 0 behaviour-only duplicates | [ours] `runs/exp_knowledge` |
| Llama 3.1 8B, same setup: 14 candidates, 3 duplicates. Of 11 evaluated, 1 structural failure, 7 runtime errors (`cannot order NoneType`, `nearest()` argument misuse, `bad_argument` tile vs list), 3 returned masked actions. The 3 that ran cleanly had effect -0.18, -0.18, +0.02 against random 0.09 | [ours] `runs/exp_knowledge_llama31_8b` |
| Llama code that runs is often semantically unrelated to the objective (`opposite(nearest_ghost.direction)`, a constant `RIGHT`) | [ours] |
| Cost per step: one programmer call about 3 s; dev evaluation 0.04 to 0.35 s; the counterfactual stage 212 s per candidate | [ours] result.json timings |
| A run makes at most 7 programmer calls (4 rounds). After the first evaluated version, every later Qwen candidate was a duplicate, nothing new was evaluated, no new critique was written, and later rounds saw essentially the same prompt | [ours] |
| Critic: Qwen K0 wrong, K1 restated the code's own logic, K2 once exact (named the `maze_distance` list error) but the programmer did not act on it. Earlier critic vs no-critic ablations showed no benefit | [ours] `refinement_ablation*.json` |
| Raising temperature to 0.8 still gave 1 distinct behaviour in 7 candidates in some arms | [ours] `refinement_ablation_chase_t0.8.json` |
| The controller-takeover diagnostic against speedrun PPO: net benefit +0.03 overall (lower bound -0.09, n=96); the speedrun PPO loses a life within 240 steps in about 65 to 73% of branch points | [ours] `counterfactual_ppo_speedrun_ppo.json`, `takeover_commit_score_ppo.json` |
| One hand-written timing-aware diagnostic (`control_timer_aware_1.5`) did pass the score-based PPO-relative gate (net +0.22, lower bound +0.10). No skill has been shown to pass the speedrun v2 protocol | [ours] same file |
| Noise: lower-bound widths imply a standard error of roughly 0.08 on net benefit at n=200 states from 40 games | [ours], derived from the intervals above |

Reading: two different failures. Qwen fails by **lack of search** (copying its own code, sampling too little, no information after a duplicate). Llama fails by **lack of reliability** (API misuse and semantic errors), which sampling more can partly absorb because dev evaluation is nearly free. Neither failure is fixed by more knowledge text: K2 added mechanics and no candidate used them.

## 2. Published architectures

| system | what the LLM does | what deterministic code does | candidates per step | feedback to the LLM | model class |
|---|---|---|---|---|---|
| Voyager [published, [site](https://voyager.minedojo.org/), [paper](https://arxiv.org/abs/2305.16291)] | curriculum, code, self-verification critic | executes code, returns environment feedback and interpreter errors, embeds skills for retrieval | one program refined up to 4 rounds, then the curriculum moves on | execution errors, environment messages, critic | GPT-4. Paper says GPT-3.5 and open-source models lack the code quality; ablation: no self-verification -73% items, GPT-3.5 for code gives 5.7 times fewer |
| Eureka [published, [paper](https://arxiv.org/abs/2310.12931)] | writes reward code from the environment source | trains RL per candidate, computes fitness, tracks per-component statistics ("reward reflection") | K=16 i.i.d. samples per iteration, 5 iterations, 5 random restarts; best candidate seeds the next iteration | scalar fitness plus per-component training curves | GPT-4; GPT-3.5 degrades but still matches humans on most Isaac tasks. No LLM critic. Without reflection -28.6%; evolution beats 32 first-attempt samples |
| FunSearch [published summary, [repository](https://github.com/google-deepmind/funsearch); islands and clustering details [recalled]] | rewrites one function inside a fixed program skeleton | skeleton, sandboxed scoring, program database with islands, best-shot prompting from the database | very many samples, asynchronous | scores only | code LLM; the repository ships the evolutionary algorithm, not the model or sandbox |
| LLM-GS [published, [paper](https://arxiv.org/abs/2405.16450), [code](https://github.com/NTURobotLearningLab/LLM-GS)] | writes Python first, converted to a DSL; supplies initial programs | Scheduled Hill Climbing: deterministic local search over program neighbours with a growing neighbourhood | an initial population, then search | episodic return | LLM for initialization only; search does the optimization |
| Evolution of Heuristics [published, [paper](https://proceedings.mlr.press/v235/liu24bs.html), [repository](https://github.com/FeiLiu36/EoH)] | writes a "thought" and its code; prompt operators e1, e2, m1, m2 | population management, scalar fitness; the user supplies a template function and `evaluate_program` returning a float or None | population per generation (example: 5 per generation, 20 generations) | fitness | API LLMs in the repository; claims fewer LLM queries than FunSearch on bin packing |
| Generative code optimization [published, [paper](https://arxiv.org/abs/2508.19506)] | rewrites policy functions | Trace framework: execution traces, graph back-tracing, staged feedback; the user defines the function interfaces, docstrings and starter code | one lineage, iterative | traces and staged natural-language feedback tied to performance level | Atari Pong, Breakout, Space Invaders; competitive with PPO and DQN baselines with far fewer interactions |
| When Do Skills Help RL? [published, [paper](https://proceedings.mlr.press/v235/li24be.html)] | n/a (theory) | n/a | n/a | n/a | Deterministic skills help less when solutions are less compressible; skills help exploration more than learning from existing experience; unexpressive macro-actions can hurt |
| Options, Sutton, Precup and Singh 1999 [recalled] | n/a | an option is an initiation set, a policy and a termination condition; options and primitive actions form a semi-Markov decision process | n/a | n/a | n/a |

A related third-party finding [published, [paper](https://arxiv.org/abs/2504.00613)]: in LLM-guided evolutionary search for deletion-correcting codes, deduplicating logically identical functions was critical for diversity, and more samples beat longer reasoning per sample.

Common pattern in the systems that work: the LLM proposes, **deterministic code scores**, **selection and diversity are algorithmic**, many candidates are evaluated per step, and the unit the LLM edits is small (one function, a reward, a priority score). Only Voyager keeps an LLM critic, with GPT-4, and its ablation does not apply to a deterministic evaluator like ours.

## 3. Assessment of SkillForge against the ten questions

1. **Too much responsibility on the LLM?** Yes. A single 7B model must understand the objective, the 16-helper API with its `None` and tile-versus-collection rules, the restricted language and the feedback, and it chooses the strategy. Eureka, FunSearch and EoH give the LLM a function-sized task and a scorer; LLM-GS uses the LLM only for initial programs.
2. **LLM versus deterministic search.** We use the LLM for refinement, which is where it is weakest at 7B (it re-emits the code in its prompt). Published systems use it for proposal and let deterministic selection do the refining. Our dev stage costs 0.1 s against 3 s per generation, so evaluation is not the bottleneck; we simply sample too few candidates (7 per run, versus 80 per Eureka run and population searches of hundreds).
3. **Population, lineages, restarts, diversity.** We have one lineage, no restart, duplicate detection that discards after the fact, and a notice telling the model to be different. Eureka, FunSearch and EoH sample i.i.d. batches, keep several parents or islands, and restart. The deduplication finding above supports exact and behavioural deduplication **before** feedback is built.
4. **Restricted Python.** Not the main obstacle: structural validity was 100% for Qwen and 10 of 11 for Llama. The cost is in the API contract: helpers returning `None`, tile arguments that reject collections, positional-only arguments. Those caused 8 of the 15 evaluated pilot candidates' failures [ours]. LLM-GS reports the opposite problem for a true DSL (the LLM cannot write it), which is why it generates Python first. Ours is already Python-shaped.
5. **Skeleton with LLM-written decision logic.** Promising [proposal, modelled on FunSearch and EoH templates]. The skeleton enumerates legal moves, computes per-move facts (distance to nearest dangerous ghost after the move, pellet distance after, frightened ticks left), handles `None` and legality, and returns `None` when the LLM's `applies` is false. The LLM writes `applies(facts)` and `score(move_facts)`. This removes the runtime-error and masked-action classes and shrinks the program to a few lines. Risk: the fact set encodes a design choice, so it limits what can be discovered; keep it generic (distances, timers, counts), with no strategy.
6. **Development fitness versus acceptance.** Our selection already ranks by stage reached, but fitness for search is a gate pattern, not a scalar. A scalar dev fitness (for example dev counterfactual net benefit, its lower bound, and deaths) would allow population search. Selection on a noisy fitness has a winner's curse: with a standard error of about 0.08, the expected maximum of 300 null candidates is roughly 3 standard errors, about +0.23, above our 0.1 net-benefit mean threshold [derived from the standard formula for the maximum of normal samples and our measured noise]. So search fitness must be separate from acceptance, and acceptance must stay on fresh pools, as it is.
7. **Traces and counterexamples.** Our feedback has aggregates plus two failure examples. The K1 bug (returns the player's current direction when the ghost is 3 to 6 steps away) would be visible deterministically as: "return at line 19 fired in N states with mean effect -0.7; return at line 16 fired in M states with mean +0.9". That is the Trace and reward-reflection idea (per-component statistics) applied to return sites [proposal]. Eureka measured a 28.6% loss without reflection [published]. It needs an interpreter hook that records the return site per call.
8. **20-step activation versus single-step selection.** Methodologically significant [ours]. The gate measures a 20-step takeover that stands in for a policy that keeps selecting the skill; the hybrid action space selects it for one step (`STEPS_PER_SELECTION = 1`, documented). Commit length changes the outcome in our own diagnostic (score PPO, danger-near states: takeover death rate 0.77 at 20 steps, 0.91 at 60, 0.66 at 240 against 0.89 for the policy) and the PPO-relative protocol evaluates only commit 20. The two quantities differ: takeover value of a sustained controller versus the value of making an action available to a learning policy. Skills may matter more for training-time exploration than for post-hoc improvement of a converged policy [published, Li et al.].
9. **Temporally extended skills.** Fixed 20-step commitment is an option with a hard-coded termination. A true option adds an initiation set (our `None`), a policy and a termination test. It is worth testing only if the single-step experiment (below) shows value appearing only with commitment, which the HYBRID_PILOT document already names as the required evidence. Voyager's skills are temporally extended programs, but its environment gives high-level primitives; ours gives 5 actions.
10. **Positive control.** Missing for the speedrun v2 protocol. One diagnostic skill passes the score-based gate [ours], none has been shown to pass v2, and the overall controller takeover is near zero (+0.03). With 65 to 73% of branches losing a life within 240 steps regardless, a 20-step intervention has low signal. Without a positive control a negative result cannot be read.

## 4. Alternative architectures

| design | change | keeps | cost and risk |
|---|---|---|---|
| A. Batch sampling with dedupe, no revision loop (Eureka-style) | K independent first-round samples per iteration (no previous code in the prompt), behaviour-fingerprint dedupe before evaluation, best by dev fitness seeds the next batch, restarts | everything but the loop | smallest change; tests whether sampling alone solves Qwen's duplicates |
| B. Population with islands (FunSearch/EoH-style) | several parent programs shown as examples, island restarts, e1/e2/m1/m2-style prompt operators | evaluator, library, protocol | more moving parts; needs a scalar dev fitness and anti-overfitting discipline |
| C. Skeleton plus LLM scoring function | LLM writes `applies` and `score` over generated move facts | evaluator, protocol, library via compiling to the existing skill language | removes API-misuse failures; the fact set is a human design choice and must stay neutral |
| D. Deterministic refinement of LLM programs (LLM-GS-style) | local search over numeric constants and thresholds in a candidate, e.g. radius, distance cutoffs | evaluator | cheap and reproducible; cannot fix structural bugs like the K1 fallthrough |
| E. Trace-guided repair | return-site statistics and a counterexample table replace the critic | evaluator | needs an interpreter hook (infrastructure change) |
| F. Options | adds a termination condition and a commitment-aware action space | none of the single-step hybrid contract | new manifest schema and training semantics; justified only by evidence from experiment 5 |

A and C can be combined (A's sampling over C's smaller program space), and E can reinforce either. All work with one local model, are reproducible with fixed seeds, and need no critic.

## 5. Prioritised small experiments (none run)

Order by cost and by how much each result changes the plan. All use the frozen protocol unless stated.

1. **Measurability (no LLM).** Run the frozen speedrun v2 protocol on a small set of fixed diagnostic programs (the existing controller clone and timing-aware diagnostics, a no-op skill, a random-action skill) on fresh pools. Report pass rates and the minimal detectable net benefit given n and noise. *Decides:* whether the protocol can accept anything at all. Existing tools: `diagnostics/counterfactual_ppo.py`, `diagnostics/replicate_skill.py`.
2. **Diversity (LLM sampling only, minutes).** 32 to 64 first-round programmer calls per model at temperatures 0.2, 0.7 and 1.0, with and without the previous code in the prompt. Metrics: distinct behaviour fingerprints, runtime-clean rate, dev-pass rate. *Decides:* whether Qwen's repetition comes from the revision prompt anchor, the temperature, or the model.
3. **Best-of-N curve (LLM sampling plus dev only).** N up to 128 independent samples per model on the fixed flee objective, dev stage only (about 6 minutes of generation). Report P(runtime-clean and dev-pass) against N, then evaluate the top 3 on the counterfactual stage. *Decides:* whether population search can plausibly reach the gate with these models.
4. **Winner's-curse check.** Repeat the best candidate of experiment 3 on fresh pools with the seed ledger. *Decides:* how much of a dev-ranked winner survives confirmation.
5. **Commit-length sensitivity.** For accepted-or-near skills from experiments 1 and 3, evaluate commit 1, 5 and 20 with the existing counterfactual tools. *Decides:* whether the 20-step gate predicts single-step value; if signs flip, the gate and the hybrid contract disagree.
6. **Return-site repair.** Start from the K1 candidate with the known fallthrough bug; compare aggregate-only feedback with return-site statistics on repair success over a fixed number of samples. Needs a prototype outside the production interpreter.
7. **Interface ablation.** The same sampling with a `None`-free helper variant, or the skeleton of design C, measured on runtime-error rate (Llama: 7 of 11).
8. **Hybrid positive control (training, later).** Hybrid PPO with the controller-clone skill against standard PPO at matched primitive steps, 3 seeds. The controller completes level one in 36 of 40 games while the speedrun PPO completes 5 of 40 [ours], so a large effect is plausible. This tests the pipeline, not LLM discovery.

## 6. Preserve, change, retire

- **Preserve:** the evaluator and its staged requirements, frozen protocols and hashes, the seed ledger, reference policies, trajectory evidence and weakness ranking, the skill language and helpers, the library and manifests, hybrid environment wrappers, the K0 to K2 knowledge bundles as ablation arms, mocked workflow tests, the diagnostics.
- **Change (proposals):** the refinement loop into batch or population sampling; duplicate handling into deduplicate-before-feedback; critic off by default; optionally a `None`-safe or skeleton interface; a scalar dev fitness kept separate from acceptance.
- **Do not change:** acceptance thresholds, protocol versions, confirmatory seed policy. Any protocol analysis (horizon, commit) is a separately versioned study.

## 7. Minimal path

1. Establish measurability: experiment 1. If nothing passes and the noise floor exceeds plausible effects, fix the evidence question before touching discovery.
2. Establish sampling headroom: experiments 2 and 3 on one model.
3. If a candidate reaches the dev gates, confirm it on fresh pools (experiment 4) under the frozen protocol.
4. Test the commitment mismatch (experiment 5) before any hybrid training.
5. Run the hybrid positive control (experiment 8), then one hybrid run with the best discovered skill and a matched no-skill control.

Success definition for the project: one autonomously discovered skill that passes the frozen speedrun v2 protocol on fresh pools and measurably improves hybrid PPO against a matched control. If step 1 shows the protocol cannot accept even a strong diagnostic skill, discovery is not the bottleneck.

## 8. Limits of this review

- The two LLM pilots are one seed per bundle; the 17 of 21 duplicate figure is an observation, not a rate estimate.
- The literature uses GPT-4-class models almost everywhere; evidence about 7B to 8B models is thin (Eureka's GPT-3.5 ablation is the nearest).
- I read the abstracts, Voyager and Eureka full text, the generative-code-optimization paper, repository pages for FunSearch, EoH and LLM-GS; FunSearch island mechanics and Sutton et al. are from memory.
- The noise and winner's-curse figures are estimates from our own interval widths.
