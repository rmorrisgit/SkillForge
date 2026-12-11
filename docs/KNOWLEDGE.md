# Knowledge bundles for skill discovery (K0 to K3R, KP to KP3R)

What the three discovery agents (curriculum, programmer, critic) are told is a setting, `discovery.knowledge`, so the effect of better documentation can be measured on its own.
The default is `K0`, which reproduces every earlier experiment exactly.

| bundle | what the agents get | input class |
|---|---|---|
| `K0` | The original prompts and the original API text, byte for byte. The control. | autonomous |
| `K1` | K0's task, with corrected and protocol-aware instructions: the live API document (corrected, with neutral syntax fragments and common mistakes), the speedrun objective, an evaluation guide (stages, counterfactual and confirmatory evidence, better/worse, activation versus selection), corrected role text, and compact feedback that keeps measurements apart from the critic's opinion. | autonomous |
| `K1P` | K1 plus one generic section (`parameters.md`) that tells the programmer it may declare bounded `PARAM_<NAME>` constants for the parameter optimiser (docs/SEARCH.md). It names no game concept and gives no strategy. | autonomous |
| `K1R` | K1P's parameter section plus a short `Required parameter declaration` section placed LAST in the programmer prompt (after the reply format and the evidence), with a complete environment-neutral example reply. Used with `discovery.parameter_declarations = required`. | autonomous |
| `K2` | K1 plus part of the verified mechanics (`mechanics.md`), cut per role to fit 12,288 tokens. A recorded condition, kept unchanged. | autonomous |
| `K3` | K1 plus the **complete** verified mechanics for the programmer and the critic (adds Level and scoring, Ghost house, the maze map with its junctions, time in agent steps, what the state does not show); the curriculum gets everything except the maze sections. K2's strategic "Hypotheses" are left out. | autonomous |
| `K3R` | K3 plus every section of `research.md` (human gameplay research), for every role. | research_guided |
| `KP` | K1 plus the predictive-capability format and outcome table (`predictive.md`), for `discovery.capability_kind = "predictive"`. A recorded condition, kept unchanged (see "Known issues"). | autonomous |
| `KP3` | KP with K3's complete mechanics, and the **plain** outcome table: the four outcome fields designed from human strategies are not described. | autonomous |
| `KP3R` | KP3 plus every research section, and the full outcome table. | research_guided |

Each step adds one kind of knowledge: K1 minus K0 is every correction that is not game mechanics; K2 and K3 minus K1 are mechanics and nothing else; K3R minus K3 is research text and nothing else. `tests/test_knowledge_levels.py` checks these differences, and pins the hashes of the recorded bundles (K1, K1P, K1R, K2, KP) so a later edit cannot silently change a condition that experiments already used.

## Kinds of knowledge, and where each lives

| kind | where | which bundles |
|---|---|---|
| programming interface | `docs/SKILL_API.md` (`api:full` for the programmer, `api:reference` for the critic), `parameters.md`, `predictive.md` | all but K0 (which keeps the original API text) |
| evaluation and goal | `evaluation.md`, `objective.md`, `roles.md` | all but K0 |
| game mechanics (facts) | `mechanics.md`, every statement tagged `[engine]`, `[measured]` or `[hypothesis]` | K2, K3, KP3 and the research bundles |
| general strategic principles | `research.md`, every statement tagged by evidence type, every section with a `Sources:` line | K3R, KP3R only |
| human-designed objectives | `configs/objectives/*.json`, `configs/objectives/catalogue/` (`--objective-file`, `objective_policy = "catalogue"`) | any bundle; recorded as `human_objective` |
| explicit algorithms, reference implementations | `skillforge/predictive/reference.py`, `docs/research/ADVANCED_GAMEPLAY_RESEARCH.md` pseudocode | **none**: no bundle contains them, and `tests/test_knowledge_levels.py` checks that `research.md` holds no code or helper calls |

## Research knowledge and origin classes

`research.md` summarises published findings, expert-player practice, engine facts and this repository's measurements (docs/research/ADVANCED_GAMEPLAY_RESEARCH.md). Its sections: evidence tags, escape by time margin, escape routes and junctions, anticipating ghost targets, scheduled reversals and waiting, ghost grouping, power pellet luring, safe windows, eating ghosts in a speedrun, clearing order and endgame, tunnel speed, lookahead. Every statement starts with a tag: `[published]` (read in a paper or its abstract), `[practice]` (expert practice; the source was not inspected), `[engine]` (checked in `pacman.c`), `[repository]` (measured in recorded games), `[hypothesis]` (untested). It states principles, never code or a complete method.

The loader derives two facts from the sections a bundle actually includes; neither is declared in `bundles.toml`, so a bundle cannot be mislabelled:

- `research`: true when any role receives a `research.md` section;
- `knowledge_sources`: the sorted source ids of those sections.

Every run records an `input_class` (docs/research/ADVANCED_GAMEPLAY_RESEARCH.md section 11) in `run.json` and in the provenance of every registered skill, together with `knowledge_sources`, `knowledge_bundle` and `knowledge_bundle_sha256`:

| input class | the agents received |
|---|---|
| `autonomous` | no human objective and no research text |
| `human_objective` | a fixed objective (`--objective-file`) or one from the objective catalogue |
| `research_guided` | research sections (K3R, KP3R) or a research-findings file (`--research`) |
| `human_objective_research_guided` | both |

Who reads a research-findings file (`--research`), rule `findings-v1`, recorded in `run.json` under `research_delivery` (`findings_file_read_by`, the sha256 of the delivered block, and which roles received research sections of the bundle):

- The curriculum agent, whenever it runs (knowledge-guided discovery). This is unchanged.
- When a fixed objective or a catalogue skips the curriculum (combined discovery), the programmer and the critic receive it instead, as one block after the objective. The critic gets it only when it is called (`critic_mode = "llm"`). Keys starting with `_` are notes about the file and are left out.
- Runs recorded before this rule have no `research_delivery` key. In those runs a skipped curriculum meant that no agent read the file, although the run is labelled research-guided.

Runs without a findings file get exactly the prompts they got before, and the knowledge bundles and their hashes are unchanged.

Trajectory evidence (`discovery.evidence`) is measured data about a policy, not human strategy, and does not change the class. `discovery.require_input_class` makes an experiment arm refuse to start (before anything is written) when the run's class differs, for example `--set discovery.require_input_class="autonomous"` with K3R is refused.

### Sources

| id | source | how it was used |
|---|---|---|
| `S-szita-2007` | Szita and Lorincz, [Learning to play using low-complexity rule-based policies](https://doi.org/10.1613/JAIR.2368), JAIR 30, 2007 | abstract read: human-designed modules, selected by cross-entropy search, acting concurrently |
| `S-schrum-2016` | Schrum and Miikkulainen, [Discovering multimodal behavior in Ms. Pac-Man](https://nn.cs.utexas.edu/downloads/papers/schrum.tciaig16.pdf), IEEE TCIAIG 2016, and the [demo page](https://nn.cs.utexas.edu/demos/pacman/imprison.html) | demo page read: the discovered luring / surrounded module |
| `S-pepels-2014` | Pepels, Winands and Lanctot, [Real-Time Monte Carlo Tree Search in Ms Pac-Man](https://ieeexplore.ieee.org/document/6731713), IEEE TCIAIG 2014 | abstract read: a path chosen at every turn from many randomised simulations |
| `S-robles-lucas-2009` | Robles and Lucas, [A simple tree search method for playing Ms. Pac-Man](https://ieeexplore.ieee.org/document/5286469), IEEE CIG 2009 | abstract read: a route tree expanded to depth 40, paths scored by hand-coded heuristics |
| `S-thiery-scherrer` | Thiery and Scherrer, [Building controllers for Tetris](https://doi.org/10.3233/ICG-2009-32104), ICGA Journal 2009 | not re-read; used only as an analogy (handcrafted features plus an optimised rule) |
| `S-dossier` | The Pac-Man Dossier ([online](https://pacman.holenet.info/); local copy `pacman.c/pacman-dossier.pdf`) | arcade mechanics; every claim used here was checked against the engine, where several differ |
| `S-pittman-video` | Pittman, ghost grouping tutorial ([video](https://www.youtube.com/watch?v=LL0LefxiTv0)) | **not inspected**; only its description; tagged `[practice]` |
| `S-engine` | `pacman.c/pacman.c`, `pacman_gym/pacman_core.c`, and read-only engine probes | `[engine]` statements |
| `R-death-analysis` | `runs/diagnostics/trajectories.json` (30 games per policy) and `runs/evidence_speedrun_v1.json` | `[repository]` statements |

A wider survey of the field (Rohlfshagen, Liu, Perez-Liebana and Lucas, [Pac-Man Conquers Academia](https://ieeexplore.ieee.org/document/8207594), IEEE Transactions on Games 10(3), 2018) was consulted for orientation only; no statement relies on it. Published results are for Ms. Pac-Man with randomised ghosts; the research text says so and does not transfer their numbers.

## Known issues of the recorded bundles (kept unchanged on purpose)

- **K2's "Hypotheses" section** reaches the curriculum agent of an autonomous bundle and hints at strategies ("when a power pellet is eaten may change how safe the following seconds are"). Its third hypothesis is also misleading for a speedrun: eating a ghost costs no agent step (the freeze is skipped), it shortens the remaining frightened time instead (measured; now in "Time in agent steps"). K3 leaves the section out.
- **K2's programmer lacks Level and scoring** (that all four power pellets must be eaten, their positions), Ghost house and the maze layout, to fit 12,288 tokens; K2's critic lacks Ghost targeting and Maze. K3 gives both roles the complete mechanics.
- **KP's outcome table carries strategy-derived measurements**: `end_safe_tiles` (escape room), `end_isolated_pellets` / `isolated_pellets_start` (stranded pellets, a clearing-order idea) and `dangerous_near_power_pellet` (luring) were designed from the same research as `skillforge/predictive/reference.py`. An autonomous KP agent is therefore pointed at human strategy concepts through the interface. KP3 describes only the plain fields; KP3R describes all of them. The fields still exist at run time in every predictive bundle; only their description differs.

## What was wrong in K0 (and is corrected in K1)

- The API document and the curriculum text said a skill replaces "the pathfinding controller" in every mode. In the PPO-relative modes it replaces a trained policy.
- The PPO curriculum was shown the controller's one-step baseline table and told that "the baseline's mean effect is poor" signals a weakness.
- The evaluation text never said that a pass in the behaviour stage is only the first stage, or that a counterfactual stage and confirmatory seeds follow.
- `state.maze.tunnel_rows` lists seven rows (10, 11, 12, 14, 16, 17, 18) although only row 14 is a tunnel; `state.level.frightened_ticks` was described as if it counted down.
- Common errors (passing ghost records where tiles are needed, calling helpers as methods, `None` results) were not documented.
- Every example used `first_action`, and every candidate did.

The engine and the skill API are unchanged; only the text changed. The old API text is kept at `knowledge/pacman/control/skill_api_k0.md` (SHA-256 pinned in `tests/test_knowledge.py`); the live copy `docs/SKILL_API.md` is the only API document for K1 and K2.

## Files (`knowledge/pacman/`)

| file | content |
|---|---|
| `bundles.toml` | which sections each role receives, per bundle, with a token budget per role |
| `mechanics.md` | engine mechanics, each statement tagged `[engine]` (read from `pacman.c`), `[measured]` (observed by running it) or `[hypothesis]` (untested). Sections: Tags, Level and scoring, Pac-Man movement, Ghost movement and speeds, Ghost targeting, Mode changes and timing, Ghost house, Maze, Differences from the arcade game, Hypotheses (K2 only), and for K3: Maze map (the start layout and the 34 junctions), Time in agent steps (speeds, phases and frightened time in steps; freezes are not steps), What the state does not show |
| `objective.md` | `goal:speedrun`, `goal:score`, `goal:general`: what the policy being improved is rewarded for |
| `evaluation.md` | `common`, `protocol:<p>` and `curriculum:<p>` for p in global, specialist, ppo_relative_v1, ppo_relative_v2 |
| `roles.md` | role titles, goals and backstories for every bundle but K0 |
| `research.md` | human gameplay research for K3R and KP3R, one section per topic, every statement tagged, every section with a `Sources:` line |
| `predictive.md` | the predictive format with the full outcome table (KP, KP3R), the same with the plain outcome table (KP3), and the reply instruction |
| `control/skill_api_k0.md` | the frozen original API text (K0) |

The native engine is the source of truth, not the Pac-Man dossier. Where they differ (no Cruise Elroy, no level-dependent speeds or dot limits, the scatter/chase clock keeps running while ghosts are frightened, no extra life) the text says so. No mechanics file contains a strategy or a hand-written solution; `[hypothesis]` lines are marked as untested.

`tests/test_knowledge.py` checks the mechanics numbers against the engine source and the maze (244 pellets and four power pellets, 300 reachable tiles, 34 junctions, no dead ends, the frightened-duration table, the scatter schedule, scatter corners, speeds). `tests/test_knowledge_levels.py` checks the maze map row by row and the junction list against the running engine, that no pellet lies in the tunnel zone, the research tags and sources, the level structure, and the prompt sizes.

## Who gets what

| role | K1 | K2 adds | K3 adds (over K1) | K3R adds (over K3) |
|---|---|---|---|---|
| curriculum | goal, `curriculum:<protocol>` evaluation summary; the evidence JSON, library history and menu as before (in PPO modes with evidence the controller baseline table is not shown) | level and scoring, movement, speeds, mode timing, differences from the arcade game, hypotheses | level and scoring, movement, speeds, targeting, mode timing, ghost house, time in steps, what the state does not show, differences (no maze map: it chooses a situation and a metric, not a route) | every research section |
| programmer | goal, evaluation guide (common + protocol), the full live API document with syntax fragments | movement, speeds, ghost targeting, mode timing, maze, differences from the arcade game | every mechanics section except Hypotheses, including the maze map | every research section |
| critic | goal, evaluation guide, the API **reference** (no syntax fragments), a rule to label each issue `Measured:` or `Interpretation:` | movement, speeds, mode timing, differences from the arcade game | the same mechanics as the programmer (it must judge the same code) | every research section |

KP3 and KP3R give the curriculum, programmer and critic the same mechanics as K3 and K3R, plus the predictive format (programmer and critic) and the tunable-parameter section (programmer). Revision and repair calls reuse the role's prompt: a revision adds the best previous version, the evaluator report, the version table and evidence examples; a format repair or duplicate notice adds at most a few hundred tokens. No stage outside the three agents reads a bundle (the evaluator is code).

Section lists are in `bundles.toml`; `{protocol}` and `{goal}` are filled from the acceptance mode and the reward weights of the evidence file. Selection is by markdown heading, nothing else: no retrieval, no vector store, no dependency.

## Feedback (every bundle but K0)

`feedback_text_compact` in `skillforge/discovery/evaluator.py` carries the same measurements as the K0 text. It drops the repeated usage note and the duplicate "largest remaining gaps" list, lists FAILED requirements first with value, threshold, shortfall and what each means, and shows PASSED requirements on one line with value and threshold. Held-out requirements still appear as pass/fail only. The workflow labels the critic's text "an opinion; the evaluator's measurements decide". The evaluator is the only authority on acceptance in every bundle.

## Context budget

Sizes are estimated at 3.8 characters per token (measured on Qwen2.5-Coder prompts); they were measured with `diagnostics.knowledge_sizes` (a research script kept only in Git history, see [research/README.md](research/README.md)) for realistic worst-case inputs (the best previous version, the evaluator report, a version table, evidence examples) with the configured reply budget. In recorded runs the estimate was 3 to 5% above the provider's own count (K2 programmer: at most 8,892 estimated, 8,586 counted by Ollama, over 13 calls with Qwen2.5-Coder 7B and Llama 3.1 8B), and replies never used more than 450 of the 2,048 reply tokens.

| bundle | curriculum | programmer | critic | programmer + reply, share of 12,288 | share of 20,480 |
|---|---|---|---|---|---|
| K1 | 2,877 | 7,871 | 6,539 | 81% | 48% |
| K2 | 4,198 | 9,172 | 7,462 | 91% | 55% |
| K3 | 4,918 | 10,581 | 9,249 | 103% | 62% |
| K3R | 6,973 | 12,636 | 11,304 | 119% | 72% |
| KP | 2,877 | 9,382 | 7,615 | 93% | 56% |
| KP3 | 4,918 | 11,995 | 10,228 | 114% | 69% |
| KP3R | 6,973 | 14,147 | 12,380 | 132% | 79% |

The Lab's Discovery › Knowledge and evidence tab shows each bundle's token budget for the configuration you choose.

(Estimated prompt tokens with the speedrun configuration; the reply budget is 2,048. Predictive runs use 1,536, which leaves a little more room.)

K3, K3R, KP3 and KP3R do not fit 12,288 tokens and are not meant to: nothing useful was cut to make them fit. Ollama silently drops the start of a prompt that does not fit `num_ctx`, so a bundle must never be run at a window it overflows. Use **`llm.num_ctx = 20480`** for every arm of a knowledge-level comparison (the largest prompt then fills 79% of the window, under the 85% `context_tight` mark), and keep it the same across arms so the window is not a confound. Qwen2.5-Coder 7B and Llama 3.1 8B both accept 32K tokens. Estimated extra memory for the key-value cache at 20,480 tokens (fp16): about 1.2 GB for Qwen2.5-Coder 7B (28 layers, 4 KV heads of 128) and about 2.7 GB for Llama 3.1 8B (32 layers, 8 KV heads); check `ollama ps` after loading. The runs record the sizes:

- `run.json` and `knowledge.json` in the run directory: bundle name, protocol and goal, per role the included sections with source, characters, estimated tokens and SHA-256, a bundle hash, and sections over their `budget_tokens`.
- `llm_calls.json`: `prompt_chars` and `est_prompt_tokens` for every call (the provider's own `prompt_tokens` stay there too).
- `result.json`: per role `max_prompt_chars`, `max_est_prompt_tokens`, `context_tight` (prompt plus reply over 85% of the window).

## Pilot (K0, K1, K2; prepared)

Qwen2.5-Coder 7B for all three agents, the frozen speedrun protocol and references, the same evidence file, critic on, `screen_only` (no confirmatory seed is spent), three seeds, two modes: the curriculum chooses among the scheduled objectives, or the fixed ghost-avoidance objective `configs/objectives/avoid_ghost_flee.json`. 18 runs in an interleaved order with a fixed shuffle.

```powershell
$env:PYTHONPATH='.'
.\.venv\Scripts\python.exe -m diagnostics.knowledge_pilot --dry-run
.\.venv\Scripts\python.exe -m diagnostics.knowledge_pilot --modes flee --seeds 1     # a first, small look (3 runs)
.\.venv\Scripts\python.exe -m diagnostics.knowledge_pilot                           # all 18
.\.venv\Scripts\python.exe -m diagnostics.compare_knowledge runs/exp_knowledge --out runs/diagnostics/compare_knowledge.json
```

`compare_knowledge` reports per arm: structural validity, runtime reliability, distinct behaviours, helper usage (including the share using `first_action`), timing-field use, objectives chosen, critic accuracy (issues that name a passing requirement, numbers that are not in the report, API names that do not exist, share of `Measured:`/`Interpretation:` prefixes), and the best development counterfactual net-benefit lower bound. Three seeds cannot separate small differences; read the table as descriptive.

A single run: `python -m skillforge.discovery run --config configs/discovery_ppo_speedrun.toml --set discovery.knowledge=K2 ...`.

## Comparing knowledge levels (prepared, not started)

`python -m diagnostics.knowledge_pilot --design levels` runs K1 (API only), K3 (complete mechanics) and K3R (mechanics and research) with everything else as in the pilot, at `llm.num_ctx = 20480` for every arm, into `runs/exp_knowledge_levels`. Each arm passes `discovery.require_input_class` with the class it must have (K1 and K3 with the curriculum: `autonomous`; K3R with the curriculum: `research_guided`; the fixed objective adds `human_objective`), so a mislabelled arm is refused before it runs. 3 bundles x 2 modes x 3 seeds = 18 runs; `--dry-run` prints them.

| comparison | isolates | arms |
|---|---|---|
| K3 vs K1 | verified mechanics | autonomous curriculum; fixed objective |
| K3R vs K3 | human research text | the same two modes |
| curriculum vs fixed objective, within a bundle | a human objective | the two modes |
| K3 vs K2 (optional) | complete instead of partial mechanics, at the same window | add `--bundles K2` (K2 then also runs at 20,480) |
| catalogue | human objectives beyond flee | `--set discovery.objective_policy=catalogue --set discovery.max_objectives=5` with K3 and with K3R; class `human_objective` or `human_objective_research_guided` |
| KP vs KP3 vs KP3R | the same steps for predictive capabilities | `configs/discovery_predictive.toml` with `--set discovery.knowledge=<bundle> --set llm.num_ctx=20480` |

Read K3R against K3, never against K1: K3R adds only research. Three seeds remain a screening design; a difference seen there is a reason for more seeds, not a result.

## Adding another game

Create `knowledge/<game>/` with the same file names (`bundles.toml`, `roles.md`, `objective.md`, `evaluation.md`, `mechanics.md`), point `discovery.knowledge_dir` at it, and keep the API document of that game where `API_PATH` in `skillforge/discovery/knowledge.py` points. The loader reads section names from `bundles.toml` and knows nothing about Pac-Man. The prompt builders in `agents.py` still contain Pac-Man's menu of situations and metrics; a second game needs its own.

## Limits

- K1 changes several things at once (API text, evaluation guide, role text, feedback format). The pilot shows whether the package helps, not which part does.
- Token counts are estimates from one model family.
- Without an evidence file in the PPO-relative modes the goal falls back to `general`.
- Three seeds per arm are a screening design.
- Remaining knowledge gaps: no measured fidelity for forecasting ghost positions from the visible state (docs/research/ADVANCED_GAMEPLAY_RESEARCH.md E0.1); no check of arcade "safe spots" in this maze; the speedrun value of eating ghosts, of waiting for reversals and of grouping is unmeasured, so the research text marks them `[hypothesis]`; the Pittman video and the Dossier text were not read for this work.
- The objective menu has 4 one-step metrics and 4 situations (9 valid pairs). Several catalogue capabilities (margin escape, escape routes, tunnel use, timed holds, baiting) share one pair, `danger_near/danger_distance_gain`, so the duplicate rule lets only one of them run per library; their real difference has to show in the counterfactual stage. A metric for them would be an evaluator change and was not made.
