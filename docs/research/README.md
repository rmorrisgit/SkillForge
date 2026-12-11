# Research history

These reports record the experiments SkillForge was developed with. They describe past results on one developer's workspace. They are not instructions for the current application: [../../README.md](../../README.md) and [../../GETTING_STARTED.md](../../GETTING_STARTED.md) are. Methodology that is still in force lives in the main docs, for example [../METHODOLOGY.md](../METHODOLOGY.md), [../PPO_RELATIVE.md](../PPO_RELATIVE.md) and [../EVALUATION_INTEGRITY.md](../EVALUATION_INTEGRITY.md).

The trained models, run folders, replays, saved configurations and campaign scripts these reports refer to are not in the repository:
- Run folders (`runs/...`) were local research data and were never committed.
- The bundled example models and replays, the saved experiment configurations (`configs/experiments/`), the Stage 1 to 3 and campaign discovery configurations, and the research-campaign scripts in `diagnostics/` were removed when the repository was prepared for a fresh team start. They remain in Git history: the last commit that contains them is `c944b46` on `skillforge-expansion`. For example, `git show c944b46:diagnostics/stage2_run.py` prints one of them.
- Commands in these reports that name such a script (`python -m diagnostics.<name>`) therefore no longer run from a fresh checkout.

The reports used to live directly in `docs/`. Code, documentation and configuration comments point to `docs/research/<NAME>.md`. A few hashed discovery inputs still cite the old path `docs/<NAME>.md`, and were deliberately not edited, because their bytes feed objective signatures, bundle hashes and frozen protocols:
- the objective catalogues in `configs/objectives/` (their `rationale` and `references` fields);
- `knowledge/pacman/research.md`;
- comments in `configs/discovery_ppo_speedrun.toml`.

| Report | What it records |
|---|---|
| [FEASIBILITY_RESULTS.md](FEASIBILITY_RESULTS.md) | Phases 1 to 3 of the discovery feasibility study (corrected by [../EVALUATION_INTEGRITY.md](../EVALUATION_INTEGRITY.md)) |
| [ARCHITECTURE_REVIEW.md](ARCHITECTURE_REVIEW.md) | Literature and architecture review behind [../ARCHITECTURE.md](../ARCHITECTURE.md) |
| [EXPERIMENTS_SPEEDRUN.md](EXPERIMENTS_SPEEDRUN.md) | The pre-registered speedrun discovery experiments: reference-selection rule, matrix, commands and runtimes |
| [RESEARCH_ROADMAP.md](RESEARCH_ROADMAP.md) | The discovery (D) and selection (S) research problems and the experiment plan |
| [CAPABILITY_SELECTION_DESIGN.md](CAPABILITY_SELECTION_DESIGN.md) | Review and design of capability selection by Hybrid PPO |
| [HYBRID_POSITIVE_CONTROL_RESULTS.md](HYBRID_POSITIVE_CONTROL_RESULTS.md) | Matched standard and hybrid PPO positive-control runs, with [figures](figures/hybrid_positive_control/) |
| [ADVANCED_GAMEPLAY_RESEARCH.md](ADVANCED_GAMEPLAY_RESEARCH.md) | Human-informed gameplay research and the design of the strategic objectives and human-reference capabilities |
| [ADVANCED_CAPABILITY_FEASIBILITY.md](ADVANCED_CAPABILITY_FEASIBILITY.md) | Probes of advanced capabilities that led to native snapshots and simulated lookahead |
| [PREDICTIVE_HEADROOM.md](PREDICTIVE_HEADROOM.md) | The predictive headroom study, snapshot layers and the generic forward model |
| [STAGE1_AND_CAMPAIGN.md](STAGE1_AND_CAMPAIGN.md) | The Stage 1 controlled experiment of multi-step Hybrid PPO and the foundational discovery campaign |
| [STAGE2_STAGE3_OVERNIGHT.md](STAGE2_STAGE3_OVERNIGHT.md) | The Stage 2 and Stage 3 overnight discovery and training runs |

## Findings from the first research phase

These results were measured before the discovery work. They are recorded here, not re-validated.

- **The observation mattered most.** With the same PPO settings at 1M steps (3 seeds each), vector features scored 1531 against 530 for raw observations, and features_v2 raised the first-level pellet fraction from .52 to .83.
- **The default PPO settings (entropy coefficient 0.05) were the most stable tested.** Lower entropy collapsed, a KL limit froze learning, 10 epochs per update gave no wall-clock gain, and gamma 0.995 was neutral.
- **A life-loss penalty of 250 did not reduce deaths.** Most deaths were to a chasing ghost about one tile away; at the final death a mean of 40 pellets remained.
- **With 3M steps the score objective reached a .87 pellet fraction** and cleared level 1 in 1 of 30 sampled episodes; 4 of about 78,000 training episodes cleared a level.
