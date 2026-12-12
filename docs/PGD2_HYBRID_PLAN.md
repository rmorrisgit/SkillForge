# PGD-2: from planner evidence to pretrained Hybrid PPO (plan, no training run yet)

Status: planning document. Nothing here trains a policy. Every number is from the files named; see `runs/planner_contrast/replicate_*`, `runs/pgd2/`.

## 1. What the evidence supports

| Question | Result | Source |
|---|---|---|
| Does a persistent intervention near ghosts help PPO? | Yes. Escape, pooled n=188 held-out states (57 without frightened ghosts): the planner in control for 20 steps changes the 240-step discounted return by +26.9 under speedrun (95% bounds +14, +42) and +108 under safe_speedrun; 40 steps gives +38.4 / +131. Gains rise with duration. | `runs/planner_contrast/replicate_pooled.json` |
| Is it a directional hold? | For at most 10 steps yes (hold ≈ planner: planner minus hold is -5.0 at 5 steps, -0.8 at 10). From 20 steps the sequence matters: +11.5 [1, 23] at 20 and +26.7 [14, 41] at 40 steps under speedrun. | same |
| Is it privileged RNG knowledge? | No sign of it in escape: states without frightened ghosts show gains as large as the others (20-step speedrun gain +29.2 [7, 55] vs +25.9). | same |
| Does later-level collection replicate? | No. Pooled n=86: 20-step gain +10.4 [2, 20] but not monotone in duration; without frightened ghosts +0.5 [-12, 13]; a held direction hurts; the existing `danger_avoid` capability costs -32.8 [-46, -21]. | same |
| Single-step capability? | One planner step is worth +13.1 under speedrun but the PPO policy takes over at once; the gain grows with duration. The evidence favours persistent execution, with state-dependent termination. | same |

## 2. Pretrained Hybrid PPO: design

### 2.1 Preserve primitive behaviour: `diagnostics/hybrid_warmstart.py`
`train.init_model` loads policy weights with `load_state_dict`, so a primitive policy cannot warm-start a hybrid run (action head width 5 vs 5+N). The tool writes a model whose only change is N extra action rows (weight 0, bias c).
Measured on `runs/bcft_d1h64_combined_s1` widened to Discrete(7), 500 states the policy visits:
- primitive probabilities with capabilities masked differ by at most 1.2e-7; the greedy action is identical; the value head output is identical (difference 0);
- with `--init-prob 0.02` each available capability gets 3.2% mean probability (bias 0.19); the greedy action is a capability in 0.6% of states;
- observation space is identical to the hybrid environment's (checked against `make_env` with `hybrid.manifest`); N must equal the manifest's number of capabilities.

### 2.2 Capability selection belongs to PPO
The agent chooses between 5 primitives and N capabilities each decision; availability is masked by the capability itself (returns an action or None). Nothing rewards selecting a capability. The planner is not in the loop: the final agent uses only the policy network and the manifest's capabilities. Evaluate it with the planner absent (it is absent by construction) and report an ablation with capability actions masked.

### 2.3 Execution
Multi-step: `hybrid.max_option_steps = 20` (option semantics, `skillforge/skills/options.py`: the capability decides before every step; a None, a masked action, a lost life or a cleared level ends it). Single-step control: `max_option_steps = 1`.

## 3. Short experiments (priority order)

Each arm: 3 seeds, 200k primitive steps (checkpoints every 50k), reward `profile_combined` unless stated, `mask.mode = stationary`, curriculum on (close calls and later levels), same evaluation suites and seeds as the existing hybrid runs (`runs/hybrid_eval_ledger.json`). Start every arm from the same pretrained weights (`bcft_200k`).

| Arm | Policy | Capabilities | Execution | Tests |
|---|---|---|---|---|
| A | pretrained PPO | none | n/a | continued training baseline |
| B | pretrained Hybrid, widened head | none (N=1 with capability always unavailable) | n/a | the widening itself changes nothing |
| C | pretrained Hybrid | best screened escape capability | 20-step option | capability value on top of pretraining |
| D | pretrained Hybrid | same | single step | duration vs one step |
| E | pretrained Hybrid | `keep_direction` control capability (to be written: keep the current heading while it is legal and no dangerous ghost is nearer than before; observable state only, no escape logic) | 20-step option | persistence without escape logic |
| F | scratch Hybrid | same as C | 20-step option | pretraining vs capability |

Metrics: maximum level reached, mean levels cleared, completion by level, steps to first death, lives remaining at level end, clear efficiency (steps per level), capability selection rate and duration, ablation (capabilities masked at evaluation), demonstration cost (planner decisions used for BC), seed spread, wall-clock. Report gameplay outcomes and aggregate reward as separate columns; an arm that raises reward while lowering levels cleared is rejected.

Go / no-go: C and D need a screened capability (section 4) before they are worth the compute. Without one, run A and B only to confirm the widened head is neutral.

## 4. Gate before any Hybrid training
The capability must be USEFUL in `runs/pgd2/screen_9921_main/analysis.txt` (usable on at least 10% of escape states; speedrun, safe_speedrun and profile_combined gains with lower bound above 0; first-death change upper bound at most +0.05; pellets lower bound at least -1; no loss in levels cleared) and must not be matched by the directional hold of the same duration.
