# How candidates are judged (K1 knowledge)

Written for the agents. `{protocol}` in `bundles.toml` selects the matching `protocol:` and `curriculum:` section: `global`, `specialist`, `ppo_relative_v1` or `ppo_relative_v2`.

## common
**What decides.** The evaluator is deterministic code and the only authority on acceptance. Nobody's opinion (yours or the critic's) changes a verdict. A pass is evidence about the situations that were tested; it does not prove that the skill will improve a policy that learns when to select it.

**Stages** (a failure stops the candidate):
1. *Structural*: only the documented language and names. Structural issues are language problems, not behaviour problems.
2. *Behaviour* (development states): the skill runs without errors, returns only legal actions, is deterministic, applies in enough of the declared situation (coverage), and its action improves the objective's metric (effect, margin over a random legal action, success fraction). A runtime error means a helper call failed: name the call and fix the argument. The metric measures what one action does in the maze; it is not game success.
3. *Counterfactual* (development): from identical game states the skill acts for a short run of consecutive steps wherever it applies, play then continues with the reference, and the outcome is compared with the reference alone. This is the stage that shows whether the skill helps the game.
4. *Held-out and confirmatory*: the same kinds of checks on states and games you never see, on separate random seeds. You are told only PASS or FAIL for them, never the numbers, so they cannot be fitted.

**Reading a report.** Each line is PASS or FAIL with the measured value and the required value. Fix the FAIL lines and keep what PASSes working; breaking a passing requirement is a regression. Numbers in the report are measured by the evaluator. Anything else, including critic advice, is interpretation and may be wrong.

**Better, worse, no clear difference.** For each compared state the evaluator labels the skill's outcome better, worse or no clear difference against the reference from the same state: losing a life the reference kept (or keeping one it lost) decides first; otherwise the protocol's own measure decides, and small differences count as none. *Net benefit* = share better minus share worse. A *lower bound* is a one-sided 95% bound obtained by resampling whole games (states of one game are correlated): when the mean passes but the lower bound does not, the evidence is not strong enough yet, and `n/a` means the states came from fewer than 3 games. *Extra deaths* are lives lost in the skill's branch minus lives lost in the reference's, with an upper bound.

**Activation versus selection.** In the evaluation the skill acts for up to 20 consecutive steps wherever it returns an action; this stands in for a policy that keeps choosing it. In a hybrid agent a policy picks, at every step, one of the 5 primitive actions or one of the skills that are available. A skill is available exactly where it returns an action and plays one primitive step. `None` therefore means "not available here".

## protocol:global
**This evaluation (global).** The reference is the handcrafted pathfinding controller (it walks to the nearest dot or power pellet and never steps onto a tile within Manhattan distance 2 of a chasing or scattering ghost). After the behaviour stage whole games are played from the same seeded starts twice: the skill acting wherever it applies with the controller elsewhere, and the controller alone. The skill must not be worse than the controller on survival, deaths per 1000 steps, game score, pellets, first-level completion, game-over rate and standing still, and it must actually act (skill usage). These are non-inferiority checks, not proof of benefit. Held-out games repeat them on other starts.

## protocol:specialist
**This evaluation (specialist).** The reference is the handcrafted pathfinding controller. After the behaviour stage the counterfactual stage judges the skill only in the states where it acts, from identical states, against the controller: `net_benefit`, `score_advantage`, `no_catastrophic_downside` (extra deaths), `no_short_term_trap` (no checkpoint much worse), `beats_random_reference`, `distinct_from_controller` (the skill's first action differs from the controller's) and `sample_size`. Better or worse uses game score and the objective's own progress measure. Whole-game play is only a catastrophe floor. A confirmatory pool, used once per candidate, decides last.

## protocol:ppo_relative_v1
**This evaluation (PPO-relative, protocol 1).** The reference is a frozen, trained PPO policy; several checkpoints are used, the first is primary and the others must not be harmed (`no_harm_<name>`). Branch points come from games that policy plays. From the same state the skill acts for up to 20 steps and the policy plays on to 240 steps, compared with the policy alone. Better or worse uses game score and the objective's own progress measure (for example ghosts eaten). Requirements: `sample_size`, `net_benefit`, `score_advantage`, `no_catastrophic_downside`, `no_short_term_trap`, `beats_random_reference` and `distinct_from_controller` (the skill's first action differs from the policy's own). Every confirmatory pool must pass, and each candidate gets its own fresh pools.

## protocol:ppo_relative_v2
**This evaluation (PPO-relative, protocol 2: survival, then pellets).** Same references, branch points and branches as protocol 1, but "better" is what a speedrun values: a life lost or kept decides first, then pellets eaten (3 pellets or fewer count as no difference). Game score, ghosts eaten and fruit never make a skill better, so a skill that only earns points fails `net_benefit` and `pellet_advantage`. Requirements: `sample_size`, `net_benefit`, `pellet_advantage` (lower bound of the pellets the skill eats beyond the policy alone, at least 0), `no_catastrophic_downside`, `no_short_term_trap`, `beats_random_reference`, `distinct_from_controller` (differs from the policy's own action) and `no_harm_<name>` for each other reference policy. Every confirmatory pool must pass, and each candidate gets its own fresh pools.

## curriculum:global
An objective is a situation, a metric from the menu and thresholds. A skill passes the behaviour stage when its action improves the metric in that situation (`min_effect`, `min_coverage`); it is then compared with the pathfinding controller in whole games. Choose objectives where better play would matter, not objectives whose metric is merely easy to move.

## curriculum:specialist
An objective is a situation, a metric from the menu and thresholds. A skill passes the behaviour stage when its action improves the metric in that situation (`min_effect`, `min_coverage`); it is then compared with the pathfinding controller from identical game states (lives lost, score and the metric's own progress). Choose objectives where better play would matter, not objectives whose metric is merely easy to move.

## curriculum:ppo_relative_v1
An objective is a situation, a metric from the menu and thresholds. A skill passes the behaviour stage when its action improves the metric in that situation; it is then compared with a frozen trained PPO policy from identical game states, by game score and the metric's own progress, and it must not harm the other reference policies. The metric only measures what one action does in the maze; passing it is not the same as helping the policy.

## curriculum:ppo_relative_v2
An objective is a situation, a metric from the menu and thresholds. A skill passes the behaviour stage when its action improves the metric in that situation; it is then compared with a frozen trained PPO policy from identical game states, by lives lost first and then pellets eaten, and it must not harm the other reference policies. Game score and ghosts do not count. The metric only measures what one action does in the maze; passing it is not the same as helping the policy, so choose objectives from the policy's measured weaknesses.
