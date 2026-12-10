# What the policy is being improved for (K1 knowledge)

One section is chosen from the reward of the policy being improved (`{goal}` in `bundles.toml`).

## goal:speedrun
**Goal: clear the first level quickly.** The policy being improved is trained to eat all 244 pellets (240 dots and 4 power pellets) before its three lives are gone, in as few steps as possible. Its reward is +10 per pellet, +1000 per level cleared and -0.5 per step; it gets nothing for game score, ghosts eaten or fruit. [engine]

What that means for a skill: a life lost ends progress and costs time, and every pellet eaten counts, so the two things that matter directly are surviving and collecting pellets. Points, eating ghosts and fruit are not in the reward; whether eating ghosts helps indirectly (safety, time) is untested. Evidence about this policy's measured weaknesses (deaths, where they happen, pellets left, completion) comes with the task.

A skill is judged from identical game states against what the policy itself would have done: lives lost first, then pellets eaten. A skill that earns points or eats ghosts but saves no lives and no pellets is not an improvement.

## goal:score
**Goal: a high game score.** The policy being improved is trained on game points (dots 10, power pellets 50, frightened ghosts 200 to 1600 in a chain, fruit). Eating frightened ghosts and fruit therefore counts directly, together with surviving long enough to keep scoring. Evidence about this policy's measured weaknesses comes with the task.

## goal:general
**Goal: better play than the baseline.** In this evaluation a skill is compared with a handcrafted pathfinding controller. The objective's metric is a one-step measurement of what an action does; the evaluation guide explains how the skill's effect on the game is then judged. The longer-term aim of the project is skills that improve a learned policy: surviving longer, clearing levels and clearing them quickly.
