# PPO-relative discovery (protocol `ppo_relative` v1)

The research objective is to improve a learned policy with autonomously discovered skills, not to beat the handcrafted pathfinding controller. This
protocol therefore measures a skill against a **frozen trained checkpoint**, from the states that checkpoint actually reaches, with that same
checkpoint playing on after the skill. The `global` and `specialist` protocols are unchanged and remain independent baselines
([METHODOLOGY.md](METHODOLOGY.md)). Commands: `configs/discovery_ppo_relative.toml`.

## 1. Evidence behind the design (investigation, exploratory)

30 to 40 matched games per policy (`diagnostics/`, `runs/evidence_ppo_v1.json`): the two reference checkpoints die 3.8 to 4.1 times per 1000 steps
against 1.25 for the controller, first die after about 130 to 180 steps (controller 384), eat pellets at nearly the same rate (286 to 294 against
308 per 1000 steps), and move onto tiles the controller treats as dangerous 2.6 to 3.8% of the time (controller 0.6%). They eat ghosts as often as or more
often than the controller, so ghost chasing is not a capability they lack. A controller takeover for 20 steps changes the reference's later
survival only slightly, and a skill's value depended on which checkpoint it was measured against, which is why references are pinned, several
are used, and the frozen controller-based protocol cannot stand in for this one.

## 2. References (`skillforge/discovery/reference.py`)

`evaluation.ppo_relative.references = [{name, run, checkpoint?, sha256?}, ...]`. The first is primary. PPO and MaskablePPO checkpoints both load, each with the
environment of its own run (features, mask mode). `python -m skillforge.discovery references` prints, per checkpoint: algorithm, mask mode, reward objective,
training seed, run directory, model-file sha256 (pin it as `sha256`; a mismatch stops the evaluation), config sha256, training and evaluation hashes. Every
report carries this provenance (`protocol.references`) and so does every registered skill (`record.acceptance.references`).

## 3. Protocol v1 (requirements fixed before any confirmatory run)

Stages, in order; a later stage runs only when the earlier ones passed:

1. `structural` (unchanged).
2. `dev` behaviour (unchanged: reliability, legality, determinism, cost, evidence, coverage, effect, margin over random, success fraction).
3. `dev_pcf`: development pool (seed 9001), one per reference.
4. `heldout` behaviour (unchanged).
5. `heldout_pcf:<k>:`: one confirmatory pool per seed in `confirm_seeds` (9301, 9302), per reference. **Every pool must pass every requirement.**

There is no controller-based gameplay stage. A candidate is accepted only when every requirement of every stage passed; no LLM output enters any of them.

**Pools.** Per reference: `pool_states` = 1500 branch points taken every 15 steps from games that reference plays with deterministic actions after a seeded
0 to 30 step no-op start (about 35 separate games). A different seed per pool and per reference; no state occurs in two pools. Each branch point stores the
action prefix that reproduces it; every replay is checked against the stored state (`replay_integrity`).

**Branch.** From the identical state: (a) the skill acts for up to 20 steps while it is applicable (the policy acts when it is not), then the policy plays on to
240 steps; (b) the policy plays alone; (c) a seeded random legal action sequence of the same length, then the policy. Outcomes at 20, 60, 120 and 240 steps:
life lost, score, pellets, power pellets, ghosts eaten, objective progress. One-sided 95% bootstrap bounds resample whole games.

**Requirements per pool**, primary reference (thresholds `acceptance.ppo_relative`; the numbers are those of specialist protocol v1 and were not tuned on PPO data):

| requirement | rule |
|---|---|
| `replay_integrity` | no replayed state differs from its stored state |
| `sample_size` | at least 60 compared states (first action differs from the policy's) from at least 12 games |
| `net_benefit` | (share better) minus (share worse) at least 0.10, lower bound at least 0 |
| `score_advantage` | lower bound of the mean point gain at least 0 |
| `no_catastrophic_downside` | extra lives lost per state: upper bound at most 0.10; share of states where only the skill branch lost a life at most 0.20 |
| `no_short_term_trap` | net benefit at no checkpoint below -0.10 |
| `beats_random_reference` | net benefit against the random sequence at least 0 |
| `distinct_from_controller` | at least 10% of applications differ from the policy's own action (the name is kept from the specialist protocol; here it means the reference policy) |
| `dev_pcf:novel_vs_library` | at most 0.95 action agreement with an accepted library skill on common development states |

Each secondary reference: `no_harm_<name>`: net benefit at least 0 and extra-death upper bound at most 0.10 (a skill must not help one checkpoint at the expense of another).

**Evidence level.** `confirmatory` only if no confirmatory seed is in `evaluation.inspected_seeds` and no other candidate has used it (`runs/seed_ledger.json`, written
when a candidate reaches the confirmatory stage). Otherwise `exploratory`, and the library refuses to register it. `confirm_seeds` must be at least two distinct
fresh seeds; a config that breaks this does not load.

**Not covered.** The counterfactual horizon is 240 steps. Hybrid training changes the policy, so the references are a proxy for the learner, not the learner.
The first test of the protocol is a hybrid-PPO pilot ([HYBRID_PILOT.md](HYBRID_PILOT.md)); until then nothing here is evidence that a skill helps PPO training.

## 4. Trajectory-grounded curriculum (`skillforge/discovery/weakness.py`)

`python -m skillforge.discovery evidence --config configs/discovery_ppo_relative.toml --out runs/evidence_ppo_v1.json` plays matched games (same seeded starts) with every
reference and with the controller, and measures what a controller takeover for 20 steps changes from the primary reference's own states. The file holds, per policy:
survival, first-death time, deaths, pellets, power pellets and ghosts per 1000 steps, dangerous-action share, agreement with the controller, death circumstances
(frightened ghost present, power pellet left, ghost within 2 tiles, whether the action differed from the controller's); per situation: its share of states, the
reference's death rate, and the takeover's effect on deaths and net benefit with game-level bounds; contrastive examples; and a ranked objective list.

Ranking (heuristic, deterministic, never an acceptance input): `score = exposure(situation) * (outcome_gap(metric) + headroom(situation))` where the gap compares the
reference with the controller on the outcome the metric stands for (deaths, pellets, ghosts eaten, power pellets) and headroom is the fall in the reference's death
rate plus the net benefit under a takeover, both floored at 0. A metric whose outcome the reference already beats the controller on gets no gap.

`discovery.evidence = <file>` gives the curriculum agent the compact evidence. `discovery.objective_policy = "evidence"` also restricts it to the top
`explore_top_k` pairs whose attempts are below `max_attempts_per_signature`, with `score / (1 + attempts)` ordering, so a pair that keeps failing sinks and the next
is tried; a reply outside the scheduled pairs is re-asked. `"free"` leaves the choice open and only suggests pairs.

## 5. Programmer guidance and behavioural diversity

With evidence configured each programmer proposal receives `discovery.evidence_examples` contrastive examples: matched states, what the learned policy chose, what the controller
would choose, and the later outcomes of both, half where the alternative decision helped and half where it hurt. They are measurements, not strategies. A different seeded subset
per proposal gives different proposals different evidence. After each round the feedback lists the behaviours already evaluated (distinct fingerprints, how often each acted
and which actions it chose) so a revision has to decide something different. The earlier fingerprint notice for identical behaviour stays.

## 6. Experimental controls

* `discovery.critic_mode = "none"`: the critic is never called; revisions see the evaluator report only. The evaluator decides in both modes.
* Seed ledger (`evaluation.seed_ledger`, default `runs/seed_ledger.json`): persistent record of which candidate used which confirmatory or replication seed. Seed 808 and the
  probe and diagnostic seeds are in `evaluation.inspected_seeds`; the specialist baseline now confirms on 8101.
* `python -m skillforge.discovery replicate SKILL --objective-file F --seeds ...`: runs the counterfactual requirements of the configured protocol on independent fresh pools
  and refuses seeds that were inspected or are in the ledger.
* `python -m skillforge.discovery protocol --out` freezes `[acceptance]`, `[evaluation]` and the evaluator version (hash `protocol_hash`); `run` and `evaluate` accept `--protocol`.
* The ghost-chasing candidate from the specialist pilot is a diagnostic artifact (`runs/diagnostics/accepted_pilot_candidate.py`, with a NOTE). It is not in any library.

## 7. Protocol v2: speedrun-aligned outcome (`evaluation.ppo_relative.outcome = "reward"`)

**Why.** Protocol v1 decides better or worse from game score and the objective's own progress measure (ghosts eaten for a ghost-chasing skill). A speedrun policy's reward is 10 per pellet,
1000 per level and -0.5 per step; it gives no points for score or ghosts. A ghost-chasing candidate passed v1 screening against the speedrun primary and both secondaries (net benefit +0.34,
lower bound +0.18) while eating 0.5 fewer pellets per state (lower bound -6.5) and saving no lives; forced into whole games it lowered pellets per game from 230 to 204 and the speedrun return
from 1,904 to 1,647 (60 matched games). v1 accepted a skill the reference's own reward does not value.

**What changes (and nothing else).**

| | v1 (`outcome = "objective"`) | v2 (`outcome = "reward"`) |
|---|---|---|
| a state is better or worse by | a life lost or saved first, then the objective's progress (ghosts eaten, pellets, distance) or game score | a life lost or saved first, then pellets eaten (a band of 3 pellets counts as no difference); score and ghosts never count |
| score requirement | `score_advantage`: lower bound of the mean point gain at least 0 | removed |
| pellet requirement | none | `pellet_advantage`: lower bound of the mean pellets eaten more than the policy alone at least `min_pellet_advantage_lb` = 0.0 (10 reward points per pellet) |
| all other requirements, thresholds, pools, references, horizon, bootstrap | | identical |

The number of requirements is unchanged (one replaced). No threshold was loosened. The protocol hash differs between v1 and v2 (the outcome is part of the evaluation settings), and `report.protocol.ppo_relative_protocol`
says `"1"` or `"2"`. The agents are told in the evaluator note that points and ghosts do not make a skill better.

**What it still does not measure.** Completion and clear time cannot appear in a 240-step branch (a level takes 800 to 1100 steps); a skill that saves lives helps completion only through survival, so
the lives it saves are the evidence. The whole-game check (`diagnostics/whole_game.py`) and the hybrid pilot measure completion directly. If a validated skill improves v2 metrics but not the whole-game
completion, that is a finding about the protocol, not a reason to relax it.

**Reporting added to v1 as well (no requirement).** The report lists the pellet change per state with its game-level bound and notes that the speedrun reward changes by 10 per pellet.


## 8. Protocol 3: evaluation-integrity options

Protocols 1 and 2 are frozen and unchanged. Protocol 3 is protocol 2 (or 1) plus any of these options in `[evaluation.ppo_relative]`, each defaulting to the old behaviour and left out of the protocol hash while at its default (`config.ADDITIVE_PPO_DEFAULTS`); a non-default value makes `ppo_relative_protocol` "3" in reports and gives a new protocol hash that must be frozen on its own (docs/EVALUATION_INTEGRITY.md has the evidence):

| option | default | effect |
|---|---|---|
| `start_random_steps` | 0 | a seeded number (0..k) of random legal actions after the no-op prefix, so games depend on the seed (without it at most `noop_max + 1` distinct games exist and pools of different seeds share 81 to 85% of their observations) |
| `pellet_accounting` | `"legacy"` | `"reward_wrapper"` counts pellets exactly like the PPO reward wrapper (`dots_eaten` delta plus 244 per level), which includes the pellet that clears a level |
| `outside_branches` | 0 | branches up to N states outside the declared situation where the skill is usable and differs from the policy (reported as `summary["outside"]["summary"]`); the availability counts outside the situation are always reported |
| `outside_min_net_benefit_lb` | none | with `outside_branches > 0`, the requirement `no_harm_outside_situation`: the outside net-benefit lower bound at least this value (an explicit choice; there is no default) |

Confirmation seeds must be fresh for protocol 3 as for the others, and protocol-3 and protocol-2 results are never pooled.
