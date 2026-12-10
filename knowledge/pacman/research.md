# Human gameplay research (research-guided bundles only)

This file holds HUMAN strategy knowledge, summarised from docs/ADVANCED_GAMEPLAY_RESEARCH.md and the sources listed there. A bundle that includes
any section of it makes a run "research_guided" (skillforge.discovery.knowledge): fully autonomous runs never see this text. Each section names its
sources on a line that starts with "Sources:"; the ids are recorded as the run's knowledge_sources (docs/KNOWLEDGE.md lists what each id is).
It states principles, never code or a complete method; how to turn a principle into a skill is left to the agents.

## Research: evidence tags
[published] read in a paper or its abstract. [practice] expert-player practice; the source was not inspected directly. [engine] checked in this
game's source. [repository] measured in this repository's recorded games. [hypothesis] proposed, not tested here. Published results are for
Ms. Pac-Man (randomised ghosts) or other games; they suggest what may matter here, they do not predict results in this deterministic engine.
Sources: S-engine

## Research: escape by time margin
- [published] Strong rule-based Pac-Man agents combine retreating from nearby ghosts with continued pellet collection rather than treating
  them as separate behaviours (modules acting together worked better than one module at a time).
- [hypothesis] Distance alone can mislead: what decides a capture is whether a ghost can reach a tile before Pac-Man does. Comparing arrival
  times (maze distance times ticks per tile) for the tiles around Pac-Man shows which escape routes remain open.
- [engine] A chasing ghost is faster than Pac-Man on dotted corridors and slightly slower on cleared ones, and a ghost never reverses by choice, so
  a route that needs a ghost to turn back is longer for it than its maze distance.
Sources: S-szita-2007, S-engine

## Research: escape routes and junctions
- [published] Evolved Ms. Pac-Man agents developed, without being told to, a separate behaviour for being nearly surrounded at a junction, which
  leads either to safety or toward a power pellet; it beat a human-designed split into "threat" and "edible" behaviours.
- [engine] This maze has no dead ends but long junction-free corridors (see Maze map). Inside such a corridor the only choices are forward and
  back; a corridor whose two ends a ghost can reach first is a trap even when no ghost is close yet.
- [hypothesis] Counting how many distinct routes stay open after a move is a better danger signal than the distance to the nearest ghost.
Sources: S-schrum-2016, S-engine

## Research: anticipating ghost targets
- [engine] Outside frightened mode ghost movement is deterministic and follows the targeting rules (see Ghost targeting); a ghost commits to
  its next turn one tile in advance.
- [practice] Expert players exploit these rules to steer ghosts.
- [engine] A change of Pac-Man's heading moves Pinky's and Inky's targets at once; a ghost that has already committed to its next turn reacts
  one tile later.
- [hypothesis] Whether a skill can use these rules in this engine (rather than general caution) has not been measured.
Sources: S-dossier, S-pittman-video, S-engine

## Research: scheduled reversals and waiting
- [engine] Every change between scatter and chase, and every power pellet, reverses all chasing and scattering ghosts at their next tile. The
  changes happen at fixed times on the clock (`state.time.phase_ticks_left` is exact).
- [practice] Expert players use the known reversal times: they hold a safe position or route while ghosts approach and let the scheduled
  reversal turn them away.
- [engine] Pac-Man stops only against a wall; under the stationary action mask used in training he cannot stay stopped for more than one step,
  so holding means moving back and forth inside a short cleared stretch, which also changes Pinky's and Inky's targets.
Sources: S-pittman-video, S-dossier, S-engine

## Research: ghost grouping
- [practice] Expert players lead the ghosts into one compact group that follows the same route, which makes the remaining maze easier to
  clear and lets one power pellet catch several ghosts.
- [engine] Ghosts in the same mode that follow each other along a corridor without junctions stay in that order: they move at the same speed
  and none of them can reverse by choice.
- [hypothesis] Grouping is a long behaviour (tens of seconds); whether it can be built from single-step decisions here is unknown.
Sources: S-pittman-video, S-engine

## Research: power pellet luring
- [published] The evolved "surrounded" behaviour above often leads ghosts toward a power pellet, so that eating it removes the most danger.
  The hand-designed modules of Szita and Lorincz include separate behaviours for approaching and for avoiding power pellets.
- [repository] 79% of the speedrun PPO policy's recorded deaths and 91% of the pathfinding controller's happened while a power pellet was
  still on the map (correlation only; it does not show that eating one would have saved the life).
- [hypothesis] A power pellet eaten with no dangerous ghost nearby removes little danger; one eaten while ghosts are close removes the most.
Sources: S-schrum-2016, S-szita-2007, R-death-analysis

## Research: safe windows
- [engine] While ghosts are frightened, and during scatter phases (ghosts head for corners outside the maze), the regions they usually occupy
  are safer. The scatter/chase clock does NOT pause while ghosts are frightened, unlike the arcade game, so a window's end is known exactly.
- [practice] Players clear the regions that are usually dangerous during such windows and leave them before the window closes.
- [engine] Eaten ghosts return as eyes, re-enter the house and leave again in scatter mode, so they come back during the window.
Sources: S-dossier, S-pittman-video, S-engine

## Research: eating ghosts in a speedrun
- [engine] In a speedrun only pellets and level clears are rewarded. Eating a frightened ghost costs no agent step (the freeze is skipped) but
  shortens the frightened time left for the other ghosts by 60 ticks; the eaten ghost is harmless until it leaves the house again.
- [hypothesis] Eating a ghost that blocks the way to remaining pellets may save time or lives; chasing ghosts away from the pellets costs steps.
  Neither has been measured here.
Sources: S-engine

## Research: clearing order and endgame
- [repository] Lost games end with tens of pellets left (median about 70 for the speedrun PPO policy and 77 for the controller in 30 recorded
  games each): the late level, with few, scattered pellets, is where completion fails.
- [hypothesis] The order in which pellet groups are cleared matters more than the nearest pellet: isolated pellets left behind and long
  returns cost many steps late in a level.
- [published] In other games (Tetris) hand-designed features combined with an optimised decision rule perform well; this supports giving a
  clearing skill a few meaningful measurements rather than a fixed route, by analogy only.
Sources: R-death-analysis, S-thiery-scherrer

## Research: tunnel speed
- [engine] Ghosts are slowed in the tunnel zone and Pac-Man is not (see Ghost movement and speeds), so he gains about 10 steps on a ghost
  following him through each 6-tile half of it (derived: 6 tiles x (16 - 9.14) ticks); the zone holds no pellets, so the detour costs time.
- [practice] Players use the tunnel to shake off pursuers.
Sources: S-dossier, S-engine

## Research: lookahead
- [published] Strong Ms. Pac-Man agents search: one expands the tree of Pac-Man's possible routes to depth 40 and scores the paths with
  hand-written criteria; another runs many simulated futures for each move (Monte Carlo tree search) at every decision.
- [engine] This engine is deterministic, and outside frightened mode every ghost move follows from the visible state and the rules above
  (except ghost-house releases after a lost life), so where ghosts can be in the next few tiles can be worked out; frightened ghosts move
  randomly and cannot be forecast from `state`.
- [hypothesis] A short look ahead at which routes stay safe matters more than a long one, because Pac-Man's later moves are not known.
Sources: S-robles-lucas-2009, S-pepels-2014, S-engine
