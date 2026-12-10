# Game mechanics of THIS engine (K2 knowledge)

Source of truth: the native engine `pacman.c/pacman.c` (headless, unmodified), not the arcade game or the Pac-Man dossier. `tests/test_knowledge.py` checks the numbers below against the running engine.
Positions are skill coordinates (`x` 0..27, `y` 0..30, `y` down); one environment step is 4 ticks; a tile is 8 pixels.

## Tags
[engine] read from the engine source. [measured] observed by running the engine. [hypothesis] untested; do not treat it as a fact.

## Level and scoring
- [engine] A level is cleared when all 244 pellets are eaten: 240 dots and 4 power pellets, so power pellets must be eaten too. [measured] The power pellets are at (1,3), (26,3), (1,23) and (26,23).
- [engine] Pac-Man has 3 lives and there is no extra life. A life is lost when Pac-Man and a chasing or scattering ghost are on the same tile. After a loss the dots stay eaten; ghosts and Pac-Man go back to their start tiles and the scatter/chase clock restarts.
- [engine] Points: dot 10, power pellet 50, frightened ghosts 200, 400, 800, 1600 in a chain per power pellet, fruit 100 to 5000. Fruit appears after 70 and again after 170 dots, stays 10 seconds, and is not needed to clear a level.
- [engine] After a clear the maze refills and the next level starts. The only things that change with the level are the frightened duration and the fruit. Frightened duration by level (1-based, seconds): 6, 5, 4, 3, 2, 5, 2, 2, 1, 5, 2, 1, 1, 3, 1, 1, then about 0 (a single tick) on levels 17, 19 and later and 1 on level 18. `state.level.number` is 0-based.

## Pac-Man movement
- [engine] Pac-Man moves 1 pixel on 7 of every 8 ticks (0.875 pixels per tick, 9.14 ticks per tile). He stalls 1 tick for each dot eaten and 3 ticks for each power pellet. [engine, derived] On a corridor with uneaten dots he needs 10.14 ticks per tile; on a cleared corridor 9.14. There is no slowdown in the tunnel.
- [engine] Pac-Man can reverse at any time and can start a turn slightly before the tile centre (cutting corners); ghosts cannot.
- [measured] Per step (4 ticks) Pac-Man covers about 3.5 pixels on average (3 or 4 in a given step).

## Ghost movement and speeds
- [engine] Chasing or scattering ghosts move 1 pixel on 6 of every 7 ticks (0.857 pixels per tick, 9.33 ticks per tile). In the tunnel (row 14, `x` <= 5 or `x` >= 22) they move at half that speed (16 ticks per tile). Frightened ghosts and ghosts inside the house move at 0.5 pixels per tick (16 ticks per tile). Eyes (eaten ghosts returning home) move at 1.5 pixels per tick (5.33 ticks per tile). [measured] 3.4, 2.0 and 6.0 pixels per step for chase, frightened and eyes.
- [engine, derived] A chasing ghost is about 2% slower than Pac-Man on a cleared corridor and about 8% faster than Pac-Man on a corridor of uneaten dots. Speeds are the same on every level.
- [engine] Ghosts decide a direction only at tile centres. They never reverse on their own; they reverse when the mode changes from chase or scatter, and when they become frightened. At each decision a ghost takes the open neighbouring tile with the smallest straight-line (squared) distance to its target, preferring up, then left, then down, then right on ties. They cannot enter walls or the ghost-house door.
- [engine] Red zones: on the 12 tiles with `x` 11..16 on rows 11 and 23, ghosts (except eyes) cannot choose to move up. Pac-Man's start tile (13,23) is on one of them.

## Ghost targeting
- [engine] Blinky targets Pac-Man's tile. Pinky targets the tile 4 ahead of Pac-Man's current direction. Inky takes the tile 2 ahead of Pac-Man and targets the point reached by doubling the vector from Blinky to it. Clyde targets Pac-Man's tile when he is more than 8 tiles away (squared distance above 64) and his own scatter corner otherwise.
- [engine] Scatter corners lie outside the maze: Blinky top right (25,-3), Pinky top left (2,-3), Inky bottom right (27,31), Clyde bottom left (0,31). Eyes target the tile just above the ghost-house door. Frightened ghosts pick a pseudo-random target, which makes their turns random; the generator restarts from the same seed at every life and level start, so the game is deterministic.
- Targets are not exposed in `state`; a skill sees tiles, directions and modes.

## Mode changes and timing
- [engine] One global clock starts when a life or level starts: scatter 7 s, chase 20 s, scatter 7 s, chase 20 s, scatter 5 s, chase 20 s, scatter 5 s, then chase for good (ticks 420, 1620, 2040, 3240, 3540, 4740, 5040). `state.time.round_ticks` and `.phase` expose it. The same schedule applies on every level.
- [engine] The clock does NOT pause while ghosts are frightened. A ghost that stops being frightened takes the mode the clock asks for at that moment.
- [engine] Eating a power pellet stalls Pac-Man 3 ticks, makes every chasing or scattering ghost frightened and reverse, and starts the level's frightened duration for all of them. A ghost that is eaten becomes eyes, is immune until the next power pellet, goes home, re-enters the house and leaves again in scatter mode. Eating a ghost freezes the game for 60 ticks.
- [measured] Entering frightened mode reversed the ghost's direction within 6 steps in 31 of 40 observed cases (the turn takes effect at the next tile centre).

## Ghost house
- [engine] Blinky starts outside the house in scatter mode. Pinky leaves at once. Inky leaves after 30 dots are eaten and Clyde after 60 more (counted one after the other), or sooner if Pac-Man eats no dot for 4 seconds (the next ghost is then forced out). After a life is lost, global counters (7, 17 and 32 dots) replace the personal ones. [measured] First level release: Pinky at tick 4, Inky at tick 284 (30 dots), Clyde at tick 932 (91 dots).
- Ghosts in the house, leaving it or re-entering it (modes 5, 6, 7) and eyes are harmless.

## Maze
- [measured] 300 corridor tiles can be reached from Pac-Man's start tile (13,23). 34 of them are junctions (28 with three exits and 6 with four) and all the others have exactly two exits. There are no dead ends. One tunnel connects `x`=0 and `x`=27 on row 14.
- [measured] The ghost-house door tiles are (13,12) and (14,12) and are closed to Pac-Man. Start tiles: Blinky (13,11), Pinky (14,14), Inky (12,14), Clyde (16,14).
- [engine] A life is lost, or a frightened ghost eaten, when Pac-Man and the ghost are on the same tile after Pac-Man moves (checked on the 7 of 8 ticks in which he moves).

## Differences from the arcade game
This engine does NOT implement the following, whatever you know about the arcade game: Cruise Elroy (Blinky speeding up near the end of a level), speeds that change with the level (including Pac-Man speeding up while ghosts are frightened), level-dependent ghost-house dot limits, level-dependent scatter/chase schedules, the scatter/chase clock pausing during frightened mode, the upward-overflow targeting quirk of Pinky and Inky, and the 10,000-point extra life.

## Hypotheses (untested)
- [hypothesis] When a power pellet is eaten may change how safe the following seconds are. Nothing has measured this.
- [hypothesis] Ghost targets follow rules a skill could anticipate from positions and directions alone; whether that helps is unknown.
- [hypothesis] Whether eating frightened ghosts helps or hurts a speedrun (it costs 60 frozen ticks per ghost but removes a threat for a while) is unknown.

## Maze map
[measured] The level at its start (`state.tiles` shows the current pellets). `#` wall, `.` dot, `o` power pellet, `-` ghost-house door, blank = empty floor (blank areas outside the walls on rows 9 to 19 cannot be reached). Row 14 wraps from `x`=0 to `x`=27.
```
   0         1         2
   0123456789012345678901234567
 0 ############################
 1 #............##............#
 2 #.####.#####.##.#####.####.#
 3 #o#  #.#   #.##.#   #.#  #o#
 4 #.####.#####.##.#####.####.#
 5 #..........................#
 6 #.####.##.########.##.####.#
 7 #.####.##.########.##.####.#
 8 #......##....##....##......#
 9 ######.##### ## #####.######
10      #.##### ## #####.#
11      #.##          ##.#
12      #.## ###--### ##.#
13 ######.## #      # ##.######
14       .   #      #   .
15 ######.## #      # ##.######
16      #.## ######## ##.#
17      #.##          ##.#
18      #.## ######## ##.#
19 ######.## ######## ##.######
20 #............##............#
21 #.####.#####.##.#####.####.#
22 #.####.#####.##.#####.####.#
23 #o..##.......  .......##..o#
24 ###.##.##.########.##.##.###
25 ###.##.##.########.##.##.###
26 #......##....##....##......#
27 #.##########.##.##########.#
28 #.##########.##.##########.#
29 #..........................#
30 ############################
```
- [measured] Junctions (three or four exits), as (x,y): (6,1) (21,1); (1,5) (6,5) (9,5) (12,5) (15,5) (18,5) (21,5) (26,5); (6,8) (21,8); (12,11) (15,11); (6,14) (9,14) (18,14) (21,14); (9,17) (18,17); (6,20) (9,20) (18,20) (21,20); (6,23) (9,23) (12,23) (15,23) (18,23) (21,23); (3,26) (24,26); (12,29) (15,29).
- [measured] The maze is left-right symmetric. Pellets per quarter: 56 in each top quarter (rows 0 to 14), 66 in each bottom quarter. The tunnel zone (row 14, `x` <= 5 or `x` >= 22) holds no pellets; the only pellets on row 14 are at (6,14) and (21,14). Rows 10 to 18 between `x` 9 and 18 (around the ghost house) hold no pellets.

## Time in agent steps
- [engine] One environment step is 4 game ticks (60 ticks per second). [engine, derived] Pac-Man needs about 2.3 steps per tile on a cleared corridor and 2.5 on a corridor with dots; a chasing or scattering ghost 2.33; a frightened ghost, a ghost in the tunnel zone or in the house 4.0; eyes 1.33.
- [engine, derived] The scatter/chase clock in steps: scatter 105, chase 300, scatter 105, chase 300, scatter 75, chase 300, scatter 75, then chase for good. One power pellet frightens ghosts for 90 steps on level 1 (75 on level 2, 60 on level 3).
- [engine, measured] Frozen game time is not an agent step: the environment skips the 60-tick freeze after a ghost is eaten, the death sequence and the level-clear pause inside the step that caused them. The clocks keep running during the ghost-eating freeze: across a step in which a ghost was eaten, the game ticks, `state.time.round_ticks` and the other frightened ghosts' `frightened_ticks_left` all moved by 62 to 65 ticks instead of 4 (three measured cases). Eating a ghost therefore costs no step but ends the remaining frightened time about 15 steps sooner.

## What the state does not show
- [engine] Ghost targets. A ghost's direction at its next tile: the engine chooses it one tile ahead, when the ghost reaches the centre of the tile before it, from the target at that moment; `state` shows only the current heading.
- [engine] The ghost-house dot counters and the timer that forces a ghost out after 4 seconds without a dot; before the first life is lost on a level they follow from `state.stats.dots_eaten` and the ghost modes, afterwards they cannot be reconstructed.
- [engine] The random generator that steers frightened ghosts, so a frightened ghost's next turn cannot be predicted from `state`.
