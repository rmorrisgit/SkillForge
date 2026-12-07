# Replay format `skillforge-replay/1`

A replay is one JSON file that describes one episode well enough to play it again in any engine build that matches
the recorded engine: the Python/native `PacmanEnv`, and the WASM build in `pacman_gym/web/`.

The game is deterministic. An episode is therefore fully described by its **no-op start count** and its **primitive
actions**. Nothing else (policy, observation features, normalization) is needed to reproduce the game. That
information is stored as metadata and telemetry so that a viewer can show what the policy was doing.

## Fields

```json
{
  "format": "skillforge-replay/1",
  "engine": {
    "engine_source_sha256": "...",     // sha256 over pacman.c/pacman.c + pacman_gym/pacman_core.c + pacman_gym/pacman_headless.h
    "native_library_sha256": "...",    // the DLL the model was trained/evaluated with (may be null)
    "frame_skip": 4,                   // game ticks per action
    "max_episode_steps": 10000
  },
  "source": {                          // free-form provenance; nothing here affects playback
    "run": "runs/ppo_x_features_v2_3m/standard/seed1", "config_name": "...", "arm": "standard", "seed": 1,
    "checkpoint": "final", "timesteps": 3000320, "policy_obs": "features_v2", "action_mode": "primitive",
    "training_hash": "...", "eval_hash": "...",
    "suite": "sto_fixed", "deterministic": false, "eval_seed": 10000, "episode": 3, "selected_by": "cleared"
  },
  "note": "human-readable description",
  "noop_start": 25,                    // no-op steps (action 0) taken after reset, before the first recorded action
  "actions": [1, 1, 2, ...],           // one primitive action per agent step; 0 noop, 1 up, 2 down, 3 left, 4 right
  "decisions": null,                   // reserved for hybrid policies (below)
  "telemetry": {                       // optional (null if not recorded); every series has one entry per action
    "action_probs": [[0.1, 0.6, ...], ...],   // policy distribution before the action was chosen
    "value": [12.3, ...]                      // value estimate before the action
  },
  "outcome": {                         // what a correct playback must reproduce
    "score": 3350, "levels_cleared": 1, "level_clear_ticks": [5262], "pellets_per_level": [244, 71],
    "deaths": 3, "steps": 1244, "game_ticks": 0, "terminated": true, "truncated": false, "noop_start": 25,
    "final_obs_digest": "1661038b4330adef"
  }
}
```

`final_obs_digest` is the first 16 hex characters of the SHA-1 of the first 942 bytes of the final `pm_obs_t`
(the same digest `pacman_gym/parity.py` and `parity.mjs` use). It makes the check sensitive to every part of the
final game state, not only the score.

## Playback

1. Reset the engine. Take `noop_start` steps with action 0 (they are part of the episode but are not in `actions`).
2. For each entry of `actions`, step once (`frame_skip` game ticks).
3. After the last action the game must be over (`terminated`) or, if `truncated`, the step limit reached. The
   outcome and digest must equal `outcome`.

`engine_source_sha256` differing is a warning, not a failure: a changed engine can still reproduce the episode,
and the outcome comparison decides.

## Hybrid policies (reserved, not yet produced)

A hybrid policy chooses either a primitive action or a skill. Initial skills are single-step (one primitive action
per environment step), but the field also allows multi-step skills later. The replay always stores the
**primitive actions**, so every viewer and verifier works unchanged. The reserved `decisions` field records the
high-level choices on top of them:

```json
"decisions": [[first_step, n_steps, action_id, "skill name or primitive"], ...]
```

For single-step skills `n_steps` is 1. Entries are ordered, non-overlapping and cover `actions`. Hybrid telemetry (skill probabilities, termination
reasons) will be added under `telemetry` with new series names. Series must have either one entry per action or
one entry per decision; the series name says which. Readers ignore series they do not know. A change that breaks
existing readers gets a new `format` version (`skillforge-replay/2`); readers reject versions they do not know.

## Tools

```
python -m skillforge.replay record --run RUN --checkpoint 800000|final --suite sto_fixed \
        --select index:0|max_pellets|max_score|cleared [--telemetry] --note "..." --out results/replays/NAME.json
python -m skillforge.replay verify results/replays/*.json        # Python engine
node pacman_gym/web/replay.mjs results/replays/*.json            # WASM engine (needs the built pacman_core.wasm)
```

`record` re-plays the evaluation episode exactly, checks it against the stored evaluation record, re-simulates the
actions on a bare `PacmanEnv`, and only then writes the file. It never overwrites an existing file. In the browser,
`pacman_gym/web/replay.mjs` exports `createPlayer(game, replay)` (step, seek, outcome, check), `playReplay(game,
replay, onStep)` and `verifyReplay(game, replay)`; the demo page's Replays tab uses them.

`results/replays/index.json` (format `skillforge-replay-index/1`) lists the replays shown in the demo, with titles.
It must name every replay file in the directory (`python -m skillforge.check replay` checks this); add a new
replay's entry when recording it. The verify commands skip it.

Replays are small (50 KB for a 1,200-step episode with telemetry) and may be committed. Models may not.
