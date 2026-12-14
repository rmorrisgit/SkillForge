"""Live view of training: a callback that samples every training environment a few times per second and writes one
small JSON snapshot, runs/<name>/live.json, which the Lab's Runs page polls and draws.

    python -m skillforge.train --live              # write live.json about 10 times per second
    python -m skillforge.train --live --live-hz 4

Visualization is decoupled from training: the callback only reads state that already exists (each env's latest raw
observation and the locals of the step just taken: infos, actions, values, log-probabilities). Every step it keeps a
small frame per env (positions, stats, chosen action, tile changes) so the Runs page can play the games back
smoothly at the speed the viewer picks, and at most `hz` times per second it runs one extra policy forward
pass on the observations the actions were chosen from to get the action probabilities. It never samples, never
touches an RNG and never changes the model or the environments, so a run with --live trains exactly like one without
(skillforge/check.py checks this). Nothing waits for the browser or the disk: the snapshot is encoded on the
training thread (fast), then a background thread writes it and replaces the file atomically; if it is still busy
with the previous snapshot, the older pending one is dropped, and a frame that cannot be written (for example while
it is being read on Windows) is skipped. Without --live nothing is added.

Hybrid runs (PPO choosing among the 5 moves and N skills; the HybridActions wrapper of the skill-discovery work) are
found by duck typing, without importing that code: "actions" then names all 5 + N policy actions, probabilities and
masks have 5 + N entries, a frame's "move" is the primitive move a chosen skill made, and "hybrid" summarizes how
often each action was chosen and available (over the last SELECTION_WINDOW steps of all envs, and since the start).

Snapshot format (version 1):
    {"version", "run", "timesteps", "total_timesteps", "elapsed", "fps", "finished", "mask", "actions",
     "hybrid": null | {"n_primitive", "skill_names": [N names or null], "manifest_hash", "recent": {"decisions", "chosen": [5 + N], "available": [5 + N]},
                       "total": {"decisions", "chosen", "available"}},
     "recent_episodes": [[timesteps, score, levels, steps], ...]   (finished training episodes, newest last)
     "envs": [{"index", "tiles": ["<28 digits>" x 31], "pacman": [x, y, dir], "ghosts": [[x, y, dir, state, frightened] x 4],
               "score", "lives", "level", "episode", "episode_steps", "episode_pellets", "deaths", "episodes_done",
               "levels_cleared", "best_score", "last_score", "action", "probs": [5] | null, "value", "mask": [5] | null,
               "episode_skill_steps", "trail": [frame, ...]}]}
A trail holds every step of that env since the snapshot before the previous one (consecutive snapshots overlap, so
a reader that misses one loses nothing), oldest first, at most TRAIL_MAX frames. A frame is a list (FRAME_FIELDS):
    [t, pacman x, y, dir, 4 x (ghost x, y, dir, state, frightened), score, lives, level, episode, episode_steps,
     episode_pellets, action, action probability, value, changes, move]
t counts the env's steps from 1; changes lists the tiles this step changed as [row * 28 + col, old, new], so the
tiles after any frame follow from the snapshot's tiles (those after the last frame) by undoing later changes.
action is the policy's choice (0..4 a move, 5 + k skill k in a hybrid run); move is the primitive move executed.
Tiles: 0 empty, 1 wall, 2 dot, 3 power pellet, 4 ghost-house door. Positions are the game's pixel coordinates
(224 x 288 screen, the maze starts at pixel row 24). Ghost state: 0 none, 1 chase, 2 scatter, 3 frightened, 4 eyes,
5 house, 6 leaving house, 7 entering house."""
import collections, json, os, threading, time

import gymnasium as gym
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnvWrapper

from pacman_gym.env import ACTIONS
from skillforge.envs import raw_observation

VERSION = 1
FILENAME = "live.json"
RECENT_EPISODES = 400
SELECTION_WINDOW = 2000                    # steps (x n_envs decisions) behind the "recent" skill-selection rates
TRAIL_MAX = 600                            # frames per env and snapshot (bounds the file if writes are delayed)
FRAME_FIELDS = (["t", "px", "py", "pdir"] + [f"g{g}{k}" for g in range(4) for k in ("x", "y", "dir", "state", "frightened")]
                + ["score", "lives", "level", "episode", "episode_steps", "episode_pellets", "action", "p", "value", "changes", "move"])


def _array(v):
    """A torch tensor or array-like as a numpy array."""
    return v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)


def unwrap_envs(venv):
    """The single environments inside a (possibly VecNormalize-wrapped) DummyVecEnv."""
    while isinstance(venv, VecEnvWrapper):
        venv = venv.venv
    return venv.envs


def find_hybrid(env):
    """The hybrid-action wrapper of one env, or None for a standard run. Found by what it offers (a `space` that names
    the 5 + N actions and a selection `telemetry`), so this module does not depend on the skills code."""
    while isinstance(env, gym.Wrapper):
        space = getattr(env, "space", None)
        if space is not None and hasattr(space, "action_name") and hasattr(env, "telemetry"):
            return env
        env = env.env
    return None


class LiveView(BaseCallback):
    def __init__(self, run_dir, hz=10.0, total_timesteps=None):
        super().__init__()
        if not hz > 0:
            raise ValueError("live view rate must be > 0 per second")
        self.path = os.path.join(run_dir, FILENAME)
        self.run_dir = run_dir
        self.run = os.path.basename(os.path.normpath(run_dir))
        self.period = 1.0 / float(hz)
        self.total = total_timesteps
        self.frames = self.skipped = 0
        self._pending = None                          # encoded snapshot waiting for the writer thread
        self._wake = threading.Condition()
        self._writer = None

    def _init_callback(self):
        n = self.training_env.num_envs
        self.t0 = time.perf_counter()
        self.next_frame = 0.0
        self.recent = collections.deque(maxlen=RECENT_EPISODES)
        self.stats = [{"episode": 1, "episode_steps": 0, "episode_pellets": 0, "deaths": 0, "episodes_done": 0,
                       "levels_cleared": 0, "best_score": None, "last_score": None, "lives": None,
                       "episode_skill_steps": 0} for _ in range(n)]
        self.steps = [0] * n                          # per-env step counter (frame t)
        self.tiles = [None] * n                       # tiles after each env's latest frame
        self.trail = [collections.deque(maxlen=TRAIL_MAX) for _ in range(n)]       # frames since the last snapshot
        self.trail_prev = [[] for _ in range(n)]      # frames of the snapshot before (sent again: overlap)
        self.envs = unwrap_envs(self.training_env)
        self.setup_hybrid(self.envs)
        self._writer = threading.Thread(target=self._write_loop, name="live-view-writer", daemon=True)
        self._writer.start()

    def _on_step(self):
        infos, dones = self.locals["infos"], self.locals["dones"]
        for i, (info, done) in enumerate(zip(infos, dones)):
            s = self.stats[i]
            s["episode_steps"] += 1
            s["episode_pellets"] += int((info.get("reward_terms") or {}).get("pellet", 0))
            lives = info.get("lives")
            if s["lives"] is not None and lives is not None and lives < s["lives"]:
                s["deaths"] += s["lives"] - lives
            s["lives"] = lives
            if done:
                score, level = int(info.get("score", 0)), int(info.get("level", 0))
                s["episodes_done"] += 1
                s["levels_cleared"] += level
                s["last_score"] = score
                s["best_score"] = score if s["best_score"] is None else max(s["best_score"], score)
                self.recent.append([int(self.num_timesteps), score, level, s["episode_steps"]])
                s.update(episode=s["episode"] + 1, episode_steps=0, episode_pellets=0, lives=None, episode_skill_steps=0)
        self.record_frames()
        now = time.perf_counter()
        if now >= self.next_frame:
            self.next_frame = now + self.period
            self.submit(self.snapshot(now))
        return True

    def record_frames(self):
        """Append this step's frame to every env's trail (reads only; see the module docstring for the layout)."""
        actions, values, log_probs = (self.locals.get(k) for k in ("actions", "values", "log_probs"))
        actions = None if actions is None else np.asarray(actions).reshape(-1)
        values = None if values is None else _array(values).reshape(-1)
        probs = None if log_probs is None else np.exp(_array(log_probs).reshape(-1))
        moves = None if actions is None else self.hybrid_step(actions)
        actions = None if actions is None else actions.tolist()
        values = None if values is None else np.round(values.astype(np.float64), 2).tolist()   # float64: short JSON
        probs = None if probs is None else np.round(probs.astype(np.float64), 3).tolist()
        for i, env in enumerate(self.envs):
            raw = raw_observation(env)
            tiles, prev = raw["tiles"], self.tiles[i]
            changes = []
            if prev is None:
                self.tiles[i] = tiles.copy()
            elif not np.array_equal(prev, tiles):           # only when a pellet is eaten or the maze resets
                idx = np.flatnonzero(prev != tiles)
                changes = np.stack([idx, prev.flat[idx], tiles.flat[idx]], axis=1).tolist()
                self.tiles[i] = tiles.copy()
            self.steps[i] += 1
            s = self.stats[i]
            frame = [self.steps[i]]
            frame += raw["pacman"].tolist()
            frame += raw["ghosts"].reshape(-1).tolist()
            frame += raw["stats"][:3].tolist()
            frame += [s["episode"], s["episode_steps"], s["episode_pellets"],
                      None if actions is None else actions[i], None if probs is None else probs[i],
                      None if values is None else values[i], changes, None if moves is None else moves[i]]
            self.trail[i].append(frame)

    def setup_hybrid(self, envs):
        """Action names and selection bookkeeping: the 5 moves, or in a hybrid run the 5 moves and the N skills."""
        self.hybrid = [find_hybrid(e) for e in envs]
        h = self.hybrid[0]
        if h is None:
            self.action_names, self.n_primitive = list(ACTIONS), len(ACTIONS)
            return
        size = h.space.size
        self.action_names = [h.space.action_name(i) for i in range(size)]
        self.n_primitive = int(getattr(h.space, "n_primitive", len(ACTIONS)))
        self.skill_names = self.manifest_names()
        self.skill_moves = [np.array(x.telemetry.skill_primitive_actions) for x in self.hybrid]   # to see which move a skill made
        self.window = collections.deque()            # per step: (chosen counts, available counts) over all envs
        self.win_chosen, self.win_available = np.zeros(size, np.int64), np.zeros(size, np.int64)

    def hybrid_step(self, actions):
        """The primitive move each env executed this step. In a hybrid run a skill's move is the wrapper's
        info["primitive_action"] when it reports one, else read from its telemetry (which counts the move each chosen skill
        made); the recent selection window is updated."""
        moves = actions.tolist()
        if self.hybrid[0] is None:
            return moves
        infos = self.locals.get("infos") or [{}] * len(moves)
        for i, h in enumerate(self.hybrid):
            now = np.array(h.telemetry.skill_primitive_actions)
            diff = now - self.skill_moves[i]
            self.skill_moves[i] = now
            if moves[i] >= self.n_primitive:
                self.stats[i]["episode_skill_steps"] += 1
                reported = infos[i].get("primitive_action")
                if reported is not None:
                    moves[i] = int(reported)
                else:
                    moves[i] = int(np.argmax(diff)) if (diff > 0).any() else None   # telemetry replaced: unknown
        chosen = np.bincount(actions, minlength=len(self.action_names))
        masks = self.locals.get("action_masks")
        available = (np.asarray(masks, dtype=np.int64).sum(axis=0) if masks is not None
                     else np.full(len(self.action_names), len(actions), np.int64))
        self.window.append((chosen, available))
        self.win_chosen += chosen
        self.win_available += available
        if len(self.window) > SELECTION_WINDOW:
            old_chosen, old_available = self.window.popleft()
            self.win_chosen -= old_chosen
            self.win_available -= old_available
        return moves

    def manifest_names(self):
        """Readable skill names ("first_neighbour") by action index, from the frozen manifest the run's config.json
        names; None for each skill when it cannot be read (the page then shows the "id@vN" action names only)."""
        names = [None] * (len(self.action_names) - self.n_primitive)
        try:
            with open(os.path.join(self.run_dir, "config.json"), encoding="utf-8") as f:
                manifest_path = json.load(f)["hybrid"]["manifest"]
            from skillforge.skills.library import resolve_path
            with open(resolve_path(manifest_path) or manifest_path, encoding="utf-8") as f:
                skills = json.load(f)["skills"]
            for sk in skills:
                k = int(sk["action_index"]) - self.n_primitive
                if 0 <= k < len(names):
                    names[k] = sk.get("name")
        except (OSError, KeyError, TypeError, ValueError):
            pass
        return names

    def hybrid_summary(self):
        if self.hybrid[0] is None:
            return None
        tel = [h.telemetry for h in self.hybrid]
        return {"n_primitive": self.n_primitive, "skill_names": self.skill_names, "manifest_hash": getattr(self.hybrid[0].space, "manifest_hash", None),
                "recent": {"decisions": int(self.win_chosen.sum()), "chosen": self.win_chosen.tolist(),
                           "available": self.win_available.tolist()},
                "total": {"decisions": int(sum(t.steps for t in tel)), "chosen": np.sum([t.chosen for t in tel], axis=0).tolist(),
                          "available": np.sum([t.available for t in tel], axis=0).tolist()}}

    def take_trail(self, i):
        """Frames to send for env i: the previous snapshot's and the new ones (overlapping snapshots)."""
        new = list(self.trail[i])
        self.trail[i].clear()
        out = (self.trail_prev[i] + new)[-TRAIL_MAX:]
        self.trail_prev[i] = new
        return out

    def _on_training_end(self):
        snap = self.snapshot(time.perf_counter(), finished=True)
        self.stop_writer()
        self.write_now(self.encode(snap))                  # the final snapshot is on disk when training returns

    def _policy_outputs(self):
        """Action probabilities for the observations the last actions were chosen from (None if unavailable)."""
        obs, masks = self.locals.get("obs_tensor"), self.locals.get("action_masks")
        if obs is None:
            return None
        import torch
        with torch.no_grad():
            dist = (self.model.policy.get_distribution(obs, action_masks=masks) if masks is not None
                    else self.model.policy.get_distribution(obs))
            return dist.distribution.probs.cpu().numpy()

    def snapshot(self, now, finished=False):
        elapsed = now - self.t0
        probs = self._policy_outputs()
        actions = self.locals.get("actions")
        values = self.locals.get("values")
        masks = self.locals.get("action_masks")
        envs = []
        for i, env in enumerate(self.envs):
            raw = raw_observation(env)
            stats = raw["stats"]
            s = self.stats[i]
            digits = (np.asarray(raw["tiles"], dtype=np.uint8) + 48).tobytes().decode("ascii")    # "0".."4"
            envs.append({
                "index": i,
                "tiles": [digits[r * 28:(r + 1) * 28] for r in range(31)],
                "pacman": raw["pacman"].tolist(), "ghosts": raw["ghosts"].tolist(),
                "score": int(stats[0]), "lives": int(stats[1]), "level": int(stats[2]),
                **{k: s[k] for k in ("episode", "episode_steps", "episode_pellets", "deaths", "episodes_done",
                                     "levels_cleared", "best_score", "last_score", "episode_skill_steps")},
                "action": None if actions is None else int(np.asarray(actions).reshape(-1)[i]),
                "probs": None if probs is None else [round(float(p), 4) for p in probs[i]],
                "value": None if values is None else round(float(_array(values).reshape(-1)[i]), 3),
                "mask": None if masks is None else [bool(m) for m in np.asarray(masks)[i]],
                "trail": self.take_trail(i),
            })
        return {
            "version": VERSION, "run": self.run, "timesteps": int(self.num_timesteps), "total_timesteps": self.total,
            "elapsed": round(elapsed, 2), "fps": round(self.num_timesteps / elapsed, 1) if elapsed > 0 else None,
            "finished": finished, "mask": masks is not None, "actions": self.action_names, "hybrid": self.hybrid_summary(),
            "recent_episodes": list(self.recent), "envs": envs, "written": time.time(),
        }

    @staticmethod
    def encode(snap):
        return json.dumps(snap, separators=(",", ":"))     # one C-encoded string (json.dump streams in tiny pieces)

    def submit(self, snap):
        """Hand a snapshot to the writer thread; a pending one it has not started on is replaced (it is older)."""
        text = self.encode(snap)
        with self._wake:
            self._pending = text
            self._wake.notify()

    def _write_loop(self):
        while True:
            with self._wake:
                while self._pending is None:
                    self._wake.wait()
                text, self._pending = self._pending, None
            if text is _STOP:
                return
            self.write_now(text)

    def stop_writer(self):
        if self._writer is not None:
            with self._wake:
                self._pending = _STOP
                self._wake.notify()
            self._writer.join()
            self._writer = None

    def write_now(self, text):
        """Replace live.json atomically; skip the frame if the file is busy (a reader has it open on Windows)."""
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w") as f:
                f.write(text)
            os.replace(tmp, self.path)
            self.frames += 1
        except OSError:
            self.skipped += 1


_STOP = object()                                     # tells the writer thread to finish
