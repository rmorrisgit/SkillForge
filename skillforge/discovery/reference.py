"""Frozen trained policies (PPO or MaskablePPO checkpoints) as REFERENCE policies for discovery and counterfactual evaluation.

The primary research question is whether a skill improves a learned policy, so the PPO-relative protocol (ppo_relative.py) measures a skill
against what a specific, pinned checkpoint would have done from the states that checkpoint actually reaches, and lets the same checkpoint
play on after the skill. This module holds the three pieces that need the trained model:

  provenance(spec)       what a checkpoint is: run directory, model and config hashes, algorithm, mask mode, training/eval hashes. A spec may
                         carry `sha256` to pin the model file; a mismatch is an error, so a reference cannot silently change.
  ReferenceRunner        loads the checkpoint with the environment of ITS run (features, mask mode), plays games with it, collects branch
                         points from those games, replays a branch point exactly (the game is deterministic, so the stored action prefix
                         reproduces the state, which is checked) and plays one branch with an optional intervention.
  interventions          "skill" (the candidate acts for `commit` steps while applicable), "random_legal" (seeded random legal actions of the
                         same length), "controller" (the pathfinding controller, used as evidence about what an alternative decision would do).

Nothing here changes training, masking, observations or rewards. Checkpoints are only read."""
import hashlib
import json
import os

import numpy as np

from skillforge import config as config_mod
from skillforge import normalization as norm_mod
from skillforge import snapshots as snaps
from skillforge.config import mask_mode
from skillforge.discovery import selective as sel
from skillforge.discovery.scenarios import state_key
from skillforge.envs import make_env, raw_observation
from skillforge.evaluate import load_model, model_path, run_config, verify_run_manifest
from skillforge.masking import action_mask
from skillforge.predictive.simulator import _isolated
from skillforge.skills.api import build_state
from skillforge.skills.hybrid_env import find_hybrid
from skillforge.skills.options import OptionExecution

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class ReferenceError(ValueError):
    pass


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_dir_of(spec):
    d = spec["run"]
    return d if os.path.isabs(d) else os.path.join(ROOT, d)


def _safe(fn, cfg):
    try:
        return fn(cfg)
    except KeyError:                      # runs from before a config section existed have no hash for it
        return None


def _rel(path):
    try:
        if os.path.commonpath([os.path.abspath(path), ROOT]) == ROOT:
            return os.path.relpath(path, ROOT).replace(os.sep, "/")
    except ValueError:
        pass
    return os.path.abspath(path).replace(os.sep, "/")


def check_availability(spec):
    """Non-throwing availability and hash-pin check for one reference checkpoint spec.
    Preserves the configured reference identity and never substitutes an unrelated model."""
    if not isinstance(spec, dict) or not spec.get("name") or not spec.get("run"):
        return {
            "name": spec.get("name") if isinstance(spec, dict) else None,
            "run": spec.get("run") if isinstance(spec, dict) else None,
            "checkpoint": spec.get("checkpoint") if isinstance(spec, dict) else None,
            "pinned_sha256": spec.get("sha256") if isinstance(spec, dict) else None,
            "model_file": None,
            "available": False,
            "status": "invalid_spec",
            "model_sha256": None,
            "sha256_verified": None,
            "normalization": None,
            "reason": f"reference spec needs 'name' and 'run': {spec!r}",
        }
    d = run_dir_of(spec)
    path = model_path(d, spec.get("checkpoint"))
    cfg_path = os.path.join(d, "config.json")
    pinned = spec.get("sha256")
    base = {
        "name": spec["name"],
        "run": spec["run"],
        "checkpoint": spec.get("checkpoint"),
        "pinned_sha256": pinned,
        "model_file": _rel(path),
    }
    if not os.path.isfile(path):
        return {**base, "available": False, "status": "missing_model", "model_sha256": None,
                "sha256_verified": None, "normalization": None,
                "reason": f"reference {spec['name']!r}: model file not found at {path}"}
    if not os.path.isfile(cfg_path):
        return {**base, "available": False, "status": "missing_config", "model_sha256": _sha256(path),
                "sha256_verified": None, "normalization": norm_mod.artifact_ref(path),
                "reason": f"reference {spec['name']!r}: config.json not found at {cfg_path}"}
    sha = _sha256(path)
    norm_ref = norm_mod.artifact_ref(path)
    if pinned and pinned != sha:
        return {**base, "available": False, "status": "sha256_mismatch", "model_sha256": sha,
                "sha256_verified": False, "normalization": norm_ref,
                "reason": f"reference {spec['name']!r}: model file hash {sha} differs from pinned {pinned}"}
    return {**base, "available": True, "status": "available", "model_sha256": sha,
            "sha256_verified": True if pinned else None, "normalization": norm_ref, "reason": None}


def validate_references(specs):
    """Validate availability and pinned identities of all configured references without substituting missing ones."""
    checked = [check_availability(s) for s in (specs or [])]
    unavailable = [r for r in checked if not r["available"]]
    return {"all_available": bool(checked) and not unavailable, "references": checked, "unavailable": unavailable}


def provenance(spec):
    """Hashes and settings that identify one reference checkpoint. spec: {"name", "run", optional "checkpoint" (timestep), optional "sha256"}."""
    for k in ("name", "run"):
        if not spec.get(k):
            raise ReferenceError(f"reference needs a {k!r}: {spec}")
    d = run_dir_of(spec)
    path = model_path(d, spec.get("checkpoint"))
    if not os.path.exists(path):
        raise ReferenceError(f"reference {spec['name']!r}: {path} not found")
    cfg_path = os.path.join(d, "config.json")
    if not os.path.exists(cfg_path):
        raise ReferenceError(f"reference {spec['name']!r}: {cfg_path} not found")
    cfg = run_config(d)
    sha = _sha256(path)
    if spec.get("sha256") and spec["sha256"] != sha:
        raise ReferenceError(f"reference {spec['name']!r}: model file hash {sha} differs from the pinned {spec['sha256']} (the checkpoint changed)")
    norm_ref = norm_mod.artifact_ref(path)
    out = {"name": spec["name"], "run": spec["run"], "checkpoint": spec.get("checkpoint"), "model_file": _rel(path),
           "model_sha256": sha, "pinned_sha256": spec.get("sha256"), "sha256_verified": True if spec.get("sha256") else None,
           "available": True, "config_sha256": _sha256(cfg_path),
           **({"normalization": norm_ref} if norm_ref is not None else {}),
           "algorithm": "PPO" if mask_mode(cfg) == "none" else "MaskablePPO", "mask_mode": mask_mode(cfg),
           "reward_objective": cfg.get("reward", {}).get("objective"), "training_hash": _safe(config_mod.training_hash, cfg), "eval_hash": _safe(config_mod.eval_hash, cfg),
           "seed": cfg.get("train", {}).get("seed"), "total_timesteps": cfg.get("train", {}).get("total_timesteps")}
    hy = cfg.get("hybrid") or {}
    if spec.get("hybrid"):
        out["hybrid"] = hybrid_identity(d, cfg)
    elif hy.get("manifest") and not hy.get("availability_only"):
        raise ReferenceError(f"reference {spec['name']!r} is a hybrid run (capability actions): set `hybrid = true` on the reference to opt in to hybrid evidence")
    return out


def hybrid_identity(run_dir, cfg):
    """Identity of a single-step hybrid reference's capability manifest (opt-in: reference spec `hybrid = true`). Checks the manifest the run's config names
    against the hash training recorded (evaluate.verify_run_manifest) and returns what a reader needs to know which capabilities the policy could select."""
    h = cfg.get("hybrid") or {}
    if not h.get("manifest"):
        raise ReferenceError(f"{run_dir}: the reference is marked hybrid but its run config names no hybrid.manifest")
    if h.get("availability_only"):
        raise ReferenceError(f"{run_dir}: an availability-only run has no capability actions (5 primitive actions); use it as a primitive reference")
    if int(h.get("max_option_steps", 1)) > 1:
        raise ReferenceError(f"{run_dir}: multi-step hybrid (max_option_steps={h['max_option_steps']}) is not supported by this evidence pipeline; only single-step hybrid models")
    manifest_hash = verify_run_manifest(run_dir, cfg)
    meta = {}
    mp = os.path.join(run_dir, "meta.json")
    if os.path.exists(mp):
        with open(mp, encoding="utf-8") as f:
            meta = json.load(f).get("hybrid") or {}
    return {"manifest": h["manifest"], "manifest_hash": manifest_hash, "tier": meta.get("tier"), "action_space_size": meta.get("action_space_size"),
            "action_map": meta.get("action_map"), "skills": meta.get("skills"), "steps_per_selection": 1,
            "api_version": meta.get("api_version")}


def describe_all(specs):
    """Provenance of every configured reference, in order (the first is the primary reference)."""
    if not specs:
        raise ReferenceError("no references configured (evaluation.ppo_relative.references is empty)")
    names = [s.get("name") for s in specs]
    if len(set(names)) != len(names):
        raise ReferenceError(f"reference names must be unique: {names}")
    return [provenance(s) for s in specs]


class ReferenceRunner:
    """One frozen checkpoint, its environment, and branch replay. `spec` = the ppo_relative settings (horizon, checkpoints, commit, seeds)."""

    def __init__(self, ref_spec, spec, step_budget=20000, eval_mask_mode="stationary"):
        self.ref_spec = ref_spec
        self.prov = provenance(ref_spec)                   # also verifies a hybrid reference's manifest against the one it was trained with
        self.name = ref_spec["name"]
        d = run_dir_of(ref_spec)
        self.cfg = run_config(d)
        self.model = load_model(d, ref_spec.get("checkpoint"))
        self.mode = mask_mode(self.cfg)
        self.spec, self.step_budget, self.eval_mask_mode = spec, step_budget, eval_mask_mode
        self.env = make_env(self.cfg, noop_max=0)          # explicit no-op starts are recorded in the action prefix instead
        self.pe = self.env.unwrapped
        # Single-step hybrid reference (opt-in, reference spec hybrid = true): the policy's actions are 5 primitives + N capabilities. Its env is the run's own
        # (HybridActions keeps every capability available and recomputes it after each step, restore and replay); `act` uses the extended mask, and traces/points
        # record the primitive action the engine executed next to the index the policy selected.
        self.hybrid = find_hybrid(self.env) if ref_spec.get("hybrid") else None
        if ref_spec.get("hybrid") and self.hybrid is None:
            raise ReferenceError(f"reference {self.name!r}: the environment of {d} has no HybridActions wrapper")
        if self.hybrid is not None and self.model.action_space.n != self.hybrid.space.size:
            raise ReferenceError(f"reference {self.name!r}: the checkpoint has {self.model.action_space.n} actions but its manifest defines {self.hybrid.space.size}")
        self._noop_start = None
        if self.hybrid is not None:                        # hybrid starting no-ops go through this wrapper (see _start)
            from skillforge.envs import NoopStart
            w = self.env
            while not isinstance(w, NoopStart):
                w = w.env
            self._noop_start = w
        self.masked_substitutions = 0                      # interventions whose primitive action was masked (hybrid only): the policy's own action was used instead
        self.checkpoints = tuple(sorted(spec["checkpoints"]))
        self.horizon = int(spec["horizon"])
        self.restore_mode = "replay"                       # "replay" (the frozen protocols) or "snapshot" (opt-in, see use_snapshot_restore)
        self._simulator = None                             # private simulator for predictive capabilities (created on first use)

    def close(self):
        if self._simulator is not None:
            self._simulator.close()
            self._simulator = None
        self.env.close()

    # -- predictive capabilities: the same simulator view a hybrid policy's environment gives them (skillforge.skills.hybrid_env._sim_context)
    def sim_context(self, point=None):
        """A SimContext of the live branch state (point None) or of a branch point's native snapshot (points from collect_points(capture_native=True))."""
        from skillforge.predictive.simulator import SimContext, Simulator
        if self._simulator is None:
            self._simulator = Simulator(mask_mode=self.eval_mask_mode)
        if point is None:
            return SimContext(self._simulator, live=self.pe)
        if point.get("native_snapshot") is None:
            raise RuntimeError("predictive capabilities need branch points collected with capture_native=True")
        return SimContext(self._simulator, snapshot=point["native_snapshot"])

    def skill_state(self, skill, raw, ticks, timers, point=None):
        """The skill state at a branch point (point given) or of the live env; a predictive capability gets its simulator."""
        sim = self.sim_context(point) if getattr(skill, "kind", "reactive") == "predictive" else None
        return build_state(raw, int(ticks), self.eval_mask_mode, timers=timers, sim=sim)

    def use_snapshot_restore(self, enabled=True):
        """Opt in to restoring branch points from native snapshots instead of replaying the action prefix from reset. Points must have been collected with
        collect_points(..., capture_snapshots=True). Outcomes are identical (tests/test_snapshot_layers.py, diagnostics/snapshot_equivalence.py); only the cost of reaching
        the branch point changes. It is a property of this runner object, not of the protocol configuration, so protocol hashes are unchanged and the replay path stays
        the default and the fallback."""
        if enabled and not self.pe.snapshots_supported:
            raise RuntimeError("this native library has no snapshot support; the replay-based restore remains in use")
        self.restore_mode = "snapshot" if enabled else "replay"

    # -- the policy
    def act(self, obs, raw):
        if self.hybrid is not None:                        # 5 + N mask of the CURRENT state (capabilities included)
            return int(self.model.predict(obs, deterministic=True, action_masks=self.hybrid.action_masks())[0])
        if self.mode == "none":
            return int(self.model.predict(obs, deterministic=True)[0])
        return int(self.model.predict(obs, deterministic=True, action_masks=action_mask(raw, self.mode))[0])

    def executed(self, a):
        """The primitive action the engine runs for the policy's selection `a` in the current state (equal to `a` for a primitive reference or a primitive selection)."""
        return int(a) if self.hybrid is None else int(self.hybrid._resolution.resolve(a).primitive_action)

    def _allowed(self, a):
        """An intervention's primitive action, or None when a hybrid environment masks it in this state (then the caller lets the policy act and the substitution
        is counted); primitive references never mask here, as before."""
        if self.hybrid is None or bool(self.hybrid._resolution.mask[int(a)]):
            return int(a)
        self.masked_substitutions += 1
        return None

    # -- games and branch points
    def collect_points(self, seed, n_states, exclude=frozenset(), capture_snapshots=False, capture_native=False):
        """Branch points from games this checkpoint plays (deterministic argmax actions, seeded no-op starts), every `stride` steps, until
        n_states are collected or max_games have been played. Each point stores the action prefix that reproduces it from reset. With capture_snapshots
        each point also stores a wrapped-environment snapshot ("snapshot": skillforge.snapshots) so that use_snapshot_restore() can skip the replay;
        the points are otherwise identical."""
        spec, rng = self.spec, np.random.default_rng(seed)
        points, seen, game = [], set(exclude), 0
        while len(points) < n_states and game < spec["max_games"]:
            actions = []
            noops = int(rng.integers(0, spec["noop_max"] + 1))
            obs, info, term, trunc = self._start(noops, actions)
            obs, info, term, trunc = self._random_start(obs, info, term, trunc, rng, actions)
            pending, steps = [], 0
            while not (term or trunc) and steps < spec["max_steps_per_game"] and len(points) + len(pending) < n_states:
                raw = raw_observation(self.env)
                a = self.act(obs, raw)
                if steps % spec["stride"] == 0:
                    key = state_key(raw)
                    if key not in seen:
                        seen.add(key)
                        pending.append((len(actions), {k: np.array(v, copy=True) for k, v in raw.items()}, int(info["ticks"]), self.pe.timers(), self.executed(a),
                                        int(self.pe.baseline_action()), snaps.capture(self.env) if capture_snapshots else None,
                                        self.pe.save_state() if capture_native else None, a,
                                        self.hybrid.action_masks().copy() if self.hybrid is not None else None))
                obs, _, term, trunc, info = self.env.step(a)
                actions.append(a)
                steps += 1
            arr = np.asarray(actions, dtype=np.int8)
            for n, raw, ticks, timers, a, base, snap, native, selected, hmask in pending:
                points.append({"index": len(points), "episode": game, "prefix": arr[:n], "raw": raw, "ticks": ticks, "timers": timers,
                               "policy_action": a, "controller_action": base})        # policy_action = the primitive action executed; prefix = the selections made
                if self.hybrid is not None:
                    points[-1].update(noop_start=noops, policy_selected=int(selected), policy_capability=bool(selected >= 5), level=int(raw["stats"][2]), hybrid_mask=hmask)
                if snap is not None:
                    points[-1]["snapshot"] = snap
                if native is not None:
                    points[-1]["native_snapshot"] = native
            game += 1
        return points

    def _start(self, noops, actions=None):
        """Reset and take exactly `noops` starting no-ops. Primitive references step no-op 0 through the whole wrapper stack and record them in `actions`
        (the original behaviour; the no-ops are part of the replay prefix). A hybrid reference cannot do that: its HybridActions wrapper rejects a masked
        no-op (the stationary mask), so the no-ops are taken by the env's own NoopStart wrapper inside the reset, below the hybrid wrapper, as in training;
        they are then NOT in `actions` (points store them as noop_start), and the capability mask is resolved in the state they reach."""
        if self.hybrid is not None:
            self._noop_start.next_noops = int(noops)
            obs, info = self.env.reset()
            return obs, info, False, False
        obs, info = self.env.reset()
        term = trunc = False
        for _ in range(int(noops)):
            obs, _, term, trunc, info = self.env.step(0)
            if actions is not None:
                actions.append(0)
        return obs, info, term, trunc

    def _random_start(self, obs, info, term, trunc, rng, actions=None):
        """Protocol-3 option start_random_steps: k seeded random legal primitive actions (k in 0..start_random_steps) after the no-op prefix, so that games differ
        by more than the no-op count. Draws nothing from `rng` when the option is 0, so protocols 1 and 2 reproduce their pools exactly."""
        n = int(self.spec.get("start_random_steps", 0) or 0)
        if not n:
            return obs, info, term, trunc
        for _ in range(int(rng.integers(0, n + 1))):
            if term or trunc:
                break
            legal = np.nonzero(action_mask(raw_observation(self.env), self.mode))[0] if self.mode != "none" else np.arange(5)
            a = int(legal[int(rng.integers(0, len(legal)))])
            obs, _, term, trunc, info = self.env.step(a)
            if actions is not None:
                actions.append(a)
        return obs, info, term, trunc

    def play_game(self, policy, seed_rng, max_steps=6000):
        """One whole game with `policy(obs, raw, pe) -> action`; returns the per-step trace used by weakness.analyse."""
        noops = int(seed_rng.integers(0, self.spec["noop_max"] + 1))
        obs, info, term, trunc = self._start(noops)
        obs, info, term, trunc = self._random_start(obs, info, term, trunc, seed_rng)
        trace, selected = [], []
        while not (term or trunc) and len(trace) < max_steps:
            raw = raw_observation(self.env)
            base = int(self.pe.baseline_action())
            a = int(policy(obs, raw, self.pe))
            if self.hybrid is not None:                    # the trace holds what the engine executed; `selected` what the policy chose (a controller game selects primitives)
                if a < 5 and self._allowed(a) is None:
                    a = self.act(obs, raw)
                selected.append(a)
                a_exec, a = self.executed(a), a
            else:
                a_exec = a
            t = raw["tiles"]
            trace.append((int(raw["stats"][1]), int(raw["stats"][2]), int(raw["stats"][0]), tuple(int(v) for v in raw["pacman"]),
                          tuple(tuple(int(v) for v in g) for g in raw["ghosts"]), 0, a_exec, base, int(((t == 2) | (t == 3)).sum()), int((t == 3).sum())))
            obs, _, term, trunc, info = self.env.step(a)
        out = {"trace": trace, "noop_start": noops, "terminated": bool(term)}
        if self.hybrid is not None:
            out["selected"] = selected
        return out

    # -- branches
    def replay(self, point):
        if self.restore_mode == "snapshot" and point.get("snapshot") is not None:
            obs, info = snaps.restore(self.env, point["snapshot"])
        else:
            obs, info, _, _ = self._start(int(point.get("noop_start", 0)))     # primitive points: noop_start absent, the no-ops are in the prefix
            for a in point["prefix"]:
                obs, _, _, _, info = self.env.step(int(a))
        same = state_key(raw_observation(self.env)) == state_key(point["raw"])
        if self.hybrid is not None and point.get("hybrid_mask") is not None:       # the capabilities must be exactly as available as when the point was collected
            same = same and bool(np.array_equal(self.hybrid.action_masks(), point["hybrid_mask"]))
        return obs, info, same

    def play(self, point, skill=None, mode=None, commit=20, execution="commit", stop_at_death=True):
        """One branch from `point`: PPO plays throughout, except the first `commit` steps when an intervention acts: `skill` (while it is
        applicable; otherwise PPO acts), or mode "random_legal" / "controller". Outcome fields match selective.BranchRunner.

        execution = "option" (skill only): the skill is executed as an option of at most `commit` steps (skillforge.skills.options): it keeps control
        while it returns a usable action and the FIRST unusable result, a lost life, a level clear or the end of the episode ends it; then PPO plays on.
        `out["option"]` records its duration, termination reason and accumulated (discounted) reward. "commit" (default) is the original window.
        stop_at_death = False lets the branch run on after a lost life to the horizon (or game over), for return comparisons over a matched horizon;
        `died` / `died_step` still record the first lost life. Every frozen protocol uses the default (the branch ends at the first lost life).
        Always recorded in addition (additive fields): the branch's reward under the reference run's own reward objective, undiscounted and discounted
        with its training gamma, levels cleared, lives lost, and the pellets left and stranded pellets at the end."""
        if execution not in ("commit", "option"):
            raise ValueError("execution is commit|option")
        obs, info, same = self.replay(point)
        raw = raw_observation(self.env)
        graph = sel.graph_for(sel.blocked_bytes(raw["tiles"]))
        lives0, score0, level0 = int(info["lives"]), int(info["score"]), int(info.get("level", 0))
        lives_prev, level_prev = lives0, level0
        pel_prev, pill_prev = sel._counts(raw)
        pellets = sel.PelletCounter(self.spec.get("pellet_accounting", "legacy"), raw, info)
        modes_prev = [int(raw["ghosts"][i][3]) for i in range(4)]
        rng = np.random.default_rng([int(self.spec["reference_seed"]), int(point["index"])]) if mode == "random_legal" else None
        gamma = float(self.cfg["ppo"]["gamma"])
        option = OptionExecution(commit, gamma) if (execution == "option" and skill is not None) else None
        out = {"replay_ok": same, "died": False, "pellets_eaten": 0, "pills_eaten": 0, "ghosts_eaten": 0, "min_danger": sel._danger_distance(graph, raw),
               "skill_steps": 0, "died_step": None, "last_skill_step": None, "reward": 0.0, "discounted_return": 0.0, "lives_lost": 0, "levels_cleared": 0, "steps": 0}
        cps = {}
        snap = lambda: {"died": out["died"], "score": int(info["score"]) - score0, "pellets_eaten": out["pellets_eaten"], "pills_eaten": out["pills_eaten"],
                        "ghosts_eaten": out["ghosts_eaten"], "min_danger": out["min_danger"]}
        for t in range(self.horizon):
            raw = raw_observation(self.env)
            act = None
            if option is not None:
                if option.active:
                    act = option.decide(skill.run(self.skill_state(skill, raw, info["ticks"], self.pe.timers()), self.step_budget))
                    if act is not None:
                        out["skill_steps"] += 1
                        out["last_skill_step"] = t
            elif t < commit:
                if skill is not None:
                    r = skill.run(self.skill_state(skill, raw, info["ticks"], self.pe.timers()), self.step_budget)
                    if r.usable:
                        act = r.action
                        out["skill_steps"] += 1
                        out["last_skill_step"] = t
                elif mode == "random_legal":
                    legal = np.nonzero(action_mask(raw, self.eval_mask_mode))[0]
                    act = int(legal[int(rng.integers(0, len(legal)))])
                elif mode == "controller":
                    act = int(self.pe.baseline_action())
            if act is not None and self.hybrid is not None and option is None:
                act = self._allowed(act)                   # a masked intervention action is replaced by the policy's own (counted)
            by_option = act is not None and option is not None
            if act is None:
                act = self.act(obs, raw)
                if self.hybrid is not None:
                    out["policy_steps"] = out.get("policy_steps", 0) + 1
                    out["policy_capability_steps"] = out.get("policy_capability_steps", 0) + int(act >= 5)
            obs, reward, term, trunc, info = self.env.step(int(act))
            out["reward"] += float(reward)
            out["discounted_return"] += (gamma ** t) * float(reward)
            out["steps"] = t + 1
            raw = raw_observation(self.env)
            pel, pill = sel._counts(raw)
            out["pellets_eaten"] = pellets.update(raw, info)
            out["pills_eaten"] += max(pill_prev - pill, 0)
            pel_prev, pill_prev = pel, pill
            modes = [int(raw["ghosts"][i][3]) for i in range(4)]
            out["ghosts_eaten"] += sum(1 for a, b in zip(modes_prev, modes) if a == 3 and b == 4)
            modes_prev = modes
            d = sel._danger_distance(graph, raw)
            if d is not None and (out["min_danger"] is None or d < out["min_danger"]):
                out["min_danger"] = d
            lost = int(info["lives"]) < lives_prev or term
            cleared = int(info.get("level", 0)) > level_prev
            lives_prev, level_prev = int(info["lives"]), int(info.get("level", 0))
            out["lives_lost"] += int(lost)
            out["levels_cleared"] += int(cleared)
            if by_option:
                option.record(reward, life_lost=lost, level_cleared=cleared, done=term or trunc)
            if lost and not out["died"]:
                out["died"] = True
                out["died_step"] = t
            if t + 1 in self.checkpoints:
                cps[t + 1] = snap()
            if term or trunc or (lost and stop_at_death):
                break
        final = snap()
        for c in self.checkpoints:
            cps.setdefault(c, final)
        out["checkpoints"] = cps
        out["score"] = final["score"]
        out["reward"], out["discounted_return"] = round(out["reward"], 4), round(out["discounted_return"], 4)
        tiles = raw["tiles"]
        left = (tiles == 2) | (tiles == 3)
        out["end_pellets_remaining"] = int(left.sum())
        out["end_isolated_pellets"] = _isolated(left)
        if option is not None:
            out["option"] = option.summary()
        return out


