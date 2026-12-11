"""Replays (format skillforge-replay/1): record evaluation episodes of a trained run, and verify replay files.

    python -m skillforge.replay record runs/<run> --suite sto_fixed --select cleared [--checkpoint 500000] [--title "..."]
    python -m skillforge.replay verify pacman_gym/web/replays/*.json

The game is deterministic, so an episode is fully described by its no-op start count and its primitive actions.
`record` plays the suite exactly as skillforge.evaluate does (with the run's action mask, if any), picks one episode (--select index:<i> | cleared |
max_pellets | max_score), re-simulates its actions on a bare PacmanEnv, and writes the replay with the policy's
action probabilities and value estimate per step (computed without sampling, so they do not change the episode).
It adds the replay to pacman_gym/web/replays/index.local.json, the git-ignored list of this machine's recordings, which the browser
demo's Replays tab lists after the bundled examples of index.json (a recording becomes a bundled example only through
`python -m lab.library freeze`, which moves its entry into index.json).
`verify` re-simulates replay files and checks their outcome and final state digest; pacman_gym/web/replay.mjs
does the same in the WASM engine.

File fields: format, engine (source hash, native library hash, frame_skip, max_episode_steps), source (run,
checkpoint, objective, hashes, suite, episode, ...; optional source.training: objective, reward weights incl.
life_loss, ent_coef, gamma, learning_rate, action mask, seed, checkpoint and timesteps, read from the run's config),
title, noop_start, actions (0 noop, 1 up, 2 down, 3 left,
4 right), telemetry {action_probs, value, ...} or null, outcome (episode metrics + final_obs_digest: the first 16 hex
chars of the SHA-1 of the final 942-byte pm_obs_t, as in pacman_gym/parity.py).

Optional telemetry fields, read by the browser Activity panel (files without them stay valid and the panel omits what is missing;
every series has one entry per action, i.e. per policy decision, not counting the no-op start):
    action_probs  per step, the policy's distribution (masked, as the action was drawn from it); 5 entries, or 5 + N for a hybrid run
    value         per step, the value estimate
    action_mask   per step, an integer whose bit i is set when action i was available to the policy (masked runs only)
    decisions     hybrid runs only: the hybrid action index the policy chose (0..4 primitive, 5 + k = skill k); `actions` stays the
                  primitive action that was executed
    hybrid        hybrid runs only: {n_primitive, steps_per_selection, manifest_hash, action_map, skills: [{index, skill_id, version,
                  name, sha256}]}
Skills are one environment step each (steps_per_selection 1): the policy decides again every step, so no skill activation,
termination, commitment length or termination reason exists to record. Recording only reads what the evaluation already computed."""
import argparse, hashlib, json, os, sys

from skillforge import config as config_mod
from skillforge import experiment_meta
from skillforge.envs import raw_observation, vec_action_masks
from skillforge.evaluate import close_all, isolated_rng, load_model, make_eval_envs, policy_act, reset_info, run_config, verify_run_manifest
from skillforge.masking import stood_still
from skillforge.metrics import EpisodeTracker

ROOT = config_mod.ROOT
FORMAT = "skillforge-replay/1"
INDEX_FORMAT = "skillforge-replay-index/1"
REPLAY_DIR = os.path.join(ROOT, "pacman_gym", "web", "replays")
OBS_DATA_BYTES = 942                       # pm_obs_t without trailing padding (as in pacman_gym/parity.py)
ENGINE_SOURCES = ["pacman.c/pacman.c", "pacman_gym/pacman_core.c", "pacman_gym/pacman_headless.h"]
OUTCOME_KEYS = ["score", "levels_cleared", "level_clear_ticks", "pellets_per_level", "deaths", "steps", "game_ticks",
                "terminated", "truncated", "noop_start"]


try:                                       # hybrid runs exist only where skillforge/skills/hybrid_env.py does
    from skillforge.skills.hybrid_env import find_hybrid, build_space
except ImportError:
    def find_hybrid(env):
        return None

    def build_space(cfg):
        return None


def mask_bits(mask):
    """A boolean action mask as an integer: bit i is set when action i was available to the policy."""
    return sum(1 << i for i, m in enumerate(mask) if m)


def hybrid_info(cfg):
    """telemetry.hybrid of a hybrid run (None otherwise): the action order and the frozen skills with their registered names.
    Display data only: when the run's manifest cannot be loaded here (absent, or not a verified manifest), it is left out; record()
    has already built the same action space in play(), so a real recording with a bad manifest fails there instead."""
    try:
        space = build_space(cfg)
    except (OSError, ValueError) as e:           # RegistrationError is a ValueError
        if type(e).__name__ != "RegistrationError" and not isinstance(e, OSError):
            raise
        return None
    if space is None:
        return None
    meta = space.training_metadata()
    library = None
    try:
        from skillforge.skills.library import Library
        library = Library(cfg["hybrid"]["library"])
    except Exception:
        pass
    skills = []
    for k, ((sid, version), s) in enumerate(zip(space.skill_ids, meta["skills"])):
        name = None
        if library is not None:
            try:
                name = library.get(sid, version)[0].get("name")
            except Exception:
                name = None
        skills.append({"index": space.n_primitive + k, "skill_id": sid, "version": version, "name": name, "sha256": s["sha256"]})
    out = {"n_primitive": space.n_primitive, "steps_per_selection": meta["steps_per_selection"],
           "manifest_hash": meta["manifest_hash"], "action_map": meta["action_map"], "skills": skills}
    if config_mod.option_steps(cfg) > 1:                 # multi-step hybrid: telemetry.option_step / option_end describe each execution
        out["steps_per_selection"] = "variable"
        out["max_option_steps"] = config_mod.option_steps(cfg)
    return out


def obs_digest(pacman_env):
    """SHA-1 (16 hex chars) of the raw observation struct; identical to pacman_gym/parity.py and replay.mjs."""
    return hashlib.sha1(bytes(pacman_env.unwrapped._obs)[:OBS_DATA_BYTES]).hexdigest()[:16]


def engine_source_sha256():
    h = hashlib.sha256()
    for rel in ENGINE_SOURCES:
        with open(os.path.join(ROOT, rel), "rb") as f:
            h.update(f.read().replace(b"\r\n", b"\n"))      # line endings differ between checkouts (autocrlf)
    return h.hexdigest()


def play(run_dir, checkpoint, suite_name):
    """Play a suite of a run exactly as evaluation does, with telemetry. Returns (episodes, model, cfg); each
    episode is {noop_start, actions, metrics, telemetry}."""
    import torch
    cfg = run_config(run_dir)
    suite = next((s for s in cfg["eval"]["suites"] if s["name"] == suite_name), None)
    if suite is None:
        raise ValueError(f"no suite {suite_name!r}; suites: {[s['name'] for s in cfg['eval']['suites']]}")
    verify_run_manifest(run_dir, cfg)                  # a hybrid replay uses exactly the manifest recorded at training
    model = load_model(run_dir, checkpoint)
    mode = config_mod.mask_mode(cfg)
    envs = make_eval_envs(cfg)
    venv, seed = envs[suite_name], cfg["eval"]["seed"]
    hybrid_env = find_hybrid(venv.envs[0])
    hybrid = hybrid_env is not None
    multi = hybrid and config_mod.option_steps(cfg) > 1
    out = []
    try:
        with isolated_rng(seed):
            venv.seed(seed)
            obs = venv.reset()
            while len(out) < suite["episodes"]:
                info0 = reset_info(venv)
                tracker = EpisodeTracker(info0)
                ep = {"noop_start": int(info0["noop_start"]), "actions": [], "telemetry": {"action_probs": [], "value": []}}
                # one hybrid replay format (the activity log's): "actions" stays the executed PRIMITIVE actions (what the engine verifies);
                # the policy's own choices are telemetry.decisions, availability is telemetry.action_mask (hybrid mask: primitives + skills)
                if mode != "none":
                    ep["telemetry"]["action_mask"] = []
                if hybrid:
                    ep["telemetry"]["decisions"] = []
                if multi:                               # multi-step hybrid: which primitive steps a running capability executed (0 = a policy decision)
                    ep["telemetry"]["option_step"] = []
                    ep["telemetry"]["option_end"] = []
                act = policy_act(model, cfg, venv, suite["deterministic"])
                while True:
                    # Everything below only reads: the mask is the one the action is drawn from, the distribution is computed
                    # without sampling, and a hybrid selection is resolved from the evaluation the environment already made.
                    with torch.no_grad():
                        t, _ = model.policy.obs_to_tensor(obs)
                        if mode == "none":
                            mask = None
                            dist = model.policy.get_distribution(t)
                        else:                           # the masked distribution the action is drawn from
                            mask = vec_action_masks(venv, mode)
                            dist = model.policy.get_distribution(t, mask)
                        probs = dist.distribution.probs[0]
                        value = model.policy.predict_values(t)[0, 0]
                    ep["telemetry"]["action_probs"].append([round(float(p), 4) for p in probs])
                    ep["telemetry"]["value"].append(round(float(value), 4))
                    if mask is not None:
                        ep["telemetry"]["action_mask"].append(mask_bits(mask[0]))
                    action = act(obs)
                    executed = int(action[0])
                    if hybrid:                          # the policy's index is a hybrid action; the engine runs one primitive
                        env0 = find_hybrid(venv.envs[0])
                        ep["telemetry"]["decisions"].append(executed)
                        executed = int(env0._resolution.resolve(executed).primitive_action)
                    raw = raw_observation(venv.envs[0])
                    obs, _, dones, infos = venv.step(action)
                    tracker.update(infos[0], stopped=not dones[0] and stood_still(raw, raw_observation(venv.envs[0])))
                    if hybrid and int(infos[0]["primitive_action"]) != executed:     # the environment's own record of what it executed
                        raise RuntimeError(f"hybrid step {len(ep['actions'])}: resolved primitive {executed}, environment executed "
                                           f"{infos[0]['primitive_action']}")
                    ep["actions"].append(executed)
                    if multi:
                        # one decision executed k primitive steps: the replay keeps every primitive action (what the engine verifies); the
                        # decision's telemetry (probabilities, value, mask, the selected capability) is repeated for the steps the capability
                        # kept control, marked by option_step = 1, 2, ...; option_end names why the execution ended, on its last step
                        steps = [int(a) for a in infos[0]["option_actions"]]
                        tel = ep["telemetry"]
                        for j, a in enumerate(steps):
                            if j:
                                ep["actions"].append(a)
                                for name in ("action_probs", "value", "action_mask", "decisions"):
                                    if name in tel:
                                        tel[name].append(tel[name][-1])
                            tel["option_step"].append(j)
                            last_of_skill = j == len(steps) - 1 and infos[0].get("hybrid_kind") == "skill"
                            tel["option_end"].append((infos[0].get("option_reason") or "") if last_of_skill else "")
                    if dones[0]:
                        ep["metrics"] = tracker.finish(infos[0], infos[0].get("TimeLimit.truncated", False))
                        out.append(ep)
                        break
    finally:
        close_all(envs)
    return out, model, cfg


def simulate(noop_start, actions, frame_skip=4):
    """Re-simulate on a bare PacmanEnv: noop_start no-op steps, then the actions. Returns (metrics, final digest)."""
    from pacman_gym import PacmanEnv
    env = PacmanEnv(frame_skip=frame_skip)
    try:
        obs, info = env.reset()
        for _ in range(noop_start):
            obs, _, term, _, info = env.step(0)
            if term:
                raise ValueError("episode ended during the no-op start")
        info["noop_start"] = noop_start
        tracker, term = EpisodeTracker(info), False
        for i, a in enumerate(actions):
            if term:
                raise ValueError(f"game over before action {i} of {len(actions)}")
            new, _, term, _, info = env.step(int(a))
            info["noop_start"] = noop_start
            tracker.update(info, stopped=i < len(actions) - 1 and stood_still(obs, new))
            obs = new
        return tracker.finish(info, truncated=not term), obs_digest(env)
    finally:
        env.close()


def select(episodes, how):
    """Index of the episode chosen by --select (episodes: metrics dicts)."""
    if how.startswith("index:"):
        i = int(how.split(":", 1)[1])
        if not 0 <= i < len(episodes):
            raise ValueError(f"index {i} out of range (suite has {len(episodes)} episodes)")
        return i
    keys = {"max_pellets": lambda e: e["levels_cleared"] * 244 + e["dots_eaten_final_level"], "max_score": lambda e: e["score"]}
    if how == "auto":                                    # what the Lab records after training
        cleared = [i for i, e in enumerate(episodes) if e["levels_cleared"] >= 1]
        if cleared:                                      # a level-completing episode: the fastest first clear (lowest index on ties)
            return min(cleared, key=lambda i: (episodes[i]["level_clear_ticks"][0], i))
        return select(episodes, "max_pellets")           # otherwise the episode with the most pellets
    if how in keys:
        return max(range(len(episodes)), key=lambda i: keys[how](episodes[i]))
    if how == "cleared":
        hits = [i for i, e in enumerate(episodes) if e["levels_cleared"] >= 1]
        if not hits:
            raise ValueError("no episode in this suite cleared a level")
        return hits[0]
    raise ValueError(f"unknown selection {how!r} (index:<i> | cleared | max_pellets | max_score | auto)")


def selection_label(how, episodes, index):
    """source.selected_by: how == 'auto' is recorded as what it resolved to."""
    if how != "auto":
        return how
    return "auto:cleared" if episodes[index]["levels_cleared"] >= 1 else "auto:max_pellets"


def auto_title(replay):
    """A title in the style of the bundled replays' ('objective | seed N | steps (model) | suite ep N | result') that starts with the
    run name, so replays recorded automatically for different runs never share a title."""
    s, o = replay["source"], replay["outcome"]
    model = "final model" if s["checkpoint"] == "final" else "checkpoint"
    head = f"{s['run']} | seed {s['seed']} | {s['timesteps']:,} steps ({model}) | {s['suite']} ep {s['episode']}"
    if o["levels_cleared"]:
        return f"{head} | level cleared: score {o['score']}, pellets {o['pellets_per_level']}, level cleared in {o['level_clear_ticks'][0]} ticks"
    return f"{head} | highest pellet count, no level cleared: score {o['score']}, pellets {o['pellets_per_level']}"


def unique_path(path):
    """path, or path with _2, _3... before the extension when it exists (replays are never overwritten)."""
    if not os.path.exists(path):
        return path
    stem, ext = os.path.splitext(path)
    k = 2
    while os.path.exists(f"{stem}_{k}{ext}"):
        k += 1
    return f"{stem}_{k}{ext}"


def training_params(run_dir, checkpoint=None, timesteps=None):
    """The training settings of the recorded model, read from the run's own config.json and meta.json (optional
    source.training field; files without it remain valid)."""
    cfg = run_config(run_dir)
    meta_path = os.path.join(run_dir, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    w = cfg["reward"]["weights"]
    return {"from": os.path.relpath(os.path.join(run_dir, "config.json"), ROOT).replace(os.sep, "/"),
            "objective": cfg["reward"]["objective"], "reward_weights": w, "life_loss": w["life_loss"],
            "ent_coef": cfg["ppo"]["ent_coef"], "gamma": cfg["ppo"]["gamma"], "learning_rate": cfg["ppo"]["learning_rate"],
            "action_mask": config_mod.mask_mode(cfg), "seed": cfg["train"]["seed"],
            "checkpoint": checkpoint if checkpoint is not None else "final", "timesteps": timesteps,
            "training_hash": meta.get("training_hash")}


def record(run_dir, suite_name, how="index:0", checkpoint=None, title="", extensions=None, extra_telemetry=None):
    """Build a verified replay dict for one evaluation episode of a run. Besides the episode it embeds the run's complete
    configuration, provenance, hashes, budgets and checkpoint identity (replay["experiment"], see skillforge.experiment_meta),
    all read from the run's own config.json / meta.json / train_summary.json / evals.jsonl; nothing is re-evaluated.
    extensions: extra experiment metadata for other experiment kinds (e.g. {"skills": {...}} for hybrid PPO);
    extra_telemetry: more per-step series ({name: one value per action}) stored next to action_probs and value."""
    unsupported = experiment_meta.unsupported_sections(experiment_meta._json(os.path.join(run_dir, "config.json")) or {})
    if unsupported:
        raise ValueError(f"{run_dir} uses configuration sections ({', '.join(unsupported)}) that skillforge.config does not know; "
                         "it was trained by a different version of SkillForge and cannot be replayed by this one")
    eps, model, cfg = play(run_dir, checkpoint, suite_name)
    metrics = [e["metrics"] for e in eps]
    index = select(metrics, how)
    return replay_from_episode(run_dir, cfg, eps[index], index, int(model.num_timesteps), suite_name,
                               selection_label(how, metrics, index), checkpoint, title, extensions, extra_telemetry)


def replay_from_episode(run_dir, cfg, ep, index, model_timesteps, suite_name, how, checkpoint=None, title="", extensions=None,
                        extra_telemetry=None):
    """The replay for one played episode (ep: noop_start, actions, metrics, telemetry) of run_dir's model, with the run's
    metadata embedded. Needs no model: record() plays the episode, this assembles, re-simulates and validates it."""
    meta = experiment_meta._json(os.path.join(run_dir, "meta.json")) or {}
    suite = next(s for s in cfg["eval"]["suites"] if s["name"] == suite_name)
    source = {"run": os.path.basename(os.path.normpath(run_dir)), "checkpoint": checkpoint if checkpoint is not None else "final",
              "timesteps": model_timesteps, "objective": cfg["reward"]["objective"], "seed": cfg["train"]["seed"],
              "policy_obs": "features_v2", "action_mask": config_mod.mask_mode(cfg), "training_hash": meta.get("training_hash"),
              "eval_hash": meta.get("eval_hash"), "suite": suite_name, "deterministic": suite["deterministic"],
              "eval_seed": cfg["eval"]["seed"], "episode": index, "selected_by": how,
              "training": training_params(run_dir, checkpoint, model_timesteps)}
    telemetry = dict(ep["telemetry"])
    # hybrid runs: the action order and the frozen skills, described only for an episode the hybrid environment played (it has decisions);
    # telemetry.hybrid without decisions would be an inconsistent replay (telemetry_problems)
    info = hybrid_info(cfg) if telemetry.get("decisions") is not None else None
    if info is not None:
        telemetry["hybrid"] = info
    for name, series in (extra_telemetry or {}).items():
        if name in telemetry or len(series) != len(ep["actions"]):
            raise ValueError(f"extra telemetry {name!r} must be new and have one value per action ({len(ep['actions'])})")
        telemetry[name] = list(series)
    engine = {"frame_skip": cfg["env"]["frame_skip"], "max_episode_steps": cfg["env"]["max_episode_steps"],
              "engine_source_sha256": engine_source_sha256(), "native_library_sha256": meta.get("native_library_sha256")}
    experiment = experiment_meta.build_experiment(run_dir, cfg, checkpoint=checkpoint, checkpoint_timesteps=model_timesteps,
                                                  suite_name=suite_name, extensions=extensions, engine=engine)
    replay = build(ep["noop_start"], ep["actions"], source, title=title, telemetry=telemetry, frame_skip=cfg["env"]["frame_skip"],
                   max_episode_steps=cfg["env"]["max_episode_steps"], native_library_sha256=meta.get("native_library_sha256"),
                   expect=ep["metrics"], experiment=experiment, hybrid=ep.get("hybrid"))
    errors, _ = experiment_meta.validate_experiment(replay)
    if errors:
        raise ValueError("the replay's experiment metadata is inconsistent: " + "; ".join(errors))
    return replay


def build(noop_start, actions, source, title="", telemetry=None, frame_skip=4, max_episode_steps=10000,
          native_library_sha256=None, expect=None, experiment=None, hybrid=None):
    """A replay dict for an episode given by its no-op start and actions, with the outcome from a bare-engine
    re-simulation. expect: episode metrics the re-simulation must reproduce (RuntimeError otherwise)."""
    metrics, digest = simulate(noop_start, actions, frame_skip)
    if expect is not None and any(metrics[k] != expect[k] for k in OUTCOME_KEYS):
        raise RuntimeError("bare-engine re-simulation differs from the evaluation episode")
    replay = {
        "format": FORMAT,
        "engine": {"engine_source_sha256": engine_source_sha256(), "native_library_sha256": native_library_sha256,
                   "frame_skip": frame_skip, "max_episode_steps": max_episode_steps},
        "source": source,
        **({"experiment": experiment} if experiment is not None else {}),     # optional; absent in older replays
        "title": title,
        "noop_start": noop_start,
        "actions": [int(a) for a in actions],
        "telemetry": telemetry,
        **({"hybrid": hybrid} if hybrid is not None else {}),
        "outcome": {**{k: metrics[k] for k in OUTCOME_KEYS}, "final_obs_digest": digest},
    }
    return replay


def verify(replay):
    """Re-simulate a replay; returns a list of problems (empty = verified)."""
    if replay.get("format") != FORMAT:
        return [f"unsupported format {replay.get('format')!r} (expected {FORMAT})"]
    problems = []
    if replay["engine"].get("engine_source_sha256") != engine_source_sha256():
        problems.append("engine sources differ from the recording (outcome checked anyway)")
    try:
        metrics, digest = simulate(replay["noop_start"], replay["actions"], replay["engine"]["frame_skip"])
    except ValueError as e:
        return problems + [str(e)]
    for k in OUTCOME_KEYS:
        if metrics[k] != replay["outcome"][k]:
            problems.append(f"{k}: replay says {replay['outcome'][k]}, re-simulation gives {metrics[k]}")
    if digest != replay["outcome"]["final_obs_digest"]:
        problems.append("final observation digest differs")
    n = len(replay["actions"])
    problems += legacy_hybrid_problems(replay, n)
    tel = replay.get("telemetry") or {}
    for name, series in tel.items():
        if name != "hybrid" and series is not None and len(series) != n:
            problems.append(f"telemetry {name} has {len(series)} entries for {n} actions")
    problems += telemetry_problems(replay, tel)
    problems += [f"metadata: {e}" for e in experiment_meta.validate_experiment(replay)[0]]
    return problems


def legacy_hybrid_problems(replay, n):
    """Replays recorded by the earlier skill-discovery recorder kept the policy's choices in a top-level "hybrid" block
    ({selected, available, manifest_hash, action_map}). New recordings use telemetry.decisions / action_mask / hybrid; this keeps the
    older files verifiable."""
    hyb = replay.get("hybrid")
    if not isinstance(hyb, dict):
        return []
    sel, avail = hyb.get("selected") or [], hyb.get("available") or []
    if len(sel) != n or len(avail) != n:
        return [f"hybrid selections ({len(sel)}) or availability ({len(avail)}) do not match {n} actions"]
    for i, (s, a) in enumerate(zip(sel, replay["actions"])):
        if s < 5 and s != a:
            return [f"step {i}: primitive selection {s} executed as {a}"]
        if not avail[i][s]:
            return [f"step {i}: hybrid action {s} was selected while unavailable"]
    return []


def telemetry_problems(replay, tel):
    """Consistency of the optional activity telemetry (action_mask, decisions, hybrid) with the recorded actions."""
    problems, n = [], len(replay["actions"])
    probs, mask, decisions, hybrid = tel.get("action_probs"), tel.get("action_mask"), tel.get("decisions"), tel.get("hybrid")
    size = (hybrid["n_primitive"] + len(hybrid["skills"])) if hybrid else 5
    if probs and any(len(p) != size for p in probs):
        problems.append(f"telemetry action_probs rows must have {size} entries")
    if mask is not None and len(mask) == n:
        bad = [i for i, m in enumerate(mask) if not isinstance(m, int) or not 0 <= m < (1 << size)]
        if bad:
            problems.append(f"telemetry action_mask has invalid entries (first at step {bad[0]})")
        elif decisions is None:
            off = [i for i, (m, a) in enumerate(zip(mask, replay["actions"])) if not m >> a & 1]
            if off:
                problems.append(f"action {replay['actions'][off[0]]} was masked out at step {off[0]}")
    if hybrid is None:
        if decisions is not None:
            problems.append("telemetry decisions without telemetry hybrid")
    elif decisions is None:
        problems.append("telemetry hybrid without decisions")
    elif len(decisions) == n:
        for i, (d, a) in enumerate(zip(decisions, replay["actions"])):
            if not isinstance(d, int) or not 0 <= d < size:
                problems.append(f"decision {d!r} at step {i} is outside the {size} hybrid actions")
                break
            if d < hybrid["n_primitive"] and d != a:
                problems.append(f"primitive decision {d} at step {i} but action {a} was executed")
                break
            if mask is not None and len(mask) == n and not mask[i] >> d & 1:
                problems.append(f"decision {d} was masked out at step {i}")
                break
    return problems


def hard_problems(problems):
    return [p for p in problems if not p.startswith("engine sources differ")]


def library_listing(file):
    """Ids of the Library experiments that list this replay file, [] if none, None if the Lab's library module is missing."""
    try:
        from lab.library import Library
    except ImportError:
        return None
    lib = Library()
    return [e["id"] for e in lib.bundled() + lib.local() if any(r["file"] == file for r in e["replays"])]


LOCAL_INDEX = "index.local.json"         # this machine's recordings (git-ignored); index.json lists the bundled examples


def read_index(replay_dir, name="index.json"):
    path = os.path.join(replay_dir, name)
    return json.load(open(path)) if os.path.exists(path) else {"format": INDEX_FORMAT, "replays": []}


def add_to_index(replay_dir, file, title, name="index.json"):
    path = os.path.join(replay_dir, name)
    index = read_index(replay_dir, name)
    title = title or file
    taken = {e.get("title") for n in ("index.json", LOCAL_INDEX) for e in read_index(replay_dir, n)["replays"]}   # titles are unique across both lists
    if title in taken:                                   # titles identify replays in the viewer's list
        k = 2
        while f"{title} ({k})" in taken:
            k += 1
        title = f"{title} ({k})"
    index["replays"].append({"file": file, "title": title})
    with open(path, "w") as f:
        json.dump(index, f, indent=2)
        f.write("\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="record an evaluation episode of a run")
    r.add_argument("run")
    r.add_argument("--suite", default="sto_fixed")
    r.add_argument("--select", default="index:0", help="index:<i> | cleared | max_pellets | max_score | auto (a level-completing episode "
                   "if any, else the most pellets)")
    r.add_argument("--auto-title", action="store_true", help="generate the title from the run and the recorded result")
    r.add_argument("--checkpoint", type=int, help="timestep of a checkpoint (default: final model)")
    r.add_argument("--title", default="", help="label shown in the browser demo")
    r.add_argument("--out", help=f"output file (default {os.path.relpath(REPLAY_DIR, ROOT)}/<run>_<suite>_<episode>.json)")
    v = sub.add_parser("verify", help="re-simulate replay files")
    v.add_argument("files", nargs="+")
    a = p.parse_args(argv)
    if a.cmd == "record":
        replay = record(a.run, a.suite, a.select, a.checkpoint, a.title)
        s, o = replay["source"], replay["outcome"]
        if a.auto_title and not a.title:
            replay["title"] = a.title = auto_title(replay)
        out = a.out or unique_path(os.path.join(REPLAY_DIR, f"{s['run']}_{s['checkpoint']}_{a.suite}_{s['episode']}.json"))
        if os.path.exists(out):
            raise FileExistsError(f"{out} exists; replays are never overwritten")
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w") as f:
            json.dump(replay, f, separators=(",", ":"))
        # validate what was actually written: integrity (re-simulation) and the embedded metadata; a bad file is removed
        with open(out, encoding="utf-8") as f:
            written = json.load(f)
        bad = hard_problems(verify(written))
        if bad:
            os.remove(out)
            print(f"error: the written replay does not validate, so it was removed: {'; '.join(bad)}", file=sys.stderr)
            return 1
        indexed = os.path.abspath(os.path.dirname(out)) == os.path.abspath(REPLAY_DIR)
        if indexed:
            add_to_index(REPLAY_DIR, os.path.basename(out), a.title, LOCAL_INDEX)
        print(f"recorded {out}: episode {s['episode']}, {len(replay['actions'])} actions, score {o['score']}, "
              f"pellets {o['pellets_per_level']}, levels cleared {o['levels_cleared']}, digest {o['final_obs_digest']}")
        t = replay["experiment"]["training"]
        print(f"metadata: validated (training hash {replay['experiment']['hashes']['recomputed']['training']}, evaluation hash "
              f"{replay['experiment']['hashes']['recomputed']['evaluation']}, trained {t['trained_timesteps']:,} of "
              f"{t['requested_budget']:,} requested steps, checkpoint {t['checkpoint']})")
        for w in experiment_meta.validate_experiment(replay)[1]:
            print(f"warning: {w}")
        if indexed:
            listed = library_listing(os.path.basename(out))
            if listed is None:
                print("library: not checked (lab.library unavailable)")
            elif not listed:
                print("error: the replay was written and indexed but the experiment Library does not list it", file=sys.stderr)
                return 1
            else:
                print(f"library: listed under {', '.join(listed)}")
        else:
            print("library: not listed (written outside pacman_gym/web/replays/, so it is not in the replay index)")
        return 0
    bad = 0
    for path in a.files:
        data = json.load(open(path))
        if data.get("format") == INDEX_FORMAT:
            print(f"skip  {path}  (replay index)")
            continue
        problems = verify(data)
        bad += bool(hard_problems(problems))
        print(f"{'OK  ' if not hard_problems(problems) else 'FAIL'}  {path}" + (f"  ({'; '.join(problems)})" if problems else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
