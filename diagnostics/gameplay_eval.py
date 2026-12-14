"""Multi-level GAMEPLAY evaluation (never training returns, which are not comparable across reward profiles). No training.

    python -m diagnostics.gameplay_eval RUN [RUN ...] [--pathfinding] [--games 30] [--seeds 10000 20000 30000] [--curriculum]
        [--ablate-capabilities] [--checkpoint STEPS] [--out FILE]

For each run's final model (or --checkpoint STEPS; hybrid runs: with capabilities available AND removed; with --ablate-capabilities on a
multi-capability run, also each individual capability enabled alone while keeping the policy's full action space unchanged) and, with --pathfinding,
the validated pathfinding controller:
  fresh games   argmax play ("det") from seeded 0..30 no-op starts and sampled play ("sto") from the fixed start, for every evaluation seed
                (seed 10000 is the runs' own evaluation seed; the others test generalisation). Standard evaluation is unchanged: fresh level-one games.
  --curriculum  argmax play from curriculum start states (skillforge/curriculum.py pool, close-call stage included), reported per start stage
                and separately from the fresh games.
Per set of games: maximum level reached, mean levels cleared, completion rate by level (share of games clearing at least k levels), time to the
first death (primitive steps; games without one count their length), level-clear time (game ticks), pellets, stagnation (share of steps at
least 50 steps after the last pellet), reversals and tile repetitions per 100 steps, lives lost, score, and for hybrid runs the overall and
per-capability availability, selection rate, chosen-when-available rate, step share and selections per capability. Output: runs/gameplay_eval/<label>.json (or --out)."""
import argparse, collections, concurrent.futures, copy, json, os, re, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
LEVELS_REPORTED = 4


def capability_info(cfg):
    """Manifest capability metadata in action order for a hybrid config, or [] for a standard config."""
    path = (cfg.get("hybrid") or {}).get("manifest")
    if not path:
        return []
    from skillforge.skills.library import load_manifest
    if not os.path.isabs(path) and not os.path.exists(path):
        path = os.path.join(ROOT, path)
    manifest = load_manifest(path)
    return [
        {
            "action_index": int(r["action_index"]),
            "action_name": f"{r['skill_id']}@v{r['version']}",
            "skill_id": r["skill_id"],
            "version": int(r["version"]),
            "name": r.get("name"),
            "origin": r.get("origin"),
            "tier": r.get("tier") or manifest.get("tier"),
        }
        for r in manifest["skills"]
    ]


def _mode_slug(cap):
    raw = str(cap.get("name") or cap["skill_id"])
    return re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_") or f"cap{cap['action_index']}"


def ablation_conditions(cfg, ablate_capabilities=False, ablate_marginal=False):
    """Ordered evaluation conditions as [(mode_name, removed_bool, disabled_actions_set)].
    Preserves the existing ['available', 'removed'] behaviour unless ablate_capabilities=True or ablate_marginal=True on a
    multi-capability hybrid run (all conditions keep the policy's full action space intact and mask out only disabled capabilities):
      - 2 capabilities: available, only_5_..., only_6_..., removed (each only_k is also leave-one-out).
      - 3+ capabilities with ablate_marginal=True: available, without_k_... (leave-one-out marginal contribution), removed.
      - 3+ capabilities with ablate_capabilities=True: available, without_k_... (marginal), only_k_... (solo), removed."""
    from skillforge import config as C
    if not C.is_hybrid(cfg):
        return [("available", False, set())]
    caps = capability_info(cfg)
    all_idx = {c["action_index"] for c in caps}
    if (not ablate_capabilities and not ablate_marginal) or len(caps) < 2:
        return [("available", False, set()), ("removed", True, set(all_idx))]
    conds = [("available", False, set())]
    if len(caps) >= 3:
        for c in caps:
            idx = c["action_index"]
            conds.append((f"without_{idx}_{_mode_slug(c)}", False, {idx}))
        if ablate_capabilities:
            for c in caps:
                idx = c["action_index"]
                conds.append((f"only_{idx}_{_mode_slug(c)}", False, all_idx - {idx}))
    else:
        for c in caps:
            idx = c["action_index"]
            conds.append((f"only_{idx}_{_mode_slug(c)}", False, all_idx - {idx}))
    conds.append(("removed", True, set(all_idx)))
    return conds


def play(venv, act, games, seed, cap_names=None, disabled_actions=None, *,
         record_episodes=False, model=None, cfg=None, deterministic=True, on_episode=None):
    """games argmax/sampled games of one 1-env VecEnv; act(obs) -> action array. Returns per-game records.
    When `record_episodes=True`, captures replay data (noop_start, actions, metrics, telemetry) inline via
    single-pass policy+telemetry inference and returns `(game_records, recorded_episodes)`."""
    from skillforge import config as C
    from skillforge import replay as replay_mod
    from skillforge.envs import raw_observation
    from skillforge.evaluate import isolated_rng
    from skillforge.masking import stood_still
    from skillforge.metrics import EpisodeTracker
    from skillforge.skills.api import player_tile
    from skillforge.skills.hybrid_env import find_hybrid
    env = venv.envs[0]
    h = find_hybrid(env)
    if disabled_actions is not None:
        disabled = {int(i) for i in disabled_actions}
    elif h is not None and h.removed:
        disabled = set(range(5, h.space.size))
    elif h is not None:
        disabled = {int(i) for i in h.disabled_actions}
    else:
        disabled = set()
    hybrid = h is not None
    mode = C.mask_mode(cfg) if (record_episodes and cfg is not None) else "none"
    multi = bool(record_episodes and hybrid and cfg is not None and C.option_steps(cfg) > 1)
    if record_episodes and model is not None:
        model.policy.set_training_mode(False)
    out = []
    recorded = [] if record_episodes else None
    with isolated_rng(seed):
        venv.seed(seed)
        obs = venv.reset()
        start_info = dict(venv.reset_infos[0]) if getattr(venv, "reset_infos", None) else {}
        while len(out) < games:
            tr = EpisodeTracker(start_info or {"level": 0, "lives": 3})
            raw = raw_observation(env)
            g = {"start": start_info.get("curriculum_start", "fresh"), "start_level": int(start_info.get("level", 0)) + 1, "first_death": None,
                 "since": 0, "stagnant": 0, "reversals": 0, "repeats": 0, "decisions": 0, "available": 0, "enabled_available": 0,
                 "selections": 0, "cap_steps": 0, "by_cap": collections.Counter(), "by_cap_steps": collections.Counter(),
                 "by_cap_avail": collections.Counter(), "by_cap_raw_avail": collections.Counter()}
            ep = None
            if record_episodes:
                ep = {"noop_start": int(start_info.get("noop_start", 0)), "actions": [], "telemetry": {"action_probs": [], "value": []}}
                if mode != "none":
                    ep["telemetry"]["action_mask"] = []
                if hybrid:
                    ep["telemetry"]["decisions"] = []
                if multi:
                    ep["telemetry"]["option_step"] = []
                    ep["telemetry"]["option_end"] = []
            recent, tile, pdir = collections.deque([player_tile(raw)], maxlen=16), player_tile(raw), int(raw["pacman"][2])
            while True:
                if record_episodes and model is not None:
                    action, probs, value, mask = replay_mod.policy_step_with_telemetry(model, obs, mode, venv, deterministic)
                    ep["telemetry"]["action_probs"].append([round(float(p), 4) for p in probs])
                    ep["telemetry"]["value"].append(round(float(value), 4))
                    if mask is not None:
                        ep["telemetry"]["action_mask"].append(replay_mod.mask_bits(mask[0]))
                    dec_idx = int(action[0])
                    if hybrid:
                        ep["telemetry"]["decisions"].append(dec_idx)
                        executed = int(h._resolution.resolve(dec_idx).primitive_action)
                    else:
                        executed = dec_idx
                else:
                    action = act(obs)
                    if record_episodes:
                        executed = int(action[0])
                        if hybrid:
                            ep["telemetry"]["decisions"].append(executed)
                            executed = int(h._resolution.resolve(executed).primitive_action)
                obs, _, dones, infos = venv.step(action)
                info, done = infos[0], bool(dones[0])
                if record_episodes:
                    if hybrid and int(info["primitive_action"]) != executed:
                        raise RuntimeError(f"hybrid step {len(ep['actions'])}: resolved primitive {executed}, env executed {info['primitive_action']}")
                    ep["actions"].append(executed)
                    if multi:
                        steps_opt = [int(a) for a in info["option_actions"]]
                        tel = ep["telemetry"]
                        for j, a_opt in enumerate(steps_opt):
                            if j:
                                ep["actions"].append(a_opt)
                                for name in ("action_probs", "value", "action_mask", "decisions"):
                                    if name in tel:
                                        tel[name].append(tel[name][-1])
                            tel["option_step"].append(j)
                            last_of_skill = j == len(steps_opt) - 1 and info.get("hybrid_kind") == "skill"
                            tel["option_end"].append((info.get("option_reason") or "") if last_of_skill else "")
                new = raw_observation(env)
                dots_before = tr.pellets, tr.level
                lives_before = tr.lives
                tr.update(info, stopped=not done and stood_still(raw, new))
                k = int(info.get("option_steps", 1))
                ate = info["level"] > dots_before[1] or (not done and int(new["stats"][3]) > int(raw["stats"][3]))
                g["since"] = 0 if ate else g["since"] + k
                g["stagnant"] += k if g["since"] >= 50 else 0
                if tr.deaths and g["first_death"] is None:
                    g["first_death"] = tr.steps
                nt, nd = player_tile(new), int(new["pacman"][2])
                if nt != tile:
                    g["reversals"] += nd == (pdir + 2) % 4
                    g["repeats"] += (nt in recent) and not ate
                    recent.append(nt)
                tile, pdir = nt, nd
                if info["lives"] < lives_before:
                    recent.clear(); recent.append(nt)
                g["decisions"] += 1
                avail = info.get("hybrid_available") or []
                g["available"] += any(avail[5:])
                g["enabled_available"] += any(m for i, m in enumerate(avail) if i >= 5 and i not in disabled)
                for i in range(5, len(avail)):
                    if avail[i]:
                        key = str(i)
                        g["by_cap_raw_avail"][key] += 1
                        if i not in disabled:
                            g["by_cap_avail"][key] += 1
                if info.get("hybrid_kind") == "skill":
                    idx = int(info.get("hybrid_action"))
                    if idx in disabled:
                        raise RuntimeError(f"disabled capability action {idx} was selected during ablation evaluation")
                    key = str(idx)
                    g["selections"] += 1
                    g["cap_steps"] += k
                    g["by_cap"][key] += 1                                          # action index 5.. = the manifest's capabilities in order
                    g["by_cap_steps"][key] += k
                raw = new
                if done:
                    m = tr.finish(info, info.get("TimeLimit.truncated", False))
                    g.update(m)
                    for ck in ("by_cap", "by_cap_steps", "by_cap_avail", "by_cap_raw_avail"):
                        g[ck] = dict(g[ck])
                    out.append(g)
                    if record_episodes:
                        ep["metrics"] = m
                        recorded.append(ep)
                    if on_episode is not None:
                        on_episode(len(out), games, m)
                    start_info = dict(venv.reset_infos[0]) if getattr(venv, "reset_infos", None) else {}
                    break
    return (out, recorded) if record_episodes else out


def summarize(games, capabilities=None, disabled_actions=None):
    n = len(games)
    cleared = np.array([g["levels_cleared"] for g in games], float)
    steps = np.array([g["steps"] for g in games], float)
    ticks = collections.defaultdict(list)
    for g in games:
        for j, t in enumerate(g["level_clear_ticks"]):
            ticks[g["start_level"] + j].append(t)
    dec, sel, cap = sum(g["decisions"] for g in games), sum(g["selections"] for g in games), sum(g["cap_steps"] for g in games)
    by_cap = collections.Counter()
    by_cap_steps = collections.Counter()
    by_cap_avail = collections.Counter()
    by_cap_raw_avail = collections.Counter()
    for g in games:
        by_cap.update(g["by_cap"])
        by_cap_steps.update(g.get("by_cap_steps") or g["by_cap"])
        by_cap_avail.update(g.get("by_cap_avail") or {})
        by_cap_raw_avail.update(g.get("by_cap_raw_avail") or {})
    disabled = {int(i) for i in (disabled_actions or ())}
    cap_by_idx = {int(c["action_index"]): c for c in (capabilities or ())}
    indices = sorted(set(cap_by_idx) | {int(k) for k in set(by_cap) | set(by_cap_avail) | set(by_cap_raw_avail)})
    has_cap = bool(sel or sum(g["available"] for g in games) or capabilities)
    cap_summary = None
    if has_cap:
        per_cap = {}
        for idx in indices:
            key = str(idx)
            sels = int(by_cap.get(key, 0))
            csteps = int(by_cap_steps.get(key, 0))
            eff_av = int(by_cap_avail.get(key, 0))
            raw_av = int(by_cap_raw_avail.get(key, eff_av))
            meta = cap_by_idx.get(idx) or {}
            per_cap[key] = {
                "action_index": idx,
                **{k: meta[k] for k in ("action_name", "skill_id", "version", "name") if meta.get(k) is not None},
                "enabled": idx not in disabled,
                "available_share": round(eff_av / max(dec, 1), 4),
                "raw_available_share": round(raw_av / max(dec, 1), 4),
                "selections": sels,
                "selection_rate": round(sels / max(dec, 1), 4),
                "chosen_when_available": round(sels / eff_av, 4) if eff_av else None,
                "step_share": round(csteps / max(steps.sum(), 1), 4),
            }
        cap_summary = {
            "available_share": round(sum(g["available"] for g in games) / max(dec, 1), 4),
            "enabled_available_share": round(sum(g.get("enabled_available", g["available"]) for g in games) / max(dec, 1), 4),
            "selection_rate": round(sel / max(dec, 1), 4),
            "step_share": round(cap / max(steps.sum(), 1), 4),
            "mean_duration": round(cap / sel, 2) if sel else None,
            "selections_by_capability": dict(by_cap),
            "per_capability": per_cap,
            **({"disabled_actions": sorted(disabled)} if disabled else {}),
        }
    per100 = lambda k: round(100 * sum(g[k] for g in games) / max(steps.sum(), 1), 2)
    return {"games": n, "max_level_reached": int(max(g["start_level"] + g["levels_cleared"] for g in games)),
            "mean_levels_cleared": round(float(cleared.mean()), 3),
            "completion_by_level": {str(k): round(float((cleared >= k).mean()), 3) for k in range(1, LEVELS_REPORTED + 1)},
            "first_death_steps": round(float(np.mean([g["first_death"] if g["first_death"] is not None else g["steps"] for g in games])), 1),
            "no_death_games": sum(g["first_death"] is None for g in games),
            "clear_ticks_by_level": {str(k): round(float(np.mean(v))) for k, v in sorted(ticks.items())},
            "pellets_mean": round(float(np.mean([sum(g["pellets_per_level"]) for g in games])), 1),
            "first_level_fraction": round(float(np.mean([g["first_level_fraction"] for g in games])), 3),
            "stagnant_share": round(float(sum(g["stagnant"] for g in games) / max(steps.sum(), 1)), 4),
            "reversals_per_100": per100("reversals"), "repeats_per_100": per100("repeats"),
            "lives_lost": round(float(np.mean([g["deaths"] for g in games])), 2), "score": round(float(np.mean([g["score"] for g in games])), 1),
            "steps": round(float(steps.mean()), 1),
            "capability": cap_summary}


def suites(games):
    return [{"name": "det", "deterministic": True, "noop_max": 30, "episodes": games}, {"name": "sto", "deterministic": False, "noop_max": 0, "episodes": games}]


def evaluate_policy(label, cfg, make_act, games, seeds, curriculum, removed=False, disabled_actions=None, capabilities=None):
    from skillforge.envs import make_vec_env
    from skillforge.skills.hybrid_env import find_hybrid
    caps = capability_info(cfg) if capabilities is None else capabilities
    disabled = {int(i) for i in (disabled_actions or ())}
    if removed:
        disabled = {c["action_index"] for c in caps} | disabled
    res = {"fresh": {}, "curriculum_starts": {}}
    for s in suites(games):
        for seed in seeds:
            venv = make_vec_env(cfg, 1, noop_max=s["noop_max"])
            h = find_hybrid(venv.envs[0])
            if h is not None:
                h.removed = bool(removed)
                h.disabled_actions = set(disabled)
            res["fresh"][f"{s['name']}@{seed}"] = summarize(
                play(venv, make_act(venv, s["deterministic"]), s["episodes"], seed, disabled_actions=disabled),
                capabilities=caps, disabled_actions=disabled,
            )
            venv.close()
            print(f"  {label}: fresh {s['name']}@{seed} done", flush=True)
    if curriculum:
        from skillforge import curriculum as cur
        base = cur.resolve({"enabled": True, "weight_danger": 1.0})
        for stage, key in cur.STAGES.items():
            c = copy.deepcopy(cfg)
            c["curriculum"] = dict(base, probability=1.0, **{k: (1.0 if k == key else 0.0) for k in cur.STAGES.values()})
            venv = make_vec_env(c, 1, noop_max=0, curriculum=True)
            h = find_hybrid(venv.envs[0])
            if h is not None:
                h.removed = bool(removed)
                h.disabled_actions = set(disabled)
            res["curriculum_starts"][stage] = summarize(
                play(venv, make_act(venv, True), games, seeds[0], disabled_actions=disabled),
                capabilities=caps, disabled_actions=disabled,
            )
            venv.close()
        print(f"  {label}: curriculum starts done", flush=True)
    return res


def _format_cap_usage(cap):
    if not cap:
        return "-"
    base = f"{cap.get('selection_rate', 0):.4f}"
    per = cap.get("per_capability") or {}
    if not per:
        return base
    parts = []
    for k, info in sorted(per.items(), key=lambda x: int(x[0])):
        tag = f"{k}:" + (f"{info['selection_rate']:.4f}" if info.get("enabled", True) else "off")
        parts.append(tag)
    return f"{base} [{' '.join(parts)}]"


_WORKER_MODELS = {}


def _matching_config_suite(cfg, suite_name, deterministic, noop_max):
    """Map gameplay_eval suite ('det'/'sto') to the run's configured eval suite name (e.g. 'det_noop30'/'sto_fixed')."""
    suites_cfg = (cfg.get("eval") or {}).get("suites") or []
    for s in suites_cfg:
        if bool(s.get("deterministic")) == bool(deterministic) and int(s.get("noop_max", 0)) == int(noop_max):
            return s["name"]
    for s in suites_cfg:
        if bool(s.get("deterministic")) == bool(deterministic):
            return s["name"]
    return suite_name


def _save_recorded_episode(out_dir, run_dir, run_name, raw_cfg, mode, suite_short, deterministic, noop_max, seed,
                           checkpoint, model_timesteps, selected_ep, selected_idx, how_label):
    """Assemble, verify, and write one replay recorded inline during gameplay_eval. Never re-evaluates the policy."""
    from skillforge import config as C
    from skillforge import replay as replay_mod
    cfg_suite = _matching_config_suite(raw_cfg, suite_short, deterministic, noop_max)
    cfg_eval_seed = (raw_cfg.get("eval") or {}).get("seed")
    in_cfg_suites = any(s.get("name") == cfg_suite for s in ((raw_cfg.get("eval") or {}).get("suites") or []))
    # Full experiment-metadata replay when matching the run's official eval seed and unablated policy;
    # otherwise write a clean verified skillforge-replay/1 file without conflicting experiment hashes.
    if mode == "available" and in_cfg_suites and int(seed) == int(cfg_eval_seed):
        rep = replay_mod.replay_from_episode(
            run_dir, raw_cfg, selected_ep, selected_idx, int(model_timesteps), cfg_suite, how_label, checkpoint=checkpoint, title=""
        )
        rep["title"] = replay_mod.auto_title(rep)
        fname = f"{run_name}_{rep['source']['checkpoint']}_{cfg_suite}_{selected_idx}.json"
    else:
        meta_path = os.path.join(run_dir, "meta.json")
        if os.path.exists(meta_path):
            with open(meta_path, encoding="utf-8") as mf:
                meta = json.load(mf)
        else:
            meta = {}
        source = {
            "run": run_name, "checkpoint": checkpoint if checkpoint is not None else "final",
            "timesteps": int(model_timesteps), "objective": raw_cfg["reward"]["objective"], "seed": raw_cfg["train"]["seed"],
            "policy_obs": "features_v2", "action_mask": C.mask_mode(raw_cfg),
            "training_hash": meta.get("training_hash"), "eval_hash": meta.get("eval_hash"),
            "suite": f"{suite_short}@{seed}", "deterministic": bool(deterministic),
            "eval_seed": int(seed), "episode": int(selected_idx), "selected_by": how_label,
            "ablation_mode": mode, "training": replay_mod.training_params(run_dir, checkpoint, int(model_timesteps)),
        }
        telemetry = dict(selected_ep["telemetry"])
        if telemetry.get("decisions") is not None:
            info = replay_mod.hybrid_info(raw_cfg)
            if info is not None:
                telemetry["hybrid"] = info
        title = (f"{run_name} ({mode}) | {suite_short}@{seed} ep {selected_idx} | "
                 f"score {selected_ep['metrics']['score']}, levels {selected_ep['metrics']['levels_cleared']}")
        rep = replay_mod.build(
            selected_ep["noop_start"], selected_ep["actions"], source, title=title, telemetry=telemetry,
            frame_skip=raw_cfg["env"]["frame_skip"], max_episode_steps=raw_cfg["env"]["max_episode_steps"],
            native_library_sha256=meta.get("native_library_sha256"), expect=selected_ep["metrics"],
            collision_mode=C.collision_mode(raw_cfg),     # the engine the episode was played on (strict runs need the strict engine)
        )
        fname = f"{run_name}_{source['checkpoint']}_{mode}_{suite_short}_s{seed}_ep{selected_idx}.json"
    out_path = replay_mod.unique_path(os.path.join(out_dir, fname))
    return replay_mod.write_verified_replay(rep, out_path, index_if_web=True)


def _run_eval_job(job, model=None):
    """Execute one independent (run, mode, fresh|curriculum, suite|stage, seed) job. Picklable for ProcessPoolExecutor."""
    import torch
    from skillforge import config as C
    from skillforge import replay as replay_mod
    from skillforge.envs import make_vec_env
    from skillforge.evaluate import load_model, policy_act
    from skillforge.skills.hybrid_env import find_hybrid

    if job.get("torch_threads") is not None:
        torch.set_num_threads(int(job["torch_threads"]))
    t0 = time.perf_counter()
    cfg = copy.deepcopy(job["cfg"])
    is_pathfinding = bool(job.get("pathfinding"))
    if not is_pathfinding and model is None:
        key = (job["run_dir"], job["checkpoint"])
        model = _WORKER_MODELS.get(key)
        if model is None:
            model = load_model(job["run_dir"], job["checkpoint"])
            _WORKER_MODELS[key] = model
    if job["section"] == "curriculum_starts":
        from skillforge import curriculum as cur
        base = cur.resolve({"enabled": True, "weight_danger": 1.0})
        stage_key = cur.STAGES[job["key"]]
        cfg["curriculum"] = dict(base, probability=1.0, **{k: (1.0 if k == stage_key else 0.0) for k in cur.STAGES.values()})
        venv = make_vec_env(cfg, 1, noop_max=0, curriculum=True)
    else:
        venv = make_vec_env(cfg, 1, noop_max=int(job["noop_max"]))
    try:
        h = find_hybrid(venv.envs[0])
        disabled = {int(i) for i in job["disabled_actions"]}
        if h is not None:
            h.removed = bool(job["removed"])
            h.disabled_actions = set(disabled)
        if is_pathfinding:
            act = lambda obs, e=venv.envs[0].unwrapped: np.array([e.baseline_action()])
        else:
            act = policy_act(model, cfg, venv, bool(job["deterministic"]))
        want_rec = bool(job.get("record_replay")) and not is_pathfinding and job["section"] == "fresh"
        if want_rec:
            games_out, rec_eps = play(
                venv, act, int(job["games"]), int(job["seed"]), disabled_actions=disabled,
                record_episodes=True, model=model, cfg=cfg, deterministic=bool(job["deterministic"]),
            )
            metrics = [e["metrics"] for e in rec_eps]
            sel_idx = replay_mod.select(metrics, job["replay_select"])
            sel_label = replay_mod.selection_label(job["replay_select"], metrics, sel_idx)
            replay_payload = {"episode": rec_eps[sel_idx], "index": sel_idx, "how_label": sel_label,
                              "model_timesteps": int(model.num_timesteps)}
        else:
            games_out = play(venv, act, int(job["games"]), int(job["seed"]), disabled_actions=disabled)
            replay_payload = None
        summary = summarize(games_out, capabilities=job["capabilities"], disabled_actions=disabled)
    finally:
        venv.close()
    return {
        "run_name": job["run_name"], "mode": job["mode"], "section": job["section"], "key": job["key"],
        "summary": summary, "seconds": round(time.perf_counter() - t0, 2),
        "replay_payload": replay_payload,
        "meta": {"run_dir": job.get("run_dir"), "suite_short": job.get("suite_short"),
                 "deterministic": job.get("deterministic"), "noop_max": job.get("noop_max"),
                 "seed": job.get("seed"), "checkpoint": job.get("checkpoint")},
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--pathfinding", action="store_true")
    ap.add_argument("--games", type=int, default=30)
    ap.add_argument("--seeds", type=int, nargs="+", default=[10000, 20000, 30000])
    ap.add_argument("--curriculum", action="store_true")
    ap.add_argument("--ablate-capabilities", action="store_true",
                    help="on multi-capability hybrid runs, evaluate full capability ablation (leave-one-out marginal for 3+ caps + each capability individually) while keeping the full action space")
    ap.add_argument("--ablate-marginal", action="store_true",
                    help="on 3+ capability hybrid runs, evaluate available, each leave-one-out without_<idx> condition (marginal contribution), and removed (for 2 caps, same as --ablate-capabilities)")
    ap.add_argument("--checkpoint", type=int, default=None, help="timestep of checkpoints/model_<N>_steps.zip (default: final model)")
    ap.add_argument("--workers", type=int, default=1, help="parallel worker processes across independent (mode, suite, seed) jobs (preserves exact RNG per job)")
    ap.add_argument("--torch-threads", type=int, default=1, help="PyTorch CPU threads per process (default 1: fastest for single-env inference and parallel workers)")
    ap.add_argument("--record-replay", metavar="DIR", default=None, help="record verified replays inline during evaluation without re-evaluating suites")
    ap.add_argument("--replay-select", default="auto", help="episode selector for --record-replay (auto | cleared | max_pellets | max_score | index:<i>)")
    ap.add_argument("--replay-modes", choices=("available", "all"), default="available",
                    help="which conditions record replays when --record-replay is set (default: available)")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    import torch
    from skillforge import config as C
    from skillforge import lineage as lineage_mod
    from skillforge.evaluate import load_model, run_config, verify_run_manifest
    from skillforge.progress import ProgressReporter

    if a.torch_threads is not None:
        torch.set_num_threads(int(a.torch_threads))
    workers = max(int(a.workers), 1)
    out = {"note": "gameplay only; fresh games are the standard evaluation, curriculum starts are reported separately", "games": a.games,
           "seeds": a.seeds, "results": {}}
    if a.checkpoint is not None:
        out["checkpoint"] = a.checkpoint
    if a.ablate_capabilities:
        out["ablate_capabilities"] = True
    if a.ablate_marginal:
        out["ablate_marginal"] = True
    t0 = time.time()

    jobs = []
    loaded_models = {}
    raw_cfgs = {}
    cap_meta = {}
    lineage_meta = {}

    def _enqueue(run_name, run_dir, cfg, mode, removed, disabled, caps, *, pathfinding=False):
        out["results"].setdefault(run_name, {}).setdefault(mode, {"fresh": {}, "curriculum_starts": {}})
        dis_list = sorted({int(i) for i in disabled} | ({c["action_index"] for c in caps} if removed else set()))
        rec_flag = bool(a.record_replay) and not pathfinding and (a.replay_modes == "all" or mode == "available")
        for s in suites(a.games):
            for seed in a.seeds:
                jobs.append({
                    "run_name": run_name, "run_dir": run_dir, "cfg": cfg, "mode": mode, "section": "fresh",
                    "key": f"{s['name']}@{seed}", "suite_short": s["name"], "deterministic": s["deterministic"],
                    "noop_max": s["noop_max"], "games": s["episodes"], "seed": seed,
                    "removed": bool(removed), "disabled_actions": dis_list, "capabilities": caps,
                    "checkpoint": a.checkpoint, "pathfinding": pathfinding, "torch_threads": a.torch_threads,
                    "record_replay": rec_flag, "replay_select": a.replay_select,
                })
        if a.curriculum:
            from skillforge import curriculum as cur
            for stage in cur.STAGES:
                jobs.append({
                    "run_name": run_name, "run_dir": run_dir, "cfg": cfg, "mode": mode, "section": "curriculum_starts",
                    "key": stage, "suite_short": stage, "deterministic": True,
                    "noop_max": 0, "games": a.games, "seed": a.seeds[0],
                    "removed": bool(removed), "disabled_actions": dis_list, "capabilities": caps,
                    "checkpoint": a.checkpoint, "pathfinding": pathfinding, "torch_threads": a.torch_threads,
                    "record_replay": False, "replay_select": a.replay_select,
                })

    if a.pathfinding:
        cfg_pf = C.load_config(None, ['mask.mode="stationary"'])
        _enqueue("pathfinding", None, cfg_pf, "available", False, set(), [], pathfinding=True)

    for run in a.runs:
        d = run if os.path.isdir(run) else os.path.join("runs", run)
        raw_cfg = run_config(d)
        cfg = copy.deepcopy(raw_cfg)
        cfg.pop("curriculum", None)                                        # evaluation never uses training curriculum starts
        if C.is_hybrid(cfg):
            verify_run_manifest(d, cfg)
        model = load_model(d, a.checkpoint)
        caps = capability_info(cfg)
        name = os.path.basename(os.path.normpath(d))
        raw_cfgs[name] = raw_cfg
        if workers == 1:
            loaded_models[(d, a.checkpoint)] = model
        if caps:
            cap_meta[name] = caps
        lineage_meta[name] = lineage_mod.for_run(d, checkpoint=a.checkpoint, current_steps=int(model.num_timesteps))
        conds = ablation_conditions(cfg, ablate_capabilities=a.ablate_capabilities, ablate_marginal=a.ablate_marginal)
        for mode, rem, dis in conds:
            _enqueue(name, d, cfg, mode, rem, dis, caps)
        if workers > 1:
            del model

    reporter = ProgressReporter(len(jobs), label="gameplay_eval", unit="jobs")
    recorded_replays = []

    def _consume(res):
        out["results"][res["run_name"]][res["mode"]][res["section"]][res["key"]] = res["summary"]
        detail = f"{res['run_name']}:{res['mode']} {res['key']} ({res['seconds']:.1f}s)"
        if res["replay_payload"] is not None and a.record_replay:
            rp = res["replay_payload"]
            rm = res["meta"]
            rpath = _save_recorded_episode(
                a.record_replay, rm["run_dir"], res["run_name"], raw_cfgs[res["run_name"]],
                res["mode"], rm["suite_short"], rm["deterministic"], rm["noop_max"], rm["seed"],
                rm["checkpoint"], rp["model_timesteps"], rp["episode"], rp["index"], rp["how_label"],
            )
            recorded_replays.append({"run": res["run_name"], "mode": res["mode"], "key": res["key"],
                                     "episode": rp["index"], "selected_by": rp["how_label"], "file": rpath})
            detail += f" -> replay {os.path.basename(rpath)}"
        print("  " + reporter.update(1, detail=detail), flush=True)

    # Pre-populate nested keys in deterministic job order so parallel completion order never shuffles JSON keys.
    for j in jobs:
        out["results"][j["run_name"]][j["mode"]][j["section"]][j["key"]] = None

    if workers == 1 or len(jobs) <= 1:
        for j in jobs:
            m_obj = None if j["pathfinding"] else loaded_models.get((j["run_dir"], j["checkpoint"]))
            _consume(_run_eval_job(j, model=m_obj))
    else:
        max_w = min(workers, len(jobs))
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_w) as ex:
            futs = [ex.submit(_run_eval_job, j) for j in jobs]
            for fut in concurrent.futures.as_completed(futs):
                _consume(fut.result())

    if cap_meta:
        out["capabilities"] = cap_meta
    if lineage_meta:
        out["lineage"] = lineage_meta
    if recorded_replays:
        recorded_replays.sort(key=lambda r: (r["run"], r["mode"], r["key"]))
        out["replays"] = recorded_replays
    out["seconds"] = round(time.time() - t0)
    path = a.out or os.path.join("runs", "gameplay_eval", "_".join(sorted(out["results"]))[:120] + ".json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    mode_w = max([9] + [len(m) for modes in out["results"].values() for m in modes])
    for name, modes in out["results"].items():
        for m, r in modes.items():
            for k, v in list(r["fresh"].items()) + [(f"start:{s}", v) for s, v in r["curriculum_starts"].items()]:
                print(f"{name[:30]:<30} {m:<{mode_w}} {k:<22} maxL {v['max_level_reached']} meanL {v['mean_levels_cleared']:.2f} "
                      f"byL {list(v['completion_by_level'].values())} death1 {v['first_death_steps']:.0f} pel {v['pellets_mean']:.0f} "
                      f"stag {v['stagnant_share']:.3f} rev {v['reversals_per_100']} rep {v['repeats_per_100']} cap {_format_cap_usage(v['capability'])}")
    print("wrote", path)
    return out


if __name__ == "__main__":
    main()
