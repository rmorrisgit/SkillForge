"""Multi-level GAMEPLAY evaluation (never training returns, which are not comparable across reward profiles). No training.

    python -m diagnostics.gameplay_eval RUN [RUN ...] [--pathfinding] [--games 30] [--seeds 10000 20000 30000] [--curriculum] [--out FILE]

For each run's final model (hybrid runs: with capabilities available AND removed) and, with --pathfinding, the validated pathfinding controller:
  fresh games   argmax play ("det") from seeded 0..30 no-op starts and sampled play ("sto") from the fixed start, for every evaluation seed
                (seed 10000 is the runs' own evaluation seed; the others test generalisation). Standard evaluation is unchanged: fresh level-one games.
  --curriculum  argmax play from curriculum start states (skillforge/curriculum.py pool, close-call stage included), reported per start stage
                and separately from the fresh games.
Per set of games: maximum level reached, mean levels cleared, completion rate by level (share of games clearing at least k levels), time to the
first death (primitive steps; games without one count their length), level-clear time (game ticks), pellets, stagnation (share of steps at
least 50 steps after the last pellet), reversals and tile repetitions per 100 steps, lives lost, score, and for hybrid runs the capability
selection rate, step share and selections per capability. Output: runs/gameplay_eval/<label>.json (or --out)."""
import argparse, collections, copy, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
LEVELS_REPORTED = 4


def play(venv, act, games, seed, cap_names=None):
    """games argmax/sampled games of one 1-env VecEnv; act(obs) -> action array. Returns per-game records."""
    from skillforge.envs import raw_observation
    from skillforge.evaluate import isolated_rng
    from skillforge.masking import stood_still
    from skillforge.metrics import EpisodeTracker
    from skillforge.skills.api import player_tile
    env = venv.envs[0]
    out = []
    with isolated_rng(seed):
        venv.seed(seed)
        obs = venv.reset()
        start_info = dict(venv.reset_infos[0]) if getattr(venv, "reset_infos", None) else {}
        while len(out) < games:
            tr = EpisodeTracker(start_info or {"level": 0, "lives": 3})
            raw = raw_observation(env)
            g = {"start": start_info.get("curriculum_start", "fresh"), "start_level": int(start_info.get("level", 0)) + 1, "first_death": None,
                 "since": 0, "stagnant": 0, "reversals": 0, "repeats": 0, "decisions": 0, "available": 0, "selections": 0, "cap_steps": 0, "by_cap": collections.Counter()}
            recent, tile, pdir = collections.deque([player_tile(raw)], maxlen=16), player_tile(raw), int(raw["pacman"][2])
            while True:
                obs, _, dones, infos = venv.step(act(obs))
                info, done = infos[0], bool(dones[0])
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
                g["available"] += any((info.get("hybrid_available") or [])[5:])
                if info.get("hybrid_kind") == "skill":
                    g["selections"] += 1
                    g["cap_steps"] += k
                    g["by_cap"][str(info.get("hybrid_action"))] += 1                          # action index 5.. = the manifest's capabilities in order
                raw = new
                if done:
                    m = tr.finish(info, info.get("TimeLimit.truncated", False))
                    g.update(m)
                    g["by_cap"] = dict(g["by_cap"])
                    out.append(g)
                    start_info = dict(venv.reset_infos[0]) if getattr(venv, "reset_infos", None) else {}
                    break
    return out


def summarize(games):
    n = len(games)
    cleared = np.array([g["levels_cleared"] for g in games], float)
    steps = np.array([g["steps"] for g in games], float)
    ticks = collections.defaultdict(list)
    for g in games:
        for j, t in enumerate(g["level_clear_ticks"]):
            ticks[g["start_level"] + j].append(t)
    dec, sel, cap = sum(g["decisions"] for g in games), sum(g["selections"] for g in games), sum(g["cap_steps"] for g in games)
    by_cap = collections.Counter()
    for g in games:
        by_cap.update(g["by_cap"])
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
            "capability": None if not sel and not sum(g["available"] for g in games) else {"available_share": round(sum(g["available"] for g in games) / max(dec, 1), 4), "selection_rate": round(sel / max(dec, 1), 4), "step_share": round(cap / max(steps.sum(), 1), 4),
                                                "mean_duration": round(cap / sel, 2) if sel else None, "selections_by_capability": dict(by_cap)}}


def suites(games):
    return [{"name": "det", "deterministic": True, "noop_max": 30, "episodes": games}, {"name": "sto", "deterministic": False, "noop_max": 0, "episodes": games}]


def evaluate_policy(label, cfg, make_act, games, seeds, curriculum, removed=False):
    from skillforge.envs import make_vec_env
    from skillforge.skills.hybrid_env import find_hybrid
    res = {"fresh": {}, "curriculum_starts": {}}
    for s in suites(games):
        for seed in seeds:
            venv = make_vec_env(cfg, 1, noop_max=s["noop_max"])
            h = find_hybrid(venv.envs[0])
            if h is not None:
                h.removed = removed
            res["fresh"][f"{s['name']}@{seed}"] = summarize(play(venv, make_act(venv, s["deterministic"]), s["episodes"], seed))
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
                h.removed = removed
            res["curriculum_starts"][stage] = summarize(play(venv, make_act(venv, True), games, seeds[0]))
            venv.close()
        print(f"  {label}: curriculum starts done", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--pathfinding", action="store_true")
    ap.add_argument("--games", type=int, default=30)
    ap.add_argument("--seeds", type=int, nargs="+", default=[10000, 20000, 30000])
    ap.add_argument("--curriculum", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    from skillforge import config as C
    from skillforge.evaluate import load_model, policy_act, run_config
    out = {"note": "gameplay only; fresh games are the standard evaluation, curriculum starts are reported separately", "games": a.games,
           "seeds": a.seeds, "results": {}}
    t0 = time.time()
    if a.pathfinding:
        cfg = C.load_config(None, ['mask.mode="stationary"'])
        act = lambda venv, det: (lambda obs, e=venv.envs[0].unwrapped: np.array([e.baseline_action()]))
        out["results"]["pathfinding"] = {"available": evaluate_policy("pathfinding", cfg, act, a.games, a.seeds, a.curriculum)}
    for run in a.runs:
        d = run if os.path.isdir(run) else os.path.join("runs", run)
        cfg = run_config(d)
        cfg.pop("curriculum", None)                                        # evaluation never uses training curriculum starts
        model = load_model(d)
        act = lambda venv, det: policy_act(model, cfg, venv, det)
        modes = ["available", "removed"] if C.is_hybrid(cfg) else ["available"]
        out["results"][os.path.basename(d)] = {m: evaluate_policy(f"{os.path.basename(d)}:{m}", cfg, act, a.games, a.seeds, a.curriculum, m == "removed")
                                               for m in modes}
    out["seconds"] = round(time.time() - t0)
    path = a.out or os.path.join("runs", "gameplay_eval", "_".join(sorted(out["results"]))[:120] + ".json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w"), indent=1)
    for name, modes in out["results"].items():
        for m, r in modes.items():
            for k, v in list(r["fresh"].items()) + [(f"start:{s}", v) for s, v in r["curriculum_starts"].items()]:
                cap = v["capability"] or {}
                print(f"{name[:30]:<30} {m:<9} {k:<22} maxL {v['max_level_reached']} meanL {v['mean_levels_cleared']:.2f} "
                      f"byL {list(v['completion_by_level'].values())} death1 {v['first_death_steps']:.0f} pel {v['pellets_mean']:.0f} "
                      f"stag {v['stagnant_share']:.3f} rev {v['reversals_per_100']} rep {v['repeats_per_100']} cap {cap.get('selection_rate', '-')}")
    print("wrote", path)


if __name__ == "__main__":
    main()
